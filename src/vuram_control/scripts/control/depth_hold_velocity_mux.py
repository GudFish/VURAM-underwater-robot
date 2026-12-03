#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
功能：在平面速度指令基础上叠加定深控制，向下游控制链路输出完整三轴速度指令。
输入：通过 ROS 参数、状态话题、里程计话题和控制输入话题接收运行配置与控制量。
输出：发布速度、姿态或位置控制相关消息，并维护控制器内部状态。
"""
import math
import threading
import time

import rospy
from geometry_msgs.msg import Twist
from mavros_msgs.msg import State
from nav_msgs.msg import Odometry


class DepthHoldVelocityMux:
    """
    功能：将平面速度命令与定深控制输出进行融合，生成最终的三轴速度指令。
    输入：构造阶段通常无显式位置参数，主要依赖 ROS 参数、订阅话题和内部成员状态。
    输出：初始化并维护该对象的运行状态，供后续回调、计算或消息发布流程使用。
    """
    def __init__(self):
        """
        功能：初始化当前对象，读取参数、创建订阅发布器并准备运行时状态。
        输入：无显式构造参数；通过 ROS 参数、话题配置和成员变量完成初始化。
        输出：无显式返回；完成对象初始化、资源创建与成员状态准备。
        """
        rospy.init_node('depth_hold_velocity_mux', anonymous=True)

        self.state_topic = rospy.get_param('~state_topic', '/mavros/state')
        self.odom_topic = rospy.get_param('~odom_topic', '/mavros/local_position/odom')
        self.input_vel_topic = rospy.get_param('~input_vel_topic', '/target_velocity_xy')
        self.output_vel_topic = rospy.get_param('~output_vel_topic', '/target_velocity')

        self.control_rate = rospy.get_param('~control_rate', 10.0)
        self.timeout = rospy.get_param('~timeout', 0.5)
        self.odom_timeout = float(rospy.get_param('~odom_timeout', 0.5))
        self.depth_kp = rospy.get_param('~depth_kp', 0.9)
        self.depth_kd = rospy.get_param('~depth_kd', 0.6)
        self.max_abs_vz = rospy.get_param('~max_abs_vz', 0.25)
        self.depth_deadband = rospy.get_param('~depth_deadband', 0.03)
        self.vz_deadband = rospy.get_param('~vz_deadband', 0.02)
        self.reset_depth_on_rearm = rospy.get_param('~reset_depth_on_rearm', True)
        # 禁用定深控制：强制垂向速度指令输出 0（仅转发平面 xy 指令）。
        # 用于只做水平面目标跟踪、不允许 z 方向控制的实验（如 target_tracking_real）。
        self.disable_depth_ctrl = bool(rospy.get_param('~disable_depth_ctrl', False))

        if not (all(math.isfinite(value) and value > 0 for value in
                    (self.control_rate, self.timeout, self.odom_timeout, self.max_abs_vz))
                and all(map(math.isfinite, (self.depth_kp, self.depth_kd,
                                            self.depth_deadband, self.vz_deadband)))):
            raise ValueError('invalid depth hold rate, timeout or gains')

        self.lock = threading.Lock()
        self.odom_time = None
        self.current_z = 0.0
        self.current_vz_enu = 0.0
        self.hold_z = None
        self.last_armed = False

        self.planar = None

        self.state_sub = rospy.Subscriber(self.state_topic, State, self.state_cb, queue_size=1)
        self.odom_sub = rospy.Subscriber(self.odom_topic, Odometry, self.odom_cb, queue_size=1)
        self.input_sub = rospy.Subscriber(self.input_vel_topic, Twist, self.input_vel_cb, queue_size=1)
        self.output_pub = rospy.Publisher(self.output_vel_topic, Twist, queue_size=1)

        period = 1.0 / self.control_rate
        self.timer = rospy.Timer(rospy.Duration(period), self.timer_cb, reset=True)
        rospy.loginfo('Depth-hold mux started. input=%s output=%s', self.input_vel_topic, self.output_vel_topic)

    def odom_fresh(self, now):
        if self.odom_time is None:
            return False
        received, stamp = self.odom_time
        return (0 <= now - received <= self.odom_timeout and not stamp.is_zero()
                and -.05 <= (rospy.Time.now() - stamp).to_sec() <= self.odom_timeout
                and all(map(math.isfinite, (self.current_z, self.current_vz_enu))))

    def capture_hold_depth(self, reason):
        if self.odom_fresh(time.monotonic()):
            self.hold_z = self.current_z
            rospy.loginfo('Depth reference latched from %s: z_ref=%.3f m', reason, self.hold_z)

    def state_cb(self, msg):
        with self.lock:
            if not self.last_armed and msg.armed:
                self.capture_hold_depth('arming event')
            if self.last_armed and not msg.armed and self.reset_depth_on_rearm:
                self.hold_z = None
            self.last_armed = msg.armed

    def odom_cb(self, msg):
        with self.lock:
            self.current_z = msg.pose.pose.position.z
            self.current_vz_enu = msg.twist.twist.linear.z
            self.odom_time = (time.monotonic(), msg.header.stamp)
            if self.last_armed and self.hold_z is None:
                self.capture_hold_depth('first odom after arming')

    def input_vel_cb(self, msg):
        with self.lock:
            xy = (msg.linear.x, msg.linear.y)
            now = time.monotonic()
            self.planar = (now, xy) if all(map(math.isfinite, xy)) and self.odom_fresh(now) else None

    def compute_vz_cmd(self):
        if self.hold_z is None:
            return 0.0

        # Odom z is ENU up-positive. BODY_NED velocity.z is down-positive.
        error = self.hold_z - self.current_z
        if abs(error) < self.depth_deadband and abs(self.current_vz_enu) < self.vz_deadband:
            return 0.0

        command = self.depth_kp * error + self.depth_kd * self.current_vz_enu
        if not math.isfinite(command):
            rospy.logwarn_throttle(5.0, 'Depth mux: invalid vertical velocity; commanding zero')
            return 0.0
        return max(-self.max_abs_vz, min(self.max_abs_vz, command))

    def timer_cb(self, _event):
        out = Twist()
        with self.lock:
            now = time.monotonic()
            if not self.odom_fresh(now):
                self.planar = None
                rospy.logwarn_throttle(5.0, 'Depth mux: odometry missing, stale or invalid; commanding zero')
            else:
                if self.planar is not None and now - self.planar[0] <= self.timeout:
                    out.linear.x, out.linear.y = self.planar[1]
                else:
                    rospy.logwarn_throttle(5.0, 'Depth mux: planar velocity missing, stale or invalid')
                if not self.disable_depth_ctrl:
                    out.linear.z = self.compute_vz_cmd()
            self.output_pub.publish(out)

    def run(self):
        """
        功能：执行 `run` 对应的核心处理逻辑。
        输入：无显式输入参数；主要依赖对象当前状态、成员配置或全局上下文。
        输出：无显式返回；持续进入事件循环并保持节点运行。
        """
        rospy.spin()


if __name__ == '__main__':
    try:
        node = DepthHoldVelocityMux()
        node.run()
    except rospy.ROSInterruptException:
        pass
