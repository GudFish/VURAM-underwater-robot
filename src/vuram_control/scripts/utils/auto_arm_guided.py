#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
功能：在仿真启动后自动将飞控切换到 GUIDED 模式并解锁（ARM）。
      等待场景（目标与障碍物）生成就绪后，再延迟 arm_delay 秒，
      然后请求 GUIDED，等飞控回报模式后再 ARM。
      这样确保每次测试在相同的场景初始状态下开始，保证对比公正。

用法：
  rosrun vuram_control auto_arm_guided.py _arm_delay:=5.0 _scene_timeout:=60.0
"""
import math
import threading
import time

import rospy
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import State
from mavros_msgs.srv import CommandBool, SetMode


def guide_and_arm(get_state, set_mode, arming, retry_timeout):
    """Use the reported flight mode and arming state to advance each stage."""
    deadline = time.monotonic() + retry_timeout
    guided_confirmed = False
    while not rospy.is_shutdown():
        state = get_state()
        if state is None:
            rospy.logwarn('[AutoArm] flight controller left GUIDED; auto-arming cancelled')
            return False
        guided = state.connected and state.mode == 'GUIDED'
        if guided_confirmed and not guided:
            rospy.logwarn('[AutoArm] GUIDED or flight-controller heartbeat lost; auto-arming cancelled')
            return False
        if guided:
            if not guided_confirmed:
                guided_confirmed = True
                deadline = time.monotonic() + retry_timeout
                rospy.loginfo('[AutoArm] FCU confirmed GUIDED mode')
            if state.armed:
                rospy.loginfo('[AutoArm] FCU confirmed armed in GUIDED')
                return True

        if time.monotonic() >= deadline:
            stage = 'arming in GUIDED' if guided_confirmed else 'GUIDED mode'
            rospy.logerr('[AutoArm] timed out waiting for %s (connected=%s, mode=%s, armed=%s)',
                         stage, state.connected, state.mode or 'unknown', state.armed)
            return False

        try:
            if not state.connected:
                rospy.loginfo_throttle(5.0, '[AutoArm] waiting for FCU connection')
            elif guided:
                if not arming(value=True).success:
                    rospy.logwarn('[AutoArm] arming request failed; will retry in GUIDED')
            elif set_mode(custom_mode='GUIDED').mode_sent:
                rospy.loginfo_throttle(5.0, '[AutoArm] GUIDED requested, awaiting FCU confirmation')
            else:
                rospy.logwarn('[AutoArm] MAVROS could not send GUIDED request; will retry')
        except rospy.ServiceException as exc:
            rospy.logwarn('[AutoArm] MAVROS service request failed: %s', exc)

        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(2.0, remaining))
    return False


def main():
    rospy.init_node('auto_arm_guided', anonymous=True)

    try:
        arm_delay = float(rospy.get_param('~arm_delay', 5.0))
        retry_timeout = float(rospy.get_param('~retry_timeout', 30.0))
        scene_timeout = float(rospy.get_param('~scene_timeout', 60.0))
    except (TypeError, ValueError):
        rospy.logerr('[AutoArm] delays and timeouts must be numeric; automatic arming disabled')
        return
    scene_ready_topic = rospy.get_param('~scene_ready_topic', '/dynamic_target/pose')
    if not (all(map(math.isfinite, (arm_delay, retry_timeout, scene_timeout)))
            and arm_delay >= 0 and retry_timeout > 0 and scene_timeout > 0):
        rospy.logerr('[AutoArm] invalid delay or timeout; automatic arming disabled')
        return

    # ====================================================================
    #  阶段 1: 等待场景就绪（目标与障碍物已生成）
    # ====================================================================
    scene_ready = {'flag': False}

    def scene_cb(_msg):
        if not scene_ready['flag']:
            rospy.loginfo('[AutoArm] scene ready — first target pose received')
        scene_ready['flag'] = True

    sub = rospy.Subscriber(scene_ready_topic, PoseStamped, scene_cb, queue_size=1)

    rospy.loginfo('[AutoArm] waiting for scene to be ready (topic: %s, timeout: %.1fs)...',
                  scene_ready_topic, scene_timeout)
    deadline = time.monotonic() + scene_timeout
    try:
        while not rospy.is_shutdown() and not scene_ready['flag']:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                rospy.logerr('[AutoArm] scene not ready after %.1fs, aborting', scene_timeout)
                return
            time.sleep(min(.5, remaining))
    finally:
        sub.unregister()

    if rospy.is_shutdown():
        return

    # ====================================================================
    #  阶段 2: 场景就绪后再等待 arm_delay 秒（让场景稳定）
    # ====================================================================
    rospy.loginfo('[AutoArm] scene ready, waiting additional %.1fs before arming...', arm_delay)
    deadline = time.monotonic() + arm_delay
    while not rospy.is_shutdown() and time.monotonic() < deadline:
        time.sleep(max(0., min(.1, deadline - time.monotonic())))

    if rospy.is_shutdown():
        return

    # ====================================================================
    #  阶段 3: 等待 MAVROS 服务就绪
    # ====================================================================
    rospy.loginfo('[AutoArm] waiting for MAVROS services...')
    try:
        rospy.wait_for_service('/mavros/set_mode', timeout=10.0)
        rospy.wait_for_service('/mavros/cmd/arming', timeout=10.0)
    except rospy.ROSException as e:
        rospy.logerr('[AutoArm] MAVROS service not available: %s', str(e))
        return

    set_mode = rospy.ServiceProxy('/mavros/set_mode', SetMode)
    arming = rospy.ServiceProxy('/mavros/cmd/arming', CommandBool)

    lock = threading.Lock()
    state = State()
    received = None
    left_guided = False

    def state_cb(msg):
        nonlocal state, received, left_guided
        with lock:
            if state.connected and state.mode == 'GUIDED' and (not msg.connected or msg.mode != 'GUIDED'):
                left_guided = True
            state = msg
            received = time.monotonic()

    def get_state():
        with lock:
            if left_guided:
                return None
            if received is None or time.monotonic() - received > 3.0:
                return State()
            return state

    state_sub = rospy.Subscriber('/mavros/state', State, state_cb, queue_size=1)
    try:
        if guide_and_arm(get_state, set_mode, arming, retry_timeout):
            rospy.loginfo('[AutoArm] auto-arm sequence complete. node exiting.')
            rospy.signal_shutdown('auto_arm_complete')
    finally:
        state_sub.unregister()


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
