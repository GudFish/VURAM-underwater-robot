#!/usr/bin/env python3
"""Send real DVL body velocities to an existing MAVROS connection (no ROS EKF)."""
import threading
import time
from collections import deque

import numpy as np
import rospy
from geometry_msgs.msg import TwistWithCovarianceStamped
from mavros_msgs.msg import Mavlink, State
from std_msgs.msg import Bool

from dvl_odometry.ros_support import Diagnostics, positive_param
from dvl_odometry.velocity_bridge import VelocityEncoder, mavlink_fields


class DvlToMavros:
    def __init__(self):
        self.lock = threading.RLock()
        self.frame = rospy.get_param('~robot_frame', 'base_link')
        self.timeout = positive_param('vel_timeout', .5)
        self.min_rate = positive_param('min_input_rate', 5.)
        self.encoder = VelocityEncoder(
            source_system=rospy.get_param('~source_system', 1),
            source_component=rospy.get_param('~source_component', 197),
            timeout=self.timeout, max_interval=positive_param('max_interval', 1.),
            velocity_std_min=positive_param('velocity_std_min', .1),
            velocity_std_max=positive_param('velocity_std_max', .9))
        self.flags = dict(mavros=False, connected=None, velocity_valid=None, resetting=None)
        self.not_before_ns = 0
        self.last_now_ns = None
        self.last_sample_wall = self.last_sent_wall = None
        self.last_delay = None
        self.input_times, self.output_times = deque(maxlen=300), deque(maxlen=300)
        self.sent, self.rejected = 0, 0
        self.mavlink_topic = rospy.get_param('~mavlink_topic', '/mavlink/to')
        self.velocity_topic = rospy.get_param('~velocity_topic', '/dvl/velocity')
        self.publisher = rospy.Publisher(self.mavlink_topic, Mavlink, queue_size=1)
        self.diagnostics = Diagnostics('dvl/fcu_velocity')
        self.subscribers = [rospy.Subscriber(
            rospy.get_param('~state_topic', '/mavros/state'), State,
            lambda msg: self.flag('mavros', msg.connected), queue_size=1)]
        for key, default in (('connected', '/dvl/connected'), ('velocity_valid', '/dvl/velocity_valid'),
                             ('resetting', '/dvl/resetting')):
            self.subscribers.append(rospy.Subscriber(
                rospy.get_param('~'+key+'_topic', default), Bool,
                lambda msg, key=key: self.flag(key, msg.data), queue_size=1))
        self.subscribers.append(rospy.Subscriber(self.velocity_topic, TwistWithCovarianceStamped,
                                               self.observe, queue_size=1, tcp_nodelay=True))
        self.last_diagnostic_wall = -float('inf')
        self.timer = rospy.Timer(rospy.Duration(.1), self.tick)
        rospy.loginfo('DVL velocity -> %s: VISION_POSITION_DELTA, three axes, no DVL pose/yaw; '
                      'firmware noise limits must match %.3f..%.3f m/s', self.mavlink_topic,
                      self.encoder.std_min, self.encoder.std_max)

    def gate_reason(self):
        for key in ('mavros', 'connected', 'velocity_valid'):
            if self.flags[key] is not True:
                return 'waiting for healthy '+key+' status'
        if self.flags['resetting'] is not False:
            return 'waiting for DVL reset completion/status'
        if self.publisher.get_num_connections() == 0:
            return 'no MAVROS subscriber on '+self.mavlink_topic
        return None

    def clock(self):
        now = rospy.Time.now().to_nsec()
        if self.last_now_ns is not None and now < self.last_now_ns:
            self.not_before_ns = now
            self.encoder.highest_stamp_ns = None
            self.encoder.last_now_ns = None
            self.encoder.clear('ROS clock moved backwards')
            self.input_times.clear()
            self.output_times.clear()
        self.last_now_ns = now
        return now

    def flag(self, key, value):
        if rospy.core.is_shutdown_requested():
            return
        with self.lock:
            self.flags[key] = bool(value)
            reason = self.gate_reason()
            if reason:
                self.encoder.clear(reason)
                self.not_before_ns = self.clock()

    def observe(self, message):
        if rospy.core.is_shutdown_requested():
            return
        with self.lock:
            now = self.clock()
            reason = self.gate_reason()
            if reason:
                self.encoder.clear(reason)
                return
            stamp = message.header.stamp.to_nsec()
            self.last_delay = (now-stamp)*1e-9
            if stamp < self.not_before_ns:
                self.rejected += 1
                self.encoder.clear('queued velocity predates input failure')
                return
            if message.header.frame_id != self.frame:
                self.rejected += 1
                self.encoder.clear('velocity frame must be '+self.frame+' (body FLU)')
                return
            vector = message.twist.twist.linear
            cov = np.asarray(message.twist.covariance).reshape(6, 6)[:3, :3]
            previous = self.encoder.highest_stamp_ns
            wire = self.encoder.observe(stamp, now, [vector.x, vector.y, vector.z], cov)
            if self.encoder.highest_stamp_ns != previous and self.encoder.last_stamp_ns == stamp:
                self.last_sample_wall = time.monotonic()
                self.input_times.append(self.last_sample_wall)
            if wire is None:
                if not self.encoder.last_reason.startswith('waiting for second'):
                    self.rejected += 1
                return
            output = Mavlink(**mavlink_fields(wire))
            output.header = message.header
            self.publisher.publish(output)
            self.sent += 1
            self.last_sent_wall = time.monotonic()
            self.output_times.append(self.last_sent_wall)

    @staticmethod
    def rate(times, now):
        recent = [stamp for stamp in times if 0 <= now-stamp <= 5.]
        return (len(recent)-1)/(recent[-1]-recent[0]) if len(recent) > 1 else 0.

    def tick(self, _event):
        if rospy.core.is_shutdown_requested():
            return
        with self.lock:
            self.clock()
            now = time.monotonic()
            reason = self.gate_reason()
            if reason:
                self.encoder.clear(reason)
                self.not_before_ns = self.last_now_ns
            elif (self.last_sample_wall is not None and
                  now-self.last_sample_wall > self.encoder.max_interval_ns*1e-9):
                self.encoder.clear('DVL velocity stream stale; forwarding paused')
            if now-self.last_diagnostic_wall < 1.:
                return
            self.last_diagnostic_wall = now
            input_hz = self.rate(self.input_times, now)
            fresh = (self.last_sent_wall is not None and
                     now-self.last_sent_wall <= self.encoder.max_interval_ns*1e-9)
            text = reason or self.encoder.last_reason
            if not reason and fresh and input_hz < self.min_rate:
                text += '; actual velocity rate below %.1f Hz' % self.min_rate
            healthy = (not reason and fresh and input_hz >= self.min_rate and
                       self.encoder.last_reason.startswith('forwarding'))
            self.diagnostics.send(
                0 if healthy else 1, text, **self.flags, sent=self.sent, rejected=self.rejected,
                input_hz=round(input_hz, 2), output_hz=round(self.rate(self.output_times, now), 2),
                interval_s=self.encoder.last_interval, velocity_std=self.encoder.last_std,
                confidence=self.encoder.last_confidence, delay_s=self.last_delay, mavlink_topic=self.mavlink_topic,
                fc_fusion_confirmed='not inferred from transmission; inspect FC estimator status/logs')


if __name__ == '__main__':
    rospy.init_node('dvl_to_mavros_node')
    DvlToMavros()
    rospy.spin()
