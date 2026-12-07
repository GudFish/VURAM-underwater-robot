#!/usr/bin/env python3
"""Send real DVL velocities and DR pose to an existing MAVROS connection.

Velocity goes out as VISION_POSITION_DELTA (body-frame odometry -> EKF3 speed
aiding). With ~send_position the driver's dead-reckoning pose is also sent as
VISION_POSITION_ESTIMATE (NED/FRD), which is what EK3_SRC1_POSXY=6
(ExternalNav) requires: delta messages carry velocity only, never position.
"""
import threading
import time
from collections import deque

import numpy as np
import rospy
from geographic_msgs.msg import GeoPointStamped
from geometry_msgs.msg import PoseWithCovarianceStamped, TwistWithCovarianceStamped
from mavros_msgs.msg import GPSRAW, Mavlink, State
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool
from tf.transformations import quaternion_slerp

from dvl_odometry.gps_anchor import GpsAnchor
from dvl_odometry.pose_bridge import PoseEncoder, quat_xyzw_to_matrix
from dvl_odometry.ros_support import Diagnostics, positive_param
from dvl_odometry.velocity_bridge import VelocityEncoder, mavlink_fields


class DvlToMavros:
    def __init__(self):
        self.lock = threading.RLock()
        self.frame = rospy.get_param('~robot_frame', 'base_link')
        self.timeout = positive_param('vel_timeout', .5)
        self.min_rate = positive_param('min_input_rate', 5.)
        self.gps_align_timeout = positive_param('gps_align_timeout_s', 20.)
        self.gps_dedup_window_s = positive_param('gps_dedup_window_s', .01)
        self.encoder = VelocityEncoder(
            source_system=rospy.get_param('~source_system', 1),
            source_component=rospy.get_param('~source_component', 197),
            timeout=self.timeout, max_interval=positive_param('max_interval', 1.),
            velocity_std_min=positive_param('velocity_std_min', .1),
            velocity_std_max=positive_param('velocity_std_max', .9))
        self.send_position = bool(rospy.get_param('~send_position', True))
        self.pose = (PoseEncoder(
            source_system=rospy.get_param('~source_system', 1),
            source_component=rospy.get_param('~source_component', 197),
            timeout=positive_param('pose_timeout', self.timeout),
            position_std_min=positive_param('position_std_min', .2))
            if self.send_position else None)
        self.align_dr_frame = self.pose is not None and bool(rospy.get_param('~align_dr_frame', True))
        self.dr_to_enu = None
        self.fcu_attitudes = deque(maxlen=200)
        self.pending_pose = None
        # Host-side GPS anchor: keeps the forwarded DVL position in the GPS
        # frame while the fix is healthy and freezes the offset on loss.
        # snap_first places the first pose at the current GPS-local position
        # (no DR-origin jump / 10 s ramp); freeze_after_first keeps the control
        # frame fixed for the run. Waiting for the EKF origin before the first
        # pose avoids aligning to the fix-position fallback origin.
        self.gps_origin_received = False
        self.anchor = (GpsAnchor(
            min_fix_type=int(rospy.get_param('~gps_min_fix_type', 3)),
            min_satellites=int(rospy.get_param('~gps_min_satellites', 10)),
            max_hdop=positive_param('gps_max_hdop', 1.5),
            settle_s=positive_param('gps_settle_s', 3.),
            tau_s=positive_param('gps_anchor_tau_s', 10.),
            max_snap_m=positive_param('gps_anchor_max_snap_m', 2.),
            fix_timeout_s=positive_param('gps_fix_timeout_s', 2.),
            snap_first=bool(rospy.get_param('~gps_anchor_snap_first', False)),
            freeze_after_first=bool(rospy.get_param('~gps_anchor_freeze_after_first', False)),
            align_samples=int(rospy.get_param('~gps_anchor_align_samples', 15)),
            align_window_s=positive_param('gps_anchor_align_window_s', 5.),
            align_max_mean_std_m=positive_param('gps_anchor_align_max_mean_std_m', .2),
            align_max_drift_m=positive_param('gps_anchor_align_max_drift_m', .5))
            if self.pose is not None and bool(rospy.get_param('~gps_anchor', True)) else None)
        self.last_dr_ned = None
        self.alignment_ready = False
        self.flags = dict(mavros=False, connected=None, velocity_valid=None, resetting=None,
                          dr_valid=None)
        self.not_before_ns = 0
        self.pose_not_before_ns = 0
        self.pose_reset_counter = 0
        self.last_now_ns = None
        self.last_sample_wall = self.last_sent_wall = None
        self.last_pose_wall = self.last_pose_sent_wall = None
        self.first_pose_wall = None
        self.last_delay = None
        self.input_times, self.output_times = deque(maxlen=300), deque(maxlen=300)
        self.pose_input_times, self.pose_output_times = deque(maxlen=300), deque(maxlen=300)
        self.sent, self.rejected = 0, 0
        self.pose_sent, self.pose_rejected = 0, 0
        self.mavlink_topic = rospy.get_param('~mavlink_topic', '/mavlink/to')
        self.velocity_topic = rospy.get_param('~velocity_topic', '/dvl/velocity')
        self.publisher = rospy.Publisher(self.mavlink_topic, Mavlink, queue_size=1)
        self.alignment_ready_topic = rospy.get_param('~alignment_ready_topic',
                                                     '/dvl/alignment_ready')
        self.alignment_ready_pub = rospy.Publisher(self.alignment_ready_topic, Bool,
                                                   queue_size=1, latch=True)
        self.alignment_ready_pub.publish(False)
        self.last_gps_stamp_ns = None
        self.last_gps_fix_key = None
        self.last_gps_fix_received = None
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
        if self.pose is not None:
            self.pose_topic = rospy.get_param('~pose_topic', '/dvl/dead_reckoning')
            self.subscribers.append(rospy.Subscriber(
                rospy.get_param('~dr_valid_topic', '/dvl/dr_valid'), Bool, self.dr_flag, queue_size=1))
            self.subscribers.append(rospy.Subscriber(
                self.pose_topic, PoseWithCovarianceStamped, self.observe_pose,
                queue_size=1, tcp_nodelay=True))
        if self.align_dr_frame:
            self.attitude_timeout_ns = round(positive_param('attitude_timeout', .3)*1e9)
            self.subscribers.append(rospy.Subscriber(
                rospy.get_param('~attitude_topic', '/mavros/imu/data'),
                Imu, self.observe_attitude, queue_size=1, tcp_nodelay=True))
        if self.anchor is not None:
            self.subscribers.append(rospy.Subscriber(
                rospy.get_param('~gps_topic', '/mavros/gpsstatus/gps1/raw'),
                GPSRAW, self.gps_fix, queue_size=1))
            self.subscribers.append(rospy.Subscriber(
                rospy.get_param('~gp_origin_topic', '/mavros/global_position/gp_origin'),
                GeoPointStamped, self.gp_origin, queue_size=1))
        self.last_diagnostic_wall = -float('inf')
        self.timer = rospy.Timer(rospy.Duration(.1), self.tick)
        rospy.loginfo('DVL velocity -> %s: VISION_POSITION_DELTA, three axes; '
                      'firmware noise limits must match %.3f..%.3f m/s', self.mavlink_topic,
                      self.encoder.std_min, self.encoder.std_max)
        if self.pose is not None:
            rospy.loginfo('DVL pose %s -> %s: VISION_POSITION_ESTIMATE (NED/FRD); '
                          'use EK3_SRC1_POSXY=6 to fuse it as external-nav position',
                          self.pose_topic, self.mavlink_topic)

    def gate_reason(self):
        for key in ('mavros', 'connected', 'velocity_valid'):
            if self.flags[key] is not True:
                return 'waiting for healthy '+key+' status'
        if self.flags['resetting'] is not False:
            return 'waiting for DVL reset completion/status'
        if self.publisher.get_num_connections() == 0:
            return 'no MAVROS subscriber on '+self.mavlink_topic
        return None

    def pose_gate_reason(self):
        # Dead-reckoning pose has no velocity-validity requirement: a lost
        # bottom track leaves the DR anchor usable even when velocity is not.
        for key in ('mavros', 'connected'):
            if self.flags[key] is not True:
                return 'waiting for healthy '+key+' status'
        if self.flags['resetting'] is not False:
            return 'waiting for DVL reset completion/status'
        if self.flags['dr_valid'] is not True:
            return 'waiting for healthy dr_valid status'
        if self.publisher.get_num_connections() == 0:
            return 'no MAVROS subscriber on '+self.mavlink_topic
        return None

    def clock(self):
        now = rospy.Time.now().to_nsec()
        if self.last_now_ns is not None and now < self.last_now_ns:
            self.not_before_ns = now
            self.pose_not_before_ns = now
            self.encoder.highest_stamp_ns = None
            self.encoder.last_now_ns = None
            self.encoder.clear('ROS clock moved backwards')
            if self.pose is not None:
                self.pose.highest_stamp_ns = None
                self.pose.last_now_ns = None
                self.pose.clear('ROS clock moved backwards')
            self.fcu_attitudes.clear()
            self.pending_pose = None
            self.last_gps_stamp_ns = None
            if self.anchor is not None:
                self.anchor.invalidate_fix()
            self.input_times.clear()
            self.output_times.clear()
            self.pose_input_times.clear()
            self.pose_output_times.clear()
        self.last_now_ns = now
        return now

    def flag(self, key, value):
        if rospy.core.is_shutdown_requested():
            return
        with self.lock:
            if key == 'mavros' and not value:
                self.fcu_attitudes.clear()
                self.pending_pose = None
                if self.anchor is not None:
                    self.anchor.invalidate_fix()
            if key == 'resetting' and value and self.flags[key] is not True:
                # A DR reset restarts the pose at the origin; tell the EKF and
                # carry the pre-reset DR position into the GPS anchor offset so
                # the reported position stays continuous.
                self.pose_reset_counter = (self.pose_reset_counter+1) % 256
                if self.anchor is not None and self.last_dr_ned is not None:
                    self.anchor.on_dvl_reset(self.last_dr_ned)
                self.last_dr_ned = None
                self.dr_to_enu = None
                self.fcu_attitudes.clear()
                self.pending_pose = None
            self.flags[key] = bool(value)
            reason = self.gate_reason()
            if reason:
                self.encoder.clear(reason)
                self.not_before_ns = self.clock()
            if self.pose is not None:
                reason = self.pose_gate_reason()
                if reason:
                    self.pose.clear(reason)
                    self.pose_not_before_ns = self.last_now_ns

    def dr_flag(self, message):
        if rospy.core.is_shutdown_requested():
            return
        with self.lock:
            self.flags['dr_valid'] = bool(message.data)
            if self.pose is not None:
                reason = self.pose_gate_reason()
                if reason:
                    self.pose.clear(reason)
                    self.pose_not_before_ns = self.clock()

    def observe_attitude(self, message):
        if rospy.core.is_shutdown_requested():
            return
        with self.lock:
            if self.dr_to_enu is not None or not self.flags['mavros']:
                return
            stamp = message.header.stamp.to_nsec()
            if stamp <= 0 or message.orientation_covariance[0] < 0:
                return
            if self.fcu_attitudes and stamp <= self.fcu_attitudes[-1][0]:
                return
            q = message.orientation
            quaternion = [q.x, q.y, q.z, q.w]
            try:
                quat_xyzw_to_matrix(quaternion)
            except ValueError:
                return
            self.fcu_attitudes.append((stamp, quaternion))
            if self.pending_pose is not None:
                self.observe_pose(self.pending_pose)

    def attitude_at(self, stamp, now):
        for index, (upper_stamp, upper_q) in enumerate(self.fcu_attitudes):
            if upper_stamp == stamp and abs(now-stamp) <= self.attitude_timeout_ns:
                return quat_xyzw_to_matrix(upper_q)
            if upper_stamp > stamp:
                if index == 0:
                    return None
                lower_stamp, lower_q = self.fcu_attitudes[index-1]
                if max(abs(now-lower_stamp), abs(now-upper_stamp)) > self.attitude_timeout_ns:
                    return None
                fraction = (stamp-lower_stamp)/(upper_stamp-lower_stamp)
                return quat_xyzw_to_matrix(quaternion_slerp(lower_q, upper_q, fraction))
        return None

    def _announce_alignment(self):
        if self.alignment_ready:
            return
        self.alignment_ready = True
        self.alignment_ready_pub.publish(True)
        quality = self.anchor.alignment_quality if self.anchor is not None else None
        if quality is not None:
            rospy.loginfo('DVL alignment converged: samples=%d mean_std=%.2fm drift=%.2fm; '
                          'translation fixed; safe to arm.', quality['samples'],
                          quality['mean_std'], quality['drift'])
        else:
            rospy.loginfo('DVL translation anchored without multi-fix convergence; '
                          'external nav is ready, verify the offset before arming.')

    def gps_position_offset(self, dr_ned):
        self.last_dr_ned = dr_ned
        was_anchored = self.anchor.anchored
        self.anchor.update(dr_ned, time.monotonic())
        if not was_anchored and self.anchor.anchored:
            self._announce_alignment()
        return self.anchor.offset_ned

    def observe_pose(self, message):
        if rospy.core.is_shutdown_requested() or self.pose is None:
            return
        with self.lock:
            now = self.clock()
            reason = self.pose_gate_reason()
            if reason:
                self.pose.clear(reason)
                return
            stamp = message.header.stamp.to_nsec()
            if stamp < self.pose_not_before_ns:
                self.pose_rejected += 1
                self.pose.clear('queued pose predates input failure')
                return
            pose = message.pose.pose
            position = [pose.position.x, pose.position.y, pose.position.z]
            quaternion = [pose.orientation.x, pose.orientation.y,
                          pose.orientation.z, pose.orientation.w]
            dr_to_enu = self.dr_to_enu
            if self.align_dr_frame and dr_to_enu is None:
                body_to_enu = self.attitude_at(stamp, now)
                if body_to_enu is None:
                    self.pending_pose = message
                    self.pose.clear('waiting for FC attitudes bracketing DVL pose timestamp')
                    return
                self.pending_pose = None
                try:
                    body_to_dr = quat_xyzw_to_matrix(quaternion)
                except ValueError:
                    self.pose_rejected += 1
                    self.pose.clear('invalid DVL quaternion')
                    return
                # Both poses describe the same body. The resulting world-frame
                # transform stays fixed until DR is reset.
                dr_to_enu = body_to_enu @ body_to_dr.T
            position_ned = self.pose.project_position(position, dr_to_enu)
            if self.anchor is not None and self.anchor.snap_first and not self.anchor.anchored:
                # Do not publish an unaligned first pose at the DR origin.
                # Feed the pre-publish NED position into the multi-fix average
                # until the translation converges, then send the first pose
                # already placed at the GPS-local position.
                now_monotonic = time.monotonic()
                if self.first_pose_wall is None:
                    self.first_pose_wall = now_monotonic
                ready = (self.gps_origin_received and
                         self.anchor.ready_to_align(now_monotonic))
                if ready:
                    self.anchor.update(position_ned, now_monotonic)
                if not self.anchor.anchored:
                    if now_monotonic - self.first_pose_wall < self.gps_align_timeout:
                        reason = ('waiting for multi-fix GPS alignment to converge'
                                  if ready else
                                  'waiting for fresh GPS fix/EKF origin for first translation alignment')
                        self.pose.clear(reason)
                        return
                    rospy.logwarn('no converged GPS alignment within %.1fs (%s); '
                                  'forwarding unaligned DVL pose and disabling the one-time alignment',
                                  self.gps_align_timeout,
                                  self.anchor.state(now_monotonic))
                    self.anchor.snap_first = False
                    self.anchor.freeze_after_first = False
                else:
                    self._announce_alignment()
            wire = self.pose.observe(
                stamp, now, position, quaternion,
                np.asarray(message.pose.covariance).reshape(6, 6),
                self.pose_reset_counter,
                position_offset_ned=self.gps_position_offset if self.anchor is not None else None,
                dr_to_enu=dr_to_enu)
            if wire is None:
                if self.pose.last_reason != 'duplicate or out-of-order pose':
                    self.pose_rejected += 1
                return
            self.dr_to_enu = dr_to_enu
            self.last_pose_wall = time.monotonic()
            self.pose_input_times.append(self.last_pose_wall)
            output = Mavlink(**mavlink_fields(wire))
            output.header = message.header
            self.publisher.publish(output)
            self.pose_sent += 1
            self.last_pose_sent_wall = time.monotonic()
            self.pose_output_times.append(self.last_pose_sent_wall)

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

    def gps_fix(self, message):
        if self.anchor is None or rospy.core.is_shutdown_requested():
            return
        with self.lock:
            if not self.flags['mavros']:
                return
            now_ros = self.clock()
            stamp = message.header.stamp.to_nsec()
            if stamp > 0:
                if self.last_gps_stamp_ns is not None and stamp <= self.last_gps_stamp_ns:
                    return
                self.last_gps_stamp_ns = stamp
            # A MAVLink router can deliver the same GPS_RAW_INT twice with
            # re-stamped headers; identical content within a few milliseconds
            # is one sample, not an independent fix for the alignment average.
            fix_key = (message.fix_type, message.lat, message.lon, message.alt,
                       message.satellites_visible, message.eph)
            received = time.monotonic()
            if (fix_key == self.last_gps_fix_key and
                    self.last_gps_fix_received is not None and
                    received - self.last_gps_fix_received <= self.gps_dedup_window_s):
                return
            self.last_gps_fix_key = fix_key
            self.last_gps_fix_received = received
            age = (now_ros-stamp)*1e-9 if stamp else 0.
            # mavros_msgs/GPSRAW mirrors MAVLink units: degE7 and millimetres.
            self.anchor.observe_fix(
                message.fix_type, message.satellites_visible, message.eph,
                message.lat*1e-7, message.lon*1e-7, message.alt*1e-3,
                time.monotonic(), age_s=age)

    def gp_origin(self, message):
        if self.anchor is None or rospy.core.is_shutdown_requested():
            return
        with self.lock:
            try:
                self.anchor.set_origin(message.position.latitude,
                                       message.position.longitude,
                                       message.position.altitude)
            except ValueError:
                pass
            else:
                self.gps_origin_received = True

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
            if self.pose is not None:
                pose_reason = self.pose_gate_reason()
                if pose_reason:
                    self.pose.clear(pose_reason)
                    self.pose_not_before_ns = self.last_now_ns
                elif (self.last_pose_wall is not None and
                      now-self.last_pose_wall > self.pose.timeout_ns*1e-9):
                    self.pose.clear('DVL pose stream stale; position forwarding paused')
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
            fields = {}
            if self.pose is not None:
                pose_hz = self.rate(self.pose_input_times, now)
                pose_fresh = (self.last_pose_sent_wall is not None and
                              now-self.last_pose_sent_wall <= self.pose.timeout_ns*1e-9)
                if pose_reason:
                    text += '; pose: '+pose_reason
                elif not pose_fresh:
                    text += '; pose: '+self.pose.last_reason
                healthy = healthy and pose_fresh and self.pose.last_reason.startswith('forwarding')
                fields = dict(pose_sent=self.pose_sent, pose_rejected=self.pose_rejected,
                              pose_input_hz=round(pose_hz, 2),
                              pose_output_hz=round(self.rate(self.pose_output_times, now), 2),
                              pose_reset_counter=self.pose_reset_counter,
                              dr_frame_aligned=not self.align_dr_frame or self.dr_to_enu is not None)
                if self.anchor is not None:
                    fields.update(
                        gps_anchor=self.anchor.state(now),
                        gps_offset_n=round(float(self.anchor.offset_ned[0]), 2),
                        gps_offset_e=round(float(self.anchor.offset_ned[1]), 2),
                        gps_anchor_updates=self.anchor.updates,
                        gps_anchor_snap_first=self.anchor.snap_first,
                        gps_anchor_freeze_after_first=self.anchor.freeze_after_first,
                        gps_origin_received=self.gps_origin_received,
                        alignment_ready=self.alignment_ready,
                        alignment_ready_topic=self.alignment_ready_topic,
                        gps_align_samples=self.anchor.alignment_sample_count,
                        gps_align_mean_std=(round(self.anchor.alignment_mean_std, 3)
                                            if self.anchor.alignment_mean_std is not None
                                            else 'none'),
                        gps_align_drift=(round(self.anchor.alignment_drift, 3)
                                         if self.anchor.alignment_drift is not None
                                         else 'none'))
            self.diagnostics.send(
                0 if healthy else 1, text, **dict(self.flags, **fields),
                sent=self.sent, rejected=self.rejected,
                input_hz=round(input_hz, 2), output_hz=round(self.rate(self.output_times, now), 2),
                interval_s=self.encoder.last_interval, velocity_std=self.encoder.last_std,
                confidence=self.encoder.last_confidence, delay_s=self.last_delay, mavlink_topic=self.mavlink_topic,
                fc_fusion_confirmed='not inferred from transmission; inspect FC estimator status/logs')


if __name__ == '__main__':
    rospy.init_node('dvl_to_mavros_node')
    DvlToMavros()
    rospy.spin()
