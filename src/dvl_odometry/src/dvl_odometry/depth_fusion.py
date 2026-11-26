"""ROS pressure/FC height observations for the DVL-only estimator's vertical axis."""
import math

import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import FluidPressure
from std_msgs.msg import Bool, Float64

from .core import rotation
from .depth import PressureDepth, VerticalFilter
from .pressure_calibration import default_calibration_file, load_calibration
from .ros_support import Diagnostics, positive_param

DEPTH_TOPICS = {'pressure': '/dvl/pressure', 'relative_alt': '/mavros/global_position/rel_alt',
                'local_odom': '/mavros/local_position/odom', 'local_pose': '/mavros/local_position/pose'}


class DepthFusion:
    def __init__(self, lock, source, vel_timeout):
        if source not in DEPTH_TOPICS:
            raise ValueError('unknown depth_source: '+source)
        self.lock, self.source = lock, source
        self.topic = rospy.get_param('~depth_topic', DEPTH_TOPICS[source])
        self.filter = VerticalFilter(
            depth_timeout=positive_param('depth_timeout', 1.), vel_timeout=vel_timeout,
            process_noise=positive_param('depth_process_noise', .1),
            min_depth_std=positive_param('depth_std', .03),
            min_velocity_std=positive_param('depth_velocity_std', .3),
            zero_on_start=rospy.get_param('~depth_zero_on_start', False))
        self.pressure = None
        self.calibration_file = 'not applicable'
        if source == 'pressure':
            surface = positive_param('surface_pressure', 0., allow_zero=True)
            surface_variance = 0.
            if surface == 0.:
                self.calibration_file = rospy.get_param('~pressure_calibration_file', '') or default_calibration_file()
                calibration = load_calibration(self.calibration_file)
                surface = calibration['surface_pressure']
                surface_variance = calibration.get('surface_pressure_variance', 0.)
            else:
                self.calibration_file = 'explicit surface_pressure override'
            self.pressure = PressureDepth(
                density=positive_param('water_density', 1000.), gravity=positive_param('gravity', 9.80665),
                surface_pressure=surface, surface_variance=surface_variance,
                pressure_std=positive_param('pressure_std', 100.))
            rospy.loginfo('Pressure depth: fixed measured water-surface pressure %.3f Pa from %s; '
                          'no automatic startup calibration', surface, self.calibration_file)
        self.paused = False
        self.ignore_before = 0.
        self.frame = None
        self.last_error = ''
        self.last_input_stamp = None
        self.pressure_pa = None
        self.valid_pub = rospy.Publisher('/dvl/depth_valid', Bool, queue_size=10, latch=True)
        self.valid_pub.publish(False)
        self.diagnostics = Diagnostics('dvl/depth')
        msg_type = {'pressure': FluidPressure, 'relative_alt': Float64,
                    'local_odom': Odometry, 'local_pose': PoseStamped}[source]
        rospy.Subscriber(self.topic, msg_type, self.observe, queue_size=30)

    def set_resetting(self, resetting):
        self.paused = resetting
        if resetting:
            # Keep WATER SURFACE pressure across DVL resets underwater.
            self.filter.clear()
            self.last_input_stamp = None
            self.ignore_before = rospy.Time.now().to_sec()
            self.valid_pub.publish(False)

    def observe(self, message):
        if rospy.core.is_shutdown_requested():
            return
        with self.lock:
            if self.paused:
                return
            now = rospy.Time.now().to_sec()
            stamp = now if self.source == 'relative_alt' else message.header.stamp.to_sec()
            if (not math.isfinite(stamp) or stamp <= 0 or stamp < self.ignore_before or
                    not 0 <= now-stamp <= self.filter.depth_timeout):
                self.reject('depth timestamp stale, future or before reset')
                return
            if self.last_input_stamp is not None and stamp <= self.last_input_stamp:
                return
            if self.source in ('local_odom', 'local_pose'):
                frame = message.header.frame_id
                if not frame or (self.frame is not None and frame != self.frame):
                    self.reject('FC height frame empty/changed; restart after checking FC origin')
                    return
            try:
                if self.source == 'pressure':
                    height, variance = self.pressure.observe(message.fluid_pressure, message.variance)
                    self.pressure_pa = message.fluid_pressure
                elif self.source == 'relative_alt':
                    height, variance = message.data, 0.
                elif self.source == 'local_odom':
                    height, variance = message.pose.pose.position.z, message.pose.covariance[14]
                else:
                    height, variance = message.pose.position.z, 0.
                if self.filter.update_depth(now, stamp, height, variance):
                    self.last_error = ''
                    self.last_input_stamp = stamp
                    if self.source in ('local_odom', 'local_pose'):
                        self.frame = frame
                    self.valid_pub.publish(True)
                else:
                    self.reject('non-finite height or invalid height covariance')
            except (ValueError, TypeError, OverflowError) as exc:
                self.reject(str(exc))

    def reject(self, reason):
        # A bad packet must not erase a still-fresh healthy pressure sample.
        self.last_error = reason
        rospy.logwarn_throttle(5., 'DVL depth measurement rejected: %s', reason)

    def update_velocity(self, now, state):
        if not state.predicting(now):
            self.filter.invalidate_velocity(now)
            return
        rot = rotation(state.quaternion)
        velocity = rot.dot(state.velocity)
        cov = rot.dot(state.vel_cov).dot(rot.T)
        # Include orientation uncertainty in the projection onto world UP.
        vx, vy, vz = state.velocity
        skew = np.array([[0., -vz, vy], [vz, 0., -vx], [-vy, vx, 0.]])
        cov += rot.dot(skew).dot(state.pose_cov[3:, 3:]).dot(skew.T).dot(rot.T)
        self.filter.update_velocity(now, state.vel_stamp, float(velocity[2]), float(cov[2, 2]))

    def apply(self, message, stamp):
        now = stamp.to_sec()
        result = self.filter.estimate(now)
        if result is None:
            return False
        z, z_variance, vz, vz_variance = result
        message.pose.pose.position.z = z
        pose_cov = np.array(message.pose.covariance).reshape(6, 6)
        pose_cov[2, :] = pose_cov[:, 2] = 0.
        pose_cov[2, 2] = z_variance
        message.pose.covariance = pose_cov.ravel().tolist()
        q = message.pose.pose.orientation
        rot = rotation([q.x, q.y, q.z, q.w])
        v = message.twist.twist.linear
        world_velocity = rot.dot([v.x, v.y, v.z])
        world_velocity[2] = vz
        v.x, v.y, v.z = rot.T.dot(world_velocity)
        twist_cov = np.array(message.twist.covariance).reshape(6, 6)
        world_cov = rot.dot(twist_cov[:3, :3]).dot(rot.T)
        world_cov[2, :] = world_cov[:, 2] = 0.
        world_cov[2, 2] = vz_variance
        twist_cov[:3, :3] = rot.T.dot(world_cov).dot(rot)
        message.twist.covariance = twist_cov.ravel().tolist()
        self.valid_pub.publish(self.filter.depth_fresh(now))
        return True

    def diagnose(self, now):
        fresh = self.filter.depth_fresh(now)
        self.valid_pub.publish(fresh)
        if self.paused:
            level, text = 1, 'waiting for DVL reset'
        elif self.filter.state is None:
            level, text = 1, 'waiting for first healthy depth observation; no odometry output yet'
        elif not fresh:
            level, text = 1, 'depth observation stale; bounded DVL vertical prediction, then hold'
            rospy.logwarn_throttle(5., text)
        else:
            level, text = 0, 'pressure/FC height + DVL vertical velocity fusion'
        self.diagnostics.send(level, text, source=self.source, topic=self.topic,
                              depth_valid=fresh, last_error=self.last_error,
                              depth_age_s=now-self.filter.depth_stamp if self.filter.depth_stamp is not None else 'none',
                              pressure_pa=self.pressure_pa,
                              surface_pressure_pa=self.pressure.surface_pressure if self.pressure else 'not applicable',
                              pressure_calibration_file=self.calibration_file)
        return level, text
