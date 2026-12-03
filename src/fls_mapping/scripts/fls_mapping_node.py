#!/usr/bin/env python3
"""Synchronize sonar pings, interpolate odometry, and publish a rolling map."""
import bisect
from collections import Counter, deque
from dataclasses import dataclass
import json
import math
import threading
import time

import cv2
import numpy as np
import rospy
import tf2_ros
import yaml
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import Point, TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rospy.numpy_msg import numpy_msg
from sensor_msgs.msg import Image
from std_msgs.msg import String
from tf.transformations import euler_matrix, quaternion_matrix, quaternion_slerp
from visualization_msgs.msg import Marker

from fls_mapping.occupancy import EchoDetector, RollingGrid, raw_geometry
from fls_detector.sonar_frame_sync import SonarFrameSynchronizer


@dataclass
class Ping:
    message: Image
    received: float

    @property
    def header(self):
        return self.message.header


@dataclass
class Pose:
    position: np.ndarray
    rotation: np.ndarray

    @classmethod
    def from_parts(cls, position, rotation):
        xyz = np.array([position.x, position.y, position.z])
        quat = np.array([rotation.x, rotation.y, rotation.z, rotation.w])
        norm = np.linalg.norm(quat)
        if not np.isfinite(norm) or norm < 1.e-8 or not np.all(np.isfinite(xyz)):
            raise ValueError('invalid pose')
        return cls(xyz, quat / norm)

    def matrix(self):
        result = quaternion_matrix(self.rotation)
        result[:3, 3] = self.position
        return result

    def interpolate(self, other, fraction):
        return Pose(self.position + fraction * (other.position - self.position),
                    quaternion_slerp(self.rotation, other.rotation, fraction))


class PoseHistory:
    def __init__(self, max_gap):
        self.max_gap_ns = round(max_gap * 1.e9)
        self.stamps = []
        self.poses = []

    def clear(self):
        self.stamps.clear()
        self.poses.clear()

    def append(self, stamp, pose):
        self.stamps.append(stamp)
        self.poses.append(pose)
        cutoff = bisect.bisect_left(self.stamps, stamp - 5_000_000_000)
        cutoff = max(cutoff, len(self.stamps) - 512)
        del self.stamps[:cutoff]
        del self.poses[:cutoff]

    def at(self, stamp):
        index = bisect.bisect_left(self.stamps, stamp)
        if index == len(self.stamps):
            return 'wait', None
        if self.stamps[index] == stamp:
            return 'ok', self.poses[index]
        if index == 0 or self.stamps[index] - self.stamps[index - 1] > self.max_gap_ns:
            return 'pose_gap', None
        fraction = (stamp - self.stamps[index - 1]) / (self.stamps[index] - self.stamps[index - 1])
        return 'ok', self.poses[index - 1].interpolate(self.poses[index], fraction)


class Mapper:
    def __init__(self):
        self.lock = threading.RLock()
        self.counts = Counter()
        self.latency = deque(maxlen=200)
        self.compute_latency = deque(maxlen=200)
        self.header_latency = deque(maxlen=200)
        self.frame = rospy.get_param('~map_frame', 'map')
        self.base = rospy.get_param('~base_frame', 'base_link')
        self.sonar = rospy.get_param('~sonar_frame', 'sonar_frame')
        self.mode = rospy.get_param('~source', 'live')
        self.bearing_sign = float(rospy.get_param('~bearing_sign', 1))
        if self.mode not in ('sim', 'bag', 'live') or self.bearing_sign not in (-1, 1):
            raise ValueError('source must be sim, bag or live and bearing_sign must be -1 or 1')
        self.max_gap = self.positive('max_pose_gap')
        self.max_pending_age = self.positive('max_pending_age')
        self.max_input_age = self.positive('max_input_age')
        self.stale_timeout = self.positive('stale_timeout')
        self.max_tilt = math.radians(self.positive('max_tilt_deg'))
        self.depth_reset = self.positive('depth_reset_m')
        self.position_jump = self.positive('position_jump_m')
        self.max_speed = self.positive('max_speed_mps')
        self.heading_jump = math.radians(self.positive('heading_jump_deg'))
        self.max_heading_rate = math.radians(self.positive('max_heading_rate_deg_s'))
        self.vertical_fov = self.positive('default_vertical_fov_deg')
        if self.vertical_fov >= 180 or self.max_tilt + math.radians(self.vertical_fov) / 2 >= math.pi / 2:
            raise ValueError('tilt and half the vertical FOV must sum to less than 90 degrees')
        self.history = PoseHistory(self.max_gap)
        self.sync = SonarFrameSynchronizer(max_frames=24, max_age=self.max_pending_age)
        self.pending = []
        self.last_clock = rospy.Time()
        self.last_ping = None
        self.last_fused = None
        self.map_started = rospy.Time()
        self.depth = None
        self.reason = 'waiting for input'
        cv2.setNumThreads(1)
        self.detector = EchoDetector(rospy.get_param('~preprocessing'), rospy.get_param('~detection'))
        self.grid = RollingGrid(self.positive('resolution'), self.positive('window_size'),
                                rospy.get_param('~fusion'))

        self.fallback = None
        self.fixed_mount = None
        self.tf_buffer = self.tf_listener = None
        if self.mode == 'live':
            self.tf_buffer = tf2_ros.Buffer()
            self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        else:
            self.fixed_mount = self.load_mount()
        if self.mode == 'bag':
            with open(rospy.get_param('~geometry_file'), encoding='utf-8') as stream:
                self.fallback = yaml.safe_load(stream)
            keys = {'n_ranges', 'num_range_bins', 'n_beams', 'num_beams'}
            if not isinstance(self.fallback, dict) or not keys.intersection(self.fallback):
                raise ValueError('bag geometry file must declare the native image size')
            self.fallback.update(backend='historical', metadata_scope='static')
            rospy.logwarn('Recorded sonar uses explicit geometry and mounting assumptions')

        self.map_pub = rospy.Publisher('~occupancy', numpy_msg(OccupancyGrid), queue_size=1, latch=True)
        self.diagnostic_pub = rospy.Publisher('~diagnostics', DiagnosticArray, queue_size=1)
        self.fan_pub = rospy.Publisher('~field_of_view', Marker, queue_size=1, latch=True)
        self.base_tf = tf2_ros.TransformBroadcaster() if rospy.get_param('~publish_base_tf', False) else None
        self.odom_sub = rospy.Subscriber(rospy.get_param('~odom_topic'), Odometry, self.on_odom,
                                         queue_size=30, tcp_nodelay=True)
        self.meta_sub = None
        if self.fallback is None:
            self.meta_sub = rospy.Subscriber(rospy.get_param('~metadata_topic'), String, self.on_metadata,
                                             queue_size=24, tcp_nodelay=True)
        self.image_sub = rospy.Subscriber(rospy.get_param('~image_topic'), Image, self.on_image,
                                         queue_size=4, buff_size=4 * 1024 * 1024, tcp_nodelay=True)
        self.timer = rospy.Timer(rospy.Duration(0.1), self.tick, reset=True)
        self.diagnostic_timer = rospy.Timer(rospy.Duration(1), self.diagnostics, reset=True)

    @staticmethod
    def positive(key):
        value = float(rospy.get_param('~' + key))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(key + ' must be finite and positive')
        return value

    def load_mount(self):
        prefix = '/forward_sonar_sim/' if self.mode == 'sim' else '~'
        xyz = np.asarray(rospy.get_param(prefix + 'sensor_xyz', [0., 0., 0.]), dtype=float)
        rpy = np.asarray(rospy.get_param(prefix + 'sensor_rpy_deg', [0., 0., 0.]), dtype=float)
        if xyz.shape != (3,) or rpy.shape != (3,) or not np.all(np.isfinite([xyz, rpy])):
            raise ValueError('sonar mounting position and RPY must have three finite values each')
        transform = euler_matrix(*np.radians(rpy))
        transform[:3, 3] = xyz
        return transform

    def publish_map(self, stamp):
        message = OccupancyGrid()
        message.header.frame_id = self.frame
        message.header.stamp = stamp
        message.info.map_load_time = self.map_started
        message.info.resolution = self.grid.resolution
        message.info.width = message.info.height = self.grid.cells
        message.info.origin.position.x, message.info.origin.position.y = self.grid.origin_xy
        message.info.origin.orientation.w = 1.
        message.data = self.grid.values().ravel()
        self.map_pub.publish(message)

    def clear_map(self, now, reason):
        self.grid.clear()
        self.last_fused = None
        self.depth = None
        self.map_started = now
        self.reason = reason
        self.publish_map(now)
        marker = Marker()
        marker.header.frame_id = self.frame
        marker.header.stamp = now
        marker.ns = 'sonar_field_of_view'
        marker.action = Marker.DELETE
        self.fan_pub.publish(marker)

    def reset_epoch(self, now, reason, keep_static):
        self.history.clear()
        self.pending.clear()
        self.sync.clear(keep_static=keep_static)
        self.last_ping = None
        self.counts[reason] += 1
        self.clear_map(now, reason)

    def now(self):
        now = rospy.Time.now()
        if now < self.last_clock:
            self.reset_epoch(now, 'clock rewind', keep_static=True)
        if self.last_fused is not None and (now - self.last_fused).to_sec() > self.stale_timeout:
            self.counts['stale resets'] += 1
            self.clear_map(now, 'stale input')
        self.last_clock = now
        return now

    def on_metadata(self, message):
        with self.lock:
            now = self.now()
            try:
                source = self.sync.source
                pairs = self.sync.add_metadata(json.loads(message.data))
                if source is not None and self.sync.source != source:
                    self.pending.clear()
                    self.clear_map(now, 'sonar source changed')
                self.queue(pairs, now)
            except (TypeError, ValueError, KeyError, OverflowError) as exc:
                self.drop('invalid metadata', exc)

    def on_image(self, message):
        ping = Ping(message, time.monotonic())
        with self.lock:
            now = self.now()
            self.counts['images'] += 1
            if message.header.frame_id != self.sonar or message.header.stamp.is_zero():
                self.drop('invalid sonar header')
                return
            pairs = [(ping, self.fallback)] if self.fallback is not None else self.sync.add_image(ping)
            self.queue(pairs, now)

    def queue(self, pairs, now):
        self.pending.extend(pairs)
        self.pending.sort(key=lambda pair: pair[0].header.stamp)
        excess = max(0, len(self.pending) - 24)
        if excess:
            del self.pending[:excess]
            self.counts['pending overflow'] += excess
        self.drain(now)

    def on_odom(self, message):
        with self.lock:
            now = self.now()
            stamp = message.header.stamp.to_nsec()
            if message.header.frame_id != self.frame or message.child_frame_id != self.base or not stamp:
                self.drop('invalid odometry header')
                return
            try:
                pose = Pose.from_parts(message.pose.pose.position, message.pose.pose.orientation)
            except ValueError as exc:
                self.drop('invalid odometry pose', exc)
                return
            if self.history.stamps:
                elapsed = (stamp - self.history.stamps[-1]) * 1.e-9
                if elapsed <= 0:
                    return
                previous = self.history.poses[-1]
                distance = np.linalg.norm(pose.position - previous.position)
                angle = 2 * math.acos(min(1., abs(np.dot(pose.rotation, previous.rotation))))
                # A long odometry outage cannot justify an unconditional jump.
                limit_time = min(elapsed, self.max_gap)
                if (distance > self.position_jump + limit_time * self.max_speed or
                        angle > self.heading_jump + limit_time * self.max_heading_rate):
                    self.reset_epoch(now, 'odometry jump', keep_static=True)
            self.history.append(stamp, pose)
            if self.base_tf is not None:
                transform = TransformStamped(header=message.header, child_frame_id=self.base)
                xyz, quat = transform.transform.translation, transform.transform.rotation
                xyz.x, xyz.y, xyz.z = pose.position
                quat.x, quat.y, quat.z, quat.w = pose.rotation
                self.base_tf.sendTransform(transform)
            self.drain(now)

    def sonar_pose(self, pose, stamp):
        if self.fixed_mount is not None:
            return pose.matrix() @ self.fixed_mount
        transform = self.tf_buffer.lookup_transform(self.base, self.sonar, stamp).transform
        return pose.matrix() @ Pose.from_parts(transform.translation, transform.rotation).matrix()

    def drain(self, now):
        while self.pending:
            ping, metadata = self.pending[0]
            stamp = ping.header.stamp
            if (time.monotonic() - ping.received > self.max_pending_age or
                    (now - stamp).to_sec() > self.max_input_age):
                self.pending.pop(0)
                self.drop('pending frame expired')
                continue
            if self.last_ping is not None and stamp <= self.last_ping:
                self.pending.pop(0)
                self.counts['late or duplicate frame'] += 1
                continue
            status, pose = self.history.at(stamp.to_nsec())
            if status == 'wait':
                self.reason = 'waiting for bracketing odometry'
                break
            if status == 'pose_gap':
                self.pending.pop(0)
                self.drop('pose gap')
                continue
            try:
                sonar = self.sonar_pose(pose, stamp)
            except tf2_ros.TransformException:
                self.reason = 'waiting for sonar mounting TF'
                break
            except ValueError as exc:
                self.pending.pop(0)
                self.drop('invalid sonar mounting TF', exc)
                continue
            self.pending.pop(0)
            self.last_ping = stamp
            try:
                self.fuse(ping, metadata, pose, sonar, now)
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                self.drop('invalid sonar frame', exc)

    def fuse(self, ping, metadata, pose, sonar, now):
        started = time.monotonic()
        message = ping.message
        if (message.encoding not in ('mono8', '8UC1') or message.step < message.width or
                len(message.data) != message.height * message.step):
            raise ValueError('expected a native mono8 image with valid stride')
        raw = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
        raw, geometry = raw_geometry(raw[:, :message.width], metadata, self.bearing_sign)
        tilt = math.acos(np.clip(sonar[2, 2], -1., 1.))
        vertical_fov = math.radians(float(geometry.get('vertical_fov_deg', self.vertical_fov)))
        if not 0 < vertical_fov < math.pi or tilt + vertical_fov / 2 >= math.pi / 2:
            self.drop('invalid vertical aperture for projection')
            return
        if tilt > self.max_tilt:
            self.drop('tilt outside mapping band')
            return
        if self.depth is not None and abs(self.depth - sonar[2, 3]) > self.depth_reset:
            self.counts['depth resets'] += 1
            self.clear_map(now, 'mapping depth band changed')
        if self.depth is None:
            self.depth = sonar[2, 3]
        # Shrink the free ray enough to account for the possible vertical
        # angle of the return. Occupied endpoints use the mid-plane estimate.
        spread = math.cos(tilt + vertical_fov / 2)
        evidence = self.detector.detect(raw, geometry, spread)
        bearings = np.radians(geometry['beam_angles_deg'])
        stamp = message.header.stamp
        if self.last_fused is None:
            self.map_started = stamp
        self.grid.integrate(stamp.to_sec(), pose.position[:2], sonar, bearings,
                            evidence, geometry['min_range_m'])
        has_echoes = np.isfinite(evidence.hit_ranges).any()
        self.last_fused = stamp
        self.reason = 'mapping' if has_echoes else 'mapping without echoes in latest ping'
        self.counts['fused'] += 1
        self.counts['pings with echoes'] += bool(has_echoes)
        self.publish_map(stamp)
        sent = time.monotonic()
        self.latency.append((sent - ping.received) * 1000)
        self.compute_latency.append((sent - started) * 1000)
        sent_ros = rospy.Time.now()
        if sent_ros >= stamp:
            self.header_latency.append((sent_ros - stamp).to_sec() * 1000)
        if self.fan_pub.get_num_connections():
            self.publish_fan(stamp, sonar, geometry)

    def publish_fan(self, stamp, sonar, geometry):
        marker = Marker()
        marker.header.stamp = stamp
        marker.header.frame_id = self.frame
        marker.ns = 'sonar_field_of_view'
        marker.type = Marker.LINE_STRIP
        marker.pose.orientation.w = 1.
        marker.scale.x = 0.04
        marker.color.g, marker.color.b, marker.color.a = .75, 1., 0.85
        bearings = geometry['beam_angles_deg']
        angles = np.radians(np.linspace(bearings[0], bearings[-1], 33))
        maximum = min(geometry['range_m'], (geometry['n_ranges'] - 1) * geometry['range_resolution_m'])
        for radius, span in ((maximum, angles), (geometry['min_range_m'], angles[::-1])):
            for angle in span:
                xyz = sonar @ [radius * math.cos(angle), radius * math.sin(angle), 0., 1.]
                marker.points.append(Point(*xyz[:3]))
        marker.points.append(marker.points[0])
        self.fan_pub.publish(marker)

    def drop(self, reason, details=None):
        self.reason = reason
        self.counts[reason] += 1
        if details is not None:
            rospy.logwarn_throttle(2, '%s: %s', reason, details)

    def tick(self, _event):
        with self.lock:
            now = self.now()
            if self.sync.expire():
                self.reason = 'waiting for matching sonar metadata'
            self.drain(now)

    def diagnostics(self, _event):
        with self.lock:
            now = self.now()
            status = DiagnosticStatus()
            status.name = 'fls_mapping: occupancy'
            status.hardware_id = self.mode
            status.level = DiagnosticStatus.OK if self.last_fused is not None else DiagnosticStatus.WARN
            status.message = self.reason
            values = dict(self.counts)
            values['unmatched images'] = self.sync.dropped_images
            values['last frame stamp'] = self.last_fused.to_sec() if self.last_fused else 0
            for name, window in (('receive to publish', self.latency),
                                 ('fusion to publish', self.compute_latency),
                                 ('header to publish', self.header_latency)):
                values[name + ' p95 ms (last 200)'] = (round(float(np.percentile(window, 95)), 2)
                                                      if window else 'unavailable')
            status.values = [KeyValue(key, str(value)) for key, value in sorted(values.items())]
            message = DiagnosticArray(status=[status])
            message.header.stamp = now
            self.diagnostic_pub.publish(message)


if __name__ == '__main__':
    rospy.init_node('fls_mapping')
    try:
        mapper = Mapper()
        rospy.spin()
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        rospy.logfatal('fls_mapping: %s', exc)
        raise SystemExit(1)
