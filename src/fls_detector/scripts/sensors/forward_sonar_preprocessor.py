#!/usr/bin/env python3
"""Preprocess native range/beam images, then publish a compatible Cartesian fan."""
import copy
import json
import threading
import time

import cv2
import numpy as np
import rospy
import yaml
from sensor_msgs.msg import Image
from std_msgs.msg import String

try:
    from sensors.sonar_frame_sync import SonarFrameSynchronizer
    from sensors.sonar_preprocessing import ScanConverter, normalize_geometry, process_raw
except ImportError:
    from sonar_frame_sync import SonarFrameSynchronizer
    from sonar_preprocessing import ScanConverter, normalize_geometry, process_raw


class HeaderPreservingImage(Image):
    # rospy's publisher otherwise overwrites header.seq during serialization.
    # This only suppresses that publisher bookkeeping: the inherited ROS type,
    # MD5 and sensor_msgs/Image wire serializer (including Header) stay intact.
    _has_header = False


class ForwardSonarPreprocessor:
    def __init__(self):
        self.lock = threading.RLock()
        self.opencv_threads = max(1, int(rospy.get_param('~opencv_threads', 1)))
        cv2.setNumThreads(self.opencv_threads)
        self.sync = SonarFrameSynchronizer(
            rospy.get_param('~metadata_max_frames', 5), rospy.get_param('~metadata_max_age', 0.5))
        self.converter = ScanConverter()
        self.width = int(rospy.get_param('~output_width', 512))
        self.height = int(rospy.get_param('~output_height', 256))
        self.config = {name: rospy.get_param('~'+name, default) for name, default in (
            ('enabled', True), ('row_background_enabled', True),
            ('row_background_alpha', 1.0), ('denoise_method', 'median'))}
        self.fallback = self._load_geometry(rospy.get_param('~geometry_file', ''))
        self.have_live_metadata = False
        self.raw_pub = rospy.Publisher(rospy.get_param('~processed_raw_topic', '/forward_sonar/image_processed_raw'), Image, queue_size=1)
        self.fan_pub = rospy.Publisher(rospy.get_param('~processed_topic', '/forward_sonar/image_processed'), Image, queue_size=1)
        self.metadata_pub = rospy.Publisher(rospy.get_param('~processed_metadata_topic', '/forward_sonar/metadata_processed'), String, queue_size=5)
        self.input_topic = rospy.get_param('~input_topic', '/forward_sonar/image_raw')
        self.image_sub = rospy.Subscriber(self.input_topic, Image, self.image_cb, queue_size=5,
                                          buff_size=8*1024*1024, tcp_nodelay=True)
        self.metadata_sub = rospy.Subscriber(rospy.get_param('~metadata_topic', '/forward_sonar/metadata'), String, self.metadata_cb,
                                             queue_size=5, tcp_nodelay=True)
        self.stop = threading.Event()
        self.expiry_thread = threading.Thread(target=self._expire, daemon=True)
        self.expiry_thread.start()
        rospy.on_shutdown(self.stop.set)

    @staticmethod
    def _load_geometry(path):
        if not path:
            return None
        with open(path, encoding='utf-8') as stream:
            metadata = yaml.safe_load(stream)
        if not isinstance(metadata, dict):
            raise ValueError('geometry_file must contain a YAML object')
        aliases = {'num_beams': 'n_beams', 'num_range_bins': 'n_ranges',
                   'range_resolution': 'range_resolution_m', 'max_range': 'range_m',
                   'min_range': 'min_range_m', 'fov_deg': 'cartesian_fov_deg',
                   'image_width': 'cartesian_width', 'image_height': 'cartesian_height'}
        for source, destination in aliases.items():
            if source in metadata and destination not in metadata:
                metadata[destination] = metadata[source]
        metadata['metadata_scope'] = 'static'
        metadata.setdefault('backend', 'explicit_geometry')
        return metadata

    def _expire(self):
        while not self.stop.wait(0.1):
            with self.lock:
                expired = self.sync.expire()
            if expired:
                rospy.logwarn_throttle(2., '[SonarPreprocessor] dropping image: matching metadata did not arrive within 0.5 s')

    def metadata_cb(self, msg):
        with self.lock:
            try:
                metadata = json.loads(msg.data)
                self._validate_metadata(metadata)
                pairs = self.sync.add_metadata(metadata)
                self.have_live_metadata = True
                self._publish_pairs(pairs)
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                rospy.logwarn_throttle(2., '[SonarPreprocessor] invalid metadata: %s', exc)

    def _validate_metadata(self, metadata):
        # Validate before the matcher consumes a pending image.
        geometry = normalize_geometry(metadata, (int(metadata['n_ranges']), int(metadata['n_beams'])),
                                      width=self.width, height=self.height)
        if not geometry.get('metric_geometry', True):
            raise ValueError('online preprocessing requires explicit metric acquisition geometry')

    def image_cb(self, msg):
        with self.lock:
            try:
                if msg.encoding not in ('mono8', '8UC1') or msg.step < msg.width:
                    raise ValueError('native image must be mono8 with a valid row stride')
                if len(msg.data) < msg.height*msg.step:
                    raise ValueError('truncated native image')
                pairs = self.sync.add_image(msg)
                if not pairs and not self.have_live_metadata and self.fallback is not None:
                    # An explicit file is the only fallback; dimensions never imply a range or FOV.
                    self._validate_metadata(self.fallback)
                    pairs = self.sync.add_metadata(self.fallback)
                self._publish_pairs(pairs)
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                rospy.logwarn_throttle(2., '[SonarPreprocessor] rejected image: %s', exc)

    @staticmethod
    def _image(array, header):
        array = np.ascontiguousarray(array, dtype=np.uint8)
        result = HeaderPreservingImage()
        result.header = copy.deepcopy(header)
        result.height, result.width = array.shape
        result.encoding, result.is_bigendian = 'mono8', 0
        result.step = result.width
        result.data = array.tobytes()
        return result

    def _publish_pairs(self, pairs):
        for image, metadata in pairs:
            try:
                start = time.perf_counter()
                raw = np.frombuffer(image.data, np.uint8, count=image.height*image.step).reshape(image.height, image.step)[:, :image.width]
                geometry = normalize_geometry(metadata, raw.shape, width=self.width, height=self.height)
                processed, fan = process_raw(raw, geometry, self.config, self.converter)
                elapsed_ms = (time.perf_counter()-start)*1000.
                output_metadata = dict(geometry)
                output_metadata.update(metadata_scope='per_ping', ping_id=int(image.header.seq),
                                       stamp_secs=int(image.header.stamp.secs), stamp_nsecs=int(image.header.stamp.nsecs),
                                       frame_id=image.header.frame_id, source_topic=self.input_topic,
                                       source_metadata_scope=metadata.get('metadata_scope', 'static'),
                                       input_preprocessed=True, preprocessing=dict(self.config),
                                       preprocessing_version=1, preprocessing_ms=elapsed_ms,
                                       sequence_convention='header_seq', opencv_threads=self.opencv_threads)
                if metadata.get('sequence_convention') == 'device_ping_id':
                    output_metadata['source_ping_id'] = int(metadata['ping_id'])
                # JSON cannot encode a numpy boolean mask supplied by normalize_geometry.
                payload = json.dumps(output_metadata, allow_nan=False,
                                     default=lambda value: value.tolist() if hasattr(value, 'tolist') else value)
                self.metadata_pub.publish(String(data=payload))
                self.raw_pub.publish(self._image(processed, image.header))
                self.fan_pub.publish(self._image(fan, image.header))
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                rospy.logwarn_throttle(2., '[SonarPreprocessor] rejected matched frame: %s', exc)


if __name__ == '__main__':
    rospy.init_node('forward_sonar_preprocessor')
    try:
        ForwardSonarPreprocessor()
        rospy.spin()
    except (OSError, ValueError, TypeError) as exc:
        rospy.logfatal('[SonarPreprocessor] %s', exc)
        raise SystemExit(1)
