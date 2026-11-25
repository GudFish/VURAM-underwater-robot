"""Behavior checks for the native acquisition-domain processing pipeline."""
from pathlib import Path
from io import BytesIO
import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from sensors.sonar_preprocessing import (ScanConverter, normalize_geometry,
                                        preprocess_raw, preview_geometry)
from sensors.sonar_frame_sync import SonarFrameSynchronizer


def geometry(rows=100, beams=80, maximum=10, minimum=0):
    return normalize_geometry({
        'range_resolution_m': maximum / (rows - 1), 'range_m': maximum,
        'min_range_m': minimum,
        'beam_angles_deg': np.linspace(-65, 65, beams).tolist(),
    }, (rows, beams))


@pytest.mark.parametrize('thickness', [1, 2, 8])
def test_common_range_stripes_cancel_even_when_crossing_target(thickness):
    rng = np.random.default_rng(14)
    raw = rng.integers(10, 20, (100, 80), dtype=np.uint8)
    raw[40:45, 30:39] += 100
    striped = raw.copy()
    striped[41:41 + thickness] += 80
    expected = preprocess_raw(raw, geometry())
    actual = preprocess_raw(striped, geometry())
    assert np.max(np.abs(actual.astype(int) - expected.astype(int))) <= 1


def test_median_preserves_resolved_local_target_and_removes_impulse():
    raw = np.full((100, 80), 30, dtype=np.uint8)
    raw[40:45, 30:39] = 130
    raw[10, 10] = 200
    result = preprocess_raw(raw, geometry())
    assert result[10, 10] == 0
    rr, bb = np.nonzero(result)
    assert len(rr) / 45 >= .9
    assert result.max() == 100
    assert abs(rr.mean() - 42) <= .5 and abs(bb.mean() - 34) <= .5


def test_none_retains_single_sample_return_and_source_is_unchanged():
    raw = np.full((100, 80), 30, dtype=np.uint8)
    raw[40, 30] = 150
    source = raw.copy()
    result = preprocess_raw(raw, geometry(), {'denoise_method': 'none'})
    assert result[40, 30] == 120
    assert np.count_nonzero(result) == 1
    assert np.array_equal(raw, source)
    assert np.array_equal(preprocess_raw(raw, geometry(), {'enabled': False}), raw)


def test_invalid_ranges_and_beams_do_not_bias_row_background():
    g = geometry(minimum=2)
    g['valid_beam_mask'] = [True] * 30 + [False] * 50
    raw = np.full((100, 80), 240, dtype=np.uint8)
    raw[:, :30] = 20
    raw[45:50, 10:19] = 120
    result = preprocess_raw(raw, g, {'denoise_method': 'none'})
    assert not np.any(result[:, 30:])
    assert not np.any(result[:20])
    assert result[47, 14] == 100
    converter = ScanConverter()
    fan = converter.convert(result, g)
    assert not np.any(fan[~converter.valid_mask])


@pytest.mark.parametrize('rows', [468, 494, 625])
@pytest.mark.parametrize('maximum', [5., 10., 15., 30.])
def test_scan_map_uses_slant_range_and_actual_nonuniform_bearings(rows, maximum):
    g = geometry(rows, 256, maximum, minimum=.2)
    # A monotonic, deliberately nonuniform angular grid.
    u = np.linspace(-1, 1, 256)
    angles = 65 * np.sign(u) * np.abs(u) ** 1.3
    g['beam_angles_deg'] = angles.tolist()
    converter = ScanConverter()
    fan = converter.convert(np.full((rows, 256), 100, np.uint8), g)
    yy, xx = np.where(converter.valid_mask)
    forward = maximum - yy / 255 * (maximum - .2)
    lateral = maximum * np.sin(np.deg2rad(65)) * (1 - 2 * xx / 511)
    radius = np.hypot(forward, lateral)
    bearing = np.rad2deg(np.arctan2(lateral, forward))
    assert np.max(np.abs(converter.map_y[yy, xx] - radius / g['range_resolution_m'])) < 1e-4
    expected_beams = np.interp(bearing, angles, np.arange(256))
    assert np.max(np.abs(converter.map_x[yy, xx] - expected_beams)) < 1e-4
    assert not np.any(fan[~converter.valid_mask])
    assert fan[0, 0] == fan[0, -1] == 0
    assert np.all(fan[converter.valid_mask] == 100)


def test_bearing_sign_and_preview_orientation_do_not_reapply_flip_flags():
    g = geometry()
    g.update(flip_horizontal=True, flip_vertical=False)
    raw = np.zeros((100, 80), dtype=np.uint8)
    raw[45:55, 60:66] = 200  # Positive bearing is displayed on the left online.
    converter = ScanConverter()
    fan = converter.convert(raw, g)
    assert np.mean(np.nonzero(fan)[1]) < fan.shape[1] / 2
    g['flip_horizontal'] = False
    assert np.array_equal(fan, converter.convert(raw, g))
    preview = preview_geometry(raw.shape)
    assert preview['metric_geometry'] is False
    preview_fan = converter.convert(raw, preview)
    assert np.mean(np.nonzero(preview_fan)[1]) > preview_fan.shape[1] / 2


def test_conversion_map_cache_tracks_all_geometry_changes():
    g = geometry()
    raw = np.zeros((100, 80), np.uint8)
    converter = ScanConverter()
    converter.convert(raw, g)
    converter.convert(raw, dict(g, ping_id=100))
    assert converter.map_builds == 1
    changed = dict(g, min_range_m=.5)
    converter.convert(raw, changed)
    assert converter.map_builds == 2
    changed['cartesian_width'] = 320
    assert converter.convert(raw, changed).shape == (256, 320)
    assert converter.map_builds == 3


@pytest.mark.parametrize('override', [
    {'n_ranges': 494}, {'n_beams': 512}, {'range_resolution_m': 0},
    {'range_m': -1}, {'min_range_m': 12}, {'cartesian_fov_deg': 180},
    {'beam_angles_deg': [0] * 80}, {'valid_beam_mask': [False] * 80},
])
def test_invalid_geometry_is_rejected_instead_of_guessing(override):
    data = geometry()
    data.update(override)
    with pytest.raises(ValueError):
        normalize_geometry(data, (100, 80))


def image_frame(seq=10, secs=1790000000, nsecs=123456789, frame_id='sonar'):
    return SimpleNamespace(header=SimpleNamespace(
        seq=seq, frame_id=frame_id, stamp=SimpleNamespace(secs=secs, nsecs=nsecs)))


def ping_metadata(image, **overrides):
    result = dict(metadata_scope='per_ping', ping_id=image.header.seq,
                  stamp_secs=image.header.stamp.secs, stamp_nsecs=image.header.stamp.nsecs,
                  frame_id=image.header.frame_id, backend='device')
    result.update(overrides)
    return result


def test_metadata_can_arrive_after_image_without_losing_nanoseconds():
    sync = SonarFrameSynchronizer()
    frame = image_frame()
    assert sync.add_image(frame, now=0) == []
    pairs = sync.add_metadata(ping_metadata(frame), now=.4)
    assert pairs[0][0] is frame
    assert pairs[0][1]['stamp_nsecs'] == 123456789


def test_same_sequence_with_different_exact_timestamp_does_not_match():
    sync = SonarFrameSynchronizer()
    frame = image_frame()
    sync.add_metadata(ping_metadata(frame, stamp_nsecs=123456790), now=0)
    assert sync.add_image(frame, now=.1) == []
    assert sync.expire(now=.7) == 1
    assert sync.dropped_images == 1


def test_device_ping_identifier_survives_transport_header_sequence_rewrite():
    sync = SonarFrameSynchronizer()
    frame = image_frame(seq=7)
    metadata = ping_metadata(frame, ping_id=8912, sequence_convention='device_ping_id')
    sync.add_metadata(metadata, now=0)
    pairs = sync.add_image(frame, now=.1)
    assert pairs[0][1]['ping_id'] == 8912


def test_processed_header_sequence_still_requires_exact_sequence_and_timestamp():
    sync = SonarFrameSynchronizer()
    frame = image_frame(seq=7)
    sync.add_metadata(ping_metadata(frame, ping_id=8, sequence_convention='header_seq'), now=0)
    assert sync.add_image(frame, now=.1) == []


def test_legacy_float_stamp_matches_with_precision_tolerance_and_sequence():
    sync = SonarFrameSynchronizer()
    frame = image_frame()
    metadata = {'ping_id': frame.header.seq, 'stamp_sec': 1790000000.12}
    sync.add_metadata(metadata, now=0)
    assert sync.add_image(frame, now=.1)[0][0] is frame
    other = image_frame(seq=11)
    sync.add_metadata(metadata, now=.2)
    assert sync.add_image(other, now=.3) == []


def test_pending_cache_is_bounded_and_expires_using_wall_time():
    sync = SonarFrameSynchronizer(max_frames=5, max_age=.5)
    for seq in range(8):
        sync.add_image(image_frame(seq=seq, nsecs=seq), now=seq * .01)
    assert len(sync.images) == 5
    assert sync.dropped_images == 3
    assert sync.expire(now=1) == 5
    assert len(sync.images) == 0


def test_static_geometry_is_reused_across_frames_and_clock_rewind():
    sync = SonarFrameSynchronizer()
    sync.add_metadata({'backend': 'raytrace', 'metadata_scope': 'static', 'range_m': 10}, now=0)
    for seq, secs in [(1, 30), (2, 31), (1, 20)]:
        pairs = sync.add_image(image_frame(seq, secs=secs), now=.1)
        assert pairs[0][1]['range_m'] == 10
    assert sync.resets == 1


def test_per_ping_rewind_cannot_reuse_previous_geometry():
    sync = SonarFrameSynchronizer()
    old = image_frame(seq=1, secs=30)
    sync.add_image(old, now=0)
    current = image_frame(seq=1, secs=20)
    assert sync.add_image(current, now=.1) == []
    assert len(sync.images) == 1
    pairs = sync.add_metadata(ping_metadata(current, range_m=5), now=.2)
    assert pairs[0][0] is current
    assert sync.resets == 1


def test_source_change_discards_pending_frames_instead_of_reusing_geometry():
    sync = SonarFrameSynchronizer()
    frame = image_frame()
    sync.add_metadata(ping_metadata(frame), now=0)
    sync.add_image(image_frame(seq=11), now=.1)
    assert sync.images
    assert sync.add_metadata({'backend': 'raytrace', 'metadata_scope': 'static'}, now=.2) == []
    assert not sync.images and sync.resets == 1


def test_new_static_source_before_new_frame_keeps_its_latched_geometry():
    sync = SonarFrameSynchronizer()
    sync.add_metadata({'backend': 'old', 'frame_id': 'old_sonar', 'metadata_scope': 'static'}, now=0)
    sync.add_image(image_frame(frame_id='old_sonar'), now=.1)
    sync.add_metadata({'backend': 'new', 'frame_id': 'new_sonar',
                       'metadata_scope': 'static', 'range_m': 5}, now=.2)
    pairs = sync.add_image(image_frame(frame_id='new_sonar'), now=.3)
    assert len(pairs) == 1 and pairs[0][1]['range_m'] == 5


def test_processed_image_serialization_preserves_acquisition_sequence_and_header():
    rospy_msg = pytest.importorskip('rospy.msg')
    from sensor_msgs.msg import Image
    from std_msgs.msg import Header
    import rospy
    from sensors.forward_sonar_preprocessor import ForwardSonarPreprocessor
    header = Header(seq=98765, stamp=rospy.Time(123, 456), frame_id='sonar')
    image = ForwardSonarPreprocessor._image(np.zeros((10, 20), np.uint8), header)
    buffer = BytesIO()
    # A ROS publisher normally overwrites seq here with its own message counter.
    rospy_msg.serialize_message(buffer, 7, image)
    received = Image().deserialize(buffer.getvalue()[4:])
    assert received.header == header
    assert image.header is not header
    assert header.seq == 98765


def test_processed_fan_detector_does_not_filter_input_again(monkeypatch):
    from sensors.batch_sonar_image_detector import make_offline_detector
    import cv2
    detector = make_offline_detector({
        'input_preprocessed': True, 'denoise_method': 'median', 'range_norm_enabled': True,
        'use_region_detection': True, 'use_local_threshold': False,
        'region_min_blob_area': 3, 'region_max_blob_area': 10000,
        'suppress_boundary_like_blobs': False, 'suppress_near_noise_blobs': False,
    })
    fan = np.zeros((256, 512), np.uint8)
    fan[120:128, 250:265] = 150
    def unexpected_filter(*args, **kwargs):
        raise AssertionError('processed fan was filtered again')
    monkeypatch.setattr(cv2, 'medianBlur', unexpected_filter)
    monkeypatch.setattr(cv2, 'GaussianBlur', unexpected_filter)
    result = detector.detect_array(fan)
    assert result[1]
    assert np.array_equal(detector._last_detection_image, fan)


def test_fifteen_meter_display_preserves_resolved_thin_target_at_eight_meters():
    from sensors.batch_sonar_image_detector import make_offline_detector
    params = dict(input_preprocessed=True, use_region_detection=True, use_local_threshold=False,
                  max_range=15., min_range=.2, region_reference_range_m=10.)
    # This models the observed 15 m scan-converted return: strong native echo,
    # 24 pixels wide but only one display row thick at ~8 m slant distance.
    fan = np.zeros((256, 512), np.uint8)
    fan[121, 245:269] = 180
    detector = make_offline_detector(params)
    result = detector.detect_array(fan)
    assert len(result[0]) == 1
    target = result[0][0]
    assert abs(target['range'] - 8.) < .1
    assert abs(target['bearing']) < np.deg2rad(1.)
    assert target['area'] == 24
    # The explicit compatibility switch retains the former fixed-pixel rules.
    legacy_scale = make_offline_detector(dict(params, region_reference_range_m=0.))
    assert not legacy_scale.detect_array(fan)[0]


def test_cached_detection_footprint_isolated_from_callers_and_geometry_updates():
    from sensors.batch_sonar_image_detector import make_offline_detector
    from sensors.sonar_geometry import cartesian_mask
    detector = make_offline_detector()
    mask = detector.valid_mask(256, 512)
    expected = mask.copy()
    mask[:] = False
    assert np.array_equal(detector.valid_mask(256, 512), expected)
    detector.min_range = 2.
    assert np.array_equal(detector.valid_mask(256, 512),
                          cartesian_mask(256, 512, 2., detector.max_range, detector.fov_deg))


@pytest.mark.parametrize('bounds', [(10, 20, 1, 24), (45, 63, 30, 18), (0, 0, 512, 256)])
def test_component_roi_optimization_preserves_physical_measurements(bounds):
    from sensors.batch_sonar_image_detector import make_offline_detector
    detector = make_offline_detector()
    mask = np.zeros((256, 512), bool)
    x, y, width, height = bounds
    mask[y:y+height, x:x+width] = np.random.default_rng(10).random((height, width)) > .3
    full = detector.component_physical_extent(mask, 256, 512)
    cropped = detector.component_physical_extent(mask, 256, 512, bounds)
    assert full == cropped


def test_native_jpg_batch_preserves_sources_and_exports_only_pixel_preview(tmp_path):
    from sensors.batch_sonar_image_detector import main
    import cv2
    source = tmp_path / 'sonar_0.jpg'
    raw = np.full((100, 80), 30, np.uint8)
    raw[65:72, 36:43] = 180
    raw[67:69] += 50
    cv2.imwrite(str(source), raw)
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    output = tmp_path / 'derived'
    assert main([str(source), '--output-dir', str(output), '--min-blob-area', '1',
                 '--max-blob-area', '10000']) == 0
    report = json.loads((output / 'statistics/sonar_0.json').read_text())
    assert not report['metric_geometry']
    assert report['candidates']
    assert report['after']['stripe_residual']['rms_gray'] < report['before']['stripe_residual']['rms_gray']
    for candidate in report['candidates']:
        assert 'range' not in candidate and 'bearing' not in candidate
        assert not any(key.endswith('_m') for key in candidate.get('shape', {}))
    assert cv2.imread(str(output / 'processed_raw/sonar_0.png'), 0).shape == raw.shape
    assert cv2.imread(str(output / 'processed_fan/sonar_0.png'), 0).shape == (256, 512)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == checksum


def test_offline_bag_uses_matching_ping_geometry_even_when_metadata_arrives_later(tmp_path):
    rosbag = pytest.importorskip('rosbag')
    import rospy
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from sensors.sonar_batch_io import iter_bag_frames
    bag_path = tmp_path / 'native.bag'
    with rosbag.Bag(str(bag_path), 'w') as bag:
        for index in range(3):
            msg = Image()
            msg.header.seq = index + 7
            msg.header.frame_id = 'sonar'
            msg.header.stamp = rospy.Time(10 + index, 123456789)
            msg.height, msg.width, msg.step = 100, 80, 84
            msg.encoding = 'mono8'
            raw = np.zeros((100, 84), np.uint8)
            raw[:, :80] = index + 20
            raw[:, 80:] = 255
            msg.data = raw.tobytes()
            bag.write('/raw', msg, rospy.Time(20 + index))
            if index < 2:
                data = geometry(maximum=10 * (index + 1))
                data.update(ping_metadata(msg))
                if index == 0:
                    # The device's SDK identifier is distinct from ROS's wire seq.
                    data.update(ping_id=8912, sequence_convention='device_ping_id')
                bag.write('/metadata', String(data=json.dumps(data)), rospy.Time(20 + index, 10000000))
    frames = list(iter_bag_frames(bag_path, '/raw', '/metadata'))
    assert [frame['metadata']['range_m'] if frame['metadata'] else None for frame in frames] == [10, 20, None]
    assert all(frame['image'].shape == (100, 80) for frame in frames)
    assert [int(frame['image'].max()) for frame in frames] == [20, 21, 22]
