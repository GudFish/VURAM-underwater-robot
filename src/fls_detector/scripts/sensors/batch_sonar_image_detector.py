#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Offline native range/beam preprocessing, fan previews and shared detections.

Default input is the original sonar_*.jpg images or a bag's image_raw topic.
Unknown geometry produces normalized previews and pixel boxes only. Legacy
fan_output processing remains available explicitly with --input-mode fan_legacy.
All derived files default to workspace outputs/sonar_preprocessing/<source>.
"""

import argparse
import importlib.util
import os
from pathlib import Path
import re
import sys
import types

import cv2
import numpy as np

try:
    from sensors.sonar_preprocessing import DEFAULT_CONFIG, ScanConverter, native_valid_mask, process_raw
    from sensors.sonar_batch_io import (image_statistics, iter_bag_frames, iter_native_images,
        load_geometry_file, load_yaml_mapping, native_image_paths, OutputPreflight,
        preview_detections, resolve_geometry, source_image_paths, write_json)
except ImportError:
    from sonar_preprocessing import DEFAULT_CONFIG, ScanConverter, native_valid_mask, process_raw
    from sonar_batch_io import (image_statistics, iter_bag_frames, iter_native_images,
        load_geometry_file, load_yaml_mapping, native_image_paths, OutputPreflight,
        preview_detections, resolve_geometry, source_image_paths, write_json)

# 与 launch/sonar_target_detector.launch 保持一致的检测参数（离线复现）
DETECTOR_PARAMS = {
    'fov_deg': 130.0,
    'max_range': 30.0,
    'min_range': 0.2,
    'threshold_percentile': 98.5,
    'min_threshold': 50.0,
    'min_blob_area': 16,
    'publish_min_score': 0.15,
    'candidate_min_score': 0.025,
    'max_candidates': 20,
    'publish_candidates_without_bearing': True,
    'max_scene_candidates': 16,
    'bearing_candidate_gate_deg': 12.0,
    'min_mean_contrast': 7.0,
    'min_peak_delta': 6.0,
    'min_excess_score': 0.025,
    'use_local_threshold': True,
    'local_threshold_window_px': 31,
    'local_threshold_std_scale': 0.9,
    'local_threshold_min_delta': 3.0,
    'local_threshold_global_floor_ratio': 0.25,
    'suppress_boundary_like_blobs': True,
    'boundary_min_area': 120,
    'boundary_min_long_axis_px': 45.0,
    'boundary_min_physical_length_m': 4.0,
    'boundary_min_aspect_ratio': 4.0,
    'boundary_min_perimeter_area_ratio': 1.2,
    'boundary_mask_dilate_px': 2,
    'suppress_near_noise_blobs': True,
    'near_noise_range_m': 2.5,
    'near_noise_min_area': 32,
    'near_noise_min_physical_length_m': 0.45,
    # 区域模式：质心量程超过该值的区域视为远处大亮带，不画框（<=0 表示不限制）
    'max_region_range': 25.0,
    # 区域模式：面积只用于剔除过小/过大的极端区域（<=0 表示不限制）
    'max_blob_area': 3000,
    # 区域模式：近处优先增益，权重 = 区域平均亮度 * (1 + near_gain * (1 - 量程/最大量程))
    'near_gain': 1.0,
    'input_preprocessed': True,
    'denoise_method': 'none',
    'range_norm_enabled': False,
    'range_norm_smooth': 15,
    'use_region_detection': False,
    'region_threshold_percentile': 93.0,
    'region_min_threshold': 40.0,
    'region_min_blob_area': 40,
    'region_max_blob_area': 600,
    'region_max_range': 25.0,
    'region_morphology_size': 3,
    'region_near_gain': 1.0,
    'region_max_count': 0,
    'max_obstacles': 8,
    'obstacle_min_score': 0.04,
    'obstacle_min_radius': 0.20,
    'obstacle_max_range': 12.0,
}


def _install_ros_stubs():
    """
    功能：在无 ROS 环境下安装 rospy 与消息包的桩模块，使检测器模块可独立加载。
    输入：无显式输入参数。
    输出：无显式返回；向 sys.modules 注册桩模块。
    """
    rospy_stub = types.ModuleType('rospy')
    rospy_stub.get_param = lambda name, default=None: default
    rospy_stub.init_node = lambda *args, **kwargs: None
    rospy_stub.loginfo = lambda *args, **kwargs: None
    rospy_stub.logwarn = lambda *args, **kwargs: None
    rospy_stub.logwarn_throttle = lambda *args, **kwargs: None
    rospy_stub.logerr = lambda *args, **kwargs: None
    rospy_stub.signal_shutdown = lambda *args, **kwargs: None
    rospy_stub.spin = lambda: None
    rospy_stub.Subscriber = object
    rospy_stub.Publisher = object
    rospy_stub.Time = object

    class _DummyMsg(object):
        """占位消息类型：离线处理流程不会构造或使用 ROS 消息。"""
        def __init__(self, *args, **kwargs):
            self.header = None
            self.data = None

    sensor_msgs = types.ModuleType('sensor_msgs')
    sensor_msgs_msg = types.ModuleType('sensor_msgs.msg')
    sensor_msgs_msg.Image = _DummyMsg
    sensor_msgs.msg = sensor_msgs_msg
    std_msgs = types.ModuleType('std_msgs')
    std_msgs_msg = types.ModuleType('std_msgs.msg')
    std_msgs_msg.Float32 = _DummyMsg
    std_msgs_msg.Float32MultiArray = _DummyMsg
    std_msgs_msg.String = _DummyMsg
    std_msgs.msg = std_msgs_msg

    sys.modules['rospy'] = rospy_stub
    sys.modules['sensor_msgs'] = sensor_msgs
    sys.modules['sensor_msgs.msg'] = sensor_msgs_msg
    sys.modules['std_msgs'] = std_msgs
    sys.modules['std_msgs.msg'] = std_msgs_msg


def _load_detector_module():
    """
    功能：加载 forward_sonar_target_detector 模块；优先真实 ROS 环境，失败则用桩模块。
    输入：无显式输入参数。
    输出：返回加载完成的检测器模块。
    """
    module_dir = os.path.dirname(os.path.abspath(__file__))
    module_path = os.path.join(module_dir, 'forward_sonar_target_detector.py')
    spec = importlib.util.spec_from_file_location('forward_sonar_target_detector', module_path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError:
        _install_ros_stubs()
        spec = importlib.util.spec_from_file_location('forward_sonar_target_detector', module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def make_offline_detector(params=None):
    """
    功能：绕过 rospy.init_node 直接构造检测器实例，参数与 launch 文件保持一致。
    输入：`params` 为可选参数覆盖字典。
    输出：返回已配置好检测参数的 ForwardSonarTargetDetector 实例。
    """
    merged = dict(DETECTOR_PARAMS)
    merged.update(params or {})
    detector = object.__new__(DETECTOR_MODULE.ForwardSonarTargetDetector)
    for key, value in merged.items():
        setattr(detector, key, value)
    detector.kernel = np.ones((3, 3), dtype=np.uint8)
    detector.latest_bearing = None
    detector.latest_bearing_stamp = None
    return detector


def detect_image(detector, image, extra_mask=None):
    """Use the exact array entry point called by the online detector."""
    return detector.detect_array(image, extra_mask=extra_mask, bearing=None)


def annotate_image(image, candidates, scene_candidates, suppressed):
    """
    功能：按 publish_debug_image 的画法在图像上标注检测结果。
    输入：`image` 为单通道图像，其余为检测流程输出的候选与抑制区域列表。
    输出：返回标注后的 BGR 三通道图像。
    """
    debug = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for item in suppressed or []:
        x, y, w, h = item['bbox']
        cv2.rectangle(debug, (x, y), (x + w - 1, y + h - 1), (0, 0, 255), 1)
    pdaf_labels = set(item.get('label') for item in candidates or [])
    for detection in scene_candidates or []:
        if detection.get('label') in pdaf_labels:
            continue
        x, y, w, h = detection['bbox']
        cv2.rectangle(debug, (x, y), (x + w - 1, y + h - 1), (0, 220, 220), 1)
    for detection in candidates or []:
        x, y, w, h = detection['bbox']
        cv2.rectangle(debug, (x, y), (x + w - 1, y + h - 1), (0, 220, 0), 1)
        center = (int(round(detection['col'])), int(round(detection['row'])))
        cv2.circle(debug, center, 4, (255, 255, 255), 1)
        cv2.line(debug, (center[0] - 5, center[1]), (center[0] + 5, center[1]), (255, 255, 255), 1)
        cv2.line(debug, (center[0], center[1] - 5), (center[0], center[1] + 5), (255, 255, 255), 1)
    return debug


def load_fan_image(path):
    """
    功能：读取扇形图像为单通道灰度图；若带 alpha 通道则同时返回扇形有效掩膜。
    输入：`path` 为图像文件路径。
    输出：返回 (灰度图, 扇形掩膜) 二元组，掩膜可为 None。
    """
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None, None
    if raw.ndim == 3 and raw.shape[2] == 4:
        gray = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
        mask = raw[:, :, 3] > 0
    elif raw.ndim == 3:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        mask = None
    else:
        gray = raw
        mask = None
    return gray, mask


def natural_key(name):
    """
    功能：按文件名中的数字序号自然排序。
    输入：`name` 为文件名。
    输出：返回用于排序的键。
    """
    match = re.search(r'\d+', name)
    return (int(match.group()) if match else 0, name)


def output_name(name, suffix='_det'):
    """
    功能：由输入文件名生成输出文件名，如 sonar_0_fan.png + '_det' -> sonar_0_det.png。
    输入：`name` 为输入文件名，`suffix` 为输出名后缀。
    输出：返回输出文件名。
    """
    stem, _ = os.path.splitext(name)
    if stem.endswith('_fan'):
        stem = stem[:-len('_fan')]
    return '{0}{1}.png'.format(stem, suffix)


def preprocess_image(image, denoise):
    """
    功能：检测前的图像去噪预处理（抑制声呐斑点噪声）。
    输入：`image` 为单通道声呐图像，`denoise` 为去噪方法名。
    输出：返回去噪后的图像（`none` 时原样返回）。
    """
    if denoise == 'median':
        return cv2.medianBlur(image, 3)
    if denoise == 'gaussian':
        return cv2.GaussianBlur(image, (5, 5), 0)
    if denoise == 'bilateral':
        return cv2.bilateralFilter(image, 5, 25, 25)
    return image


def remove_range_arcs(image, mask=None, smooth=15):
    """
    功能：去除等距弧形噪声条带——按距离环估计背景亮度（环上像素的中值，
          目标只占少数方位角，中值近似纯背景），平滑后从图像中相减，
          抑制沿方位均匀分布、随量程起伏的增益条带。
    输入：`image` 为单通道声呐图像（扇形原点位于底部中心的翻转坐标系），
          `mask` 为有效区域掩膜，`smooth` 为背景剖面的平滑窗口（px）。
    输出：返回去除弧形条带后的图像。
    """
    height, width = image.shape[:2]
    cx = width // 2
    apex_y = height - 1
    yy, xx = np.mgrid[0:height, 0:width]
    radius = np.hypot(xx - cx, yy - apex_y).astype(np.int32)
    valid = (radius >= 0) & (radius <= height)
    if mask is not None:
        valid &= mask
    flat_r = radius[valid]
    flat_v = image[valid].astype(np.float32)
    if flat_r.size == 0:
        return image

    num_bins = height + 1
    counts = np.bincount(flat_r, minlength=num_bins)
    # 按 (半径, 亮度) 二级排序: 同一环内亮度升序, 便于取中值
    order = np.lexsort((flat_v, flat_r))
    v_sorted = flat_v[order]
    cum = np.cumsum(counts)
    nonzero = counts > 0
    # 每个距离环的精确中值: 奇数个取中间元素, 偶数个取中间两元素的平均
    upper = cum - counts + counts // 2
    lower = np.where((counts % 2 == 0) & nonzero, upper - 1, upper)
    ring_median = np.zeros(num_bins, dtype=np.float32)
    ring_median[nonzero] = (v_sorted[upper[nonzero]] + v_sorted[lower[nonzero]]) * 0.5
    # 填充无像素的距离环（线性插值）
    valid_idx = np.nonzero(nonzero)[0]
    ring_median = np.interp(np.arange(num_bins), valid_idx, ring_median[valid_idx])
    # 平滑背景剖面，避免过拟合真实目标
    window = max(int(smooth), 1)
    kernel = np.ones(window, np.float32) / window
    ring_bg = np.convolve(ring_median, kernel, mode='same')

    bg_map = ring_bg[np.clip(radius, 0, height)]
    result = image.astype(np.float32) - bg_map
    return np.clip(result, 0.0, 255.0).astype(np.uint8)


def detect_regions(detector, image, extra_mask=None):
    """Compatibility wrapper around the online region implementation."""
    footprint = detector.valid_mask(*image.shape[:2])
    if extra_mask is not None:
        footprint &= extra_mask
    return detector.detect_regions(image, footprint)


def annotate_regions(image, regions):
    """
    功能：在图像上为每个区域绘制外接框与质心十字。
    输入：`image` 为单通道图像，`regions` 为 detect_regions 返回的区域列表。
    输出：返回标注后的 BGR 三通道图像。
    """
    debug = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for region in regions:
        x, y, w, h = region['bbox']
        cv2.rectangle(debug, (x, y), (x + w - 1, y + h - 1), (0, 220, 0), 2)
        center = (int(round(region['col'])), int(round(region['row'])))
        cv2.circle(debug, center, 4, (255, 255, 255), 1)
        cv2.line(debug, (center[0] - 5, center[1]), (center[0] + 5, center[1]), (255, 255, 255), 1)
        cv2.line(debug, (center[0], center[1] - 5), (center[0], center[1] + 5), (255, 255, 255), 1)
    return debug


def _package_config(name):
    source = Path(__file__).resolve().parents[2] / 'config' / name
    if source.is_file():
        return source
    try:
        import rospkg
    except ImportError:
        return source
    try:
        return Path(rospkg.RosPack().get_path('fls_detector')) / 'config' / name
    except rospkg.ResourceNotFound:
        return source


def _workspace_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / '.catkin_workspace').exists() or (parent / 'src' / 'fls_detector').is_dir():
            return parent
    return Path.cwd()


def build_argument_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('path', help='native image directory/image or ROS bag; legacy fan directory only with --input-mode fan_legacy')
    parser.add_argument('--input-mode', choices=('raw', 'fan_legacy'), default='raw')
    parser.add_argument('--preprocess-config', '--preprocess-config-file', dest='preprocess_config',
                        default=str(_package_config('bhq750d_preprocess.yaml')),
                        help='same native preprocessing YAML used online; explicit CLI controls override it')
    parser.add_argument('--geometry-file', help='explicit SDK or historical approximation geometry JSON/YAML; bag metadata takes priority')
    parser.add_argument('--raw-topic', default='/forward_sonar/image_raw')
    parser.add_argument('--metadata-topic', default='/forward_sonar/metadata')
    parser.add_argument('--cartesian-width', type=int, default=512, help='fan preview width if geometry does not specify one')
    parser.add_argument('--cartesian-height', type=int, default=256, help='fan preview height if geometry does not specify one')
    parser.add_argument('--preview-fov-deg', type=float, default=130.0, help='uncalibrated preview aperture only')
    parser.add_argument('--fan-dir', default='fan_output', help='fan_legacy input subdirectory')
    parser.add_argument('--output-dir', help='derived output root; default workspace outputs/sonar_preprocessing/<source>')
    parser.add_argument('--ext', nargs='+', help='source extensions; raw defaults jpg/jpeg, legacy png/jpg/jpeg; raw directories require sonar_<number> names')
    parser.add_argument('--max-images', type=int, default=0, help='maximum input frames, 0 means all')
    parser.add_argument('--start-index', type=int, default=0, help='skip this many input frames before selecting outputs')
    parser.add_argument('--start-time', type=float, default=0.0, help='bag only: seconds after the first raw Image record')
    parser.add_argument('--show', action='store_true')
    region = parser.add_mutually_exclusive_group()
    region.add_argument('--region', action='store_true', dest='region', default=None, help='use the shared online region detector (raw default)')
    region.add_argument('--no-region', action='store_false', dest='region', help='use the shared small-blob detector (fan_legacy default)')
    parser.add_argument('--threshold-percentile', type=float)
    parser.add_argument('--min-threshold', type=float)
    parser.add_argument('--min-blob-area', type=int)
    parser.add_argument('--max-blob-area', type=int)
    parser.add_argument('--max-region-range', type=float, help='metric region range limit; disabled for uncalibrated preview')
    parser.add_argument('--near-gain', type=float, help='region proximity weighting; disabled for uncalibrated preview')
    parser.add_argument('--max-regions', type=int, default=0)
    parser.add_argument('--denoise', choices=('none', 'median', 'gaussian', 'bilateral'), default=None,
                        help='raw supports none/median; gaussian/bilateral retained for fan_legacy')
    parser.add_argument('--no-preprocess', action='store_true', default=None, help='disable native preprocessing for an explicit baseline')
    parser.add_argument('--no-row-background', action='store_true', default=None, help='disable native per-range row-median subtraction')
    parser.add_argument('--row-background-alpha', type=float)
    parser.add_argument('--range-norm', action='store_true', help='legacy ring normalization; raw already defaults to unsmoothed row-median subtraction')
    parser.add_argument('--range-norm-smooth', type=int, default=15, help='fan_legacy ring smoothing only; raw never smooths the row background')
    return parser


def detector_parameters(args, geometry, legacy=False):
    params = {'input_preprocessed': not legacy, 'use_region_detection': args.region,
              'metric_geometry': geometry['metric_geometry'],
              'region_max_count': args.max_regions,
              'region_morphology_size': 5 if legacy else 3,
              'region_min_blob_area': 300 if legacy else 40,
              'region_max_blob_area': 3000 if legacy else 600,
              'fov_deg': geometry['cartesian_fov_deg'],
              'max_range': geometry['range_m'], 'min_range': geometry['min_range_m']}
    for name in ('threshold_percentile', 'min_threshold', 'min_blob_area'):
        value = getattr(args, name)
        if value is not None:
            params[name] = value
            params['region_' + name] = value
    for old, new in (('max_blob_area', 'region_max_blob_area'),
                     ('max_region_range', 'region_max_range'), ('near_gain', 'region_near_gain')):
        value = getattr(args, old)
        if value is not None:
            params[old] = value
            params[new] = value
    if not geometry['metric_geometry']:
        params.update(suppress_boundary_like_blobs=False, suppress_near_noise_blobs=False,
                      region_max_range=0.0, region_near_gain=0.0, obstacle_max_range=0.0)
    return params


def _save_image(path, image, source=None, safety=None):
    if safety is not None:
        safety.guard_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if source and path.resolve() == Path(source).resolve():
        raise ValueError('refusing to overwrite a source image')
    if not cv2.imwrite(str(path), image):
        raise IOError('could not write image: ' + str(path))


def _counts(result):
    return dict(candidates=len(result[0]), scene_candidates=len(result[1]), suppressed=len(result[2]))


def _output_paths(output, stem, legacy=False):
    paths = {
        'original_fan': output / 'original_fan' / (stem + '.png'),
        'processed_fan': output / 'processed_fan' / (stem + '.png'),
        'detections': output / 'detections' / (stem + '_det.png'),
        'geometry': output / 'geometry' / (stem + '.json'),
        'statistics': output / 'statistics' / (stem + '.json'),
    }
    if not legacy:
        paths['processed_raw'] = output / 'processed_raw' / (stem + '.png')
    return paths


def _preflight(output, source_paths, stems=None, legacy=False):
    safety = OutputPreflight(source_paths)
    paths = [output / 'summary.json']
    for stem in stems or []:
        paths.extend(_output_paths(output, stem, legacy).values())
    safety.plan(paths)
    return safety


def _record_result(output, frame, geometry, before_raw, after_raw, original_fan,
                   processed_fan, fan_mask, config, args, legacy=False, safety=None):
    """Detect in canonical online coordinates; flip only saved fan previews."""
    params = detector_parameters(args, geometry, legacy)
    detector = make_offline_detector(params)
    original_result = detect_image(detector, original_fan, fan_mask)
    result = detect_image(detector, processed_fan, fan_mask)
    candidates, scene_candidates, suppressed = result
    annotated = annotate_image(processed_fan, candidates, scene_candidates, suppressed)
    stem = frame['name']
    source = frame['source'].get('path')
    saved = _output_paths(output, stem, legacy)
    if not legacy:
        _save_image(saved['processed_raw'], after_raw, source, safety)
    # Converter/detector use far-at-row-zero Cartesian coordinates. Native input
    # is never flipped. Only saved human previews use the top-origin convention.
    _save_image(saved['original_fan'], np.flipud(original_fan), source, safety)
    _save_image(saved['processed_fan'], np.flipud(processed_fan), source, safety)
    _save_image(saved['detections'], np.flipud(annotated), source, safety)
    write_json(saved['geometry'], geometry, safety)
    valid = fan_mask if legacy else native_valid_mask(geometry)
    domain = 'legacy_cartesian_rows' if legacy else 'native_range_beam'
    report = {
        'source': frame['source'], 'input_mode': 'fan_legacy' if legacy else 'raw',
        'native_shape': list(before_raw.shape), 'preprocessing': config,
        'detector_parameters': dict(DETECTOR_PARAMS, **params),
        'geometry': geometry, 'metric_geometry': geometry['metric_geometry'],
        'measurement_status': ('approximate metric geometry' if geometry.get('approximate') else
                               'metric sampling geometry; calibration depends on source') if geometry['metric_geometry'] else
                              'uncalibrated normalized preview; pixel detections only',
        'pixel_coordinates': 'saved fan previews: top-center origin, near at top, screen left/right preserved',
        'before': image_statistics(before_raw, valid, domain),
        'after': image_statistics(after_raw, valid, domain),
        'candidate_counts': {'before': _counts(original_result), 'after': _counts(result)},
        'candidates': preview_detections(candidates, processed_fan.shape[0], geometry['metric_geometry']),
        'scene_candidates': preview_detections(scene_candidates, processed_fan.shape[0], geometry['metric_geometry']),
        'suppressed': preview_detections(suppressed, processed_fan.shape[0], geometry['metric_geometry']),
        'outputs': {key: str(value) for key, value in saved.items()},
    }
    write_json(saved['statistics'], report, safety)
    print('[batch_sonar] %s | %s | candidates %d -> %d | stripe RMS %.2f -> %.2f | local contrast %.2f -> %.2f' % (
        stem, report['measurement_status'], len(original_result[0]), len(candidates),
        report['before']['stripe_residual']['rms_gray'], report['after']['stripe_residual']['rms_gray'],
        report['before']['local_contrast']['rms_gray'], report['after']['local_contrast']['rms_gray']))
    if args.show:
        cv2.imshow(stem, np.flipud(annotated))
    return report


def main(argv=None):
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    source = Path(args.path).expanduser().resolve()
    if not source.exists():
        parser.error('input does not exist: ' + str(source))
    if args.region is None:
        args.region = args.input_mode == 'raw'
    if args.input_mode == 'raw' and args.denoise is not None and args.denoise not in ('none', 'median'):
        parser.error('native preprocessing supports --denoise none/median; select fan_legacy for old fan filters')
    if args.row_background_alpha is not None and not 0.0 <= args.row_background_alpha <= 1.0:
        parser.error('--row-background-alpha must be in [0,1]')
    if min(args.cartesian_width, args.cartesian_height) < 2:
        parser.error('Cartesian preview dimensions must be at least two pixels')
    if not 0.0 < args.preview_fov_deg < 180.0:
        parser.error('--preview-fov-deg must be between 0 and 180 degrees')
    if source.suffix.lower() == '.bag' and args.input_mode != 'raw':
        parser.error('bag input requires --input-mode raw')
    if args.start_index < 0 or not np.isfinite(args.start_time) or args.start_time < 0:
        parser.error('start index/time must be finite and nonnegative')
    if args.start_time and source.suffix.lower() != '.bag':
        parser.error('--start-time requires a ROS bag input')
    output = Path(args.output_dir).expanduser().resolve() if args.output_dir else (
        _workspace_root() / 'outputs' / 'sonar_preprocessing' / source.stem)
    try:
        explicit = load_geometry_file(args.geometry_file)
        config = dict(DEFAULT_CONFIG)
        if args.input_mode == 'raw' and args.preprocess_config:
            config.update(load_yaml_mapping(args.preprocess_config, 'preprocess config'))
        if args.no_preprocess is not None:
            config['enabled'] = not args.no_preprocess
        if args.input_mode == 'raw' and args.range_norm:
            config['row_background_enabled'] = True
        if args.no_row_background is not None:
            config['row_background_enabled'] = not args.no_row_background
        if args.row_background_alpha is not None:
            config['row_background_alpha'] = args.row_background_alpha
        if args.denoise is not None:
            config['denoise_method'] = args.denoise
        args.denoise = config['denoise_method'] if args.input_mode == 'raw' else (args.denoise or 'median')
        if args.input_mode == 'raw' and args.denoise not in ('none', 'median'):
            raise ValueError('native preprocessing config denoise_method must be none or median')
        if args.input_mode == 'raw':
            config.setdefault('opencv_threads', 1)
            cv2.setNumThreads(max(1, int(config['opencv_threads'])))
        defaults = ('jpg', 'jpeg') if args.input_mode == 'raw' else ('png', 'jpg', 'jpeg')
        extensions = tuple('.' + ext.lower().lstrip('.') for ext in (args.ext or defaults))
        reports = []
        configuration_paths = [args.geometry_file, args.preprocess_config]
        print('[batch_sonar] input=%s mode=%s output=%s' % (source, args.input_mode, output))
        if args.input_mode == 'raw':
            is_bag = source.suffix.lower() == '.bag'
            if is_bag:
                safety = _preflight(output, [source] + configuration_paths)
                frames = iter_bag_frames(source, args.raw_topic, args.metadata_topic, args.max_images,
                                        args.start_index, args.start_time)
            else:
                all_files = native_image_paths(source, extensions)
                reserved = [source] if source.is_file() else source_image_paths(source) + all_files
                files = all_files[args.start_index:]
                if args.max_images > 0:
                    files = files[:args.max_images]
                safety = _preflight(output, reserved + configuration_paths, [path.stem for path in files])
                frames = iter_native_images(files)
            converter = ScanConverter()
            for frame in frames:
                if is_bag:
                    safety.plan(_output_paths(output, frame['name']).values())
                image = frame['image']
                geometry = resolve_geometry(frame['metadata'], explicit, image.shape,
                    args.cartesian_width, args.cartesian_height, args.preview_fov_deg)
                original_fan = converter.convert(image, geometry)
                processed, fan = process_raw(image, geometry, config, converter)
                reports.append(_record_result(output, frame, geometry, image, processed,
                    original_fan, fan, converter.valid_mask, config, args, safety=safety))
                if args.show and cv2.waitKey(30) & 0xFF == ord('q'):
                    break
        else:
            directory = source / args.fan_dir if source.is_dir() and (source / args.fan_dir).is_dir() else source
            all_files = [directory] if directory.is_file() else sorted(
                (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in extensions),
                key=lambda p: natural_key(p.name))
            reserved = [directory] if directory.is_file() else source_image_paths(directory) + all_files
            files = all_files[args.start_index:]
            if args.max_images > 0:
                files = files[:args.max_images]
            stems = [re.sub('_fan$', '', path.stem) for path in files]
            safety = _preflight(output, reserved + configuration_paths, stems, legacy=True)
            # The explicit legacy mode retains the historical 30m/130deg display
            # assumptions, fan filtering, ring normalization and Gaussian stage.
            geometry = {'range_m': DETECTOR_PARAMS['max_range'], 'min_range_m': DETECTOR_PARAMS['min_range'],
                        'cartesian_fov_deg': DETECTOR_PARAMS['fov_deg'], 'metric_geometry': True,
                        'calibrated': False, 'approximate': True, 'geometry_source': 'legacy_display_assumption'}
            if explicit is not None:
                geometry.update({key: value for key, value in explicit.items() if key in geometry})
            for path in files:
                image, mask = load_fan_image(str(path))
                if image is None:
                    raise ValueError('cannot read legacy fan: ' + str(path))
                original = np.flipud(image)
                mask = np.flipud(mask) if mask is not None else None
                detector = make_offline_detector(detector_parameters(args, geometry, True))
                mask = detector.valid_mask(*original.shape) if mask is None else mask & detector.valid_mask(*original.shape)
                processed = preprocess_image(original, args.denoise)
                if args.range_norm:
                    processed = remove_range_arcs(processed, mask, args.range_norm_smooth)
                frame = {'name': re.sub('_fan$', '', path.stem),
                         'source': {'path': str(path), 'format': 'legacy derived fan display image'}}
                reports.append(_record_result(output, frame, geometry, original, processed,
                    original, processed, mask, {'denoise_method': args.denoise, 'range_norm_enabled': args.range_norm,
                    'range_norm_smooth': args.range_norm_smooth}, args, legacy=True, safety=safety))
                if args.show and cv2.waitKey(30) & 0xFF == ord('q'):
                    break
        if not reports:
            parser.error('no matching native sonar images or bag Image messages found')
        summary = {'source': str(source), 'input_mode': args.input_mode, 'frames': len(reports),
                   'output_root': str(output), 'metric_frames': sum(r['metric_geometry'] for r in reports),
                   'selection': {'start_index': args.start_index, 'start_time_sec': args.start_time,
                                 'max_images': args.max_images},
                   'candidate_counts': {'before': sum(r['candidate_counts']['before']['candidates'] for r in reports),
                                        'after': sum(r['candidate_counts']['after']['candidates'] for r in reports)},
                   'statistics_files': [r['outputs']['statistics'] for r in reports],
                   'interpretation': 'Display-domain preprocessing statistics, not raw acoustic power calibration.'}
        write_json(output / 'summary.json', summary, safety)
        print('[batch_sonar] completed %d frames; summary=%s' % (len(reports), output / 'summary.json'))
        return 0
    except (ValueError, TypeError, OSError, ImportError) as exc:
        print('[batch_sonar] ERROR: %s' % exc, file=sys.stderr)
        return 1
    finally:
        if args.show:
            cv2.destroyAllWindows()


DETECTOR_MODULE = _load_detector_module()


if __name__ == '__main__':
    sys.exit(main())
