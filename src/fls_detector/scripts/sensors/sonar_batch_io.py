"""Read native sonar frames and report display-domain preprocessing statistics."""
import bisect
import json
from pathlib import Path
import re

import cv2
import numpy as np

try:
    from sensors.sonar_preprocessing import normalize_geometry, preview_geometry
    from sensors.sonar_frame_sync import frame_matches_metadata, image_stamp_ns, metadata_stamp_ns
except ImportError:
    from sonar_preprocessing import normalize_geometry, preview_geometry
    from sonar_frame_sync import frame_matches_metadata, image_stamp_ns, metadata_stamp_ns


def natural_key(path):
    name = Path(path).name
    match = re.search(r'\d+', name)
    return (int(match.group()) if match else 0, name)


def load_yaml_mapping(path, description):
    import yaml
    source = Path(path).expanduser().resolve()
    try:
        value = yaml.safe_load(source.read_text())
    except yaml.YAMLError as exc:
        raise ValueError('invalid %s YAML in %s: %s' % (description, source, exc)) from None
    if not isinstance(value, dict):
        raise ValueError('%s must contain a JSON/YAML mapping' % description)
    return value


def load_geometry_file(path):
    if not path:
        return None
    source = Path(path).expanduser().resolve()
    text = source.read_text()
    try:
        geometry = json.loads(text)
    except ValueError:
        geometry = load_yaml_mapping(source, 'geometry file')
    if not isinstance(geometry, dict):
        raise ValueError('geometry file must contain a JSON/YAML mapping')
    geometry = dict(geometry.get('geometry', geometry))
    geometry['geometry_file'] = str(source)
    return geometry


class OutputPreflight:
    """Protect every input, and reject aliased or duplicate derived destinations."""

    def __init__(self, source_paths):
        self.sources = {Path(path).expanduser().resolve() for path in source_paths if path}
        self.source_inodes = set()
        for path in self.sources:
            if path.is_file():
                stat = path.stat()
                self.source_inodes.add((stat.st_dev, stat.st_ino))
        self.planned = set()

    def _check_source(self, path):
        if path in self.sources:
            raise ValueError('output would overwrite a source input: ' + str(path))
        if path.is_file():
            stat = path.stat()
            if (stat.st_dev, stat.st_ino) in self.source_inodes:
                raise ValueError('output aliases a source input: ' + str(path))

    def plan(self, paths):
        pending = set()
        for value in paths:
            path = Path(value).expanduser().resolve()
            self._check_source(path)
            if path in self.planned or path in pending:
                raise ValueError('duplicate output path; input names must have distinct stems: ' + str(path))
            pending.add(path)
        self.planned.update(pending)

    def guard_write(self, value):
        path = Path(value).expanduser().resolve()
        self._check_source(path)
        if path not in self.planned:
            raise ValueError('output path was not preflighted: ' + str(path))


def source_image_paths(directory):
    """Reserve source images even when extension, offset or count filters skip them."""
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.pgm', '.ppm', '.webp'}
    return [path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in extensions]


def _complete_geometry(data, shape, source):
    data = dict(data)
    for old, new in (('image_width', 'cartesian_width'), ('image_height', 'cartesian_height')):
        if old in data and new not in data:
            data[new] = data[old]
    spacing = data.get('range_resolution_m', data.get('range_resolution'))
    if 'range_m' not in data and 'max_range' not in data and spacing is not None:
        data['range_m'] = (shape[0] - 1) * float(spacing)
    data.setdefault('min_range_m', data.get('min_range', 0.0))
    data.setdefault('geometry_source', source)
    if data.get('historical_approx') or data.get('historical_approximation') or data['geometry_source'] in (
            'historical_approx', 'historical_approximation'):
        data['geometry_source'] = 'historical_approximation'
        data['calibrated'] = False
        data['approximate'] = True
    data.setdefault('metric_geometry', True)
    data.setdefault('range_units', 'm' if data['metric_geometry'] else 'normalized')
    return data


def resolve_geometry(metadata, explicit, shape, width=512, height=256, fov=130.0):
    """Recorded usable geometry wins; a missing geometry remains non-metric."""
    rejected = []
    for data, source in ((metadata, 'recorded_metadata'), (explicit, 'geometry_file')):
        if data is None:
            continue
        try:
            result = normalize_geometry(_complete_geometry(data, shape, source), shape, width, height)
            result['geometry_selection_notes'] = rejected
            return result
        except (KeyError, ValueError, TypeError) as exc:
            if source == 'geometry_file':
                raise ValueError('explicit geometry is incompatible with native image: ' + str(exc))
            rejected.append('recorded metadata rejected: ' + str(exc))
    result = preview_geometry(shape, fov, width, height)
    result['calibrated'] = False
    result['geometry_selection_notes'] = rejected + [
        'No usable sampling/bearing geometry; normalized preview and pixel detections only.']
    return result


def image_message_to_mono8(msg):
    """Honor sensor_msgs/Image row padding; never reinterpret a color screenshot."""
    if msg.encoding not in ('mono8', '8UC1'):
        raise ValueError('native bag images must be mono8/8UC1, got ' + msg.encoding)
    height, width, step = int(msg.height), int(msg.width), int(msg.step)
    if min(height, width) < 2 or step < width:
        raise ValueError('invalid mono8 Image dimensions/step')
    data = np.frombuffer(msg.data, np.uint8)
    if data.size < height * step:
        raise ValueError('truncated mono8 Image payload')
    return data[:height * step].reshape(height, step)[:, :width].copy()


def iter_bag_frames(path, topic, metadata_topic, max_images=0, start_index=0, start_time_sec=0.0):
    """Match per-ping records on either side of raw publication; time-index static config."""
    import rosbag
    events, per_ping, device_stamps = [], {}, {}
    with rosbag.Bag(str(path), 'r') as bag:
        for _, msg, stamp in bag.read_messages(topics=[metadata_topic]):
            try:
                value = json.loads(msg.data)
                if isinstance(value, dict):
                    events.append((stamp.to_nsec(), value))
                    scope = value.get('metadata_scope', 'per_ping' if 'ping_id' in value else 'static')
                    if scope == 'per_ping':
                        per_ping.setdefault(int(value['ping_id']), []).append((stamp.to_nsec(), value))
                        exact = metadata_stamp_ns(value)
                        if (exact is not None and value.get('backend') == 'device'
                                and value.get('sequence_convention') == 'device_ping_id'):
                            device_stamps.setdefault(exact, []).append((stamp.to_nsec(), value))
            except (ValueError, TypeError, AttributeError, KeyError, OverflowError):
                continue
    events.sort(key=lambda item: item[0])
    event_times = [item[0] for item in events]
    yielded, first_stamp_sec = 0, None
    with rosbag.Bag(str(path), 'r') as bag:
        for index, (_, msg, stamp) in enumerate(bag.read_messages(topics=[topic])):
            if first_stamp_sec is None:
                first_stamp_sec = stamp.to_sec()
            if max_images > 0 and yielded >= max_images:
                break
            if index < start_index or stamp.to_sec() - first_stamp_sec < start_time_sec:
                continue
            match = bisect.bisect_right(event_times, stamp.to_nsec()) - 1
            matched = None
            candidates = per_ping.get(int(msg.header.seq), []) + device_stamps.get(image_stamp_ns(msg), [])
            for event in sorted(candidates,
                                key=lambda item: abs(item[0] - stamp.to_nsec())):
                try:
                    if frame_matches_metadata(msg, event[1]):
                        matched = event
                        break
                except (ValueError, TypeError, KeyError, OverflowError):
                    continue
            if matched is None and match >= 0:
                event = events[match]
                scope = event[1].get('metadata_scope', 'per_ping' if 'ping_id' in event[1] else 'static')
                if scope == 'static' and (not event[1].get('frame_id') or event[1]['frame_id'] == msg.header.frame_id):
                    matched = event
            metadata = dict(matched[1]) if matched is not None else None
            yielded += 1
            yield {
                'name': 'sonar_%06d' % index,
                'image': image_message_to_mono8(msg),
                'metadata': metadata,
                'source': {'path': str(path), 'topic': topic, 'frame_index': index,
                           'bag_stamp_ns': stamp.to_nsec(),
                           'bag_offset_sec': stamp.to_sec() - first_stamp_sec,
                           'header_stamp_ns': msg.header.stamp.to_nsec(),
                           'header_seq': int(msg.header.seq),
                           'metadata_topic': metadata_topic,
                           'metadata_stamp_ns': matched[0] if matched is not None else None,
                           'metadata_matching': 'shared acquisition stamp/sequence convention predicate, or time-indexed static configuration',
                           'encoding': msg.encoding, 'format': 'ROS mono8 display image'},
            }


def native_image_paths(path, extensions):
    if path.is_file():
        return [path]
    return sorted((p for p in path.iterdir() if p.is_file()
                   and re.match(r'^sonar_\d+\.', p.name, re.IGNORECASE)
                   and p.suffix.lower() in extensions), key=natural_key)


def iter_native_images(paths):
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError('cannot read native image: ' + str(path))
        if image.dtype != np.uint8 or image.ndim != 2:
            raise ValueError('native image must be grayscale uint8: ' + str(path))
        yield {'name': path.stem, 'image': image, 'metadata': None,
               'source': {'path': str(path), 'format': 'grayscale JPEG display image' if
                          path.suffix.lower() in ('.jpg', '.jpeg') else 'grayscale display image'}}


def image_statistics(image, mask=None, domain='native_range_beam'):
    """Metrics describe grayscale texture, including scene clutter and JPEG effects."""
    image = np.asarray(image, dtype=np.float32)
    valid = np.ones(image.shape, bool) if mask is None else np.asarray(mask, bool)
    values = image[valid]
    if not values.size:
        return {'valid_pixels': 0, 'domain': domain}
    row_medians = np.array([np.median(row[selected]) for row, selected in zip(image, valid)
                            if np.any(selected)], dtype=np.float32)
    window = 15
    padded = np.pad(row_medians, window // 2, mode='edge')
    baseline = np.median(np.stack([padded[i:i + len(row_medians)] for i in range(window)]), axis=0)
    stripe = row_medians - baseline
    weights = valid.astype(np.float32)
    local_count = cv2.boxFilter(weights, -1, (9, 9), normalize=False)
    local_sum = cv2.boxFilter(image * weights, -1, (9, 9), normalize=False)
    local_mean = local_sum / np.maximum(local_count, 1.0)
    local_contrast = (image - local_mean)[valid]
    return {
        'domain': domain, 'valid_pixels': int(values.size), 'mean_gray': float(values.mean()),
        'std_gray': float(values.std()),
        'stripe_residual': {'definition': 'row median minus 15-row running median; scene structure remains',
                            'window_rows': window, 'rms_gray': float(np.sqrt(np.mean(stripe ** 2))),
                            'mean_absolute_gray': float(np.abs(stripe).mean()),
                            'row_median_std_gray': float(row_medians.std())},
        'local_contrast': {'definition': 'gray minus masked 9x9 local mean',
                           'rms_gray': float(np.sqrt(np.mean(local_contrast ** 2))),
                           'median_absolute_gray': float(np.median(np.abs(local_contrast)))},
    }


def preview_detections(items, height, metric):
    """Express pixel coordinates in saved near-at-top previews; strip fake meters."""
    result = []
    remove = {'range', 'bearing', 'forward', 'lateral', 'uncertainty', 'bearing_error'}
    for item in items:
        value = dict(item)
        if 'bbox' in value:
            x, y, w, h = value['bbox']
            value['bbox'] = [int(x), int(height - y - h), int(w), int(h)]
        if 'row' in value:
            value['row'] = height - 1 - value['row']
        if not metric:
            value = {key: val for key, val in value.items() if key not in remove}
            if 'shape' in value:
                value['shape'] = {key: val for key, val in value['shape'].items() if not key.endswith('_m')}
        result.append(value)
    return result


def write_json(path, value, safety=None):
    def encode(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, Path):
            return str(item)
        raise TypeError('not JSON serializable: %r' % type(item))
    if safety is not None:
        safety.guard_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=encode, allow_nan=False) + '\n')
