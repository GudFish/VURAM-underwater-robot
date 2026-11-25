"""Native range/beam preprocessing and scan conversion, without ROS dependencies.

Rows increase with range; bearing lookup always applies to the *published* raw
columns.  Upstream flip flags describe work already done and are not reapplied.
"""
import math

import cv2
import numpy as np


DEFAULT_CONFIG = {
    'enabled': True,
    'row_background_enabled': True,
    'row_background_alpha': 1.0,
    'denoise_method': 'median',
}


def normalize_geometry(metadata, raw_shape, width=512, height=256):
    """Validate acquisition geometry and return a self-contained plain mapping.

    ``range_resolution_m`` is the acquisition spacing, not the display minimum
    range or the manufacturer's nominal resolving power. Descending beam arrays
    are supported without reordering the image. No geometry is inferred from a
    noise profile or the number of display pixels.
    """
    data = dict(metadata)
    if len(raw_shape) != 2 or min(raw_shape) < 2:
        raise ValueError('raw image must have at least two range rows and beams')
    rows, beams = (int(v) for v in raw_shape)
    declared_rows = int(data.get('n_ranges', data.get('num_range_bins', rows)))
    declared_beams = int(data.get('n_beams', data.get('num_beams', beams)))
    if declared_rows not in (0, rows) or declared_beams != beams:
        raise ValueError('metadata shape does not match raw image')
    spacing = float(data.get('range_resolution_m', data.get('range_resolution', 0)))
    maximum = float(data.get('range_m', data.get('max_range', 0)))
    minimum = float(data.get('min_range_m', data.get('min_range', 0)))
    angles = np.asarray(data.get('beam_angles_deg', []), dtype=np.float64)
    if angles.ndim != 1 or angles.size != beams or not np.all(np.isfinite(angles)):
        raise ValueError('one finite bearing per published raw column is required')
    differences = np.diff(angles)
    if not (np.all(differences > 0) or np.all(differences < 0)):
        raise ValueError('beam bearings must be strictly monotonic')
    fov = float(data.get('cartesian_fov_deg', data.get('fov_deg', np.ptp(angles))))
    if (not np.all(np.isfinite([spacing, maximum, minimum, fov]))
            or spacing <= 0 or maximum <= minimum or minimum < 0
            or not 0 < fov < 180 or np.max(np.abs(angles)) >= 90):
        raise ValueError('invalid sonar range, spacing or field of view')
    if (rows - 1) * spacing < minimum:
        raise ValueError('no acquired range samples within the display interval')
    output_width = int(data.get('cartesian_width', data.get('image_width', width)))
    output_height = int(data.get('cartesian_height', data.get('image_height', height)))
    if min(output_width, output_height) < 2:
        raise ValueError('Cartesian dimensions must be at least two pixels')
    beam_mask = np.asarray(data.get('valid_beam_mask', np.ones(beams, bool)), dtype=bool)
    if beam_mask.shape != (beams,) or not np.any(beam_mask):
        raise ValueError('valid_beam_mask must select at least one acquired beam')
    data.update(n_ranges=rows, n_beams=beams, range_resolution_m=spacing,
                range_m=maximum, min_range_m=minimum,
                beam_angles_deg=angles.tolist(), cartesian_fov_deg=fov,
                cartesian_width=output_width, cartesian_height=output_height,
                valid_beam_mask=beam_mask.tolist(),
                metric_geometry=bool(data.get('metric_geometry', True)))
    return data


def preview_geometry(raw_shape, fov_deg=130.0, width=512, height=256):
    """Uncalibrated, normalized-distance preview preserving screen left/right.

    Column zero is displayed on the left. These placeholder bearings and the
    unit range must never be exported as calibrated robot measurements.
    """
    if len(raw_shape) != 2 or min(raw_shape) < 2:
        raise ValueError('preview requires at least two range rows and beams')
    rows, beams = raw_shape
    return normalize_geometry({
        'range_resolution_m': 1.0 / (rows - 1), 'range_m': 1.0,
        'min_range_m': 0.0, 'beam_angles_deg': np.linspace(fov_deg / 2, -fov_deg / 2, beams).tolist(),
        'cartesian_fov_deg': fov_deg, 'metric_geometry': False,
        'range_units': 'normalized', 'geometry_source': 'uncalibrated_preview',
    }, raw_shape, width, height)


def native_valid_mask(geometry):
    rows = np.arange(geometry['n_ranges']) * geometry['range_resolution_m']
    valid_rows = ((rows >= geometry['min_range_m']) & (rows <= geometry['range_m']))
    beams = np.asarray(geometry.get('valid_beam_mask', np.ones(geometry['n_beams'], bool)), bool)
    return valid_rows[:, None] & beams[None, :]


def preprocess_raw(raw, geometry, config=None):
    """Subtract per-range common background, then optionally median-filter once."""
    image = np.asarray(raw)
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError('raw sonar image must be a mono8 array')
    if image.shape != (geometry['n_ranges'], geometry['n_beams']):
        raise ValueError('raw image and acquisition geometry have different shapes')
    options = dict(DEFAULT_CONFIG)
    options.update(config or {})
    if not options['enabled']:
        return image.copy()
    alpha = float(options['row_background_alpha'])
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('row_background_alpha must be between zero and one')
    method = options['denoise_method']
    if method not in ('none', 'median'):
        raise ValueError('raw denoise_method must be none or median')
    valid = native_valid_mask(geometry)
    valid_rows = np.any(valid, axis=1)
    valid_beams = np.asarray(geometry['valid_beam_mask'], bool)
    result = image.astype(np.float32)
    if options['row_background_enabled'] and np.any(valid_rows):
        # Partition bytes rather than a four-times-larger float scratch array;
        # uint8 medians are exact integers/half-integers, so this is equivalent.
        background = np.median(image[valid_rows][:, valid_beams], axis=1).astype(np.float32)
        result[valid_rows] -= alpha * background[:, None]
    result[~valid] = 0
    # OpenCV's float median keeps fractional row medians until the final cast.
    if method == 'median':
        result = cv2.medianBlur(result, 3)
    result[~valid] = 0
    return np.rint(np.clip(result, 0, 255)).astype(np.uint8)


class ScanConverter:
    """Cache a single inverse map; interpolate in the native range/beam grid."""

    def __init__(self):
        self._key = None
        self.map_x = self.map_y = self.valid_mask = None
        self.map_builds = 0

    @staticmethod
    def _geometry_key(geometry):
        return (geometry['n_ranges'], geometry['n_beams'],
                geometry['range_resolution_m'], geometry['range_m'], geometry['min_range_m'],
                geometry['cartesian_fov_deg'], geometry['cartesian_width'], geometry['cartesian_height'],
                tuple(geometry['beam_angles_deg']), tuple(geometry['valid_beam_mask']))

    def _build(self, geometry):
        g = geometry
        maximum, minimum = g['range_m'], g['min_range_m']
        half_fov = math.radians(g['cartesian_fov_deg']) / 2
        forward = np.linspace(maximum, minimum, g['cartesian_height'])[:, None]
        span = maximum * math.sin(half_fov)
        lateral = np.linspace(span, -span, g['cartesian_width'])[None, :]
        radius = np.hypot(forward, lateral)
        bearing = np.degrees(np.arctan2(lateral, forward))
        angles = np.asarray(g['beam_angles_deg'])
        columns = np.arange(g['n_beams'], dtype=float)
        if angles[0] > angles[-1]:
            angles, columns = angles[::-1], columns[::-1]
        source_x = np.interp(bearing, angles, columns).astype(np.float32)
        source_y = (radius / g['range_resolution_m']).astype(np.float32)
        valid = ((radius >= minimum) & (radius <= maximum)
                 & (np.abs(bearing) <= g['cartesian_fov_deg'] / 2)
                 & (bearing >= angles[0]) & (bearing <= angles[-1])
                 & (source_y <= g['n_ranges'] - 1))
        source_x[~valid] = -1
        source_y[~valid] = -1
        # Do not interpolate across a missing beam or a masked acquisition row.
        weights = cv2.remap(native_valid_mask(g).astype(np.float32), source_x, source_y,
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        valid &= weights >= 1.0 - 1e-6
        self.map_x, self.map_y, self.valid_mask = source_x, source_y, valid
        self._key = self._geometry_key(g)
        self.map_builds += 1

    def convert(self, raw, geometry):
        image = np.asarray(raw)
        if image.dtype != np.uint8 or image.shape != (geometry['n_ranges'], geometry['n_beams']):
            raise ValueError('scan conversion requires mono8 with the declared acquisition shape')
        if self._key != self._geometry_key(geometry):
            self._build(geometry)
        fan = cv2.remap(image, self.map_x, self.map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        fan[~self.valid_mask] = 0
        return fan


def process_raw(raw, geometry, config=None, converter=None):
    """Return (processed rectangular image, processed fan image)."""
    processed = preprocess_raw(raw, geometry, config)
    return processed, (converter or ScanConverter()).convert(processed, geometry)
