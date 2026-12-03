"""Native sonar inverse sensor model and a metric rolling grid."""
import math
from dataclasses import dataclass

import cv2
import numpy as np
from fls_detector.sonar_preprocessing import normalize_geometry, preprocess_raw


def raw_geometry(raw, metadata, bearing_sign):
    """Align device acquisition axes to pixels then express bearings in FLU."""
    if metadata.get('backend') == 'device' and 'cartesian_fov_deg' in metadata:
        metadata = dict(metadata, cartesian_fov_deg=abs(float(metadata['cartesian_fov_deg'])))
    geometry = normalize_geometry(metadata, raw.shape)
    if not geometry['metric_geometry']:
        raise ValueError('mapping requires metric sonar geometry')
    angles = np.asarray(geometry['beam_angles_deg']) * bearing_sign
    if metadata.get('backend') == 'device':
        # The driver flips pixels after copying the SDK angle and range axes.
        if metadata.get('flip_horizontal', False):
            angles = angles[::-1]
            geometry['valid_beam_mask'] = geometry['valid_beam_mask'][::-1]
        if metadata.get('flip_vertical', False):
            raw = raw[::-1]
    geometry['beam_angles_deg'] = angles.tolist()
    return raw, geometry


@dataclass
class BeamEvidence:
    """Per-beam ranges in metres. NaN denotes no hit and zero denotes no free ray."""
    hit_ranges: np.ndarray
    return_free_ends: np.ndarray
    no_return_ends: np.ndarray
    observed_range: float


class EchoDetector:
    """Find the first prominent return or a valid no-return ray per beam."""
    def __init__(self, preprocessing, options):
        self.preprocessing = preprocessing
        self.min_intensity = float(options['min_intensity'])
        self.min_prominence = float(options['min_prominence'])
        self.background_window = float(options['background_window_m'])
        self.free_guard = float(options['free_guard_m'])
        self.free_enabled = bool(options['free_enabled'])
        if not all(np.isfinite(v) and v > 0 for v in (
                self.min_intensity, self.min_prominence, self.background_window, self.free_guard)):
            raise ValueError('invalid echo detection parameters')

    def detect(self, raw, geometry, spread):
        image = preprocess_raw(raw, geometry, self.preprocessing)
        spacing = geometry['range_resolution_m']
        ranges = np.arange(image.shape[0]) * spacing
        observed_range = min(geometry['range_m'], ranges[-1])
        near = np.searchsorted(ranges, geometry['min_range_m'])
        far = np.searchsorted(ranges, observed_range + 1e-9, side='right')
        beam_count = image.shape[1]
        evidence = BeamEvidence(np.full(beam_count, np.nan), np.zeros(beam_count),
                                np.zeros(beam_count), observed_range)
        if far <= near:
            return evidence
        image = image[near:far]
        window = min(len(image), max(3, int(self.background_window / spacing))) | 1
        # Estimate a slowly varying background along each beam. A return shared
        # by many adjacent beams remains visible, unlike full row subtraction.
        background = cv2.morphologyEx(image, cv2.MORPH_OPEN, np.ones((window, 1), np.uint8))
        candidates = (image >= self.min_intensity) & (cv2.subtract(image, background) >= self.min_prominence)
        valid = np.asarray(geometry['valid_beam_mask'], dtype=bool)
        candidates[:, ~valid] = False
        has_return = np.any(candidates, axis=0)
        beams = np.flatnonzero(has_return)
        first = np.argmax(candidates[:, beams], axis=0)
        # Move from the detection threshold crossing to the nearby echo peak.
        peak_rows = np.minimum(first + np.arange(max(1, min(12, round(0.14 / spacing))))[:, None], len(image) - 1)
        peak = peak_rows[np.argmax(image[peak_rows, beams], axis=0), np.arange(len(beams))]
        evidence.hit_ranges[beams] = ranges[peak + near]
        if not self.free_enabled:
            return evidence

        first_range = ranges[first + near]
        by_beam = np.full(beam_count + 2, np.inf)
        by_beam[beams + 1] = first_range
        neighbour_ranges = np.minimum(by_beam[:-2], by_beam[2:])
        neighbours = neighbour_ranges[beams]
        # An isolated echo can add a hit but cannot clear its preceding ray.
        # An earlier return in either neighbour shortens the free segment.
        supported = np.isfinite(neighbours) & (np.abs(neighbours - first_range) <= 0.35)
        evidence.return_free_ends[beams[supported]] = (
            np.minimum(first_range[supported], neighbours[supported]) * spread - self.free_guard)
        # Adjacent beams may straddle the same reflector. A missing return in
        # one of those beams does not provide a line of sight behind it.
        open_beams = valid & ~has_return & ~np.isfinite(neighbour_ranges)
        evidence.no_return_ends[open_beams] = observed_range
        return evidence


class RollingGrid:
    MAX_CELLS = 1024
    RECENTER_CELLS = 5
    LAYERS = (('odds', np.float32, 0), ('last_hit', np.float64, -np.inf),
              ('last_free', np.float64, -np.inf), ('no_return_streak', np.uint8, 0))

    def __init__(self, resolution, size, options):
        if not (np.isfinite(resolution) and np.isfinite(size) and 0 < resolution <= size):
            raise ValueError('invalid map size or resolution')
        self.resolution = resolution
        self.cells = round(size / resolution)
        if not 2 <= self.cells <= self.MAX_CELLS:
            raise ValueError('map must have between 2 and 1024 cells per side')
        self.hit = float(options['hit_log_odds'])
        self.miss = float(options['miss_log_odds'])
        self.occupied = float(options['occupied_threshold'])
        self.free = float(options['free_threshold'])
        self.hit_timeout = float(options['occupied_timeout'])
        self.free_timeout = float(options['free_timeout'])
        self.confirm_no_return = options.get('no_return_confirm_frames', 6)
        if not (0 < self.hit <= 3.0 and -3.0 <= self.miss < 0 and
                0 < self.occupied <= 3.0 and -3.0 <= self.free < 0 and
                0 < self.free_timeout <= self.hit_timeout < math.inf):
            raise ValueError('invalid occupancy fusion parameters')
        if type(self.confirm_no_return) is not int or not 2 <= self.confirm_no_return <= 255:
            raise ValueError('no_return_confirm_frames must be an integer from 2 to 255')
        shape = (self.cells, self.cells)
        for name, dtype, fill in self.LAYERS:
            setattr(self, name, np.full(shape, fill, dtype=dtype))
        self.origin = None

    def clear(self):
        for name, _, fill in self.LAYERS:
            getattr(self, name).fill(fill)

    @property
    def origin_xy(self):
        return np.zeros(2) if self.origin is None else self.origin * self.resolution

    def ensure_range(self, radius):
        # Leave room for intervening vehicle motion before the next recenter.
        half = math.ceil(radius / self.resolution) + self.RECENTER_CELLS + 1
        cells = min(2 * half, self.MAX_CELLS)
        if cells <= self.cells:
            return
        before = cells // 2 - self.cells // 2
        after = cells - self.cells - before
        for name, _, fill in self.LAYERS:
            expanded = np.pad(getattr(self, name), (before, after), constant_values=fill)
            setattr(self, name, expanded)
        if self.origin is not None:
            self.origin -= before
        self.cells = cells

    def recenter(self, xy):
        center = np.floor(np.asarray(xy) / self.resolution).astype(np.int64)
        origin = center - self.cells // 2
        if self.origin is None:
            self.origin = origin
            return
        dx, dy = origin - self.origin
        if max(abs(dx), abs(dy)) < self.RECENTER_CELLS:
            return
        self.origin = origin
        if abs(dx) >= self.cells or abs(dy) >= self.cells:
            self.clear()
            return
        for name, _, fill in self.LAYERS:
            shifted = np.roll(getattr(self, name), (-dy, -dx), axis=(0, 1))
            if dx > 0:
                shifted[:, -dx:] = fill
            elif dx < 0:
                shifted[:, :-dx] = fill
            if dy > 0:
                shifted[-dy:, :] = fill
            elif dy < 0:
                shifted[:-dy, :] = fill
            setattr(self, name, shifted)

    def expire(self, stamp):
        # Expire based on the timestamp for the current kind of evidence. Misses
        # cannot keep an old positive cell alive, and vice versa.
        expired = ((self.odds > 0) & (stamp - self.last_hit >= self.hit_timeout)
                   | (self.odds < 0) & (stamp - self.last_free >= self.free_timeout))
        self.odds[expired] = 0
        self.last_hit[expired] = -np.inf
        self.last_free[expired] = -np.inf

    def _indices(self, xy):
        ix, iy = np.floor(xy / self.resolution).astype(np.int64) - self.origin[:, None]
        inside = (ix >= 0) & (ix < self.cells) & (iy >= 0) & (iy < self.cells)
        return iy[inside] * self.cells + ix[inside]

    def _ray_cells(self, origin, directions, ends, min_range):
        visible = ends > min_range
        samples = np.arange(min_range, min(ends.max(), self.cells * self.resolution * 2),
                            self.resolution / 2)
        rays, steps = np.nonzero(samples[None, :] < ends[visible, None])
        indices = self._indices(origin + directions[:, visible][:, rays] * samples[steps])
        return np.bincount(indices, minlength=self.cells ** 2) > 0

    def integrate(self, stamp, body_xy, sonar_pose, bearings, evidence, min_range):
        origin = sonar_pose[:2, 3, None]
        offset = np.max(np.abs(origin[:, 0] - body_xy))
        self.ensure_range(evidence.observed_range + offset)
        self.recenter(body_xy)
        self.expire(stamp)
        directions = sonar_pose[:2, :2] @ np.stack((np.cos(bearings), np.sin(bearings)))
        hits = np.isfinite(evidence.hit_ranges)
        hit_indices = self._indices(origin + directions[:, hits] * evidence.hit_ranges[hits])
        occupied = np.bincount(hit_indices, minlength=self.cells ** 2) > 0
        free = self._ray_cells(origin, directions, evidence.return_free_ends, min_range) & ~occupied
        no_return = self._ray_cells(origin, directions, evidence.no_return_ends, min_range) & ~occupied & ~free

        streak = self.no_return_streak.ravel()
        streak[~no_return] = 0
        below_threshold = no_return & (streak < self.confirm_no_return)
        streak[below_threshold] += 1
        inferred_free = no_return & (streak >= self.confirm_no_return)

        odds = self.odds.ravel()
        odds[occupied] = np.minimum(odds[occupied] + self.hit, 3.0)
        odds[free] = np.maximum(odds[free] + self.miss, -3.0)
        # Confirmed no-returns supply enough evidence to mark an unknown cell
        # free, but only gradually clear accumulated positive echo evidence.
        previous = odds[inferred_free]
        odds[inferred_free] = np.where(previous > 0, previous + self.miss, np.minimum(previous, self.free))
        self.last_hit.ravel()[occupied] = stamp
        self.last_free.ravel()[free | inferred_free] = stamp

    def values(self):
        data = np.full(self.odds.shape, -1, dtype=np.int8)
        data[self.odds <= self.free] = 0
        data[self.odds >= self.occupied] = 100
        return data
