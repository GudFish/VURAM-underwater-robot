"""Bounded image/geometry matching without ROS or simulated-clock dependencies."""
import copy
import math
import time


def image_stamp_ns(image):
    stamp = image.header.stamp
    if hasattr(stamp, 'to_nsec'):
        return int(stamp.to_nsec())
    return int(stamp.secs) * 1000000000 + int(stamp.nsecs)


def metadata_stamp_ns(metadata):
    """Return exact integer stamps when present; never demote them to floats."""
    if 'stamp_secs' in metadata or 'stamp_nsecs' in metadata:
        secs, nsecs = int(metadata['stamp_secs']), int(metadata['stamp_nsecs'])
        if secs < 0 or not 0 <= nsecs < 1000000000:
            raise ValueError('invalid integer sonar timestamp')
        return secs * 1000000000 + nsecs
    return None


def frame_matches_metadata(image, metadata, float_tolerance=0.02):
    """Public per-ping predicate for offline indexes and live bounded queues."""
    if metadata.get('frame_id') and metadata['frame_id'] != image.header.frame_id:
        return False
    exact = metadata_stamp_ns(metadata)
    stamp = image_stamp_ns(image)
    if (exact is not None and metadata.get('backend') == 'device'
            and metadata.get('sequence_convention') == 'device_ping_id'):
        # roscpp/image_transport replaces Header.seq with its publication count;
        # the SDK ping ID is a different counter. Exact acquisition-header time
        # identifies this raw frame without changing the original ROS stream.
        return exact == stamp
    if int(metadata['ping_id']) != int(image.header.seq):
        return False
    if exact is not None:
        return exact == stamp
    return abs(stamp / 1000000000.0-float(metadata['stamp_sec'])) <= float_tolerance


class SonarFrameSynchronizer:
    """Pair per-ping metadata by sequence AND time, or reuse static geometry.

    Public add methods return ``[(image, metadata), ...]``. The caller owns
    locking. ``now`` is an optional monotonic wall time for deterministic tests.
    Static geometry has no acquisition time and survives a clock rewind; all
    pending frame associations are discarded on a rewind or source change.
    """
    def __init__(self, max_frames=5, max_age=0.5, float_tolerance=0.02):
        if int(max_frames) < 1 or not math.isfinite(max_age) or max_age <= 0:
            raise ValueError('invalid sonar synchronization limits')
        self.max_frames = int(max_frames)
        self.max_age = float(max_age)
        self.float_tolerance = float(float_tolerance)
        self.images, self.metadata = [], []
        self.static_metadata = None
        self.source = None
        self.last_image_stamp = self.last_metadata_stamp = None
        self.last_frame_id = None
        self.dropped_images = self.dropped_metadata = self.resets = 0

    def clear(self, keep_static=False):
        self.images.clear()
        self.metadata.clear()
        if not keep_static:
            self.static_metadata = None
        self.last_image_stamp = self.last_metadata_stamp = None
        self.last_frame_id = None
        self.resets += 1

    def expire(self, now=None):
        now = time.monotonic() if now is None else now
        before_images, before_metadata = len(self.images), len(self.metadata)
        self.images = [entry for entry in self.images if now-entry[0] <= self.max_age]
        self.metadata = [entry for entry in self.metadata if now-entry[0] <= self.max_age]
        self.dropped_images += before_images-len(self.images)
        self.dropped_metadata += before_metadata-len(self.metadata)
        return before_images-len(self.images)

    def add_image(self, image, now=None):
        now = time.monotonic() if now is None else now
        self.expire(now)
        stamp = image_stamp_ns(image)
        frame_id = str(image.header.frame_id)
        if self.last_frame_id is not None and frame_id != self.last_frame_id:
            self.clear()
            self.source = None
        elif self.last_image_stamp is not None and stamp < self.last_image_stamp:
            self.clear(keep_static=True)
        self.last_frame_id, self.last_image_stamp = frame_id, stamp
        self.images.append((now, image))
        if len(self.images) > self.max_frames:
            self.images.pop(0)
            self.dropped_images += 1
        return self._match()

    def add_metadata(self, metadata, now=None):
        now = time.monotonic() if now is None else now
        self.expire(now)
        if not isinstance(metadata, dict):
            raise ValueError('sonar metadata must be an object')
        metadata = copy.deepcopy(metadata)
        scope = metadata.get('metadata_scope', 'per_ping' if 'ping_id' in metadata else 'static')
        if scope not in ('static', 'per_ping'):
            raise ValueError('invalid sonar metadata scope')
        source = tuple(metadata.get(key, '') for key in ('backend', 'device', 'source_id', 'frame_id'))
        if self.source is not None and source != self.source:
            self.clear()
        self.source = source
        if scope == 'static':
            self.static_metadata = metadata
        else:
            int(metadata['ping_id'])
            stamp = metadata_stamp_ns(metadata)
            if stamp is None:
                legacy_stamp = float(metadata['stamp_sec'])
                if not math.isfinite(legacy_stamp) or legacy_stamp < 0:
                    raise ValueError('invalid sonar timestamp')
                stamp = int(round(legacy_stamp * 1000000000))
            if self.last_metadata_stamp is not None and stamp < self.last_metadata_stamp:
                self.clear(keep_static=True)
            self.last_metadata_stamp = stamp
            self.static_metadata = None
            self.metadata.append((now, metadata))
            if len(self.metadata) > self.max_frames:
                self.metadata.pop(0)
                self.dropped_metadata += 1
        return self._match()

    def _matches(self, image, metadata):
        return frame_matches_metadata(image, metadata, self.float_tolerance)

    def _match(self):
        pairs, pending = [], []
        for received, image in self.images:
            if self.static_metadata is not None:
                pairs.append((image, copy.deepcopy(self.static_metadata)))
                continue
            index = next((i for i, (_, metadata) in enumerate(self.metadata)
                          if self._matches(image, metadata)), None)
            if index is None:
                pending.append((received, image))
            else:
                pairs.append((image, self.metadata.pop(index)[1]))
        self.images = pending
        return pairs
