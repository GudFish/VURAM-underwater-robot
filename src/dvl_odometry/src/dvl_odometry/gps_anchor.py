"""Host-side GPS anchor for the DVL external-nav position (EK3_SRC1_POSXY=6).

ArduPilot fuses only one position source per EKF source set, so a DVL-only
external-nav position slowly drifts away from the global frame and the EKF
cannot correct it with GPS. This helper keeps the forwarded pose expressed in
a GPS-referenced local frame instead of switching EKF sources:

  * the GPS fix is converted to local NED around the EKF origin (or the first
    healthy fix when the origin is unavailable);
  * while the fix stays healthy the offset (GPS-local NED minus DVL DR) is
    tracked with a slow low-pass, so the forwarded position converges to the
    global frame without injecting GPS noise;
  * with ``snap_first`` the first pose is aligned immediately even for a large
    offset, and ``freeze_after_first`` keeps that translation fixed so a
    tracking run does not chase a moving coordinate frame;
  * a bad or missing fix freezes the offset, so after a dive the position
    continues from the last GPS-corrected point with only DVL dead-reckoning
    error;
  * a DVL dead-reckoning reset is compensated by carrying the pre-reset DR
    position into the offset, keeping the reported position continuous.

Only the horizontal axes are anchored. Depth stays on the FC pressure sensor
(POSZ=1).
"""
import math
import time
from collections import deque

import numpy as np


class GpsAnchor:
    """Track a GPS-derived NED offset with quality gating and immediate freeze.

    ``snap_first`` replaces the settle/slow-ramp startup with a multi-fix
    alignment: several distinct quality-gated GPS fixes (one alignment sample
    per fix) are averaged until the mean is stable, and only then is the first
    DVL pose placed at the GPS-local position instead of the DR origin.
    ``freeze_after_first`` keeps that converged translation for the rest of the
    run so the control frame cannot move under the controller; a DVL reset
    still shifts the frozen offset for continuity.
    """

    def __init__(self, min_fix_type=3, min_satellites=10, max_hdop=1.5,
                 settle_s=3., tau_s=10., max_snap_m=2., earth_radius=6371000.,
                 fix_timeout_s=2., snap_first=False, freeze_after_first=False,
                 align_samples=15, align_window_s=5., align_max_mean_std_m=.2,
                 align_max_drift_m=.5):
        if isinstance(min_fix_type, bool) or not isinstance(min_fix_type, int) or not 1 <= min_fix_type <= 8:
            raise ValueError('min_fix_type must be an integer in 1..8')
        if isinstance(min_satellites, bool) or not isinstance(min_satellites, int) or not 0 <= min_satellites <= 64:
            raise ValueError('min_satellites must be an integer in 0..64')
        if not all(math.isfinite(v) and v > 0 for v in
                   (max_hdop, settle_s, tau_s, max_snap_m, earth_radius, fix_timeout_s)):
            raise ValueError('GPS anchor limits must be finite and positive')
        if not isinstance(snap_first, bool) or not isinstance(freeze_after_first, bool):
            raise ValueError('snap_first/freeze_after_first must be booleans')
        if isinstance(align_samples, bool) or not isinstance(align_samples, int) or align_samples < 1:
            raise ValueError('align_samples must be a positive integer')
        if not all(math.isfinite(v) and v > 0 for v in
                   (align_window_s, align_max_mean_std_m, align_max_drift_m)):
            raise ValueError('alignment limits must be finite and positive')
        self.min_fix_type = min_fix_type
        self.min_satellites = min_satellites
        self.max_eph = max_hdop*100.          # GPS_RAW_INT eph is HDOP scaled by 100
        self.settle_s = settle_s
        self.tau_s = tau_s
        self.max_snap_m = max_snap_m
        self.snap_first = snap_first
        self.freeze_after_first = freeze_after_first
        self.align_samples = align_samples
        self.align_window_s = align_window_s
        self.align_max_mean_std_m = align_max_mean_std_m
        self.align_max_drift_m = align_max_drift_m
        self.earth_radius = earth_radius
        self.fix_timeout_s = fix_timeout_s
        self.origin = None                    # (lat, lon, alt)
        self.fix = None                       # (lat, lon, alt) while healthy
        self.last_fix = None                  # monotonic time of the last healthy fix
        self.good_since = None
        self.fix_serial = 0                   # increments per accepted GPS fix
        self._align_samples = deque()         # (fix_serial, update_time, target, dr)
        self.alignment_sample_count = 0
        self.alignment_mean_std = None
        self.alignment_drift = None
        self.alignment_quality = None
        self.offset_ned = np.zeros(2)         # north, east (m)
        self.anchored = False
        self.frozen = False
        self.last_update = None
        self.updates = 0

    def set_origin(self, latitude, longitude, altitude=0.):
        """Set the local NED origin (EKF origin, or the first healthy fix)."""
        values = (latitude, longitude, altitude)
        if not (-90. <= latitude <= 90. and -180. <= longitude <= 180.
                and math.isfinite(altitude)):
            raise ValueError('invalid GPS anchor origin')
        self.origin = tuple(float(v) for v in values)

    def local_ned(self, latitude, longitude):
        """Small-area tangent-plane NED relative to the origin (2-vector)."""
        if self.origin is None:
            raise ValueError('GPS anchor origin is not set')
        lat0, lon0 = self.origin[0], self.origin[1]
        north = math.radians(latitude-lat0)*self.earth_radius
        east = (math.radians(longitude-lon0)*self.earth_radius *
                math.cos(math.radians(lat0)))
        return np.array([north, east])

    def invalidate_fix(self):
        """Freeze the offset and require a fresh settling interval."""
        self.fix = self.last_fix = self.good_since = self.last_update = None
        if not self.anchored:
            # A GPS gap can make the pre-gap alignment targets incomparable
            # with the new fix epoch; restart the multi-fix average.
            self._align_samples.clear()
            self.alignment_sample_count = 0
            self.alignment_mean_std = self.alignment_drift = None

    def _fix_is_fresh(self, now):
        return self.last_fix is not None and 0 <= now-self.last_fix <= self.fix_timeout_s

    def observe_fix(self, fix_type, satellites, eph, latitude, longitude,
                    altitude=0., now=None, *, age_s=0.):
        """Feed one raw GPS sample; any quality failure freezes immediately."""
        if now is None:
            now = time.monotonic()
        good = (fix_type >= self.min_fix_type and
                self.min_satellites <= satellites < 255 and
                0 < eph <= self.max_eph and
                -90. <= latitude <= 90. and -180. <= longitude <= 180. and
                math.isfinite(altitude) and abs(age_s) <= self.fix_timeout_s)
        if not good or not self._fix_is_fresh(now):
            self.invalidate_fix()
        if not good:
            return False
        if self.origin is None:
            self.set_origin(latitude, longitude, altitude)
        self.fix = (float(latitude), float(longitude), float(altitude))
        self.last_fix = now-max(0., age_s)
        self.fix_serial += 1
        if self.good_since is None:
            self.good_since = now
        return True

    def healthy(self, now):
        """True once the fix has been continuously healthy for settle_s."""
        return self._fix_is_fresh(now) and now-self.good_since >= self.settle_s

    def ready_to_align(self, now):
        """True when a quality-gated, fresh fix and an origin allow a snap."""
        try:
            now = float(now)
        except (TypeError, ValueError, OverflowError):
            return False
        return (self.fix is not None and self.origin is not None and
                self._fix_is_fresh(now))

    def _target(self, dr_ned, now):
        """GPS-local minus DR position in NED, or None without a fresh fix."""
        if not self.ready_to_align(now):
            return None
        dr = np.asarray(dr_ned, dtype=float)
        # Callers pass the full NED pose; only the horizontal axes are anchored.
        if dr.ndim != 1 or dr.size < 2 or not np.isfinite(dr).all():
            return None
        target = self.local_ned(self.fix[0], self.fix[1]) - dr[:2]
        return target if np.isfinite(target).all() else None

    def update(self, dr_ned, now):
        """Track the offset; False while the first snap waits for a fix."""
        if not self.anchored:
            if self.snap_first:
                # Average several distinct fixes before the first pose: one
                # GPS sample can bias the translation by the receiver noise
                # at the moment of arming.
                target = self._target(dr_ned, now)
                if target is None:
                    self.last_update = None
                    return False
                dr = np.asarray(dr_ned, dtype=float)[:2]
                if not self._align_samples or self._align_samples[-1][0] != self.fix_serial:
                    self._align_samples.append((self.fix_serial, float(now), target, dr))
                cutoff = float(now) - self.align_window_s
                while self._align_samples and self._align_samples[0][1] < cutoff:
                    self._align_samples.popleft()
                self.alignment_sample_count = len(self._align_samples)
                if len(self._align_samples) < self.align_samples:
                    self.last_update = None
                    return False
                targets = np.array([sample[2] for sample in self._align_samples])
                positions = np.array([sample[3] for sample in self._align_samples])
                mean = targets.mean(axis=0)
                # Standard error of the mean in each horizontal axis.
                mean_std = float(np.max(targets.std(axis=0) /
                                        math.sqrt(len(targets))))
                drift = float(np.max(np.linalg.norm(positions - positions[0],
                                                    axis=1)))
                self.alignment_mean_std = mean_std
                self.alignment_drift = drift
                if mean_std > self.align_max_mean_std_m or drift > self.align_max_drift_m:
                    self.last_update = None
                    return False
                self.offset_ned = mean
                self.anchored = True
                self.frozen = self.freeze_after_first
                self.alignment_quality = dict(
                    samples=len(targets), mean_std=mean_std, drift=drift,
                    raw_std=float(np.max(targets.std(axis=0))))
                self.last_update = float(now)
                self.updates += 1
                return True
            if not self.healthy(now):
                self.last_update = None
                return False
            target = self._target(dr_ned, now)
            if target is None:
                return False
            # A small startup offset snaps once. A large one converges slowly.
            self.offset_ned = target.copy() if np.linalg.norm(target) <= self.max_snap_m \
                else np.zeros(2)
            self.anchored = True
            self.frozen = self.freeze_after_first
            self.last_update = float(now)
            self.updates += 1
            return True
        if self.frozen:
            # The one-time translation is intentionally fixed for this run;
            # the DVL reset hook may still shift it to preserve continuity.
            self.last_update = float(now)
            self.updates += 1
            return True
        if not self.healthy(now):
            self.last_update = None
            return False
        target = self._target(dr_ned, now)
        if target is None:
            return False
        previous = self.last_update
        self.last_update = float(now)
        if previous is None or not 0 < now-previous <= self.fix_timeout_s:
            # Start with a new time base after a GPS or DR gap.
            return False
        alpha = 1.-math.exp(-(now-previous)/self.tau_s)
        self.offset_ned = self.offset_ned + alpha*(target-self.offset_ned)
        self.updates += 1
        return True

    def on_dvl_reset(self, last_dr_ned):
        """Keep the reported position continuous across a DR reset to zero."""
        if not self.anchored:
            # The DR frame changed, so pre-reset alignment targets are stale.
            self._align_samples.clear()
            self.alignment_sample_count = 0
            self.alignment_mean_std = self.alignment_drift = None
            return
        last = np.asarray(last_dr_ned, dtype=float)[:2]
        if np.isfinite(last).all():
            self.offset_ned = self.offset_ned + last
            self.last_update = None

    def state(self, now):
        if self.snap_first and not self.anchored:
            return 'aligning' if self._fix_is_fresh(now) else 'waiting for healthy GPS fix'
        if self.anchored and self.frozen:
            return 'aligned'
        if self.anchored and not self.healthy(now):
            return 'frozen'
        if not self._fix_is_fresh(now):
            return 'waiting for healthy GPS fix'
        if not self.healthy(now):
            return 'settling'
        return 'tracking GPS'
