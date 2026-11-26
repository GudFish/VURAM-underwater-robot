"""Pressure conversion and a ROS-independent [height, vertical velocity] filter.

Height is positive UP. DR height is deliberately absent from this estimator:
it must not repeatedly pull a pressure-constrained dive back toward zero.
"""
import math
import struct

import numpy as np

from .core import UNKNOWN_VARIANCE


class PressureDepth:
    def __init__(self, density=1000., gravity=9.80665, surface_pressure=0.,
                 pressure_std=100., surface_variance=0.):
        if not all(math.isfinite(v) and v > 0 for v in (density, gravity, pressure_std)):
            raise ValueError('water density, gravity and pressure_std must be positive')
        if not math.isfinite(surface_pressure) or surface_pressure <= 0:
            raise ValueError('measured surface pressure must be positive; run calibrate_pressure.py at surface')
        if not math.isfinite(surface_variance) or surface_variance < 0:
            raise ValueError('surface pressure variance must be finite and non-negative')
        self.scale = density * gravity
        self.pressure_variance = pressure_std**2
        self.surface_pressure = surface_pressure
        self.surface_variance = surface_variance

    def observe(self, pressure, variance=0.):
        if not math.isfinite(pressure) or pressure <= 0:
            raise ValueError('absolute pressure must be finite and positive, in Pa')
        if not math.isfinite(variance) or variance < 0:
            raise ValueError('invalid pressure variance')
        variance = max(variance, self.pressure_variance)
        return (-(pressure-self.surface_pressure)/self.scale,
                (variance+self.surface_variance)/self.scale**2)


def scaled_pressure(message, message_id=137, sysid=1, compid=1):
    """Decode an already CRC-validated mavros_msgs/Mavlink pressure envelope.

    SCALED_PRESSURE{,2,3} have the same wire layout. MAVLink2 can truncate
    zero-valued trailing bytes; absolute pressure ends at byte 8. Units: hPa -> Pa.
    Returns (FC boot milliseconds, absolute pressure Pa), or None for other frames.
    """
    if message_id not in (29, 137, 143):
        raise ValueError('pressure message id must be 29, 137 or 143')
    if (message.msgid != message_id or message.framing_status != 1 or
            (sysid and message.sysid != sysid) or (compid and message.compid != compid)):
        return None
    length = int(message.len)
    if message.magic not in (253, 254) or not 8 <= length <= 16:
        raise ValueError('invalid scaled pressure payload length/protocol')
    if message.magic == 254 and length < 14:
        raise ValueError('truncated MAVLink1 scaled pressure payload')
    payload = struct.pack('<%dQ' % len(message.payload64), *message.payload64)
    if len(payload) < length:
        raise ValueError('incomplete scaled pressure payload')
    boot_ms, pressure_hpa = struct.unpack_from('<If', payload)
    pressure = float(pressure_hpa)*100.
    if not math.isfinite(pressure) or pressure <= 0:
        raise ValueError('scaled absolute pressure unavailable')
    return boot_ms, pressure


class VerticalFilter:
    """Constant-velocity KF, corrected by pressure height and DVL world vz.

    Prediction stops when both inputs expire. New DR anchors cannot change this
    state. Reusing one measurement at every output tick is explicitly avoided.
    """
    def __init__(self, depth_timeout=1., vel_timeout=1., process_noise=.1,
                 min_depth_std=.03, min_velocity_std=.3, zero_on_start=False):
        values = (depth_timeout, vel_timeout, process_noise, min_depth_std, min_velocity_std)
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError('vertical filter settings must be finite and positive')
        self.depth_timeout, self.vel_timeout = depth_timeout, vel_timeout
        self.process_noise = process_noise
        self.depth_variance = min_depth_std**2
        self.velocity_variance = min_velocity_std**2
        self.zero_on_start = zero_on_start
        self.clear()

    def clear(self):
        self.state = None
        self.cov = None
        self.time = None
        self.depth_stamp = self.velocity_stamp = None
        self.origin = None

    def depth_fresh(self, now):
        return self.depth_stamp is not None and 0 <= now-self.depth_stamp <= self.depth_timeout

    def velocity_fresh(self, now):
        return self.velocity_stamp is not None and 0 <= now-self.velocity_stamp <= self.vel_timeout

    def predict(self, now):
        if self.state is None or now <= self.time:
            return
        deadline = max(self.depth_stamp+self.depth_timeout,
                       self.velocity_stamp+self.vel_timeout if self.velocity_stamp is not None else -math.inf)
        end = max(self.time, min(now, deadline))
        dt = end-self.time
        transition = np.array([[1., dt], [0., 1.]])
        noise = self.process_noise*np.array([[dt**3/3., dt**2/2.], [dt**2/2., dt]])
        self.state = transition.dot(self.state)
        self.cov = transition.dot(self.cov).dot(transition.T)+noise
        # Holding a stale estimate is not a perfect stationary observation.
        self.cov += np.eye(2)*self.process_noise*(now-end)
        self.time = now

    def _correct(self, value, variance, index):
        h = np.eye(2)[index]
        gain = self.cov.dot(h)/(self.cov[index, index]+variance)
        self.state += gain*(value-self.state[index])
        residual = np.eye(2)-np.outer(gain, h)
        self.cov = residual.dot(self.cov).dot(residual.T)+np.outer(gain, gain)*variance
        self.cov = .5*(self.cov+self.cov.T)

    def update_depth(self, now, source_stamp, height, variance=0.):
        if not all(math.isfinite(value) for value in (now, source_stamp, height, variance)) or variance < 0:
            return False
        if not 0 <= now-source_stamp <= self.depth_timeout:
            return False
        if self.depth_stamp is not None and source_stamp <= self.depth_stamp:
            return False
        variance = max(variance, self.depth_variance)
        if self.origin is None:
            self.origin = height if self.zero_on_start else 0.
        height -= self.origin
        if self.state is None:
            self.state = np.array([height, 0.])
            self.cov = np.diag([variance, 1.])
            self.time = now
        else:
            self.predict(now)
            self._correct(height, variance, 0)
        self.depth_stamp = source_stamp
        return True

    def update_velocity(self, now, source_stamp, velocity, variance):
        if self.state is None or not all(math.isfinite(v) for v in (now, source_stamp, velocity, variance)):
            return False
        if variance < 0 or not 0 <= now-source_stamp <= self.vel_timeout:
            return False
        if self.velocity_stamp is not None and source_stamp <= self.velocity_stamp:
            return False
        self.predict(now)
        self._correct(velocity, max(variance, self.velocity_variance), 1)
        self.velocity_stamp = source_stamp
        return True

    def invalidate_velocity(self, now):
        self.predict(now)
        self.velocity_stamp = None

    def estimate(self, now):
        self.predict(now)
        if self.state is None:
            return None
        valid = self.depth_fresh(now) or self.velocity_fresh(now)
        return (float(self.state[0]), float(self.cov[0, 0]),
                float(self.state[1]) if valid else 0.,
                float(self.cov[1, 1]) if valid else UNKNOWN_VARIANCE)
