"""Velocity-only adapter for the ArduSub 4.2 body-odometry observation path.

There is no position state here. VISION_POSITION_DELTA is a wire container:
the target firmware divides its translation by dt to recover body velocity.
"""
import math
import struct

import numpy as np
from pymavlink.dialects.v20 import ardupilotmega


class VelocityEncoder:
    def __init__(self, source_system=1, source_component=197, timeout=.5,
                 max_interval=1., velocity_std_min=.1, velocity_std_max=.9):
        if not all(isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 255
                   for v in (source_system, source_component)):
            raise ValueError('MAVLink source system/component must be integers in 1..255')
        if not all(math.isfinite(v) and v > 0 for v in
                   (timeout, max_interval, velocity_std_min, velocity_std_max)):
            raise ValueError('velocity bridge limits must be finite and positive')
        if velocity_std_max <= velocity_std_min:
            raise ValueError('velocity_std_max must exceed velocity_std_min')
        self.timeout_ns = round(timeout*1e9)
        self.max_interval_ns = round(max_interval*1e9)
        self.std_min, self.std_max = velocity_std_min, velocity_std_max
        self.mav = ardupilotmega.MAVLink(None, srcSystem=source_system, srcComponent=source_component)
        self.last_stamp_ns = self.highest_stamp_ns = self.last_now_ns = None
        self.last_reason = 'waiting for first healthy velocity'
        self.last_interval = self.last_std = self.last_confidence = None

    def clear(self, reason):
        self.last_stamp_ns = None
        self.last_reason = reason

    def observe(self, stamp_ns, now_ns, velocity_flu, covariance_flu):
        if self.last_now_ns is not None and now_ns < self.last_now_ns:
            self.highest_stamp_ns = None  # A new ROS clock epoch needs a new baseline.
            self.clear('ROS clock moved backwards')
        self.last_now_ns = now_ns
        if stamp_ns <= 0 or now_ns < stamp_ns or now_ns-stamp_ns > self.timeout_ns:
            self.clear('velocity timestamp zero, future or stale')
            return None
        if self.highest_stamp_ns is not None and stamp_ns <= self.highest_stamp_ns:
            self.last_reason = 'duplicate or out-of-order velocity'
            return None
        self.highest_stamp_ns = stamp_ns
        try:
            velocity = np.asarray(velocity_flu, dtype=float)
            cov = np.asarray(covariance_flu, dtype=float)
            if velocity.shape != (3,) or cov.shape != (3, 3):
                raise ValueError('invalid velocity/covariance shape')
            if not np.isfinite(velocity).all() or not np.isfinite(cov).all():
                raise ValueError('non-finite velocity/covariance')
            if not np.allclose(cov, cov.T, atol=1e-10, rtol=1e-6):
                raise ValueError('velocity covariance must be symmetric')
            eigenvalues = np.linalg.eigvalsh(.5*(cov+cov.T))
            if eigenvalues[0] < -1e-10:
                raise ValueError('velocity covariance must be positive semidefinite')
            std = math.sqrt(max(0., float(eigenvalues[-1])))
            self.last_std = std
            if std > self.std_max+1e-12:
                raise ValueError('velocity uncertainty exceeds configured firmware noise maximum')
            confidence = 100.*(self.std_max-max(self.std_min, std))/(self.std_max-self.std_min)
            self.last_confidence = min(100., max(0., confidence))
            previous = self.last_stamp_ns
            self.last_stamp_ns = stamp_ns
            if previous is None or stamp_ns-previous > self.max_interval_ns:
                self.last_reason = 'waiting for second healthy velocity after startup/gap'
                return None
            # Match the interval to the integer microseconds actually sent.
            dt_us = (stamp_ns-previous)//1000
            if dt_us < 1:
                self.last_stamp_ns = previous
                self.last_reason = 'velocity interval below one microsecond'
                return None
            dt = dt_us*1e-6
            self.last_interval = dt
            delta = velocity*np.array([1., -1., -1.])*dt
            if (not np.isfinite(delta).all() or
                    np.max(np.abs(delta)) > np.finfo(np.float32).max):
                raise ValueError('velocity delta outside MAVLink float range')
            message = self.mav.vision_position_delta_encode(
                stamp_ns//1000, dt_us, [0., 0., 0.], delta.tolist(), self.last_confidence)
            wire = message.pack(self.mav)
            self.mav.seq = (self.mav.seq+1) % 256
            self.last_reason = 'forwarding measured body velocity; FC fusion not confirmed'
            return wire
        except (ValueError, TypeError, OverflowError, struct.error, np.linalg.LinAlgError) as exc:
            self.clear(str(exc))
            return None


def mavlink_fields(wire):
    """Preserve the v2 header, sequence and CRC, independently of mavutil globals."""
    if len(wire) < 12 or wire[0] != 253 or len(wire) != wire[1]+12:
        raise ValueError('expected one complete unsigned MAVLink 2 frame')
    size = wire[1]
    payload = wire[10:10+size]
    padded = payload+b'\0'*(-size % 8)
    return dict(framing_status=1, magic=253, len=size, incompat_flags=wire[2],
                compat_flags=wire[3], seq=wire[4], sysid=wire[5], compid=wire[6],
                msgid=int.from_bytes(wire[7:10], 'little'),
                checksum=struct.unpack_from('<H', wire, 10+size)[0],
                payload64=list(struct.unpack('<%dQ' % (len(padded)//8), padded)), signature=[])
