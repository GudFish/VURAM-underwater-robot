"""DVL DR pose (local world / body FLU) -> VISION_POSITION_ESTIMATE (NED/FRD).

The velocity bridge only feeds body-frame velocity deltas, which ArduPilot
uses as velocity observations. External-nav *position* (EK3_SRC1_POSXY=6)
needs a position-carrying message, so this encoder converts the driver's
dead-reckoning pose into the NED/FRD convention ArduPilot expects for
VISION_POSITION_ESTIMATE (positions in NED metres, roll/pitch/yaw of the
body-FRD-to-NED attitude in radians).

Frame conversion (VISO_ORIENT=0 on the FC, so no extra sensor rotation):

    T = C @ R_dr_to_enu,  C = ENU->NED permutation
    p_ned = T @ p_dr
    R_ned_frd = T @ R_dr_flu @ diag(1, -1, -1)

Note that A50 dead reckoning has no depth sensor, so the z component is only
as good as the integrated vertical velocity. Keep EK3_SRC1_POSZ on the
pressure/baro source (1) unless a real depth source is fused upstream.
"""
import math

import numpy as np
from pymavlink.dialects.v20 import ardupilotmega

# ENU (east, north, up) -> NED (north, east, down)
C_ENU_TO_NED = np.array([[0., 1., 0.],
                         [1., 0., 0.],
                         [0., 0., -1.]])
# Body FLU (forward, left, up) -> FRD (forward, right, down)
R_FLU_TO_FRD = np.diag([1., -1., -1.])

# Upper-triangular 6x6 covariance diagonal indices inside the 21-value wire array.
_POS_DIAG, _ATT_DIAG = (0, 6, 11), (15, 18, 20)


def quat_xyzw_to_matrix(quaternion_xyzw):
    """Rotation matrix of a (normalised) xyzw quaternion; body -> world."""
    x, y, z, w = np.asarray(quaternion_xyzw, dtype=float)
    norm = math.sqrt(x*x + y*y + z*z + w*w)
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError('invalid quaternion norm')
    x, y, z, w = x/norm, y/norm, z/norm, w/norm
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def matrix_to_euler_ned(matrix):
    """Aerospace ZYX roll/pitch/yaw (rad) of a body-FRD-to-NED rotation."""
    roll = math.atan2(matrix[2, 1], matrix[2, 2])
    pitch = math.asin(max(-1., min(1., -matrix[2, 0])))
    yaw = math.atan2(matrix[1, 0], matrix[0, 0])
    return roll, pitch, yaw


def enu_flu_to_ned_frd(position_enu, quaternion_xyzw):
    """Pose in ENU/FLU -> (position NED, roll, pitch, yaw of body FRD in NED)."""
    return _pose_to_ned_frd(position_enu, quaternion_xyzw, C_ENU_TO_NED)


def _pose_to_ned_frd(position, quaternion_xyzw, world_to_ned):
    position = np.asarray(position, dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError('position must be a finite 3-vector')
    position_ned = world_to_ned @ position
    rotation = world_to_ned @ quat_xyzw_to_matrix(quaternion_xyzw) @ R_FLU_TO_FRD
    return position_ned, matrix_to_euler_ned(rotation)


def _wire_covariance(covariance, position_std_min, world_to_ned):
    """6x6 pose covariance -> 21-value NED/FRD upper triangle.

    Position variances are rotated into NED; attitude variances are carried
    as their maximum because ArduPilot only reduces them to one scalar.
    """
    pose_cov = np.asarray(covariance, dtype=float)
    if pose_cov.shape != (6, 6) or not np.isfinite(pose_cov).all():
        raise ValueError('pose covariance must be a finite 6x6 matrix')
    if not np.allclose(pose_cov, pose_cov.T, atol=1e-10, rtol=1e-6):
        raise ValueError('pose covariance must be symmetric')
    position = world_to_ned @ pose_cov[:3, :3] @ world_to_ned.T
    position = .5*(position+position.T)
    if np.linalg.eigvalsh(position)[0] < -1e-10:
        raise ValueError('pose covariance must be positive semidefinite')
    floor = position_std_min**2
    wire = [0.]*21
    for index, diagonal in enumerate(_POS_DIAG):
        wire[diagonal] = max(float(position[index, index]), floor)
    attitude = max(float(np.max(np.diag(pose_cov[3:, 3:]))), floor)
    for diagonal in _ATT_DIAG:
        wire[diagonal] = attitude
    return wire


class PoseEncoder:
    """DVL DR pose -> VISION_POSITION_ESTIMATE wire frame (MAVLink 2)."""

    @staticmethod
    def project_position(position_enu, dr_to_enu=None):
        """Translate an ENU position into NED without encoding a message.

        Used by the startup alignment to feed the same NED position that
        :meth:`observe` will later forward, before a pose is published.
        """
        world_to_ned = C_ENU_TO_NED
        if dr_to_enu is not None:
            world_to_ned = C_ENU_TO_NED @ np.asarray(dr_to_enu, dtype=float)
        return world_to_ned @ np.asarray(position_enu, dtype=float)

    def __init__(self, source_system=1, source_component=197, timeout=.5,
                 position_std_min=.2):
        if not all(isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 255
                   for v in (source_system, source_component)):
            raise ValueError('MAVLink source system/component must be integers in 1..255')
        if not all(math.isfinite(v) and v > 0 for v in (timeout, position_std_min)):
            raise ValueError('pose bridge limits must be finite and positive')
        self.timeout_ns = round(timeout*1e9)
        self.position_std_min = position_std_min
        self.mav = ardupilotmega.MAVLink(None, srcSystem=source_system,
                                         srcComponent=source_component)
        self.last_stamp_ns = self.highest_stamp_ns = self.last_now_ns = None
        self.last_reason = 'waiting for first healthy DVL pose'
        self.last_euler = self.last_position = None

    def clear(self, reason):
        self.last_stamp_ns = None
        self.last_reason = reason

    def observe(self, stamp_ns, now_ns, position_enu, quaternion_xyzw,
                covariance_enu_flu, reset_counter=0, position_offset_ned=None,
                *, dr_to_enu=None):
        """Encode a pose; a callable offset receives the validated position in NED."""
        if self.last_now_ns is not None and now_ns < self.last_now_ns:
            self.highest_stamp_ns = None  # A new ROS clock epoch needs a new baseline.
            self.clear('ROS clock moved backwards')
        self.last_now_ns = now_ns
        if stamp_ns <= 0 or now_ns < stamp_ns or now_ns-stamp_ns > self.timeout_ns:
            self.clear('pose timestamp zero, future or stale')
            return None
        if self.highest_stamp_ns is not None and stamp_ns <= self.highest_stamp_ns:
            self.last_reason = 'duplicate or out-of-order pose'
            return None
        self.highest_stamp_ns = stamp_ns
        try:
            world_to_ned = C_ENU_TO_NED
            if dr_to_enu is not None:
                dr_to_enu = np.asarray(dr_to_enu, dtype=float)
                if dr_to_enu.shape != (3, 3) or not np.isfinite(dr_to_enu).all():
                    raise ValueError('DR-to-ENU rotation must be a finite 3x3 matrix')
                world_to_ned = C_ENU_TO_NED @ dr_to_enu
            position_ned, (roll, pitch, yaw) = _pose_to_ned_frd(
                position_enu, quaternion_xyzw, world_to_ned)
            wire_cov = _wire_covariance(covariance_enu_flu, self.position_std_min, world_to_ned)
            if not isinstance(reset_counter, int) or not 0 <= reset_counter <= 255:
                raise ValueError('reset counter must be an integer in 0..255')
            if callable(position_offset_ned):
                position_offset_ned = position_offset_ned(position_ned)
            if position_offset_ned is not None:
                offset = np.asarray(position_offset_ned, dtype=float)
                if offset.shape != (2,) or not np.isfinite(offset).all():
                    raise ValueError('position offset must be a finite north/east 2-vector')
                position_ned = position_ned + np.array([offset[0], offset[1], 0.])
            message = self.mav.vision_position_estimate_encode(
                stamp_ns//1000, float(position_ned[0]), float(position_ned[1]),
                float(position_ned[2]), roll, pitch, yaw, wire_cov, reset_counter)
            wire = message.pack(self.mav)
            self.mav.seq = (self.mav.seq+1) % 256
        except (ValueError, TypeError, OverflowError) as exc:
            self.clear(str(exc))
            return None
        self.last_stamp_ns = stamp_ns
        self.last_position = position_ned
        self.last_euler = (roll, pitch, yaw)
        self.last_reason = 'forwarding DVL DR pose; FC fusion not confirmed'
        return wire
