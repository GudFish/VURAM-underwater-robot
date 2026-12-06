"""Frame conversion and wire checks for the VISION_POSITION_ESTIMATE bridge."""
import math

import numpy as np
import pytest
from pymavlink.dialects.v20 import ardupilotmega as mav

from dvl_odometry.pose_bridge import (C_ENU_TO_NED, R_FLU_TO_FRD,
                                      PoseEncoder, enu_flu_to_ned_frd)

COV = np.diag([.04, .09, .25, .01, .01, .01])


def enu_flu_from_ned_frd(yaw, pitch, roll):
    """ENU/FLU quaternion for the given body-FRD-to-NED euler attitude."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    rotation = np.array([
        [cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
        [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
        [-sp, cp*sr, cp*cr]])
    m = np.eye(4)
    m[:3, :3] = C_ENU_TO_NED.T @ rotation @ R_FLU_TO_FRD.T
    # matrix -> xyzw quaternion (Shepperd)
    w = math.sqrt(max(0., 1.+m[0, 0]+m[1, 1]+m[2, 2]))/2.
    x = math.sqrt(max(0., 1.+m[0, 0]-m[1, 1]-m[2, 2]))/2.*np.sign(m[2, 1]-m[1, 2])
    y = math.sqrt(max(0., 1.-m[0, 0]+m[1, 1]-m[2, 2]))/2.*np.sign(m[0, 2]-m[2, 0])
    z = math.sqrt(max(0., 1.-m[0, 0]-m[1, 1]+m[2, 2]))/2.*np.sign(m[1, 0]-m[0, 1])
    return [x, y, z, w]


def decode(wire):
    return mav.MAVLink(None).parse_char(bytearray(wire))


def test_position_conversion_enu_to_ned():
    position, _ = enu_flu_to_ned_frd([1., 2., 3.], [0., 0., 0., 1.])
    assert np.allclose(position, [2., 1., -3.])


def test_heading_conversions():
    _, (r, p, y) = enu_flu_to_ned_frd([0., 0., 0.], enu_flu_from_ned_frd(0., 0., 0.))
    assert max(abs(r), abs(p), abs(y)) < 1e-9
    _, (_, _, y) = enu_flu_to_ned_frd([0., 0., 0.], enu_flu_from_ned_frd(math.pi/2, 0., 0.))
    assert y == pytest.approx(math.pi/2, abs=1e-9)


def test_random_attitude_round_trip():
    rng = np.random.default_rng(0)
    worst = 0.
    for _ in range(200):
        yaw, pitch, roll = (rng.uniform(-math.pi, math.pi),
                            rng.uniform(-1.4, 1.4), rng.uniform(-math.pi, math.pi))
        _, (r, p, y) = enu_flu_to_ned_frd(
            [0., 0., 0.], enu_flu_from_ned_frd(yaw, pitch, roll))
        worst = max(worst, abs((y-yaw+math.pi) % (2*math.pi)-math.pi),
                    abs(p-pitch), abs((r-roll+math.pi) % (2*math.pi)-math.pi))
    assert worst < 1e-6


def test_encoder_wire_and_covariance():
    encoder = PoseEncoder(timeout=.5, position_std_min=.1)
    wire = encoder.observe(int(5e9), int(5e9)+10**7, [1., 2., 0.],
                           [0., 0., 0., 1.], COV, reset_counter=2)
    assert wire is not None
    message = decode(wire)
    assert message.get_msgId() == 102
    assert (message.x, message.y, message.z) == pytest.approx((2., 1., 0.), abs=1e-6)
    assert message.yaw == pytest.approx(math.pi/2, abs=1e-6)   # facing east
    assert message.reset_counter == 2
    # ENU diagonal (east, north, up) is reordered into NED.
    assert message.covariance[0] == pytest.approx(.09)
    assert message.covariance[6] == pytest.approx(.04)
    assert message.covariance[11] == pytest.approx(.25)


def test_encoder_applies_ned_offset():
    encoder = PoseEncoder(timeout=.5, position_std_min=.1)
    wire = encoder.observe(int(5e9), int(5e9)+10**7, [1., 2., 0.],
                           [0., 0., 0., 1.], COV, position_offset_ned=(10., -3.))
    message = decode(wire)
    assert (message.x, message.y, message.z) == pytest.approx((12., -2., 0.), abs=1e-6)


def test_project_position_matches_the_forwarded_ned_position():
    encoder = PoseEncoder()
    dr_to_enu = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    projected = PoseEncoder.project_position([2., 1., -.4], dr_to_enu)
    wire = encoder.observe(int(5e9), int(5e9)+10**7, [2., 1., -.4],
                           [0., 0., 0., 1.], COV, dr_to_enu=dr_to_enu)
    message = decode(wire)
    assert projected == pytest.approx([message.x, message.y, message.z])


def test_encoder_aligns_dr_before_applying_gps_offset():
    encoder = PoseEncoder(position_std_min=.1)
    dr_to_enu = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])

    def gps_offset(position_ned):
        np.testing.assert_allclose(position_ned, [2., -1., .4])
        return [10., -3.]

    wire = encoder.observe(int(5e9), int(5e9)+10**7, [2., 1., -.4],
                           [0., 0., 0., 1.], COV, position_offset_ned=gps_offset,
                           dr_to_enu=dr_to_enu)
    message = decode(wire)
    assert (message.x, message.y, message.z) == pytest.approx((12., -4., .4))
    assert message.yaw == pytest.approx(0.)
    assert message.covariance[0] == pytest.approx(.04)
    assert message.covariance[6] == pytest.approx(.09)
    assert message.covariance[11] == pytest.approx(.25)


def test_rejected_pose_does_not_update_gps_offset():
    encoder = PoseEncoder()
    stamp = int(5e9)

    def unexpected_offset(_position_ned):
        pytest.fail('a rejected pose updated the GPS offset')

    assert not encoder.observe(stamp, stamp, [0.]*3, [0., 0., 0., 1.], -COV,
                               position_offset_ned=unexpected_offset)
    assert not encoder.observe(stamp, stamp, [0.]*3, [0., 0., 0., 1.], COV,
                               position_offset_ned=unexpected_offset)


def test_encoder_rejects_stale_duplicate_and_bad_input():
    assert PoseEncoder(timeout=.5).observe(int(1e9), int(3e9), [0.]*3,
                                           [0., 0., 0., 1.], COV) is None
    encoder = PoseEncoder(timeout=.5)
    assert encoder.observe(int(5e9), int(5e9)+10**7, [0.]*3, [0., 0., 0., 1.], COV)
    assert encoder.observe(int(5e9), int(5e9)+2*10**7, [0.]*3, [0., 0., 0., 1.], COV) is None
    assert PoseEncoder().observe(int(5e9), int(5e9)+10**7, [0.]*3,
                                 [0., 0., 0., 0.], COV) is None
    assert PoseEncoder().observe(int(5e9), int(5e9)+10**7, [0.]*3, [0., 0., 0., 1.],
                                 COV, position_offset_ned=(float('nan'), 0.)) is None
