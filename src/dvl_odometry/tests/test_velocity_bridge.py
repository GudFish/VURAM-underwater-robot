"""Wire-level, quality, timing and launch checks for velocity-only FC input."""
from pathlib import Path

import numpy as np
import pytest
from mavros.mavlink import convert_to_bytes
from mavros_msgs.msg import Mavlink
from pymavlink.dialects.v20 import ardupilotmega as mav

from dvl_odometry.velocity_bridge import VelocityEncoder, mavlink_fields


def ns(seconds):
    return round(seconds*1e9)


def observe(encoder, stamp, now=None, velocity=(.3, -.2, .1), cov=None):
    return encoder.observe(ns(stamp), ns(stamp if now is None else now), velocity,
                           np.eye(3)*.01 if cov is None else cov)


def decode(wire):
    envelope = Mavlink(**mavlink_fields(wire))
    reconstructed = bytes(convert_to_bytes(envelope))
    assert reconstructed == wire  # Sequence, payload length and CRC survive ROS transport.
    decoded = mav.MAVLink(None).parse_char(reconstructed)
    assert decoded.get_type() == 'VISION_POSITION_DELTA' and decoded.get_msgId() == 11011
    return decoded


def test_flu_frd_three_axes_no_pose_yaw_and_no_position_accumulation():
    encoder = VelocityEncoder(source_system=4, source_component=197)
    assert observe(encoder, 100.) is None
    for i in range(1, 5):
        wire = observe(encoder, 100.+.1*i)
        message = decode(wire)
        assert wire[0] == 253 and message.get_srcSystem() == 4
        assert message.get_srcComponent() == 197 and message.get_seq() == i-1
        assert message.time_delta_usec == 100000
        np.testing.assert_allclose(np.array(message.position_delta)*10., [.3, .2, -.1], rtol=1e-6)
        assert message.angle_delta == [0., 0., 0.]
        assert message.time_usec == 100000000+i*100000


@pytest.mark.parametrize('std,confidence', [(.01, 100.), (.1, 100.), (.5, 50.), (.9, 0.)])
def test_quality_matches_firmware_scalar_noise_model(std, confidence):
    encoder = VelocityEncoder()
    # A rotated covariance with nonzero off-diagonals must use the largest eigenvalue.
    q, _ = np.linalg.qr(np.array([[1., 2., 3.], [3., 1., 2.], [2., 3., 1.]]))
    cov = q @ np.diag([std**2, std**2/4., std**2/9.]) @ q.T
    assert observe(encoder, 1., cov=cov) is None
    message = decode(observe(encoder, 1.1, cov=cov))
    assert message.confidence == pytest.approx(confidence, abs=1e-5)
    firmware_std = .1+(.9-.1)*(1.-message.confidence*.01)
    assert firmware_std == pytest.approx(max(.1, std), abs=1e-6)


@pytest.mark.parametrize('cov', [np.eye(3), np.eye(3)*float('nan'), np.diag([-.1, .1, .1]),
                               np.array([[.1, .1, 0], [0, .1, 0], [0, 0, .1]])])
def test_bad_or_excessive_covariance_breaks_baseline(cov):
    encoder = VelocityEncoder()
    observe(encoder, 1.)
    assert observe(encoder, 1.1, cov=cov) is None
    assert encoder.last_stamp_ns is None
    assert observe(encoder, 1.2) is None
    assert observe(encoder, 1.3) is not None


def test_duplicates_reordering_stale_future_long_gap_and_clock_reset():
    encoder = VelocityEncoder()
    observe(encoder, 1.)
    assert observe(encoder, 1.) is None
    assert observe(encoder, .9, now=1.) is None
    assert decode(observe(encoder, 1.1)).time_delta_usec == 100000
    assert observe(encoder, 1.2, now=2.) is None
    assert encoder.last_stamp_ns is None
    assert observe(encoder, 2.1, now=2.) is None
    assert observe(encoder, 2.2) is None
    assert decode(observe(encoder, 2.3)).time_delta_usec == 100000
    assert observe(encoder, 4.) is None
    assert decode(observe(encoder, 4.1)).time_delta_usec == 100000
    assert observe(encoder, 1.) is None  # ROS time moved backwards.
    assert decode(observe(encoder, 1.1)).time_delta_usec == 100000


def test_clear_does_not_replay_previous_sample_and_two_hz_remains_two_hz():
    encoder = VelocityEncoder()
    observe(encoder, 1.)
    assert observe(encoder, 1.5) is not None
    encoder.clear('disconnect')
    assert observe(encoder, 1.5) is None
    assert observe(encoder, 2.) is None
    message = decode(observe(encoder, 2.5))
    assert message.time_delta_usec == 500000


def test_packet_sequence_wraps_and_float_overflow_is_rejected():
    encoder = VelocityEncoder()
    observe(encoder, 100.)
    for i in range(1, 260):
        assert decode(observe(encoder, 100.+i*.1)).get_seq() == (i-1) % 256
    assert observe(encoder, 126., velocity=[1e50, 0, 0]) is None


@pytest.mark.parametrize('settings', [dict(source_system=0), dict(source_component=256),
                                      dict(source_system=1.1), dict(timeout=0),
                                      dict(max_interval=float('inf')),
                                      dict(velocity_std_min=1., velocity_std_max=.1)])
def test_invalid_configuration_is_rejected(settings):
    with pytest.raises(ValueError):
        VelocityEncoder(**settings)


def test_launch_owns_only_driver_and_bridge_and_can_reuse_driver():
    import roslaunch
    import rospkg
    path = Path(rospkg.RosPack().get_path('dvl_odometry'))/'launch'/'dvl_to_mavros.launch'
    for args, expected in [([], ['dvl_velocity_node.py', 'dvl_to_mavros_node.py']),
                           (['start_driver:=false'], ['dvl_to_mavros_node.py'])]:
        config = roslaunch.config.ROSLaunchConfig()
        roslaunch.xmlloader.XmlLoader().load(str(path), config, argv=args, verbose=False)
        assert [node.type for node in config.nodes] == expected
        assert config.params['/dvl_to_mavros_node/mavlink_topic'].value == '/mavlink/to'
        assert not any(node.package == 'mavros' for node in config.nodes)
        if not args:
            # Position forwarding anchors the EKF at the DVL DR origin, so the
            # driver resets DR on start by default; pass reset_on_start:=false
            # to reuse an existing device origin.
            assert config.params['/dvl_velocity_node/reset_on_start'].value is True
            assert config.params['/dvl_velocity_node/velocity_rate'].value == 0.
