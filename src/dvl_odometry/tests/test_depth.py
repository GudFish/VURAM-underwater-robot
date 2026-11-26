import math
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from dvl_odometry.core import UNKNOWN_VARIANCE
from dvl_odometry.depth import PressureDepth, VerticalFilter, scaled_pressure


def frame(pressure=101325., message_id=137, magic=253):
    payload = struct.pack('<Iffh', 1234, pressure/100., 0., 2000)
    payload += b'\0' * (-len(payload) % 8)
    return SimpleNamespace(msgid=message_id, framing_status=1, magic=magic,
                           len=14, payload64=struct.unpack('<2Q', payload), sysid=1, compid=1)


def test_pressure_units_sign_and_two_meter_dive():
    conversion = PressureDepth(surface_pressure=101325.)
    height, variance = conversion.observe(101325.+2.*1000.*9.80665)
    assert height == pytest.approx(-2.)
    assert variance > 0.
    assert scaled_pressure(frame())[1] == pytest.approx(101325., abs=.02)


def test_seawater_density_uses_fixed_measured_surface_pressure():
    conversion = PressureDepth(density=1025., surface_pressure=100000.)
    assert conversion.observe(100000.+1025.*9.80665)[0] == pytest.approx(-1.)
    assert conversion.surface_pressure == 100000.


@pytest.mark.parametrize('surface', [0., -1., float('nan'), float('inf')])
def test_pressure_conversion_never_auto_calibrates(surface):
    with pytest.raises(ValueError, match='measured surface pressure'):
        PressureDepth(surface_pressure=surface)


@pytest.mark.parametrize('pressure,variance', [(float('nan'), 0), (0, 0), (-1, 0),
                                             (100000, -1), (100000, float('inf'))])
def test_invalid_pressure_does_not_corrupt_surface_calibration(pressure, variance):
    conversion = PressureDepth(surface_pressure=100000.)
    with pytest.raises(ValueError):
        conversion.observe(pressure, variance)
    assert conversion.surface_pressure == 100000.


@pytest.mark.parametrize('field,value', [('msgid', 29), ('sysid', 2), ('compid', 2), ('framing_status', 2)])
def test_raw_pressure_filters_sensor_source_and_bad_crc(field, value):
    message = frame()
    setattr(message, field, value)
    assert scaled_pressure(message) is None


@pytest.mark.parametrize('message_id', [29, 137, 143])
def test_explicit_pressure_sensor_instance_selection(message_id):
    assert scaled_pressure(frame(message_id=message_id), message_id)[1] > 100000


def test_mavlink2_trailing_zero_truncation_and_payload_integrity():
    message = frame()
    message.len = 8  # Valid when omitted trailing fields are all zero.
    assert scaled_pressure(message)[0] == 1234
    message.magic = 254
    with pytest.raises(ValueError):
        scaled_pressure(message)
    message = frame()
    message.payload64 = message.payload64[:1]
    with pytest.raises(ValueError):
        scaled_pressure(message)
    message = frame(float('nan'))
    with pytest.raises(ValueError):
        scaled_pressure(message)


def test_pressure_corrects_two_meter_dive_even_with_bad_zero_dvl_vz():
    vertical = VerticalFilter()
    vertical.update_depth(0., 0., 0.)
    for i in range(1, 201):
        now = i*.05
        vertical.update_velocity(now, now, 0., .0001)
        if i % 2 == 0:
            vertical.update_depth(now, now, -.2*now)
    z, variance, _, _ = vertical.estimate(10.)
    assert z == pytest.approx(-2., abs=.03)
    assert 0 < variance < .01


def test_missing_depth_predicts_from_dvl_without_a_dr_height_anchor():
    vertical = VerticalFilter()
    vertical.update_depth(0., 0., -1.)
    for i in range(1, 81):
        t = i*.05
        vertical.update_velocity(t, t, -.25, .01)
    assert vertical.estimate(4.)[0] == pytest.approx(-2., abs=.03)
    assert not vertical.depth_fresh(4.)


def test_both_inputs_stale_hold_position_and_mark_velocity_unknown():
    vertical = VerticalFilter()
    vertical.update_depth(0., 0., 0.)
    vertical.update_velocity(.1, .1, -.3, .01)
    before = vertical.estimate(2.)
    after = vertical.estimate(3.)
    assert before[0] == after[0]
    assert after[1] > before[1]
    assert after[2:] == (0., UNKNOWN_VARIANCE)


def test_stale_nan_or_duplicate_height_does_not_refresh_last_good_sample():
    vertical = VerticalFilter()
    assert vertical.update_depth(1., 1., -1.)
    for args in [(1.1, 1., -2.), (1.1, 1.2, -2.), (3., 1.2, -2.),
                 (1.1, 1.1, float('nan')), (1.1, 1.1, -2., -1.)]:
        assert not vertical.update_depth(*args)
        assert vertical.depth_stamp == 1.
    assert not vertical.depth_fresh(3.)


def test_relative_origin_reset_and_absolute_surface_origin_are_explicit():
    relative = VerticalFilter(zero_on_start=True)
    relative.update_depth(0., 0., -2.)
    assert relative.estimate(0.)[0] == 0.
    relative.clear()
    relative.update_depth(1., 1., -3.)
    assert relative.estimate(1.)[0] == 0.
    absolute = VerticalFilter(zero_on_start=False)
    absolute.update_depth(1., 1., -3.)
    assert absolute.estimate(1.)[0] == -3.


def test_prediction_covariance_does_not_depend_on_odom_output_frequency():
    slow, fast = VerticalFilter(), VerticalFilter()
    for estimator in (slow, fast):
        estimator.update_depth(0., 0., 0.)
        estimator.update_velocity(0., 0., -.1, .01)
    slow.predict(.8)
    for t in np.arange(.05, .81, .05):
        fast.predict(t)
    np.testing.assert_allclose(slow.state, fast.state)
    np.testing.assert_allclose(slow.cov, fast.cov)
