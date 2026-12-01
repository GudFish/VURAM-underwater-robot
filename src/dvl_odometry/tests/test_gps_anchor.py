"""Quality gating, convergence, freeze and reset checks for the GPS anchor."""
import math

import numpy as np
import pytest

from dvl_odometry.gps_anchor import GpsAnchor

ORIGIN = (31.0, 121.0, 0.)


def fix(anchor, now, latitude=ORIGIN[0], longitude=ORIGIN[1],
        fix_type=4, satellites=15, eph=80, altitude=0.):
    return anchor.observe_fix(fix_type, satellites, eph, latitude, longitude,
                              altitude, now)


def test_local_ned_conversion():
    anchor = GpsAnchor()
    anchor.set_origin(*ORIGIN)
    north, east = anchor.local_ned(31.001, 121.001)
    assert north == pytest.approx(111.19, abs=0.5)   # 0.001 deg latitude
    assert east == pytest.approx(95.32, abs=0.5)     # scaled by cos(31 deg)


def test_quality_gate_rejects_bad_fix():
    anchor = GpsAnchor()
    assert not fix(anchor, 0., fix_type=2)     # 2D fix
    assert anchor.fix is None
    assert not fix(anchor, 0., eph=200)        # HDOP 2.0 > 1.5
    assert not fix(anchor, 0., satellites=6)   # too few satellites
    assert not fix(anchor, 0., eph=0)          # unknown HDOP
    assert anchor.fix is None


def test_settle_before_anchor():
    anchor = GpsAnchor(settle_s=3.)
    assert fix(anchor, 0.)
    assert not anchor.update(np.zeros(2), 1.)
    assert not anchor.anchored
    assert anchor.update(np.zeros(2), 3.)
    assert anchor.anchored


def test_small_offset_snaps_once():
    anchor = GpsAnchor(settle_s=.5, max_snap_m=2.)
    fix(anchor, 0.)
    fix(anchor, .6)
    anchor.update(np.array([1., .5]), .6)
    assert anchor.anchored
    assert np.allclose(anchor.offset_ned, (-1., -.5))


def test_large_offset_converges_without_jump():
    anchor = GpsAnchor(settle_s=.5, tau_s=10., max_snap_m=1.)
    fix(anchor, 0.)
    fix(anchor, .6)
    anchor.update(np.array([10., 0.]), .6)
    assert anchor.anchored
    assert np.allclose(anchor.offset_ned, 0.)        # no jump
    anchor.update(np.array([10., 0.]), 10.6)         # dt = tau
    assert anchor.offset_ned[0] == pytest.approx(-10.*(1.-math.exp(-1.)), rel=1e-6)


def test_bad_fix_freezes_offset():
    anchor = GpsAnchor(settle_s=.5)
    fix(anchor, 0.)
    fix(anchor, .6)
    anchor.update(np.array([1., 0.]), .6)
    before = anchor.offset_ned.copy()
    assert not fix(anchor, .7, fix_type=1)
    assert not anchor.update(np.array([5., 0.]), .8)
    assert np.allclose(anchor.offset_ned, before)
    assert anchor.state(.8) == 'frozen'


def test_recovers_after_fix_returns():
    anchor = GpsAnchor(settle_s=1.)
    fix(anchor, 0.)
    fix(anchor, 1.1)
    anchor.update(np.zeros(2), 1.1)
    fix(anchor, 2., fix_type=1)
    assert not anchor.update(np.zeros(2), 2.1)
    fix(anchor, 3.)
    assert not anchor.update(np.zeros(2), 3.5)       # settling again
    assert anchor.update(np.zeros(2), 4.)


def test_reset_carries_last_dr():
    anchor = GpsAnchor(settle_s=.5, max_snap_m=100.)
    fix(anchor, 0.)
    fix(anchor, .6)
    anchor.update(np.array([3., -2.]), .6)
    before = anchor.offset_ned.copy()
    anchor.on_dvl_reset(np.array([3., -2.]))
    assert np.allclose(anchor.offset_ned, before + np.array([3., -2.]))
    # After the DR reset the device reports zero, so the forwarded position
    # must still equal the GPS-local position.
    sent = np.zeros(2) + anchor.offset_ned
    assert np.allclose(sent, anchor.local_ned(*ORIGIN[:2]))


def test_gp_origin_overrides_frame():
    anchor = GpsAnchor()
    anchor.set_origin(31., 121.)
    assert anchor.local_ned(31.001, 121.)[0] == pytest.approx(111.19, abs=.5)
    anchor.set_origin(31.001, 121.)
    assert anchor.local_ned(31.001, 121.)[0] == pytest.approx(0., abs=1e-9)
