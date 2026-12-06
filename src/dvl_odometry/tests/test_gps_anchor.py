"""Quality gating, convergence, freeze and reset checks for the GPS anchor."""
import math

import numpy as np
import pytest

from dvl_odometry.gps_anchor import GpsAnchor

ORIGIN = (31.0, 121.0, 0.)


def fix(anchor, now, latitude=ORIGIN[0], longitude=ORIGIN[1],
        fix_type=4, satellites=15, eph=80, altitude=0., age_s=0.):
    return anchor.observe_fix(fix_type, satellites, eph, latitude, longitude,
                              altitude, now, age_s=age_s)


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
    assert not fix(anchor, 0., satellites=255)  # unknown satellite count
    assert anchor.fix is None


def test_settle_before_anchor():
    anchor = GpsAnchor(settle_s=3.)
    assert fix(anchor, 0.)
    assert not anchor.update(np.zeros(2), 1.)
    assert not anchor.anchored
    assert fix(anchor, 1.5)
    assert fix(anchor, 2.9)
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
    for second in range(1, 11):
        assert fix(anchor, .6+second)
        assert anchor.update(np.array([10., 0.]), .6+second)
    assert anchor.offset_ned[0] == pytest.approx(-10.*(1.-math.exp(-1.)), rel=1e-6)


def test_snap_first_aligns_large_offset_without_settle_or_ramp():
    anchor = GpsAnchor(settle_s=10., max_snap_m=.1, snap_first=True,
                       freeze_after_first=True, align_samples=5,
                       align_window_s=5., align_max_mean_std_m=.2,
                       align_max_drift_m=.5)
    anchor.set_origin(*ORIGIN)
    # Multi-fix convergence: one GPS sample is not trusted.
    for index in range(4):
        now = index*.2
        assert fix(anchor, now)
        assert not anchor.update(np.array([10., 0., 3.]), now)
    assert not anchor.anchored
    assert anchor.alignment_sample_count == 4
    now = 4*.2
    assert fix(anchor, now)
    # The converged pose is snapped even though settle_s/max_snap_m would
    # normally delay or ramp a 10 m correction.
    assert anchor.update(np.array([10., 0., 3.]), now)
    assert anchor.anchored
    assert np.allclose(anchor.offset_ned, (-10., 0.))
    assert anchor.state(now) == 'aligned'
    assert anchor.alignment_quality['samples'] == 5


def test_snap_first_accepts_full_ned_pose_and_ignores_depth():
    anchor = GpsAnchor(snap_first=True, freeze_after_first=True,
                       align_samples=3, align_window_s=5.)
    anchor.set_origin(*ORIGIN)
    # PoseEncoder passes the full NED pose, not a pre-trimmed 2-vector.
    for index in range(3):
        now = index*.2
        assert fix(anchor, now)
        anchor.update(np.array([10., -5., 3.]), now)
    assert anchor.anchored
    assert np.allclose(anchor.offset_ned, (-10., 5.))


def test_snap_first_waits_for_a_fresh_fix():
    anchor = GpsAnchor(snap_first=True, fix_timeout_s=1., align_samples=2,
                       align_window_s=2.)
    assert not anchor.update(np.zeros(2), 0.)
    assert not anchor.anchored
    assert fix(anchor, 0.)
    anchor.set_origin(*ORIGIN)
    assert anchor.ready_to_align(.5)
    assert not anchor.update(np.zeros(3), .5)   # one sample only
    assert not anchor.anchored
    assert fix(anchor, .6)
    assert anchor.update(np.zeros(3), .6)
    assert anchor.anchored
    assert not anchor.ready_to_align(2.)


def test_freeze_after_first_keeps_the_initial_translation():
    anchor = GpsAnchor(settle_s=.5, snap_first=True, freeze_after_first=True,
                       align_samples=3, align_window_s=5.)
    anchor.set_origin(*ORIGIN)
    for index in range(3):
        now = index*.2
        assert fix(anchor, now)
        anchor.update(np.array([2., -1.]), now)
    before = anchor.offset_ned.copy()
    for now, dr in ((1., [50., -50.]), (5., [80., 20.]), (20., [-5., 7.])):
        assert fix(anchor, now)
        assert anchor.update(np.array(dr), now)
        np.testing.assert_array_equal(anchor.offset_ned, before)
    assert anchor.state(20.) == 'aligned'


def test_snap_first_needs_fix_and_origin_before_alignment():
    anchor = GpsAnchor(snap_first=True, align_samples=2, align_window_s=2.)
    assert not anchor.ready_to_align(0.)
    assert fix(anchor, 0.)
    assert anchor.ready_to_align(0.)
    assert not anchor.update(np.zeros(3), 0.)  # one sample only
    assert not anchor.anchored
    assert fix(anchor, .6)
    assert anchor.update(np.zeros(3), .6)
    assert anchor.anchored


def test_noisy_targets_do_not_converge_and_old_samples_age_out():
    anchor = GpsAnchor(snap_first=True, align_samples=4, align_window_s=1.,
                       align_max_mean_std_m=.05, align_max_drift_m=5.)
    anchor.set_origin(*ORIGIN)
    for index, dr in enumerate(([10., 0.], [10.5, 0.], [9.5, 0.], [10., 0.])):
        now = index*.2
        assert fix(anchor, now)
        assert not anchor.update(np.r_[dr, 0.], now)
    assert not anchor.anchored
    assert anchor.alignment_mean_std > .05
    # After the noisy window ages out, stable fixes converge.
    for index in range(4):
        now = 3. + index*.1
        assert fix(anchor, now)
        anchor.update(np.array([10., 0., 0.]), now)
    assert anchor.anchored
    assert np.allclose(anchor.offset_ned, (-10., 0.))


def test_moving_dr_during_alignment_blocks_convergence():
    anchor = GpsAnchor(snap_first=True, align_samples=4, align_window_s=100.,
                       align_max_mean_std_m=10., align_max_drift_m=.1)
    anchor.set_origin(*ORIGIN)
    for index, dr in enumerate(([10., 0.], [10.2, 0.], [10.4, 0.], [10.6, 0.])):
        now = index*.2
        assert fix(anchor, now)
        assert not anchor.update(np.r_[dr, 0.], now)
    assert not anchor.anchored
    assert anchor.alignment_drift > .1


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


@pytest.mark.parametrize('bad_fix_reported', [False, True])
def test_recovers_without_applying_elapsed_time_since_loss(bad_fix_reported):
    anchor = GpsAnchor(settle_s=1., fix_timeout_s=1.)
    fix(anchor, 0.)
    fix(anchor, .6)
    fix(anchor, 1.1)
    assert anchor.update(np.zeros(2), 1.1)
    if bad_fix_reported:
        fix(anchor, 1.2, fix_type=1)
    assert anchor.state(50.) == 'frozen'
    # GPS may recover before the next DVL sample or diagnostics tick.
    assert fix(anchor, 60.)
    assert fix(anchor, 60.6)
    assert not anchor.update([10., 0.], 60.6)
    assert not anchor.update([10., 0.], 61.)  # new filter baseline
    assert np.allclose(anchor.offset_ned, 0.)
    assert anchor.update([10., 0.], 61.2)
    assert anchor.offset_ned[0] == pytest.approx(-10.*(1.-math.exp(-.2/10.)))


def test_gps_silence_freezes_during_dvl_motion():
    anchor = GpsAnchor(settle_s=.5, fix_timeout_s=1.)
    fix(anchor, 0.)
    fix(anchor, .5)
    assert anchor.update([1., 0.], .5)
    before = anchor.offset_ned.copy()
    assert not anchor.update([5., 0.], 1.6)
    assert anchor.state(1.6) == 'frozen'
    np.testing.assert_array_equal(anchor.offset_ned, before)


def test_old_measurement_stamp_cannot_refresh_fix_age():
    anchor = GpsAnchor(settle_s=.5, fix_timeout_s=1.)
    fix(anchor, 0.)
    fix(anchor, .5)
    assert anchor.update([1., 0.], .5)
    assert fix(anchor, 1.4, age_s=.9)  # same fix from t=.5
    assert anchor.state(1.6) == 'frozen'
    assert not fix(anchor, 1.6, age_s=1.1)
    assert not anchor.update([5., 0.], 1.6)
    np.testing.assert_array_equal(anchor.offset_ned, [-1., 0.])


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
