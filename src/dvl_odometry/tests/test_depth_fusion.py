"""Check ROS depth input and public odometry composition without hardware/master."""
from types import SimpleNamespace
from unittest.mock import Mock
import threading

import numpy as np
import pytest
import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import FluidPressure
from std_msgs.msg import Bool, Float64
from tf.transformations import quaternion_from_euler

from dvl_odometry.core import DvlPredictor, rotation
from dvl_odometry.depth_fusion import DepthFusion
from dvl_odometry.dvl_estimator import DvlEstimator


@pytest.fixture
def make_depth(monkeypatch):
    clock = SimpleNamespace(now=100.)
    monkeypatch.setattr(rospy.Time, 'now', staticmethod(lambda: rospy.Time.from_sec(clock.now)))
    monkeypatch.setattr(rospy.core, 'is_shutdown_requested', lambda: False)
    monkeypatch.setattr(rospy, 'Publisher', lambda *a, **k: Mock())
    monkeypatch.setattr(rospy, 'Subscriber', lambda *a, **k: Mock())
    monkeypatch.setattr(rospy, 'Service', lambda *a, **k: Mock())
    monkeypatch.setattr(rospy, 'logwarn', lambda *a, **k: None)
    monkeypatch.setattr(rospy, 'loginfo', lambda *a, **k: None)
    monkeypatch.setattr(rospy, 'logwarn_throttle', lambda *a, **k: None)
    def create(source='pressure', **params):
        params.setdefault('surface_pressure', 100000.)
        monkeypatch.setattr(rospy, 'get_param', lambda key, default=None: params.get(key.lstrip('~'), default))
        return DepthFusion(threading.RLock(), source, 1.), clock
    return create


def pressure(stamp, depth=2.):
    message = FluidPressure()
    message.header.stamp = rospy.Time.from_sec(stamp)
    message.fluid_pressure = 100000.+depth*1000.*9.80665
    return message


def test_pressure_height_survives_each_new_wrong_dr_anchor(make_depth):
    depth, clock = make_depth()
    depth.observe(pressure(clock.now))
    node = object.__new__(DvlEstimator)
    node.depth, node.angular, node.angular_valid_pub = depth, None, None
    node.output = SimpleNamespace(odom_frame='odom', robot_frame='base_link', publish=Mock())
    node.predictor = DvlPredictor()
    for _ in range(10):
        clock.now += .05
        depth.observe(pressure(clock.now))
        node.predictor.anchor(clock.now, [1., 2., -.2], [0., 0., 0., 1.], np.eye(6))
        node.publish(rospy.Time.from_sec(clock.now), predict=True)
    output = node.output.publish.call_args[0][0]
    assert output.pose.pose.position.z == pytest.approx(-2.)
    assert output.pose.pose.position.x == 1. and output.pose.pose.position.y == 2.
    assert 0 < output.pose.covariance[14] < .1


def test_body_twist_uses_fused_world_vertical_velocity_at_tilt(make_depth):
    depth, clock = make_depth()
    depth.observe(pressure(clock.now))
    depth.filter.state[1] = -.2
    message = Odometry()
    q = quaternion_from_euler(.3, -.5, .9)
    (message.pose.pose.orientation.x, message.pose.pose.orientation.y,
     message.pose.pose.orientation.z, message.pose.pose.orientation.w) = q
    rot = rotation(q)
    body = rot.T.dot([.4, -.1, .6])
    (message.twist.twist.linear.x, message.twist.twist.linear.y,
     message.twist.twist.linear.z) = body
    message.twist.covariance = np.eye(6).ravel().tolist()
    assert depth.apply(message, rospy.Time.from_sec(clock.now))
    v = message.twist.twist.linear
    np.testing.assert_allclose(rot.dot([v.x, v.y, v.z]), [.4, -.1, -.2], atol=1e-12)
    assert np.linalg.eigvalsh(np.array(message.twist.covariance).reshape(6, 6)).min() >= 0


def test_dvl_reset_keeps_water_surface_pressure_and_actual_depth(make_depth):
    depth, clock = make_depth()
    depth.observe(pressure(clock.now))
    depth.set_resetting(True)
    clock.now += .2
    depth.observe(pressure(clock.now, 3.))
    assert depth.filter.state is None
    assert depth.pressure.surface_pressure == 100000.
    depth.set_resetting(False)
    depth.observe(pressure(clock.now, 3.))
    assert depth.filter.estimate(clock.now)[0] == pytest.approx(-3.)


@pytest.mark.parametrize('source', ['relative_alt', 'local_pose', 'local_odom'])
def test_all_configurable_fc_height_sources_use_up_positive_meters(make_depth, source):
    depth, clock = make_depth(source)
    if source == 'relative_alt':
        message = Float64(-1.5)
    else:
        message = PoseStamped() if source == 'local_pose' else Odometry()
        message.header.stamp = rospy.Time.from_sec(clock.now)
        message.header.frame_id = 'map'
        if source == 'local_pose':
            message.pose.position.z = -1.5
        else:
            message.pose.pose.position.z = -1.5
    depth.observe(message)
    assert depth.filter.estimate(clock.now)[0] == pytest.approx(-1.5)


def test_bad_pressure_packet_keeps_recent_healthy_measurement(make_depth):
    depth, clock = make_depth()
    depth.observe(pressure(clock.now))
    stamp = depth.filter.depth_stamp
    clock.now += .01
    invalid = pressure(clock.now)
    invalid.fluid_pressure = float('nan')
    depth.observe(invalid)
    assert depth.filter.depth_stamp == stamp
    assert depth.filter.depth_fresh(clock.now)
    clock.now += 2.
    depth.observe(pressure(clock.now+1.))
    assert depth.filter.depth_stamp == stamp
    assert not depth.filter.depth_fresh(clock.now)


def test_saved_surface_is_loaded_for_underwater_start_and_restart(make_depth, tmp_path):
    from dvl_odometry.pressure_calibration import save_calibration
    path = tmp_path/'pressure.yaml'
    save_calibration(path, dict(units='Pa', surface_pressure=100000., surface_pressure_variance=25.))
    before = path.read_bytes()
    for _ in range(2):
        depth, clock = make_depth(surface_pressure=0., pressure_calibration_file=str(path))
        depth.observe(pressure(clock.now, 2.))
        assert depth.filter.estimate(clock.now)[0] == pytest.approx(-2.)
        assert depth.pressure.surface_variance == 25.
    assert path.read_bytes() == before


def test_missing_calibration_cannot_be_replaced_by_startup_pressure(make_depth, tmp_path):
    with pytest.raises(ValueError, match='calibrate_pressure.py'):
        make_depth(surface_pressure=0., pressure_calibration_file=str(tmp_path/'missing.yaml'))
