"""Initial DR alignment must compare the same physical instant."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import rospy
from geometry_msgs.msg import PoseWithCovarianceStamped
from sensor_msgs.msg import Imu
from tf.transformations import quaternion_from_euler


@pytest.fixture
def bridge(monkeypatch):
    path = Path(__file__).parents[1]/'scripts'/'dvl_to_mavros_node.py'
    spec = importlib.util.spec_from_file_location('dvl_bridge_under_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Publisher:
        def __init__(self, *args, **kwargs):
            self.messages = []

        def publish(self, message):
            self.messages.append(message)

        def get_num_connections(self):
            return 1

    monkeypatch.setattr(rospy, 'get_param',
                        lambda name, default=None: False if name == '~gps_anchor' else default)
    monkeypatch.setattr(rospy, 'Publisher', Publisher)
    monkeypatch.setattr(rospy, 'Subscriber', lambda *args, **kwargs: None)
    monkeypatch.setattr(rospy, 'Timer', lambda *args: None)
    monkeypatch.setattr(rospy.Time, 'now', lambda: rospy.Time.from_sec(100.))
    node = module.DvlToMavros()
    node.flags.update(mavros=True, connected=True, resetting=False, dr_valid=True, velocity_valid=True)
    return node


def attitude(stamp, yaw):
    message = Imu()
    message.header.stamp = rospy.Time.from_sec(stamp)
    (message.orientation.x, message.orientation.y,
     message.orientation.z, message.orientation.w) = quaternion_from_euler(0., 0., yaw)
    return message


def pose(stamp, yaw):
    message = PoseWithCovarianceStamped()
    message.header.stamp = rospy.Time.from_sec(stamp)
    message.pose.pose.position.x = 2.
    q = attitude(stamp, yaw).orientation
    message.pose.pose.orientation = q
    message.pose.covariance = (np.eye(6)*.01).ravel().tolist()
    return message


def test_delayed_pose_does_not_lock_in_a_spurious_world_rotation(bridge):
    bridge.observe_attitude(attitude(99.75, .4))
    bridge.observe_attitude(attitude(100., .65))
    bridge.observe_pose(pose(99.8, .45))  # Same axes; vehicle turns at 1 rad/s.
    np.testing.assert_allclose(bridge.dr_to_enu, np.eye(3), atol=1e-8)
    assert bridge.pose_sent == 1


def test_pose_arriving_before_its_imu_waits_for_the_matching_attitude(bridge):
    bridge.observe_attitude(attitude(99.75, .4))
    bridge.observe_pose(pose(99.8, .45))
    assert bridge.pose_sent == 0
    bridge.observe_attitude(attitude(99.85, .5))
    assert bridge.pose_sent == 1
    np.testing.assert_allclose(bridge.dr_to_enu, np.eye(3), atol=1e-8)


def test_alignment_interpolates_across_yaw_wrap_and_ignores_duplicate_imu(bridge):
    bridge.observe_attitude(attitude(99.8, np.pi-.1))
    bridge.observe_attitude(attitude(100., -np.pi+.1))
    bridge.observe_attitude(attitude(100., 0.))
    bridge.observe_pose(pose(99.9, np.pi))
    np.testing.assert_allclose(bridge.dr_to_enu, np.eye(3), atol=1e-8)


def test_reset_discards_pending_pre_reset_alignment(bridge):
    bridge.observe_attitude(attitude(99.75, .4))
    bridge.observe_pose(pose(99.8, .45))
    bridge.flag('resetting', True)
    bridge.flag('resetting', False)
    bridge.observe_attitude(attitude(100., .65))
    assert bridge.pose_sent == 0
    assert bridge.dr_to_enu is None
