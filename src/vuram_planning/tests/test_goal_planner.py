"""RViz goals generate world-frame references and persistent endpoint holds."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from planning import goal_planner_node as module


@pytest.fixture
def planner(monkeypatch):
    clock = SimpleNamespace(now=10.)
    monkeypatch.setattr(module.rospy, 'init_node', Mock())
    monkeypatch.setattr(module.rospy, 'get_param', lambda key, default=None: default)
    monkeypatch.setattr(module.rospy, 'Subscriber', Mock())
    monkeypatch.setattr(module.rospy, 'Publisher', Mock(side_effect=lambda *a, **k: Mock()))
    monkeypatch.setattr(module.rospy, 'Timer', Mock())
    monkeypatch.setattr(module.rospy, 'loginfo', Mock())
    monkeypatch.setattr(module.rospy, 'logwarn', Mock())
    monkeypatch.setattr(module.rospy.Time, 'now', lambda: rospy.Time.from_sec(clock.now))
    node = module.GoalPlannerNode()
    odom = Odometry()
    odom.header.frame_id = 'map'
    odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z = 2., 3., -4.
    odom.pose.pose.orientation.z = odom.pose.pose.orientation.w = np.sqrt(.5)
    odom.twist.twist.linear.x = .2  # body forward at yaw=pi/2 => world +y
    node._odom_cb(odom)
    return node, clock


def goal(x, y, frame='map'):
    msg = PoseStamped()
    msg.header.frame_id = frame
    msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = x, y, 999.
    msg.pose.orientation.w = 1.
    return msg


def test_goal_reference_uses_current_depth_and_world_velocity_then_holds_endpoint(planner):
    node, clock = planner
    node._goal_cb(goal(7., 8.))
    trajectory = node._plan[0]
    node._tick(None)
    msg = node.ref_pub.publish.call_args.args[0]
    assert msg.header.frame_id == 'map'
    np.testing.assert_allclose([msg.pose.pose.position.x, msg.pose.pose.position.y,
                               msg.pose.pose.position.z], [2., 3., -4.])
    np.testing.assert_allclose([msg.twist.twist.linear.x, msg.twist.twist.linear.y], [0., .2], atol=1e-12)
    for extra in (0., 1., 30.):
        # ROS timestamps have nanosecond resolution; sample just after T.
        clock.now = 10.+trajectory.T+extra+1e-6
        node._tick(None)
        msg = node.ref_pub.publish.call_args.args[0]
        np.testing.assert_allclose([msg.pose.pose.position.x, msg.pose.pose.position.y,
                                   msg.pose.pose.position.z], [7., 8., -4.])
        assert msg.twist.twist.linear.x == msg.twist.twist.linear.y == msg.twist.twist.angular.z == 0.


def test_new_goal_replans_from_latest_measured_pose_instead_of_old_endpoint(planner):
    node, clock = planner
    node._goal_cb(goal(7., 8.))
    old = node._plan[0]
    clock.now += 1.
    node._odom_msg.pose.pose.position.x = 2.5
    node._goal_cb(goal(-3., 5.))
    assert node._plan[0] is not old
    np.testing.assert_array_equal(node._plan[0].eval(0.)[0], [2.5, 3., -4.])
    np.testing.assert_array_equal(node._plan[0].goal_pos, [-3., 5., -4.])


def test_hold_anchor_is_fixed_and_wrong_frame_goals_do_not_replace_it(planner):
    node, _ = planner
    node._odom_msg.pose.pose.position.x = 9.
    node._tick(None)
    assert node.ref_pub.publish.call_args.args[0].pose.pose.position.x == 2.
    node._goal_cb(goal(7., 8., 'odom'))
    assert node._plan is None
    module.rospy.logwarn.assert_called_once()


def test_disabling_visualization_does_not_disable_reference_generation(planner):
    node, clock = planner
    node.enable_viz = False
    node._goal_cb(goal(7., 8.))
    clock.now += 1.
    node._viz_tick(None)
    node._tick(None)
    node.viz_pub.publish.assert_not_called()
    node.ref_pub.publish.assert_called_once()


@pytest.mark.parametrize('twist_in_world', [True, False])
def test_plan_holds_depth_for_entire_route_when_vehicle_has_vertical_velocity(planner, twist_in_world):
    node, _ = planner
    node.twist_in_world = twist_in_world
    node._odom_msg.twist.twist.linear.z = -.3
    node._goal_cb(goal(5., 3.))
    trajectory = node._plan[0]
    for time in np.linspace(0., trajectory.T, 20):
        pos, _, vel, _ = trajectory.eval(time)
        assert pos[2] == pytest.approx(-4.)
        assert vel[2] == pytest.approx(0.)
