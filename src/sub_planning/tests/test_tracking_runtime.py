"""Drive both planner loops without a ROS master or an actuator publisher."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32MultiArray

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from planners import mpc_belief_target_tracker, mpc_dynamic_target_tracker
from planners import tracking_input


@pytest.fixture(params=['belief', 'dynamic'])
def tracker(request, monkeypatch):
    clock = SimpleNamespace(wall=10., ros=10.)
    monkeypatch.setattr(tracking_input, 'time', SimpleNamespace(monotonic=lambda: clock.wall))
    monkeypatch.setattr(rospy.Time, 'now', lambda: rospy.Time.from_sec(clock.ros))
    monkeypatch.setattr(rospy, 'get_param', lambda key, default: default)
    monkeypatch.setattr(rospy, 'logwarn_throttle', Mock())
    monkeypatch.setattr(rospy, 'loginfo_throttle', Mock())
    monkeypatch.setattr(rospy, 'Rate', Mock(return_value=Mock()))
    if request.param == 'belief':
        cls = mpc_belief_target_tracker.BeliefAwareMPCTracker
        solution = (.2, .0, .3, False, .1)
        target = Odometry()
        target_update = 'belief_cb'
    else:
        cls = mpc_dynamic_target_tracker.DynamicTargetMPCTracker
        solution = (.2, .0, .3, False)
        target = PoseStamped()
        target_update = 'target_cb'
    node = object.__new__(cls)
    node.control_rate = 5.
    node.target_yaw = .0
    node.odom_input = tracking_input.TrackingInput('odom_timeout', .5)
    node.target_input = tracking_input.TrackingInput('target_timeout', 1.)
    node.vel_pub, node.yaw_pub, node.alpha_pub = Mock(), Mock(), Mock()
    node.u_max, node.v_max = 1., 1.
    node.avoidance = SimpleNamespace(filter_command=Mock(side_effect=lambda u, v, yaw, *_: (u, v, yaw, False)))
    node._refresh_boundary_constraints = Mock(return_value=True)
    node.solve_mpc = Mock(return_value=solution)
    node.unc_low, node.unc_high = .0, 1.
    node.search_enable = False

    odom = Odometry(child_frame_id='base_link')
    odom.pose.pose.orientation.z = odom.pose.pose.orientation.w = 2 ** -.5
    odom.twist.twist.linear.x = .4  # body forward, even at 90 degrees yaw

    def feed(odom_enabled=True, target_enabled=True):
        if odom_enabled:
            odom.header.stamp = rospy.Time.now()
            node.odom_cb(odom)
        if target_enabled:
            target.header.stamp = rospy.Time.now()
            getattr(node, target_update)(target)

    def tick():
        monkeypatch.setattr(rospy, 'is_shutdown', Mock(side_effect=[False, True]))
        node.run()
        velocity = node.vel_pub.publish.call_args.args[0].linear
        return (velocity.x, velocity.y, velocity.z)

    return node, clock, odom, feed, tick


@pytest.mark.parametrize('missing', ['odom', 'target'])
def test_loss_stops_both_planners_and_fresh_input_restores_tracking(tracker, missing):
    node, clock, _, feed, tick = tracker
    assert tick() == (0., 0., 0.)
    feed()
    assert tick() == (.2, 0., 0.)
    assert (node.u, node.v) == pytest.approx((.4, 0.))
    clock.ros += 1.1
    clock.wall += 1.1
    feed(odom_enabled=missing != 'odom', target_enabled=missing != 'target')
    assert tick() == (0., 0., 0.)
    assert node.solve_mpc.call_count == node.yaw_pub.publish.call_count == 1
    if isinstance(node, mpc_dynamic_target_tracker.DynamicTargetMPCTracker):
        node.avoidance.filter_command.assert_called_once()
    feed()
    assert tick() == (.2, 0., 0.)


@pytest.mark.parametrize('failure', ['nan', 'stale_header', 'future_header', 'stalled_wall', 'zero_quaternion'])
def test_bad_odometry_is_not_given_to_solver(tracker, failure):
    node, clock, odom, feed, tick = tracker
    feed()
    if failure == 'nan':
        odom.twist.twist.linear.x = float('nan')
    elif failure == 'zero_quaternion':
        odom.pose.pose.orientation.z = odom.pose.pose.orientation.w = 0.
    elif failure == 'stale_header':
        odom.header.stamp = rospy.Time.from_sec(clock.ros - .6)
    elif failure == 'future_header':
        odom.header.stamp = rospy.Time.from_sec(clock.ros + .6)
    elif failure == 'stalled_wall':
        clock.wall += .6
    if failure != 'stalled_wall':
        node.odom_cb(odom)
    assert tick() == (0., 0., 0.)
    node.solve_mpc.assert_not_called()
    node.yaw_pub.publish.assert_not_called()


@pytest.mark.parametrize('failure', ['exception', 'nonfinite', 'late_result'])
def test_bad_solve_result_is_inhibited(tracker, failure):
    node, clock, _, feed, tick = tracker
    feed()
    result = node.solve_mpc.return_value
    if failure == 'exception':
        node.solve_mpc.side_effect = RuntimeError('test solver error')
    elif failure == 'nonfinite':
        node.solve_mpc.return_value = (float('inf'), *result[1:])
    else:
        def slow_solve():
            clock.wall += .6
            clock.ros += .6
            feed()
            return result
        node.solve_mpc.side_effect = slow_solve
    assert tick() == (0., 0., 0.)
    node.yaw_pub.publish.assert_not_called()


def test_bad_sonar_count_does_not_raise(tracker):
    node, _, _, feed, _ = tracker
    if not isinstance(node, mpc_belief_target_tracker.BeliefAwareMPCTracker):
        return
    feed()
    node.scene_candidates_cb(Float32MultiArray(data=[float('nan')]))
    assert node.scene_candidates_world == []


def test_repeated_loss_and_recovery_never_reuses_an_expired_command(tracker):
    node, clock, _, feed, tick = tracker
    for _ in range(60):
        feed()
        assert tick() == (.2, 0., 0.)
        clock.wall += 1.2
        clock.ros += 1.2
        assert tick() == (0., 0., 0.)
    assert node.yaw_pub.publish.call_count == 60
