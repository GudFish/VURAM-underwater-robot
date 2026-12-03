"""Run control callbacks with a fake clock and no ROS master or flight controller."""
from pathlib import Path
import sys
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import rospy
from geometry_msgs.msg import Twist
from mavros_msgs.msg import State
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32, Float64MultiArray
from std_srvs.srv import SetBoolRequest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from control import depth_hold_velocity_mux, set_6dof_cmd, set_body_vel_yaw


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=10.)
    def sleep(seconds):
        clock.now += seconds

    for module in (set_6dof_cmd, set_body_vel_yaw, depth_hold_velocity_mux):
        monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    monkeypatch.setattr(rospy.Time, 'now', lambda: rospy.Time.from_sec(clock.now))
    monkeypatch.setattr(rospy, 'get_param', lambda name, default=None: default)
    for name in ('init_node', 'Subscriber', 'Service', 'ServiceProxy', 'Timer', 'on_shutdown',
                 'loginfo', 'logwarn', 'logerr', 'logwarn_throttle', 'logerr_throttle'):
        monkeypatch.setattr(rospy, name, Mock())
    monkeypatch.setattr(rospy, 'Publisher', Mock(side_effect=lambda *a, **kw: Mock()))
    monkeypatch.setattr(rospy, 'is_shutdown', lambda: False)
    return clock


@pytest.fixture
def rc_bridge(clock, monkeypatch):
    cls = set_6dof_cmd.SixDofCmdNode
    for name in ('_wait_for_mavros', '_setup_fc_params', '_confirm_mode'):
        monkeypatch.setattr(cls, name, lambda _: True)
    monkeypatch.setattr(cls, '_check_fc_failsafes', lambda _: None)
    node = cls()
    node.state_cb(State(connected=True, armed=True, mode='MANUAL'))
    return node


def rc_command(value):
    return Float64MultiArray(data=[1500, 1500, 1500, 1500, value, 1500])


def last_pwm(node):
    return node.override_pub.publish.call_args.args[0].channels[:6]


@pytest.mark.parametrize('invalid', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_rc_fails_closed_without_refreshing_watchdog(rc_bridge, invalid):
    rc_bridge.cmd_cb(rc_command(1700))
    rc_bridge.control_loop(None)
    assert last_pwm(rc_bridge)[4] == 1700

    rc_bridge.cmd_cb(rc_command(invalid))
    assert last_pwm(rc_bridge) == [1500] * 6
    assert rc_bridge.last_cmd_time is None
    rc_bridge.control_loop(None)
    assert last_pwm(rc_bridge) == [1500] * 6


def test_rc_requires_new_command_after_disable_rearm_or_shutdown(rc_bridge, clock):
    rc_bridge.cmd_cb(rc_command(1700))
    assert rc_bridge.enable_cb(SetBoolRequest(data=False)).success
    assert not rc_bridge.enabled_pub.publish.call_args.args[0].data
    assert last_pwm(rc_bridge) == [1500] * 6
    clock.now += .1
    rc_bridge.cmd_cb(rc_command(1850))
    rc_bridge.enable_cb(SetBoolRequest(data=True))
    rc_bridge.control_loop(None)
    assert last_pwm(rc_bridge) == [1500] * 6

    rc_bridge.cmd_cb(rc_command(1650))
    rc_bridge.control_loop(None)
    assert last_pwm(rc_bridge)[4] == 1650

    rc_bridge.state_cb(State(connected=True, armed=False, mode='MANUAL'))
    rc_bridge.cmd_cb(rc_command(1900))
    rc_bridge.state_cb(State(connected=True, armed=True, mode='MANUAL'))
    rc_bridge.control_loop(None)
    assert last_pwm(rc_bridge) == [1500] * 6
    rc_bridge._stop()
    assert not rc_bridge.enable_cb(SetBoolRequest(data=True)).success
    rc_bridge.override_pub.publish.reset_mock()
    rc_bridge.cmd_cb(rc_command(1650))
    rc_bridge.control_loop(None)
    rc_bridge.override_pub.publish.assert_not_called()


def test_rc_watchdog_uses_wall_time_and_rejects_stale_fcu(rc_bridge, clock, monkeypatch):
    rc_bridge.cmd_cb(rc_command(1700))
    monkeypatch.setattr(rospy.Time, 'now', lambda: rospy.Time(10))
    clock.now += 1.01
    rc_bridge.control_loop(None)
    assert last_pwm(rc_bridge) == [1500] * 6
    clock.now += 3.
    rc_bridge.override_pub.publish.reset_mock()
    rc_bridge.cmd_cb(rc_command(1900))
    rc_bridge.control_loop(None)
    rc_bridge.override_pub.publish.assert_not_called()


def test_rc_disable_serializes_with_a_timer_publish(rc_bridge):
    sending, release_publish, disabling = Event(), Event(), Event()
    outputs = []

    def publish(message):
        channels = message.channels[:6]
        if channels[4] != 1500:
            sending.set()
            release_publish.wait(2.)
        outputs.append(channels)

    def disable():
        disabling.set()
        rc_bridge.enable_cb(SetBoolRequest(data=False))

    rc_bridge.override_pub.publish.side_effect = publish
    rc_bridge.cmd_cb(rc_command(1650))
    timer = Thread(target=rc_bridge.control_loop, args=(None,), daemon=True)
    service = Thread(target=disable, daemon=True)
    timer.start()
    try:
        assert sending.wait(2.)
        service.start()
        assert disabling.wait(2.)
    finally:
        release_publish.set()
        timer.join(2.)
        if service.ident is not None:
            service.join(2.)
    assert not timer.is_alive() and not service.is_alive()
    assert [channels[4] for channels in outputs] == [1650, 1500]
    rc_bridge.control_loop(None)
    assert outputs[-1] == [1500] * 6


@pytest.mark.parametrize('failure', ['services', 'configuration', 'mode'])
def test_rc_startup_failure_never_arms_or_publishes_motion(clock, monkeypatch, failure):
    cls = set_6dof_cmd.SixDofCmdNode
    monkeypatch.setattr(rospy, 'get_param', lambda name, default=None: True if name == '~arm_vehicle' else default)
    monkeypatch.setattr(cls, '_wait_for_mavros', lambda _: failure != 'services')
    monkeypatch.setattr(cls, '_setup_fc_params', lambda _: failure != 'configuration')
    monkeypatch.setattr(cls, '_check_fc_failsafes', lambda _: None)
    mode_service = Mock(return_value=SimpleNamespace(mode_sent=True))
    monkeypatch.setattr(rospy, 'ServiceProxy', Mock(return_value=mode_service))
    arm = Mock()
    monkeypatch.setattr(cls, '_arm', arm)

    bridge = cls()
    assert bridge.ready_pub.publish.call_args.args[0].data is False
    if failure == 'mode':
        mode_service.assert_called_once_with(base_mode=0, custom_mode='MANUAL')
    arm.assert_not_called()
    bridge.state_cb(State(connected=True, armed=True, mode='MANUAL'))
    bridge.cmd_cb(rc_command(1900))
    bridge.control_loop(None)
    bridge.override_pub.publish.assert_not_called()


def test_velocity_bridge_expires_yaw_and_rejects_nonfinite_velocity(clock):
    node = set_body_vel_yaw.CombinedPlanner()
    node.state_cb(State(connected=True, armed=True, mode='GUIDED'))
    cmd = Twist()
    cmd.linear.x = .3
    node.cmd_vel_cb(cmd)
    node.target_yaw_cb(Float32(data=.4))
    node.control_loop(None)
    node.att_pub.publish.assert_called_once()
    assert node.vel_pub.publish.call_args.args[0].velocity.x == .3

    clock.now += .6
    node.cmd_vel_cb(Twist())  # depth mux can keep publishing during planner loss
    node.control_loop(None)
    assert node.vel_pub.publish.call_args.args[0].velocity.x == 0.
    assert node.att_pub.publish.call_count == 1
    cmd.linear.x = float('nan')
    node.cmd_vel_cb(cmd)
    node.target_yaw_cb(Float32(data=.4))
    node.control_loop(None)
    assert node.vel_pub.publish.call_args.args[0].velocity.x == 0.
    assert node.att_pub.publish.call_count == 1


def test_depth_mux_zeros_all_axes_on_odometry_loss(clock):
    node = depth_hold_velocity_mux.DepthHoldVelocityMux()
    node.state_cb(State(connected=True, armed=True, mode='GUIDED'))
    odom = Odometry()
    odom.header.stamp = rospy.Time.now()
    node.odom_cb(odom)
    odom.pose.pose.position.z = -.5
    node.odom_cb(odom)
    cmd = Twist()
    cmd.linear.x = .2
    node.input_vel_cb(cmd)
    node.timer_cb(None)
    out = node.output_pub.publish.call_args.args[0]
    assert out.linear.x == .2 and out.linear.z != 0.

    clock.now += .6
    node.input_vel_cb(cmd)
    node.timer_cb(None)
    out = node.output_pub.publish.call_args.args[0]
    assert (out.linear.x, out.linear.y, out.linear.z) == (0., 0., 0.)
