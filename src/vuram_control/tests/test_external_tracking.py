"""External PD/policy tracking and faults without ROS master or vehicle I/O."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from nav_msgs.msg import Odometry

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE/'scripts'))

from control import external_tracking as external
from control import tracking_node as node
from control.observation import load_spec
from control.pd_controller import PDController
from control.pd_controller_node import run_pd_node
from vuram_policy import policy_inference


def message(stamp, x=1., y=0., frame='map'):
    msg = Odometry()
    msg.header.frame_id = frame
    msg.header.stamp = SimpleNamespace(to_sec=lambda: stamp)
    msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = x, y, -2.
    msg.pose.pose.orientation.w = 1.
    return msg


def test_reference_keeps_world_velocity_and_normalizes_quaternion(monkeypatch):
    monkeypatch.setattr(external.rospy, 'Subscriber', Mock())
    reference = external.ExternalReference('/reference', 'map')
    msg = message(100.)
    msg.pose.pose.orientation.w = 2.
    msg.twist.twist.linear.y = .4
    msg.twist.twist.angular.z = .2
    reference._callback(msg)
    ref, reason = reference.get(external.time.monotonic(), 100.)
    assert reason is None
    np.testing.assert_array_equal(ref, [1., 0., -2., 1., 0., 0., 0., 0., .4, 0., .2])
    reference.close()
    reference.sub.unregister.assert_called_once_with()


@pytest.mark.parametrize('fault', ['frame', 'quaternion', 'nan', 'stamp'])
def test_invalid_reference_latches_after_arm_but_recovers_during_startup(monkeypatch, fault):
    monkeypatch.setattr(external.rospy, 'Subscriber', Mock())
    reference = external.ExternalReference('/reference', 'map')
    bad = message(100.)
    if fault == 'frame':
        bad.header.frame_id = 'other'
    elif fault == 'quaternion':
        bad.pose.pose.orientation.w = 0.
    elif fault == 'nan':
        bad.twist.twist.linear.x = float('nan')
    else:
        bad.header.stamp = SimpleNamespace(to_sec=lambda: float('nan'))
    reference._callback(bad)
    assert reference.get(external.time.monotonic(), 100.)[1]
    reference._callback(message(100.))
    assert reference.get(external.time.monotonic(), 100.)[1] is None
    reference.arm()
    reference._callback(bad)
    reference._callback(message(100.1))
    assert reference.get(external.time.monotonic(), 100.1)[1]


@pytest.fixture
def run(monkeypatch, tmp_path):
    def execute(kind='pd', fault=None, never_armed=False):
        commands, zeros, errors, callbacks, subscriptions = [], [], [], {}, []
        clock = SimpleNamespace(now=0.)
        monkeypatch.setattr(node, 'time', SimpleNamespace(
            monotonic=lambda: clock.now,
            sleep=lambda seconds: setattr(clock, 'now', clock.now + seconds)))
        monkeypatch.setattr(external, 'time', SimpleNamespace(monotonic=lambda: clock.now))
        params = {'~ref_source': 'external', '~save_data': False,
                  '~learning_root': str(tmp_path), '~data_dir': str(tmp_path/'inbox'),
                  '~wait_param_list': False, '~check_mavros_imu': False,
                  '~odom_ready_window': .1, '~odom_timeout': .08, '~ref_timeout': .08}
        state = SimpleNamespace(connected=True, armed=False, mode='MANUAL')
        physical = np.r_[np.zeros(6), [1., 0., 0., 0.], [0., 0., -2.]]
        allocator = SimpleNamespace(scales=np.full(5, 100.), negative_scales=np.full(5, 100.))
        if kind == 'pd':
            controller = PDController(allocator)
            controller.step = Mock(wraps=controller.step)
            monkeypatch.setattr(PDController, 'from_ros_params', Mock(return_value=controller))
        else:
            controller = SimpleNamespace(version=7, history_shape=(20, 18), controller_type='policy',
                step=Mock(side_effect=lambda obs, history, valid: np.clip(obs[[0, 1, 2, 3, 5]]*.2, -1., 1.)))
        source = Mock(take_ready=Mock(side_effect=[controller, AssertionError('unexpected model switch')]))
        monkeypatch.setattr(policy_inference, 'PolicyReloader', Mock(return_value=source))
        monkeypatch.setattr(policy_inference, 'configure_inference_threads', Mock())
        monkeypatch.setattr(node, 'TrainingContract', Mock(return_value=SimpleNamespace(allocator=allocator)))
        writer = Mock(side_effect=AssertionError('writer in external mode'))
        monkeypatch.setattr(node, 'EpisodeWriter', writer)
        monkeypatch.setattr(node, 'FixedFigure8', Mock(side_effect=AssertionError('figure8 in goal mode')))
        monkeypatch.setattr(node, 'next_iteration', Mock(side_effect=AssertionError('numbering in goal mode')))

        class Pose:
            sub = Mock()
            snapshot = None

            def __init__(self, topic, on_sample, **kwargs):
                self.on_sample = on_sample

            def step(self):
                state.armed = clock.now >= .2 and not never_armed
                if fault == 'disarm' and len(commands) >= 2:
                    state.armed = False
                callbacks['/mavros/state'](state)
                if fault == 'disable' and len(commands) >= 2:
                    callbacks['/dof_cmd/enabled'](SimpleNamespace(data=False))
                if not (fault == 'odometry_timeout' and len(commands) >= 2):
                    self.on_sample(100.+clock.now, clock.now)
                    self.snapshot = dict(state=physical.copy(), time=100.+clock.now,
                                         received_monotonic=clock.now)
                if not (fault == 'reference_timeout' and len(commands) >= 2):
                    msg = message(100.+clock.now, x=float(len(commands) < 3), y=float(len(commands) >= 3))
                    if fault == 'invalid_reference' and len(commands) >= 2:
                        bad = message(100.+clock.now, x=float('nan'))
                        callbacks['/planning/reference_odom'](bad)
                    callbacks['/planning/reference_odom'](msg)
                return self.snapshot

        class Thrusters:
            wrench_gain = 1.

            def set_zero(self):
                zeros.append(clock.now)

            def set_wrench_action(self, action):
                assert state.armed
                commands.append((clock.now, action.copy()))

            def shutdown(self):
                self.set_zero()

        class Watchdog:
            fault = None

            def __init__(self, check, neutral, **kwargs):
                self.check = check

            def publish(self, action, send):
                reason = self.check()
                if reason:
                    raise RuntimeError(reason)
                send(action)
                return 100.+clock.now

            def close(self):
                pass

        def subscribe(topic, kind, callback, **kwargs):
            callbacks[topic] = callback
            sub = Mock()
            subscriptions.append(sub)
            if topic.endswith(('/ready', '/enabled')):
                callback(SimpleNamespace(data=True))
            return sub

        monkeypatch.setattr(node.rospy, 'Subscriber', subscribe)
        monkeypatch.setattr(node.rospy, 'get_param', lambda key, default=None: params.get(key, default))
        monkeypatch.setattr(node.rospy, 'on_shutdown', Mock())
        monkeypatch.setattr(node.rospy, 'is_shutdown', lambda: len(commands) >= 6 or clock.now > 1.)
        monkeypatch.setattr(node.rospy.Time, 'now', lambda: SimpleNamespace(to_sec=lambda: 100.+clock.now))
        monkeypatch.setattr(node.rospy, 'logerr', lambda *args: errors.append(args))
        monkeypatch.setattr(node.rospy, 'loginfo', Mock())
        monkeypatch.setattr(node.rospy, 'loginfo_throttle', Mock())
        monkeypatch.setattr(node, 'PoseState', Pose)
        monkeypatch.setattr(node, 'ThrusterInterface', lambda topic: Thrusters())
        monkeypatch.setattr(node, 'CollectionWatchdog', Watchdog)
        viz = Mock()
        monkeypatch.setattr(node, 'TrajVisualizer', lambda *args, **kwargs: viz)
        spec = load_spec(str(PACKAGE/'config/obs_act.yaml'))
        if kind == 'pd':
            run_pd_node(spec, .2)
            policy_inference.PolicyReloader.assert_not_called()
            policy_inference.configure_inference_threads.assert_not_called()
        else:
            policy_inference.run_policy_node('', str(PACKAGE/'config/obs_act.yaml'))
            assert source.take_ready.call_count == 1
        writer.assert_not_called()
        viz.start_episode.assert_not_called()
        assert not (tmp_path/'inbox').exists()
        assert all(s.unregister.call_count == 1 for s in subscriptions)
        return SimpleNamespace(commands=commands, zeros=zeros, errors=errors, controller=controller)
    return execute


@pytest.mark.parametrize('kind', ['pd', 'policy'])
def test_both_controllers_follow_new_goals_and_keep_history_until_shutdown(run, kind):
    result = run(kind)
    assert not result.errors
    assert len(result.commands) == 6
    assert result.commands[0][0] >= .2
    np.testing.assert_allclose(np.diff([t for t, _ in result.commands]), .05)
    actions = [a for _, a in result.commands]
    assert actions[0][0] > 0 and actions[0][1] == 0
    assert actions[3][0] == 0 and actions[3][1] > 0
    calls = result.controller.step.call_args_list
    assert [c.args[2] for c in calls] == list(range(6))
    for previous_action, current in zip(actions, calls[1:]):
        np.testing.assert_array_equal(current.args[0][16:], previous_action)
    assert result.zeros[-1] >= result.commands[-1][0]


@pytest.mark.parametrize('kind', ['pd', 'policy'])
@pytest.mark.parametrize('fault', ['reference_timeout', 'invalid_reference', 'odometry_timeout', 'disarm', 'disable'])
def test_external_fault_stops_commands_and_neutralizes(run, kind, fault):
    result = run(kind, fault=fault)
    assert 2 <= len(result.commands) < 6
    assert result.errors
    if fault in ('reference_timeout', 'invalid_reference'):
        assert 'reference' in str(result.errors)
    assert result.zeros[-1] >= result.commands[-1][0]


@pytest.mark.parametrize('kind', ['pd', 'policy'])
def test_unarmed_goal_tracking_stays_neutral(run, kind):
    result = run(kind, never_armed=True)
    assert not result.commands and not result.errors
    assert result.zeros


def test_external_h5_flag_is_rejected_before_any_vehicle_or_training_access(monkeypatch):
    monkeypatch.setattr(node.rospy, 'get_param',
        lambda key, default=None: {'~ref_source': 'external', '~save_data': True}.get(key, default))
    contract, thrusters = Mock(), Mock()
    monkeypatch.setattr(node, 'TrainingContract', contract)
    monkeypatch.setattr(node, 'ThrusterInterface', thrusters)
    with pytest.raises(ValueError, match='save_data=false'):
        node.run_tracking_node({}, 60., Mock())
    contract.assert_not_called()
    thrusters.assert_not_called()
