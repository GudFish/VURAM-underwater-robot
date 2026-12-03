"""Mode requests must be confirmed by the FCU before any arming request."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from mavros_msgs.msg import State
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/utils/auto_arm_guided.py'
SPEC = importlib.util.spec_from_file_location('auto_arm_guided', SCRIPT)
node = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(node)


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(node, 'time', SimpleNamespace(
        monotonic=lambda: clock.now, sleep=lambda secs: setattr(clock, 'now', clock.now + secs)))
    monkeypatch.setattr(node.rospy, 'is_shutdown', lambda: False)
    for logger in ('loginfo', 'loginfo_throttle', 'logwarn', 'logerr'):
        monkeypatch.setattr(node.rospy, logger, Mock())
    return clock


def test_retries_mode_until_heartbeat_then_waits_for_armed_state(clock):
    requests = []

    def state():
        mode = 'MANUAL' if clock.now < 4 else 'GUIDED'
        return State(connected=True, mode=mode, armed=clock.now >= 8)

    def set_mode(custom_mode):
        requests.append((clock.now, custom_mode))
        return SimpleNamespace(mode_sent=True)

    def arm(value):
        assert value and state().mode == 'GUIDED'
        requests.append((clock.now, 'arm'))
        return SimpleNamespace(success=True)

    assert node.guide_and_arm(state, set_mode, arm, retry_timeout=6.)
    assert requests == [(0., 'GUIDED'), (2., 'GUIDED'), (4., 'arm'), (6., 'arm')]
    assert clock.now == 8.


def test_no_arming_when_the_mode_is_never_confirmed(clock):
    set_mode = Mock(return_value=SimpleNamespace(mode_sent=True))
    arm = Mock()
    state = State(connected=True, mode='MANUAL', armed=False)
    assert not node.guide_and_arm(lambda: state, set_mode, arm, retry_timeout=5.)
    assert set_mode.call_count == 3
    arm.assert_not_called()
    assert clock.now == 5.


@pytest.mark.parametrize('lost_mode', ['MANUAL', 'DISCONNECTED', 'INTERRUPTED'])
def test_leaving_guided_cancels_auto_arm(clock, lost_mode):
    def state():
        if clock.now == 0:
            return State(connected=True, mode='GUIDED')
        if lost_mode == 'INTERRUPTED':
            return None
        return State(connected=lost_mode != 'DISCONNECTED', mode=lost_mode)

    set_mode = Mock()
    arm = Mock(return_value=SimpleNamespace(success=True))
    assert not node.guide_and_arm(state, set_mode, arm, retry_timeout=7.)
    set_mode.assert_not_called()
    arm.assert_called_once_with(value=True)


def test_mode_service_failure_expires_without_arming(clock):
    state = State(connected=True, mode='MANUAL')
    set_mode = Mock(side_effect=node.rospy.ServiceException('unavailable'))
    arm = Mock()
    assert not node.guide_and_arm(lambda: state, set_mode, arm, retry_timeout=3.)
    assert set_mode.call_count == 2
    arm.assert_not_called()


def test_disconnected_state_never_triggers_a_request(clock):
    set_mode, arm = Mock(), Mock()
    state = State(connected=False, mode='GUIDED', armed=True)
    assert not node.guide_and_arm(lambda: state, set_mode, arm, retry_timeout=3.)
    set_mode.assert_not_called()
    arm.assert_not_called()
