"""Device reports must not become fresh measurements just by arriving again."""
import importlib.util
from pathlib import Path

import pytest
import rospy

from dvl_odometry.simulator import DvlSimulator
from dvl_odometry.transport import JsonClient


@pytest.fixture
def driver(monkeypatch):
    path = Path(__file__).parents[1]/'scripts'/'dvl_velocity_node.py'
    spec = importlib.util.spec_from_file_location('dvl_driver_under_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Publisher:
        def __init__(self, *args, **kwargs):
            self.messages = []

        def publish(self, message):
            self.messages.append(message)

    clock = [100.]
    monkeypatch.setattr(rospy, 'get_param', lambda name, default=None: default)
    monkeypatch.setattr(rospy, 'Publisher', Publisher)
    monkeypatch.setattr(rospy, 'Service', lambda *args: None)
    monkeypatch.setattr(rospy, 'Timer', lambda *args: None)
    monkeypatch.setattr(rospy, 'on_shutdown', lambda *args: None)
    monkeypatch.setattr(rospy.Time, 'now', lambda: rospy.Time.from_sec(clock[0]))
    monkeypatch.setattr(JsonClient, 'start', lambda self: None)
    node = module.DvlVelocityNode()
    return node, clock


def velocity(valid=1000., transmit=None):
    report = DvlSimulator().velocity_report()
    report.update(time_of_validity=round(valid*1e6),
                  time_of_transmission=round((valid if transmit is None else transmit)*1e6))
    return report


def send(node, report):
    try:
        node.on_message(report)
    except ValueError:
        pass  # The TCP owner reports measurement errors and continues reading.


@pytest.mark.parametrize('second_time', [1000., 999.9])
def test_repeated_or_reordered_device_velocity_is_not_a_new_sample(driver, second_time):
    node, clock = driver
    send(node, velocity())
    clock[0] += .1
    send(node, velocity(second_time))
    assert len(node.velocity_pub.messages) == 1
    assert not node.vel_valid


def test_velocity_stamp_includes_device_processing_delay(driver):
    node, _ = driver
    send(node, velocity(1000., 1000.2))
    assert node.velocity_pub.messages[-1].header.stamp.to_sec() == pytest.approx(99.8)


def test_delayed_pose_uses_the_same_device_clock_as_velocity(driver):
    node, clock = driver
    send(node, velocity(1000., 1000.2))
    clock[0] = 100.3
    pose = DvlSimulator().dr_report()
    pose['ts'] = 1000.3  # 0.2 seconds old, rather than the current receive time.
    send(node, pose)
    assert node.pose_pub.messages[-1].header.stamp.to_sec() == pytest.approx(100.1)
    clock[0] += .1
    send(node, pose)
    assert len(node.pose_pub.messages) == 1
    assert not node.dr_valid


def test_network_backlog_is_stale_and_a_fresh_report_recovers(driver):
    node, clock = driver
    send(node, velocity())
    clock[0] = 102.
    send(node, velocity(1000.1))
    assert len(node.velocity_pub.messages) == 1
    assert not node.vel_valid
    send(node, velocity(1002.))
    assert len(node.velocity_pub.messages) == 2
    assert node.vel_valid


def test_reconnect_does_not_relabel_old_buffered_reports_as_fresh(driver):
    node, clock = driver
    node.reset_sent = True
    send(node, velocity())
    node.on_connection(False)
    clock[0] = 102.
    node.on_connection(True)
    send(node, velocity(1000.1))
    assert len(node.velocity_pub.messages) == 1
    assert not node.vel_valid


def test_device_intervals_survive_receive_jitter_and_host_clock_rollback(driver):
    node, clock = driver
    send(node, velocity())
    clock[0] = 100.18
    send(node, velocity(1000.1))
    stamps = [message.header.stamp.to_sec() for message in node.velocity_pub.messages]
    assert stamps[1]-stamps[0] == pytest.approx(.1)
    clock[0] = 20.
    send(node, velocity(1000.2))
    assert node.velocity_pub.messages[-1].header.stamp.to_sec() == pytest.approx(20.)


@pytest.mark.parametrize('field,value', [('time_of_validity', float('nan')),
                                        ('time_of_validity', -1),
                                        ('time_of_transmission', 999e6)])
def test_invalid_device_time_cannot_publish(driver, field, value):
    node, _ = driver
    report = velocity()
    report[field] = value
    send(node, report)
    assert not node.velocity_pub.messages
    assert not node.vel_valid
