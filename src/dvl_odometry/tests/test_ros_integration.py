"""Real ROS/TCP regression tests, isolated from a running vehicle ROS master.

Run after catkin_make and sourcing devel/setup.bash:
  python3 -m pytest -q src/dvl_odometry/tests/test_ros_integration.py
"""
import collections
import json
import os
import random
import signal
import socket
import subprocess
import time

import numpy as np
import pytest


def wait_for(predicate, timeout=10.):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.025)
    raise AssertionError('condition not met within %.1f seconds' % timeout)


def free_port():
    # ROS creates ephemeral XMLRPC sockets during launch. Pick outside Linux's
    # ephemeral range so one cannot claim the simulator port before it binds.
    for port in random.sample(range(12000, 30000), 100):
        with socket.socket() as sock:
            try:
                sock.bind(('127.0.0.1', port))
                return port
            except OSError:
                continue
    raise RuntimeError('no free isolated test port')


@pytest.fixture(scope='module')
def ros(tmp_path_factory):
    directory = tmp_path_factory.mktemp('dvl_ros')
    env = os.environ.copy()
    env.update(ROS_MASTER_URI='http://127.0.0.1:%d' % free_port(), ROS_HOSTNAME='127.0.0.1',
               ROS_LOG_DIR=str(directory))
    env.pop('ROS_IP', None)
    os.environ.update({key: env[key] for key in ('ROS_MASTER_URI', 'ROS_HOSTNAME', 'ROS_LOG_DIR')})
    os.environ.pop('ROS_IP', None)
    master_log = open(directory/'master.log', 'w')
    port = env['ROS_MASTER_URI'].rsplit(':', 1)[1]
    master = subprocess.Popen(['roscore', '-p', port], env=env, stdout=master_log,
                              stderr=subprocess.STDOUT, start_new_session=True)
    import rosgraph
    wait_for(lambda: rosgraph.is_master_online())
    import rospy
    rospy.init_node('dvl_regression', anonymous=True, disable_signals=True)
    yield rospy, env, directory
    rospy.signal_shutdown('tests complete')
    os.killpg(master.pid, signal.SIGINT)
    master.wait(timeout=15)
    master_log.close()


class Rig:
    def __init__(self, ros, mode, sim_args=(), driver_args=(), wait_for_odom=True):
        self.rospy, self.env, self.directory = ros
        self.messages = collections.deque(maxlen=5000)
        self.poses = collections.deque(maxlen=5000)
        self.velocities = collections.deque(maxlen=5000)
        self.diagnostics = collections.deque(maxlen=5000)
        self.transforms = collections.deque(maxlen=5000)
        self.angular_valid = collections.deque(maxlen=5000)
        from nav_msgs.msg import Odometry
        from geometry_msgs.msg import PoseWithCovarianceStamped, TwistWithCovarianceStamped
        from diagnostic_msgs.msg import DiagnosticArray
        from tf2_msgs.msg import TFMessage
        from std_msgs.msg import Bool
        self.subscribers = [
            self.rospy.Subscriber('/dvl/odom', Odometry, self.messages.append, queue_size=100),
            self.rospy.Subscriber('/dvl/dead_reckoning', PoseWithCovarianceStamped,
                                  self.poses.append, queue_size=100),
            self.rospy.Subscriber('/dvl/velocity', TwistWithCovarianceStamped, self.velocities.append, queue_size=100),
            self.rospy.Subscriber('/dvl/angular_velocity_valid', Bool, self.angular_valid.append, queue_size=100),
            self.rospy.Subscriber('/diagnostics', DiagnosticArray, self.diagnostics.append, queue_size=100),
            self.rospy.Subscriber('/tf', TFMessage, self.transforms.append, queue_size=100)]
        self.port = free_port()
        self.processes, self.logs = [], []
        self.start('sim', ['roslaunch', 'dvl_odometry', 'dvl_simulator.launch', 'publish_imu:=true',
                           'port:=%d' % self.port]+list(sim_args))
        self.start('driver', ['roslaunch', 'dvl_odometry', 'dvl_odometry.launch', 'mode:='+mode,
                              'ip:=127.0.0.1', 'port:=%d' % self.port, 'publish_tf:=true', 'depth_source:=none']+list(driver_args))
        if wait_for_odom:
            wait_for(lambda: len(self.messages) >= 5, timeout=15.)

    def start(self, name, command):
        path = self.directory/('%s-%d.log' % (name, time.time_ns()))
        handle = open(path, 'w')
        self.logs.append((path, handle))
        self.processes.append(subprocess.Popen(command, env=self.env, stdout=handle,
                                                stderr=subprocess.STDOUT, start_new_session=True))

    def fault(self, name, seconds=2.):
        with socket.create_connection(('127.0.0.1', self.port), timeout=2.) as sock:
            sock.sendall((json.dumps(dict(command=name, parameters=dict(seconds=seconds)))+'\n').encode())
            time.sleep(.05)

    def statuses(self, name):
        return [status for array in list(self.diagnostics) for status in array.status if status.name == name]

    def close(self):
        for process in reversed(self.processes):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=3)
        for subscriber in self.subscribers:
            subscriber.unregister()
        for path, handle in self.logs:
            handle.close()
            print('\n'+str(path)+'\n'+path.read_text()[-5000:])


@pytest.fixture
def rig_factory(ros):
    rigs = []
    def factory(*args, **kwargs):
        # Construct in two stages so failed startup is also cleaned up.
        rig = Rig.__new__(Rig)
        rigs.append(rig)
        rig.__init__(ros, *args, **kwargs)
        return rig
    yield factory
    for rig in reversed(rigs):
        rig.close()


def measured_rate(messages):
    stamps = [message.header.stamp.to_sec() for message in list(messages)]
    return (len(stamps)-1)/(stamps[-1]-stamps[0])


def vector(message):
    v = message.twist.twist.linear
    return np.array([v.x, v.y, v.z])


def angular_vector(message):
    v = message.twist.twist.angular
    return np.array([v.x, v.y, v.z])


def angular_covariance(message):
    return np.array(message.twist.covariance).reshape(6, 6)[3:, 3:]


def angular_known(message):
    return np.max(np.diag(angular_covariance(message))) < 1.e5


@pytest.mark.parametrize('mode,minimum,maximum', [('dvl_raw', 4., 6.), ('dvl_fused', 18., 22.)])
def test_real_mode_rates_and_body_velocity(rig_factory, mode, minimum, maximum):
    rig = rig_factory(mode)
    time.sleep(2.2)
    assert minimum < measured_rate(rig.messages) < maximum
    assert np.linalg.norm(vector(rig.messages[-1])-[.3, 0., 0.]) < .06
    assert all(m.header.frame_id == 'odom' and m.child_frame_id == 'base_link' for m in rig.messages)
    assert len(rig.transforms) > 0


def test_velocity_cap_does_not_fabricate_samples(rig_factory):
    rig = rig_factory('dvl_fused', sim_args=['velocity_rate:=2.0'], driver_args=['velocity_rate:=20.0'])
    time.sleep(2.5)
    assert 1.7 < measured_rate(rig.velocities) < 2.3
    stamps = [m.header.stamp.to_nsec() for m in rig.velocities]
    assert len(stamps) == len(set(stamps))
    assert any('below requested cap' in s.message for s in rig.statuses('dvl/driver'))


def test_dvl_hold_reset_bad_packets_and_reconnect(rig_factory):
    rig = rig_factory('dvl_fused', sim_args=['yaw_rate:=0.0'])
    rig.fault('sim_pause_dr', 2.5)
    rig.fault('sim_pause_velocity', 2.5)
    time.sleep(1.4)
    position = rig.messages[-1].pose.pose.position.x
    time.sleep(.4)
    assert abs(rig.messages[-1].pose.pose.position.x-position) < .005
    time.sleep(1.)
    rig.fault('sim_malformed')
    old = len(rig.messages)
    wait_for(lambda: len(rig.messages) > old+5)
    from std_srvs.srv import Trigger
    reset = rig.rospy.ServiceProxy('/dvl_odometry/reset', Trigger)
    before = len(rig.messages)
    assert reset().success
    wait_for(lambda: len(rig.messages) > before+5)
    assert rig.messages[-1].pose.pose.position.x < .2
    time.sleep(2.)
    before_x = rig.messages[-1].pose.pose.position.x
    rig.fault('sim_dropout')
    time.sleep(2.)
    assert rig.messages[-1].pose.pose.position.x > before_x+.25  # no automatic reconnect reset


def test_dvl_fused_low_rate_only_follows_device_reports(rig_factory):
    rig = rig_factory('dvl_fused', driver_args=['odom_rate:=2.0'])
    time.sleep(2.)
    assert 1.4 < measured_rate(rig.messages) <= 2.05
    stamps = [m.header.stamp.to_nsec() for m in rig.messages]
    assert len(stamps) == len(set(stamps))


@pytest.mark.parametrize('roll,pitch,yaw_rate', [(0., 0., .1), (.35, -.25, -.1),
                                               (-.25, .35, 2.)])
def test_dvl_fused_estimates_body_angular_velocity(rig_factory, roll, pitch, yaw_rate):
    # The last case crosses the +/-pi yaw branch in about 1.6 seconds. A direct
    # Euler derivative would spike there and a world-z rate would miss x/y.
    rig = rig_factory('dvl_fused', sim_args=['roll:=%s' % roll, 'pitch:=%s' % pitch,
                                           'yaw_rate:=%s' % yaw_rate])
    from dvl_odometry.simulation import rpy_rotation
    expected = rpy_rotation(roll, pitch, 0.).T.dot([0., 0., yaw_rate])
    wait_for(lambda: angular_known(rig.messages[-1]))
    wait_for(lambda: rig.angular_valid and rig.angular_valid[-1].data)
    start = rig.rospy.Time.now().to_sec()
    time.sleep(3.)
    samples = [message for message in rig.messages if message.header.stamp.to_sec() > start]
    assert len(samples) > 45
    assert all(angular_known(message) for message in samples)
    estimates = np.array([angular_vector(message) for message in samples])
    # Receipt stamps carry scheduler jitter; allow five percent at the fast
    # wrap test, while still detecting a frame error or Euler-wrap spike.
    assert np.max(np.linalg.norm(estimates-expected, axis=1)) < max(.03, .05*abs(yaw_rate))
    covariances = [angular_covariance(message) for message in samples]
    assert all(np.linalg.eigvalsh(covariance).min() > 0. for covariance in covariances)
    assert all(np.isfinite(covariance).all() for covariance in covariances)


def test_dvl_fused_angular_velocity_invalidates_and_recovers(rig_factory):
    rig = rig_factory('dvl_fused', sim_args=['yaw_rate:=0.1'],
                      driver_args=['dr_timeout:=0.6', 'angular_timeout:=2.0'])
    wait_for(lambda: angular_known(rig.messages[-1]))

    rig.fault('sim_pause_dr', 1.6)
    time.sleep(.15)
    assert angular_known(rig.messages[-1])
    assert np.linalg.norm(angular_vector(rig.messages[-1])-[0., 0., .1]) < .02
    wait_for(lambda: not angular_known(rig.messages[-1]), timeout=2.)
    wait_for(lambda: not rig.angular_valid[-1].data, timeout=.3)
    assert np.array_equal(angular_vector(rig.messages[-1]), np.zeros(3))
    wait_for(lambda: angular_known(rig.messages[-1]), timeout=3.)
    wait_for(lambda: rig.angular_valid[-1].data, timeout=.3)
    assert np.linalg.norm(angular_vector(rig.messages[-1])-[0., 0., .1]) < .02
    # The independently configured angular timeout (2 s) cannot bridge a DR
    # timeout (0.6 s). Recovery anchors once, then needs a second new attitude.
    pose_stamps = [pose.header.stamp.to_sec() for pose in rig.poses]
    recovery_index = next(index for index in range(1, len(pose_stamps))
                          if pose_stamps[index]-pose_stamps[index-1] > .6)
    first_recovery, second_recovery = pose_stamps[recovery_index:recovery_index+2]
    recovery_messages = [message for message in rig.messages
                         if message.header.stamp.to_sec() >= first_recovery]
    assert any(not angular_known(message) and message.header.stamp.to_sec() < second_recovery
               for message in recovery_messages)
    assert next(message.header.stamp.to_sec() for message in recovery_messages
                if angular_known(message)) >= second_recovery

    # Explicit invalidity must clear the estimate immediately rather than
    # leaving a previously valid rate alive until its freshness timeout.
    from std_msgs.msg import Bool
    invalid = rig.rospy.Publisher('/dvl/dr_valid', Bool, queue_size=1)
    try:
        wait_for(lambda: invalid.get_num_connections() > 0)
        rig.fault('sim_pause_dr', 1.0)
        invalid.publish(False)
        wait_for(lambda: not angular_known(rig.messages[-1]), timeout=.3)
        wait_for(lambda: not rig.angular_valid[-1].data, timeout=.3)
        assert np.array_equal(angular_vector(rig.messages[-1]), np.zeros(3))
        wait_for(lambda: angular_known(rig.messages[-1]), timeout=2.)
    finally:
        invalid.unregister()

    # Reset changes the DR coordinate frame. The first new pose must be an
    # unknown-rate anchor, not a difference across the frame discontinuity.
    from std_srvs.srv import Trigger
    reset = rig.rospy.ServiceProxy('/dvl_odometry/reset', Trigger)
    stamp = rig.rospy.Time.now().to_sec()
    assert reset().success
    wait_for(lambda: any(message.header.stamp.to_sec() > stamp and
                         not angular_known(message) for message in rig.messages))
    wait_for(lambda: angular_known(rig.messages[-1]))
    samples = [message for message in rig.messages if message.header.stamp.to_sec() > stamp]
    assert max(np.linalg.norm(angular_vector(message)) for message in samples) < .15

    stamp = rig.rospy.Time.now().to_sec()
    rig.fault('sim_dropout')
    wait_for(lambda: not angular_known(rig.messages[-1]), timeout=2.)
    assert np.array_equal(angular_vector(rig.messages[-1]), np.zeros(3))
    wait_for(lambda: angular_known(rig.messages[-1]), timeout=4.)
    samples = [message for message in rig.messages if message.header.stamp.to_sec() > stamp]
    assert max(np.linalg.norm(angular_vector(message)) for message in samples) < .15


def test_dvl_raw_keeps_angular_velocity_unknown(rig_factory):
    rig = rig_factory('dvl_raw', sim_args=['yaw_rate:=0.2'])
    time.sleep(.5)
    assert all(not angular_known(message) for message in rig.messages)
    assert all(np.array_equal(angular_vector(message), np.zeros(3)) for message in rig.messages)


class PressureStream:
    """Synthetic external sensor on the MAVROS raw bridge (or a ROS pressure topic)."""
    def __init__(self, rospy, topic='/mavlink/from', raw=True):
        import threading
        from mavros_msgs.msg import Mavlink
        from sensor_msgs.msg import FluidPressure
        self.rospy, self.raw = rospy, raw
        self.publisher = rospy.Publisher(topic, Mavlink if raw else FluidPressure, queue_size=10)
        self.depth = 0.
        self.enabled = True
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        import struct
        from mavros_msgs.msg import Mavlink
        from sensor_msgs.msg import FluidPressure
        index = 0
        while not self.stop.wait(.05):
            if not self.enabled:
                continue
            index += 1
            pressure_pa = 100000.+1000.*9.80665*self.depth
            message = Mavlink() if self.raw else FluidPressure()
            message.header.stamp = self.rospy.Time.now()
            message.header.frame_id = 'pressure_link'
            if self.raw:
                message.magic, message.framing_status = 253, Mavlink.FRAMING_OK
                message.msgid, message.sysid, message.compid, message.len = 137, 1, 1, 14
                payload = struct.pack('<Iffh', index*50, pressure_pa/100., 0., 2000)+b'\0\0'
                message.payload64 = struct.unpack('<2Q', payload)
            else:
                message.fluid_pressure = pressure_pa
                message.variance = 10000.
            self.publisher.publish(message)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2.)
        self.publisher.unregister()


@pytest.fixture
def pressure_factory(ros):
    streams = []
    def factory(**kwargs):
        stream = PressureStream(ros[0], **kwargs)
        streams.append(stream)
        return stream
    yield factory
    for stream in streams:
        stream.close()


def test_pressure_mavlink_dive_depth_survives_wrong_dr_and_underwater_reset(rig_factory, pressure_factory):
    stream = pressure_factory()
    rig = rig_factory('dvl_fused', sim_args=['speed:=0', 'yaw_rate:=0'],
                      driver_args=['depth_source:=pressure', 'request_pressure_rate:=false',
                                   'surface_pressure:=100000'])
    time.sleep(.2)
    for i in range(1, 41):
        stream.depth = .05*i
        time.sleep(.075)
    time.sleep(.6)
    assert rig.messages[-1].pose.pose.position.z == pytest.approx(-2., abs=.05)
    assert abs(rig.poses[-1].pose.pose.position.z) < .01  # broken DR still reports zero
    assert abs(rig.messages[-1].pose.pose.position.x) < .01
    assert 18 < measured_rate(rig.messages) < 22
    assert rig.statuses('dvl/pressure_transport')[-1].level == 0
    assert rig.statuses('dvl/depth')[-1].level == 0
    assert rig.messages[-1].pose.covariance[14] < rig.poses[-1].pose.covariance[14]
    from std_srvs.srv import Trigger
    reset = rig.rospy.ServiceProxy('/dvl_odometry/reset', Trigger)
    assert reset().success
    count = len(rig.messages)
    wait_for(lambda: len(rig.messages) > count+5)
    assert rig.messages[-1].pose.pose.position.z == pytest.approx(-2., abs=.05)
    stream.enabled = False
    time.sleep(1.4)
    wait_for(lambda: rig.statuses('dvl/depth')[-1].level == 1, timeout=3.)
    assert rig.messages[-1].pose.pose.position.z < -1.8  # no switch back to the faulty DR z
    stream.enabled = True
    stream.depth = 2.5
    wait_for(lambda: abs(rig.messages[-1].pose.pose.position.z+2.5) < .05)
    wait_for(lambda: rig.statuses('dvl/depth')[-1].level == 0, timeout=3.)


def test_pressure_requires_measurement_and_supports_existing_fluid_pressure_topic(rig_factory, pressure_factory):
    rig = rig_factory('dvl_fused', sim_args=['speed:=0', 'yaw_rate:=0'], wait_for_odom=False,
                      driver_args=['depth_source:=pressure', 'pressure_input:=topic',
                                   'depth_topic:=/test/water_pressure', 'surface_pressure:=100000'])
    time.sleep(2.)
    assert len(rig.messages) == 0
    stream = pressure_factory(topic='/test/water_pressure', raw=False)
    stream.depth = 1.5
    wait_for(lambda: len(rig.messages) > 5)
    wait_for(lambda: abs(rig.messages[-1].pose.pose.position.z+1.5) < .05)
    stream.enabled = False
    rig.fault('sim_pause_dr', 4.)
    rig.fault('sim_pause_velocity', 4.)
    time.sleep(1.5)
    before = rig.messages[-1]
    time.sleep(.3)
    after = rig.messages[-1]
    assert after.pose.pose.position.z == pytest.approx(before.pose.pose.position.z, abs=.001)
    assert after.twist.covariance[14] >= 1e5
    assert after.pose.covariance[14] > before.pose.covariance[14]


@pytest.mark.parametrize('raw', [False, True])
def test_manual_surface_calibration_persists_across_underwater_restart(
        ros, rig_factory, pressure_factory, tmp_path, raw):
    from dvl_odometry.pressure_calibration import load_calibration, save_calibration
    topic = '/mavlink/from' if raw else '/test/calibrated_pressure'
    stream = pressure_factory(raw=raw, topic=topic)
    path = tmp_path/'surface.yaml'
    save_calibration(path, dict(units='Pa', surface_pressure=101000.))
    command = ['rosrun', 'dvl_odometry', 'calibrate_pressure.py', '--input', 'mavlink' if raw else 'topic',
               '--pressure-topic', topic, '--no-request-rate', '--samples', '10', '--timeout', '8',
               '--output', str(path)]
    result = subprocess.run(command, env=ros[1], capture_output=True, text=True, timeout=12.)
    assert result.returncode == 0, result.stdout+result.stderr
    assert load_calibration(str(path))['surface_pressure'] == pytest.approx(100000., abs=.02)
    before = path.read_bytes()
    # A failed manual attempt must preserve the previous successful calibration.
    failed = subprocess.run(command+['--input', 'topic', '--pressure-topic', '/test/absent_pressure',
                                    '--timeout', '.5'], env=ros[1], capture_output=True, text=True, timeout=5.)
    assert failed.returncode != 0
    assert path.read_bytes() == before
    stream.depth = 1.5
    args = ['depth_source:=pressure', 'request_pressure_rate:=false',
            'pressure_input:='+('mavlink' if raw else 'topic'), 'depth_topic:=/dvl/pressure' if raw
            else 'depth_topic:='+topic, 'pressure_calibration_file:='+str(path)]
    rig = rig_factory('dvl_fused', sim_args=['speed:=0', 'yaw_rate:=0'], driver_args=args)
    assert rig.messages[-1].pose.pose.position.z == pytest.approx(-1.5, abs=.05)
    driver = rig.processes[-1]
    os.killpg(driver.pid, signal.SIGINT)
    driver.wait(timeout=15.)
    stream.depth = 2.
    count = len(rig.messages)
    rig.start('restarted_driver', ['roslaunch', 'dvl_odometry', 'dvl_odometry.launch',
                                  'mode:=dvl_fused', 'ip:=127.0.0.1', 'port:=%d' % rig.port]+args)
    wait_for(lambda: len(rig.messages) >= count+5, timeout=15.)
    assert rig.messages[-1].pose.pose.position.z == pytest.approx(-2., abs=.05)
    assert path.read_bytes() == before


def test_missing_saved_surface_reference_fails_without_auto_calibration(
        rig_factory, pressure_factory, tmp_path):
    stream = pressure_factory(raw=False, topic='/test/uncalibrated_pressure')
    stream.depth = 2.
    path = tmp_path/'missing_surface.yaml'
    rig = rig_factory('dvl_fused', wait_for_odom=False,
                      driver_args=['depth_source:=pressure', 'pressure_input:=topic',
                                   'depth_topic:=/test/uncalibrated_pressure',
                                   'pressure_calibration_file:='+str(path)])
    wait_for(lambda: rig.processes[-1].poll() is not None, timeout=15.)
    assert not rig.messages
    assert not path.exists()
    assert 'calibrate_pressure.py' in rig.logs[-1][0].read_text()


class VelocityRig(Rig):
    """Real TCP driver and bridge, with only the MAVROS connection flag simulated."""
    def __init__(self, ros, reuse_driver=False, rate=10.):
        from diagnostic_msgs.msg import DiagnosticArray
        from mavros_msgs.msg import Mavlink, State
        from std_msgs.msg import Bool
        self.rospy, self.env, self.directory = ros
        self.messages, self.diagnostics, self.reset_flags = [], [], []
        self.processes, self.logs = [], []
        self.subscribers = [
            self.rospy.Subscriber('/mavlink/to', Mavlink, self.messages.append, queue_size=100),
            self.rospy.Subscriber('/diagnostics', DiagnosticArray, self.diagnostics.append, queue_size=100),
            self.rospy.Subscriber('/dvl/resetting', Bool, self.reset_flags.append, queue_size=10)]
        self.state_pub = self.rospy.Publisher('/mavros/state', State, queue_size=1, latch=True)
        self.fcu_connected = True
        self.state_timer = self.rospy.Timer(self.rospy.Duration(.05), lambda _: self.state_pub.publish(
            State(connected=self.fcu_connected)))
        self.port = free_port()
        self.start('velocity_sim', ['roslaunch', 'dvl_odometry', 'dvl_simulator.launch',
                                   'port:=%d' % self.port, 'velocity_rate:=%s' % rate])
        if reuse_driver:
            self.start('existing_velocity_driver', ['rosrun', 'dvl_odometry', 'dvl_velocity_node.py',
                       '_ip:=127.0.0.1', '_port:=%d' % self.port, '_reset_on_start:=false'])
        self.start('velocity_bridge', ['roslaunch', 'dvl_odometry', 'dvl_to_mavros.launch',
                   'ip:=127.0.0.1', 'port:=%d' % self.port,
                   'start_driver:='+str(not reuse_driver).lower(),
                   'send_position:=false', 'reset_on_start:=false'])
        wait_for(lambda: len(self.messages) >= 5, timeout=15.)

    def close(self):
        if hasattr(self, 'state_timer'):
            self.state_timer.shutdown()
            self.state_pub.unregister()
        super().close()


@pytest.fixture
def velocity_rig_factory(ros):
    rigs = []
    def factory(**kwargs):
        rig = VelocityRig.__new__(VelocityRig)
        rigs.append(rig)
        rig.__init__(ros, **kwargs)
        return rig
    yield factory
    for rig in reversed(rigs):
        rig.close()


def decode_packet(message):
    from mavros.mavlink import convert_to_bytes
    from pymavlink.dialects.v20 import ardupilotmega
    return ardupilotmega.MAVLink(None).parse_char(bytes(convert_to_bytes(message)))


def test_pose_bridge_realigns_dr_axes_after_reset(ros):
    from diagnostic_msgs.msg import DiagnosticArray
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from mavros_msgs.msg import Mavlink, State
    from sensor_msgs.msg import Imu
    from std_msgs.msg import Bool

    rig = Rig.__new__(Rig)
    rig.rospy, rig.env, rig.directory = ros
    rig.messages, rig.diagnostics, rig.processes, rig.logs = [], [], [], []
    rig.subscribers = [
        rig.rospy.Subscriber('/mavlink/to', Mavlink, rig.messages.append, queue_size=10),
        rig.rospy.Subscriber('/diagnostics', DiagnosticArray, rig.diagnostics.append, queue_size=10)]
    attitude = rig.rospy.Publisher('/mavros/imu/data', Imu, queue_size=1)
    pose = rig.rospy.Publisher('/dvl/dead_reckoning', PoseWithCovarianceStamped, queue_size=1)
    state = rig.rospy.Publisher('/mavros/state', State, queue_size=1, latch=True)
    flags = {name: rig.rospy.Publisher('/dvl/'+name, Bool, queue_size=1, latch=True)
             for name in ('connected', 'dr_valid', 'resetting')}
    publishers = [attitude, pose, state, *flags.values()]

    def sample(enu_yaw=None):
        stamp = rig.rospy.Time.now()
        if enu_yaw is not None:
            message = Imu()
            message.header.stamp = stamp
            message.orientation.z = np.sin(enu_yaw/2.)
            message.orientation.w = np.cos(enu_yaw/2.)
            attitude.publish(message)
            time.sleep(.05)
        message = PoseWithCovarianceStamped()
        message.header.stamp = stamp
        message.pose.pose.orientation.w = 1.
        message.pose.pose.position.x = 2.
        message.pose.covariance = (np.eye(6)*.01).ravel().tolist()
        pose.publish(message)

    def resetting(expected):
        statuses = rig.statuses('dvl/fcu_velocity')
        return statuses and any(pair.key == 'resetting' and pair.value == str(expected)
                                for pair in statuses[-1].values)

    try:
        state.publish(State(connected=True))
        flags['connected'].publish(True)
        flags['dr_valid'].publish(True)
        flags['resetting'].publish(False)
        rig.start('pose_bridge', ['roslaunch', 'dvl_odometry', 'dvl_to_mavros.launch',
                                 'start_driver:=false', 'gps_anchor:=false'])
        wait_for(lambda: all(publisher.get_num_connections() for publisher in publishers))
        wait_for(lambda: resetting(False))
        sample()
        time.sleep(.15)
        assert not rig.messages

        sample(np.pi/2.)  # FC faces north in ENU, while native DR faces local +X.
        wait_for(lambda: len(rig.messages) == 1)
        first = decode_packet(rig.messages[-1])
        assert first.get_msgId() == 102
        assert (first.x, first.y) == pytest.approx((2., 0.), abs=1e-6)
        sample(0.)  # The initial frame must stay fixed within the DR epoch.
        wait_for(lambda: len(rig.messages) == 2)
        assert decode_packet(rig.messages[-1]).x == pytest.approx(2.)

        flags['resetting'].publish(True)
        wait_for(lambda: resetting(True))
        flags['resetting'].publish(False)
        wait_for(lambda: resetting(False))
        sample(0.)  # FC now faces east and the new DR frame is reset to +X.
        wait_for(lambda: len(rig.messages) == 3)
        after = decode_packet(rig.messages[-1])
        assert (after.x, after.y) == pytest.approx((0., 2.), abs=1e-6)
        assert after.reset_counter == (first.reset_counter+1) % 256
    finally:
        for publisher in publishers:
            publisher.unregister()
        rig.close()


@pytest.mark.parametrize('reuse_driver', [False, True])
def test_velocity_bridge_driver_ownership_and_no_pose_yaw(velocity_rig_factory, reuse_driver):
    rig = velocity_rig_factory(reuse_driver=reuse_driver)
    assert rig.reset_flags and not any(flag.data for flag in rig.reset_flags)
    assert not any(message.msgid != 11011 for message in rig.messages)
    for envelope in rig.messages[-4:]:
        message = decode_packet(envelope)
        assert message.angle_delta == [0., 0., 0.]
        np.testing.assert_allclose(np.array(message.position_delta)/(message.time_delta_usec*1e-6),
                                   [.3, 0., 0.], atol=1e-5)
        assert envelope.magic == 253 and envelope.sysid == 1 and envelope.compid == 197
    rig.fault('sim_invalid', 1.8)
    time.sleep(.25)
    count = len(rig.messages)
    time.sleep(.5)
    assert len(rig.messages) == count  # No zero velocity / stale repetition during lost lock.
    wait_for(lambda: len(rig.messages) >= count+3)
    assert max(decode_packet(m).time_delta_usec for m in rig.messages[count:]) < 1000000
    rig.fcu_connected = False
    time.sleep(.25)
    count = len(rig.messages)
    time.sleep(.4)
    assert len(rig.messages) == count
    rig.fcu_connected = True
    wait_for(lambda: len(rig.messages) >= count+3)
    if not reuse_driver:
        from std_srvs.srv import Trigger
        assert rig.rospy.ServiceProxy('/dvl_driver/reset_dead_reckoning', Trigger)().success
        wait_for(lambda: any(flag.data for flag in rig.reset_flags))
        wait_for(lambda: not rig.reset_flags[-1].data)
        count = len(rig.messages)
        wait_for(lambda: len(rig.messages) >= count+3)
        assert all(decode_packet(m).time_delta_usec < 1000000 for m in rig.messages[count:])
        rig.fault('sim_dropout')
        time.sleep(.2)
        count = len(rig.messages)
        time.sleep(.4)
        assert len(rig.messages) == count
        wait_for(lambda: len(rig.messages) >= count+3)


def test_velocity_bridge_rejects_bad_timestamps_frames_and_queued_reset_samples(ros):
    from geometry_msgs.msg import TwistWithCovarianceStamped
    from mavros_msgs.msg import Mavlink, State
    from std_msgs.msg import Bool
    rig = Rig.__new__(Rig)
    rig.rospy, rig.env, rig.directory = ros
    rig.messages, rig.processes, rig.logs, rig.subscribers = [], [], [], []
    publishers = []
    try:
        rig.subscribers.append(rig.rospy.Subscriber('/mavlink/to', Mavlink, rig.messages.append,
                                                   queue_size=100))
        velocity = rig.rospy.Publisher('/dvl/velocity', TwistWithCovarianceStamped, queue_size=1)
        state = rig.rospy.Publisher('/mavros/state', State, queue_size=1, latch=True)
        flags = {name: rig.rospy.Publisher('/dvl/'+name, Bool, queue_size=1, latch=True)
                 for name in ('connected', 'velocity_valid', 'resetting')}
        publishers = [velocity, state, *flags.values()]
        state.publish(State(connected=True))
        for name, publisher in flags.items():
            publisher.publish(name != 'resetting')
        rig.start('manual_velocity_bridge', ['roslaunch', 'dvl_odometry', 'dvl_to_mavros.launch',
                                            'start_driver:=false'])
        wait_for(lambda: all(publisher.get_num_connections() for publisher in publishers))
        time.sleep(.2)

        def sample(stamp=None, frame='base_link'):
            message = TwistWithCovarianceStamped()
            message.header.stamp = rig.rospy.Time.now() if stamp is None else stamp
            message.header.frame_id = frame
            message.twist.twist.linear.x = .4
            message.twist.covariance = (np.eye(6)*.01).ravel().tolist()
            velocity.publish(message)
            time.sleep(.08)
            return message.header.stamp

        stamp = sample()
        assert not rig.messages  # The first sample never becomes a velocity observation.
        sample()
        wait_for(lambda: len(rig.messages) == 1)
        sample(stamp)  # Older than the last accepted observation.
        sample(rig.messages[-1].header.stamp)  # Duplicate.
        assert len(rig.messages) == 1
        for args in [dict(frame='odom'),
                     dict(stamp=rig.rospy.Time.now()-rig.rospy.Duration(2.)),
                     dict(stamp=rig.rospy.Time.now()+rig.rospy.Duration(2.))]:
            count = len(rig.messages)
            sample(**args)
            sample()
            assert len(rig.messages) == count  # Each rejection breaks the baseline.
            sample()
            wait_for(lambda: len(rig.messages) == count+1)

        before_reset = rig.rospy.Time.now()
        flags['resetting'].publish(True)
        time.sleep(.15)
        count = len(rig.messages)
        sample()
        assert len(rig.messages) == count
        flags['resetting'].publish(False)
        time.sleep(.15)
        sample(before_reset)  # A queued pre-reset packet must not become the new baseline.
        sample()
        assert len(rig.messages) == count
        sample()
        wait_for(lambda: len(rig.messages) == count+1)
        assert decode_packet(rig.messages[-1]).time_delta_usec < 200000
    finally:
        for publisher in publishers:
            publisher.unregister()
        rig.close()


def test_velocity_bridge_two_hz_is_not_resampled_and_silence_stays_silent(velocity_rig_factory):
    rig = velocity_rig_factory(rate=2.)
    time.sleep(1.6)
    assert 1.7 < measured_rate(rig.messages) < 2.3
    stamps = [message.header.stamp.to_nsec() for message in rig.messages]
    assert len(stamps) == len(set(stamps))
    assert all(400000 < decode_packet(m).time_delta_usec < 700000 for m in rig.messages)
    wait_for(lambda: any('below' in s.message for s in rig.statuses('dvl/fcu_velocity')))
    rig.fault('sim_pause_velocity', 2.5)
    time.sleep(.3)
    count = len(rig.messages)
    time.sleep(1.3)
    assert len(rig.messages) == count
    wait_for(lambda: len(rig.messages) >= count+2)
    assert all(decode_packet(m).time_delta_usec < 1000000 for m in rig.messages[count:])


@pytest.fixture
def sitl_velocity_factory(ros, tmp_path):
    from pathlib import Path
    from sitl_velocity_support import SitlVelocityRig
    binary = Path(os.environ.get('ARDUSUB_SITL_BINARY', '~/ardupilot/build/sitl/bin/ardusub')).expanduser()
    if not binary.is_file():
        pytest.skip('set ARDUSUB_SITL_BINARY to the local ArduSub 4.2.0-dev SITL binary')
    rigs = []
    def create(**kwargs):
        rig = SitlVelocityRig.__new__(SitlVelocityRig)
        rigs.append(rig)
        rig.__init__(ros, binary, tmp_path/('sitl-%d' % len(rigs)), **kwargs)
        return rig
    yield create
    for rig in reversed(rigs):
        rig.close()


def test_sitl_velocity_only_without_gps_turn_dive_and_lost_lock(sitl_velocity_factory):
    from pymavlink.dialects.v20 import ardupilotmega as mav
    rig = sitl_velocity_factory()
    assert any('relative aiding' in text.lower() for text in rig.texts)
    rig.arm()
    start_truth, start_estimate, _ = rig.snapshot()
    rig.manual = (250, 0, 500, 0)
    time.sleep(5.)
    truth, estimate, state = rig.snapshot()
    assert np.linalg.norm(truth-start_truth) > .25
    assert np.linalg.norm((estimate-start_estimate)-(truth-start_truth)) < .6
    rig.manual = (200, 0, 400, 200)
    yaw_start = state.yaw
    time.sleep(5.)
    truth, estimate, state = rig.snapshot()
    assert abs(state.yaw-yaw_start) > .15
    assert np.linalg.norm((estimate-start_estimate)-(truth-start_truth)) < 1.
    assert rig.odom[-1].pose.pose.position.z < -.1
    rig.manual = (0, 0, 500, 0)
    rig.enable_dvl(False)
    time.sleep(1.2)
    assert any(status.name == 'dvl/fcu_velocity' and status.level == 1
               for array in rig.diagnostics[-15:] for status in array.status)
    rig.enable_dvl(True)
    time.sleep(1.2)
    assert rig.latest['EKF_STATUS_REPORT'].flags & mav.EKF_POS_HORIZ_REL
    low_rate_start = time.monotonic()
    rig.dvl_rate = 2.
    time.sleep(6.)
    statuses = [status for array in rig.diagnostics[-10:] for status in array.status
                if status.name == 'dvl/fcu_velocity']
    values = dict((value.key, value.value) for value in statuses[-1].values)
    assert 1.7 < float(values['output_hz']) < 2.3
    assert statuses[-1].level == 1 and 'below' in statuses[-1].message
    health = [bool(message.onboard_control_sensors_health & mav.MAV_SYS_STATUS_SENSOR_VISION_POSITION)
              for when, message in rig.sensor_health if when > low_rate_start+1.]
    # At 2 Hz the firmware's 300 ms visual-odometry health timeout actually expires.
    assert set(health) == {False, True}


def test_sitl_gps_position_with_dvl_velocity_gps_loss_and_recovery(sitl_velocity_factory):
    rig = sitl_velocity_factory(gps=True)
    from pymavlink.dialects.v20 import ardupilotmega as mav
    wait_for(lambda: ('EKF_STATUS_REPORT' in rig.latest and
                     rig.latest['EKF_STATUS_REPORT'].flags & mav.EKF_POS_HORIZ_ABS), timeout=40.)
    rig.arm()
    rig.manual = (200, 0, 500, 0)
    time.sleep(3.)
    rig.set_param('SIM_GPS_DISABLE', 1.)
    rig.set_param('EK3_SRC1_POSXY', 0.)
    wait_for(lambda: not (rig.latest['EKF_STATUS_REPORT'].flags & mav.EKF_POS_HORIZ_ABS), timeout=20.)
    assert rig.latest['EKF_STATUS_REPORT'].flags & mav.EKF_POS_HORIZ_REL
    rig.set_param('SIM_GPS_DISABLE', 0.)
    wait_for(lambda: rig.latest.get('GPS_RAW_INT') and rig.latest['GPS_RAW_INT'].fix_type >= 3,
             timeout=25.)
    rig.set_param('EK3_SRC1_POSXY', 3.)
    wait_for(lambda: rig.latest['EKF_STATUS_REPORT'].flags & mav.EKF_POS_HORIZ_ABS, timeout=25.)


def test_sitl_combined_dvl_position_and_velocity_turn(sitl_velocity_factory):
    rig = sitl_velocity_factory(external_position=True)
    wait_for(lambda: any(status.name == 'dvl/fcu_velocity' and
                         any(value.key == 'pose_sent' and int(value.value) > 5 for value in status.values)
                         for array in rig.diagnostics for status in array.status), timeout=15.)
    rig.arm()
    start_truth, start_estimate, _ = rig.snapshot()
    rig.manual = (250, 0, 500, 0)
    time.sleep(4.)
    rig.manual = (200, 120, 500, 350)
    time.sleep(5.)
    truth, estimate, state = rig.snapshot()
    assert np.linalg.norm(truth-start_truth) > .5
    assert abs(state.yaw) > .2
    assert np.linalg.norm((estimate-start_estimate)-(truth-start_truth)) < .7
