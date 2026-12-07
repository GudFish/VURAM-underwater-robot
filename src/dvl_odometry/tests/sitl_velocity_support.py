"""Isolated ArduSub/MAVROS fixture; synthetic DVL uses SIM_STATE truth, never EKF output."""
from collections import deque
import math
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import threading
import time

import numpy as np
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import PoseWithCovarianceStamped, TwistWithCovarianceStamped
from mavros.mavlink import convert_to_bytes
from mavros_msgs.msg import Mavlink, State
from nav_msgs.msg import Odometry
from pymavlink.dialects.v20 import ardupilotmega as mav
from std_msgs.msg import Bool
from tf.transformations import quaternion_from_matrix

from dvl_odometry.core import rotation
from dvl_odometry.velocity_bridge import mavlink_fields
from dvl_odometry.pose_bridge import C_ENU_TO_NED, R_FLU_TO_FRD


def free_port():
    for port in random.sample(range(12000, 30000), 100):
        with socket.socket() as sock:
            try:
                sock.bind(('127.0.0.1', port))
                return port
            except OSError:
                continue
    raise RuntimeError('no free isolated SITL port')


def wait_for(predicate, timeout=30.):
    end = time.monotonic()+timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(.05)
    raise AssertionError('SITL condition timed out after %.1f s' % timeout)


class SitlVelocityRig:
    def __init__(self, ros, binary, directory, gps=False, external_position=False):
        self.rospy, self.env, _ = ros
        self.directory = directory
        self.directory.mkdir()
        self.processes, self.logs, self.subscribers = [], [], []
        self.timer = None
        self.lock = threading.RLock()
        self.send_lock = threading.Lock()
        self.decoder = mav.MAVLink(None)
        self.sender = mav.MAVLink(None, srcSystem=255, srcComponent=190)
        self.latest, self.texts, self.odom, self.diagnostics = {}, [], deque(maxlen=5000), []
        self.sensor_health = deque(maxlen=5000)
        self.truth = deque(maxlen=5000)
        self.ne = np.zeros(2)
        self.last_truth_time = None
        self.external_position = external_position
        self.dr_origin_rotation = None
        self.next_pose_time = -math.inf
        self.connected = self.dvl_enabled = False
        self.dvl_rate = 10.
        self.scheduled_dvl_rate = None
        self.next_dvl_time = -math.inf
        self.manual = (0, 0, 500, 0)
        self.last_heartbeat = -math.inf
        self.to_fc = self.rospy.Publisher('/mavlink/to', Mavlink, queue_size=20)
        self.velocity = self.rospy.Publisher('/dvl/velocity', TwistWithCovarianceStamped, queue_size=1)
        self.pose = self.rospy.Publisher('/dvl/dead_reckoning', PoseWithCovarianceStamped, queue_size=1)
        self.flags = {name: self.rospy.Publisher('/dvl/'+name, Bool, queue_size=1, latch=True)
                      for name in ('connected', 'velocity_valid', 'resetting', 'dr_valid')}
        self.subscribers.extend([
            self.rospy.Subscriber('/mavlink/from', Mavlink, self.receive, queue_size=200),
            self.rospy.Subscriber('/mavros/state', State, self.state, queue_size=5),
            self.rospy.Subscriber('/mavros/local_position/odom', Odometry, self.odom.append, queue_size=100),
            self.rospy.Subscriber('/diagnostics', DiagnosticArray, self.diagnostics.append, queue_size=100)])
        params = dict(EK3_ENABLE=1, EK2_ENABLE=0, AHRS_EKF_TYPE=3, VISO_TYPE=1, VISO_ORIENT=0,
                      VISO_POS_X=0, VISO_POS_Y=0, VISO_POS_Z=0, VISO_DELAY_MS=0,
                      EK3_SRC1_POSXY=6 if external_position else (3 if gps else 0), EK3_SRC1_VELXY=6,
                      EK3_SRC1_POSZ=1, EK3_SRC1_VELZ=0, EK3_SRC1_YAW=1, EK3_SRC_OPTIONS=0,
                      EK3_VIS_VERR_MIN=.1, EK3_VIS_VERR_MAX=.9,
                      SIM_GPS_DISABLE=0 if gps else 1, SIM_GPS2_DISABLE=1,
                      ARMING_CHECK=0, FS_GCS_ENABLE=0, FS_PILOT_INPUT=0, LOG_DISARMED=1)
        defaults = directory/'velocity.parm'
        defaults.write_text(''.join('%s %s\n' % item for item in params.items()))
        base = binary.parents[3]/'Tools'/'autotest'/'default_params'/'sub.parm'
        port = free_port()
        self.start('sitl', [str(binary), '--model', 'vectored', '--speedup', '1', '--wipe',
                   '--home=-35.363261,149.165230,0,0', '--base-port', str(free_port()),
                   '--rc-in-port', str(free_port()), '--sim-port-in', str(free_port()),
                   '--sim-port-out', str(free_port()), '--irlock-port', str(free_port()),
                   '--serial0', 'udpclient:127.0.0.1:%d' % port,
                   '--defaults', str(base)+','+str(defaults)])
        self.start('mavros', ['roslaunch', 'mavros', 'apm.launch',
                             'fcu_url:=udp://127.0.0.1:%d@' % port])
        self.start('bridge', ['roslaunch', 'dvl_odometry', 'dvl_to_mavros.launch', 'start_driver:=false',
                             'gps_anchor:=false' if external_position else 'gps_anchor:=true'])
        self.timer = self.rospy.Timer(self.rospy.Duration(.1), self.tick)
        wait_for(lambda: self.connected, timeout=30.)
        self.enable_dvl(True)
        for message_id, hz in ((108, 20.), (32, 20.), (31, 20.), (193, 10.), (24, 5.), (1, 10.)):
            self.command(mav.MAV_CMD_SET_MESSAGE_INTERVAL, message_id, 1e6/hz)
        self.send(self.sender.set_mode_encode(1, mav.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 19))
        wait_for(lambda: len(self.truth) >= 10 and len(self.odom) >= 5, timeout=30.)
        wait_for(lambda: any('fusing odometry' in text.lower() for text in self.texts), timeout=40.)

    def start(self, name, command):
        path = self.directory/(name+'.log')
        handle = open(path, 'w')
        self.logs.append((path, handle))
        self.processes.append(subprocess.Popen(command, cwd=self.directory, env=self.env,
                              stdout=handle, stderr=subprocess.STDOUT, start_new_session=True))

    def state(self, message):
        self.connected = message.connected

    def send(self, message):
        with self.send_lock:
            wire = message.pack(self.sender)
            self.sender.seq = (self.sender.seq+1) % 256
            output = Mavlink(**mavlink_fields(wire))
            output.header.stamp = self.rospy.Time.now()
            self.to_fc.publish(output)

    def command(self, command, *parameters):
        args = list(parameters)+[0.]*(7-len(parameters))
        self.send(self.sender.command_long_encode(1, 1, command, 0, *args))

    def set_param(self, name, value):
        self.send(self.sender.param_set_encode(1, 1, name.encode(), value, mav.MAV_PARAM_TYPE_REAL32))
        wait_for(lambda: ('PARAM_VALUE:'+name in self.latest and
                         abs(self.latest['PARAM_VALUE:'+name].param_value-value) < .001))

    def enable_dvl(self, enabled):
        self.dvl_enabled = enabled
        self.flags['connected'].publish(True)
        self.flags['resetting'].publish(False)
        self.flags['velocity_valid'].publish(enabled)
        self.flags['dr_valid'].publish(enabled and self.external_position)

    def tick(self, _event):
        if self.rospy.is_shutdown():
            return
        now = time.monotonic()
        if now-self.last_heartbeat >= 1.:
            self.last_heartbeat = now
            self.send(self.sender.heartbeat_encode(mav.MAV_TYPE_GCS, mav.MAV_AUTOPILOT_INVALID, 0, 0, 4))
        self.send(self.sender.manual_control_encode(1, *self.manual, 0))

    def receive(self, envelope):
        if envelope.framing_status != Mavlink.FRAMING_OK:
            return
        try:
            message = self.decoder.parse_char(bytes(convert_to_bytes(envelope)))
        except mav.MAVError:
            return
        if message is None or message.get_srcSystem() != 1:
            return
        now = time.monotonic()
        kind = message.get_type()
        with self.lock:
            self.latest[kind] = message
            if kind == 'SYS_STATUS':
                self.sensor_health.append((now, message))
            if kind == 'PARAM_VALUE':
                self.latest[kind+':'+message.param_id] = message
            if kind == 'STATUSTEXT':
                self.texts.append(message.text)
            if kind != 'SIM_STATE':
                return
            if self.last_truth_time is not None:
                self.ne += np.array([message.vn, message.ve])*(now-self.last_truth_time)
            self.last_truth_time = now
            self.truth.append((now, self.ne.copy(), message))
            if not self.dvl_enabled:
                return
            if self.scheduled_dvl_rate != self.dvl_rate:
                self.scheduled_dvl_rate = self.dvl_rate
                self.next_dvl_time = now
            if now < self.next_dvl_time:
                return
            # Fixed deadlines avoid accumulating SIM_STATE arrival jitter into
            # a slower synthetic sensor. Every publication still uses new truth.
            period = 1./self.dvl_rate
            if now-self.next_dvl_time >= period:
                self.next_dvl_time = now
            self.next_dvl_time += period
            rot = rotation([message.q2, message.q3, message.q4, message.q1])
            body_frd = rot.T.dot([message.vn, message.ve, message.vd])
            sample = TwistWithCovarianceStamped()
            sample.header.stamp = self.rospy.Time.now()
            sample.header.frame_id = 'base_link'
            (sample.twist.twist.linear.x, sample.twist.twist.linear.y,
             sample.twist.twist.linear.z) = body_frd*np.array([1., -1., -1.])
            sample.twist.covariance = (np.eye(6)*.01).ravel().tolist()
            self.velocity.publish(sample)
            if self.external_position and now >= self.next_pose_time:
                if now-self.next_pose_time >= .2:
                    self.next_pose_time = now
                self.next_pose_time += .2
                body_to_enu = C_ENU_TO_NED.T @ rot @ R_FLU_TO_FRD
                if self.dr_origin_rotation is None:
                    self.dr_origin_rotation = body_to_enu
                body_to_dr = self.dr_origin_rotation.T @ body_to_enu
                position = self.dr_origin_rotation.T @ [self.ne[1], self.ne[0], 0.]
                transform = np.eye(4)
                transform[:3, :3] = body_to_dr
                q = quaternion_from_matrix(transform)
                pose = PoseWithCovarianceStamped()
                pose.header.stamp = sample.header.stamp
                pose.header.frame_id = 'odom'
                pose.pose.pose.position.x, pose.pose.pose.position.y, pose.pose.pose.position.z = position
                (pose.pose.pose.orientation.x, pose.pose.pose.orientation.y,
                 pose.pose.pose.orientation.z, pose.pose.pose.orientation.w) = q
                pose.pose.covariance = (np.eye(6)*.01).ravel().tolist()
                self.pose.publish(pose)

    def arm(self):
        self.command(mav.MAV_CMD_COMPONENT_ARM_DISARM, 1., 21196.)
        wait_for(lambda: ('HEARTBEAT' in self.latest and
                         self.latest['HEARTBEAT'].base_mode & mav.MAV_MODE_FLAG_SAFETY_ARMED), timeout=15.)

    def snapshot(self):
        with self.lock:
            truth = self.truth[-1]
            position = self.odom[-1].pose.pose.position
            return truth[1].copy(), np.array([position.y, position.x]), truth[2]

    def close(self):
        if self.timer is not None:
            self.timer.shutdown()
        for process in reversed(self.processes):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=10.)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=3.)
        for sub in self.subscribers:
            sub.unregister()
        for publisher in (self.to_fc, self.velocity, self.pose, *self.flags.values()):
            publisher.unregister()
        for path, handle in self.logs:
            handle.close()
            print('\n'+str(path)+'\n'+path.read_text()[-5000:])
        print('SITL status:', self.texts[-40:])
