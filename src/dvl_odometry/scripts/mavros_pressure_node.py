#!/usr/bin/env python3
"""Expose a selected FC barometer as FluidPressure through the existing MAVROS link.

The default is sensor instance 1 (SCALED_PRESSURE2, 137), commonly the external
water pressure sensor. This is configurable, not automatic sensor discovery.
"""
import threading
from collections import deque

import rospy
from mavros_msgs.msg import Mavlink
from mavros_msgs.srv import MessageInterval
from sensor_msgs.msg import FluidPressure

from dvl_odometry.depth import scaled_pressure
from dvl_odometry.ros_support import Diagnostics, positive_param


class MavrosPressure:
    def __init__(self):
        self.message_id = int(rospy.get_param('~message_id', 137))
        if self.message_id not in (29, 137, 143):
            raise ValueError('message_id must be 29, 137, or 143')
        self.sysid = int(rospy.get_param('~sysid', 1))
        self.compid = int(rospy.get_param('~compid', 1))
        if not 0 <= self.sysid <= 255 or not 0 <= self.compid <= 255:
            raise ValueError('MAVLink system/component ids must be 0..255')
        self.rate = positive_param('pressure_rate', 10.)
        self.std = positive_param('pressure_std', 100.)
        self.publisher = rospy.Publisher(rospy.get_param('~pressure_topic', '/dvl/pressure'),
                                         FluidPressure, queue_size=20)
        self.diagnostics = Diagnostics('dvl/pressure_transport')
        self.times = deque(maxlen=100)
        self.errors = 0
        self.last_boot = None
        self.last_receive = None
        self.request_accepted = False
        rospy.Subscriber(rospy.get_param('~mavlink_topic', '/mavlink/from'), Mavlink,
                         self.on_message, queue_size=100)
        rospy.Timer(rospy.Duration(1.), self.diagnose)
        if rospy.get_param('~request_pressure_rate', True):
            threading.Thread(target=self.request_rate, daemon=True).start()
        rospy.logwarn('Pressure input selects MAVLink %d, sysid=%d compid=%d; verify this is the external water sensor',
                      self.message_id, self.sysid, self.compid)

    def on_message(self, message):
        if rospy.core.is_shutdown_requested():
            return
        try:
            decoded = scaled_pressure(message, self.message_id, self.sysid, self.compid)
            if decoded is None:
                return
            boot, pressure = decoded
            now = rospy.Time.now().to_sec()
            if self.last_boot is not None:
                delta = (boot-self.last_boot) & 0xffffffff
                # Accept a counter restart after a transport gap, but reject
                # duplicate/reordered packets on a healthy stream (wrap is OK).
                if delta == 0 or (delta >= 0x80000000 and now-self.last_receive < 1.):
                    return
            self.last_boot = boot
            self.last_receive = now
            output = FluidPressure()
            # The raw MAVROS envelope already uses host receive time. FC boot
            # milliseconds are not a ROS Unix timestamp and must not be used as one.
            output.header = message.header
            output.fluid_pressure, output.variance = pressure, self.std**2
            self.publisher.publish(output)
            self.times.append(now)
        except (ValueError, TypeError, OverflowError) as exc:
            self.errors += 1
            rospy.logwarn_throttle(5., 'Pressure MAVLink frame rejected: %s', exc)

    def request_rate(self):
        service = rospy.get_param('~message_interval_service', '/mavros/set_message_interval')
        while not rospy.is_shutdown():
            try:
                rospy.wait_for_service(service, timeout=1.)
                response = rospy.ServiceProxy(service, MessageInterval)(
                    message_id=self.message_id, message_rate=self.rate)
                if response.success:
                    self.request_accepted = True
                    return
                rospy.logwarn_throttle(10., 'FC rejected pressure message %d rate request', self.message_id)
            except (rospy.ROSException, rospy.ServiceException) as exc:
                rospy.logwarn_throttle(10., 'Waiting to request pressure telemetry: %s', exc)
            # Wall-clock waits keep this transport independent of simulated /clock.
            retry_wait = threading.Event()
            for _ in range(50):
                if rospy.is_shutdown():
                    return
                retry_wait.wait(.1)

    def diagnose(self, _event):
        now = rospy.Time.now().to_sec()
        times = [stamp for stamp in list(self.times) if 0 <= now-stamp < 5.]
        fresh = bool(times) and now-times[-1] <= 1.
        hz = (len(times)-1)/(times[-1]-times[0]) if len(times) > 1 else 0.
        self.diagnostics.send(0 if fresh else 1,
                              'selected pressure stream available' if fresh else 'waiting for selected pressure stream',
                              message_id=self.message_id, sysid=self.sysid, compid=self.compid,
                              actual_hz=round(hz, 2), requested_hz=self.rate,
                              request_accepted=self.request_accepted, errors=self.errors)


if __name__ == '__main__':
    rospy.init_node('mavros_pressure_node')
    MavrosPressure()
    rospy.spin()
