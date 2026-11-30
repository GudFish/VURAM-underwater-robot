#!/usr/bin/env python3
"""Manually sample water-surface pressure and atomically overwrite its YAML file.

Requires MAVROS, but does not require the DVL driver/odometry to be running.
"""
import argparse
from datetime import datetime, timezone
import math
import threading
import time

import rospy
from mavros_msgs.msg import Mavlink
from mavros_msgs.srv import MessageInterval
from sensor_msgs.msg import FluidPressure

from dvl_odometry.depth import scaled_pressure
from dvl_odometry.pressure_calibration import (
    SurfaceSampler, default_calibration_file, save_calibration)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', choices=['mavlink', 'topic'], default='mavlink')
    parser.add_argument('--mavlink-topic', default='/mavlink/from')
    parser.add_argument('--pressure-topic', default='/dvl/pressure', help='FluidPressure topic in Pa')
    parser.add_argument('--message-id', type=int, choices=[29, 137, 143], default=137)
    parser.add_argument('--sysid', type=int, default=1)
    parser.add_argument('--compid', type=int, default=1)
    parser.add_argument('--rate', type=float, default=10.)
    parser.add_argument('--no-request-rate', action='store_true')
    parser.add_argument('--message-interval-service', default='/mavros/set_message_interval')
    parser.add_argument('--samples', type=int, default=100)
    parser.add_argument('--timeout', type=float, default=60., help='total wall-clock seconds')
    parser.add_argument('--max-gap', type=float, default=1., help='freshness/maximum sample gap seconds')
    parser.add_argument('--max-std', type=float, default=300., help='maximum sample standard deviation in Pa')
    parser.add_argument('--pressure-std', type=float, default=100., help='measurement noise floor in Pa')
    parser.add_argument('--output', default=None, help='default: dvl_odometry/config/pressure_calibration.yaml')
    return parser.parse_args(rospy.myargv()[1:])


def calibrate(args):
    sampler = SurfaceSampler(args.samples, args.max_gap, args.max_std)
    if not all(math.isfinite(v) and v > 0 for v in (args.timeout, args.rate, args.pressure_std)):
        raise ValueError('timeout, rate and pressure_std must be finite and positive')
    if not 0 <= args.sysid <= 255 or not 0 <= args.compid <= 255:
        raise ValueError('sysid and compid must be 0..255')
    output = args.output or default_calibration_file()
    done = threading.Event()
    lock = threading.Lock()
    start_stamp = rospy.Time.now().to_sec()
    last_boot, last_receive = None, None

    def observe(message):
        nonlocal last_boot, last_receive
        with lock:
            if done.is_set():
                return
            try:
                now = rospy.Time.now().to_sec()
                stamp = message.header.stamp.to_sec()
                if not math.isfinite(stamp) or stamp <= 0 or stamp < start_stamp or not 0 <= now-stamp <= args.max_gap:
                    return
                if args.input == 'mavlink':
                    decoded = scaled_pressure(message, args.message_id, args.sysid, args.compid)
                    if decoded is None:
                        return
                    boot, pressure = decoded
                    if last_boot is not None:
                        delta = (boot-last_boot) & 0xffffffff
                        if delta == 0 or (delta >= 0x80000000 and now-last_receive < args.max_gap):
                            return
                    last_boot, last_receive = boot, now
                    variance = args.pressure_std**2
                else:
                    pressure, variance = message.fluid_pressure, message.variance
                    if not math.isfinite(variance) or variance < 0:
                        raise ValueError('invalid FluidPressure variance')
                    variance = max(variance, args.pressure_std**2)
                if sampler.add(stamp, pressure, variance):
                    done.set()
            except (ValueError, TypeError, OverflowError) as exc:
                rospy.logwarn_throttle(5., 'Calibration rejected pressure packet: %s', exc)

    stop_request = threading.Event()

    def request_rate():
        while not stop_request.is_set() and not rospy.is_shutdown():
            try:
                rospy.wait_for_service(args.message_interval_service, timeout=1.)
                response = rospy.ServiceProxy(args.message_interval_service, MessageInterval)(
                    message_id=args.message_id, message_rate=args.rate)
                if response.success:
                    return
                rospy.logwarn_throttle(5., 'FC rejected requested pressure telemetry rate')
            except (rospy.ROSException, rospy.ServiceException) as exc:
                rospy.logwarn_throttle(5., 'Waiting to request pressure telemetry: %s', exc)
            stop_request.wait(1.)

    topic = args.mavlink_topic if args.input == 'mavlink' else args.pressure_topic
    rospy.logwarn('Manual surface calibration: keep the selected WATER pressure sensor at the WATER SURFACE. '
                  'input=%s topic=%s message_id=%d samples=%d output=%s',
                  args.input, topic, args.message_id, args.samples, output)
    subscriber = rospy.Subscriber(topic, Mavlink if args.input == 'mavlink' else FluidPressure,
                                 observe, queue_size=100)
    if args.input == 'mavlink' and not args.no_request_rate:
        threading.Thread(target=request_rate, daemon=True).start()
    deadline = time.monotonic()+args.timeout
    try:
        while not done.wait(.1):
            if rospy.is_shutdown():
                raise ValueError('calibration interrupted; saved calibration unchanged')
            if time.monotonic() >= deadline:
                raise ValueError('calibration timed out (%d/%d samples); saved calibration unchanged'
                                 % (len(sampler.samples), args.samples))
        with lock:
            data = sampler.result()
        data.update(calibrated_at_utc=datetime.now(timezone.utc).isoformat(),
                    source=dict(input=args.input, topic=topic))
        if args.input == 'mavlink':
            data['source'].update(message_id=args.message_id, sysid=args.sysid, compid=args.compid)
        save_calibration(output, data)
        rospy.loginfo('Saved surface pressure %.3f Pa (std %.3f Pa, %d samples) to %s. '
                      'Restart dvl_odometry to load it.', data['surface_pressure'],
                      data['sample_std_pa'], data['sample_count'], output)
        return data
    finally:
        stop_request.set()
        subscriber.unregister()


if __name__ == '__main__':
    options = arguments()
    rospy.init_node('dvl_pressure_calibration', anonymous=True)
    try:
        calibrate(options)
    except (ValueError, OSError, rospy.ROSException) as error:
        rospy.logerr('%s', error)
        raise SystemExit(1)
