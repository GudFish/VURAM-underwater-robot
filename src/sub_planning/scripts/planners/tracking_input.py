"""Timestamped input snapshots for the two target-tracking planners."""
import math
import time
from typing import NamedTuple

import rospy


class Sample(NamedTuple):
    stamp: float
    received: float
    values: tuple


class TrackingInput:
    def __init__(self, timeout_param, default):
        self.timeout = float(rospy.get_param('~' + timeout_param, default))
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError(timeout_param + ' must be positive and finite')
        self.latest = None

    def update(self, header, values):
        # Replace the complete sample so the solver never sees half a callback.
        self.latest = Sample(header.stamp.to_sec(), time.monotonic(), values)

    def fresh(self, sample):
        return (sample is not None and sample.stamp > 0
                and 0 <= time.monotonic() - sample.received <= self.timeout
                and -.05 <= rospy.Time.now().to_sec() - sample.stamp <= self.timeout
                and all(map(math.isfinite, sample.values)))

    def read(self):
        sample = self.latest
        return sample if self.fresh(sample) else None


def quaternion_yaw(q):
    norm = math.hypot(q.x, q.y, q.z, q.w)
    if not math.isfinite(norm) or norm < 1e-9:
        return math.nan
    x, y, z, w = (value / norm for value in (q.x, q.y, q.z, q.w))
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def odometry_state(msg):
    pose = msg.pose.pose
    twist = msg.twist.twist
    # nav_msgs/Odometry expresses twist in the child (vehicle) frame.
    return (pose.position.x, pose.position.y, quaternion_yaw(pose.orientation),
            twist.linear.x, twist.linear.y, twist.angular.z)
