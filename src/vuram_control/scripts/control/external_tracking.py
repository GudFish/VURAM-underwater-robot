"""External world-frame references and controller-independent tracking steps."""
from contextlib import nullcontext
import threading
import time

import numpy as np
import rospy
from nav_msgs.msg import Odometry

from control.observation import build_obs, build_ref11
from control.telemetry import StreamMonitor
from utils.math3d import quat_normalize


class ExternalReference:
    """Cache a reference with both source-clock and receive-clock freshness.

    Reference position, orientation and linear velocity share ``frame_id``.
    Unlike vehicle odometry, reference twist is world-frame. Invalid packets
    latch a fault after arming, even if a good packet arrives before a tick.
    """

    def __init__(self, topic, frame_id, timeout=.5):
        if not np.isfinite(timeout) or timeout <= 0:
            raise ValueError('ref_timeout must be positive and finite')
        self.frame_id, self.timeout = frame_id, timeout
        self.stream = StreamMonitor('external reference')
        self._lock = threading.Lock()
        self._reference = None
        self._error = None
        self._armed = False
        self.sub = rospy.Subscriber(topic, Odometry, self._callback, queue_size=5)

    def _callback(self, msg):
        with self._lock:
            if self._armed and self._error:
                return
            try:
                if msg.header.frame_id != self.frame_id:
                    raise ValueError('external reference frame {!r} differs from {!r}'.format(
                        msg.header.frame_id, self.frame_id))
                p, q, v = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist.linear
                ref = build_ref11([p.x, p.y, p.z], [q.w, q.x, q.y, q.z],
                                  [v.x, v.y, v.z], msg.twist.twist.angular.z)
                norm = np.linalg.norm(ref[3:7])
                if not np.isfinite(ref).all() or not np.isfinite(norm) or norm < 1e-12:
                    raise ValueError('invalid external reference state/quaternion')
                ref[3:7] = quat_normalize(ref[3:7])
                self.stream.push(msg.header.stamp.to_sec(), time.monotonic())
                self._reference, self._error = ref, None
            except ValueError as exc:
                self._error = str(exc)

    def get(self, now, ros_now):
        with self._lock:
            reason = self._error or self.stream.freshness_reason(now, ros_now, self.timeout)
            return (None if self._reference is None else self._reference.copy()), reason

    def arm(self):
        with self._lock:
            self._armed = True

    def close(self):
        self.sub.unregister()


class ExternalTracker:
    """Continuous control/history, with no artificial laps or terminal actions."""

    def __init__(self, controller, spec):
        self.controller, self.spec = controller, spec
        self.history, self.previous = [], np.zeros(spec['a_dim'])
        self.step_index = 0

    def record(self, state, reference, publish, timing=None):
        measure = timing.measure if timing is not None else lambda phase: nullcontext()
        with measure('reference_observation'):
            obs = build_obs(state, reference, self.previous, self.spec['obs_layout'])
            context, width = self.controller.history_shape
            history = np.zeros((context, width), np.float32)
            if self.history:
                history[-len(self.history):] = self.history
        with measure('controller_step'):
            action = np.asarray(self.controller.step(obs, history, len(self.history)), dtype=float)
            if action.shape != (5,) or not np.isfinite(action).all():
                raise ValueError('controller must return five finite normalized wrench actions')
            action = np.clip(action, -1., 1.)
        with measure('command_publish'):
            publish(action)
        self.previous = action
        self.history.append(np.r_[state, action].astype(np.float32))
        self.history = self.history[-context:]
        self.step_index += 1
