"""The Gazebo boundary of the replay: a paused server stepped by hand (imported only by tools/check_replay.py).

Step replies are not trusted: on this machine a step request is sometimes answered False or not at all while the step still
happens (P1 found this; the settle pause makes it rare). The sim clock topic is the truth: a step is done when the clock moved.
"""
import threading
import time

from .core import ReplayError

# The step reply never arrives in this world (measured: every request with a 1000 ms timeout returned False after 1.00 s, while
# the clock had moved within 30 ms), so a long timeout only slows the replay by a factor of 20. The request is sent at once;
# the timeout only decides how long the call blocks.
REQUEST_TIMEOUT_MS = 5


class GzWorld:
    def __init__(self, world, dt, deadline_wall):
        from gz.msgs10.twist_pb2 import Twist
        from gz.msgs10.clock_pb2 import Clock
        from gz.transport13 import Node
        self.world, self.dt, self.deadline = world, dt, deadline_wall
        self._node, self._Twist = Node(), Twist
        self._t, self._lock, self.stalls = None, threading.Lock(), 0
        self._node.subscribe(Clock, f"/world/{world}/clock", self._on_clock)
        self._pub = self._node.advertise("/cmd_vel", Twist)

    def _on_clock(self, msg):
        with self._lock:
            self._t = msg.sim.sec + msg.sim.nsec * 1e-9

    def wait_ready(self, timeout_s):
        t0 = time.time()
        while self.now() is None:
            if time.time() - t0 > timeout_s:
                raise ReplayError(f"no clock from /world/{self.world}/clock after {timeout_s:.0f} s (the simulator did not start)")
            time.sleep(0.05)

    def now(self):
        with self._lock:
            return self._t

    def step(self, n):
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.world_control_pb2 import WorldControl
        target = self.now() + n * self.dt
        for _ in range(5):
            if time.time() > self.deadline:
                raise ReplayError("wall-clock cap reached during the replay")
            req = WorldControl()
            req.multi_step, req.pause = n, True
            self._node.request(f"/world/{self.world}/control", req, WorldControl, Boolean, REQUEST_TIMEOUT_MS)   # reply ignored on purpose
            t0 = time.time()
            while self.now() < target - 1e-6 and time.time() - t0 < 2.0:
                time.sleep(0.0005)
            if self.now() >= target - 1e-6:
                return
            self.stalls += 1
        raise ReplayError(f"the clock did not reach {target:.3f} after 5 step requests (it reads {self.now():.3f})")

    def publish(self, linear, angular):
        msg = self._Twist()
        msg.linear.x, msg.angular.z = linear, angular
        self._pub.publish(msg)

    def settle(self):
        time.sleep(0.010)
