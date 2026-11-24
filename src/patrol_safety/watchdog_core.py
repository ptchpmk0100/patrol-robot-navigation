"""Watchdog decision logic (ticket 37), no ROS. Two independent reasons to stop the robot:
  1. a critical process is gone (a node died);
  2. a critical sensor stream is stale (the LiDAR gap).
A process death is a hard fault: the robot is held stopped for as long as the process is gone (nothing resumes by itself).
A sensor gap is a soft fault: the robot is held stopped while the stream is stale and released `resume_after_s` after it is fresh again, so a
short LiDAR gap pauses the mission instead of ending it. Every change is returned as an event for the log."""
from dataclasses import dataclass, field


@dataclass
class Watchdog:
    processes: list                    # names of the critical processes (matched against the running process names)
    streams: dict                      # stream name -> maximum age in seconds before it counts as stale
    resume_after_s: float = 1.0
    process_grace_s: float = 0.3       # a process must be missing this long before it counts as dead (a restart blip is not a death)
    state: str = "ok"                  # ok | sensor_gap | node_dead
    events: list = field(default_factory=list)
    _missing_since: dict = field(default_factory=dict)
    _fresh_since: float = None
    _dead: set = field(default_factory=set)
    _seen: set = field(default_factory=set)             # a process is supervised only after it has been seen once (the stack is still starting)

    def update(self, now, running_processes, last_stream_times):
        """running_processes: set of names present now; last_stream_times: stream name -> time of the last message (None if never).
        Returns the state after this update ('ok' lets commands through, anything else stops the robot)."""
        for p in self.processes:
            if p in running_processes:
                self._seen.add(p)
                self._missing_since.pop(p, None)
            elif p not in self._seen:
                continue
            elif p not in self._missing_since:
                self._missing_since[p] = now
            elif now - self._missing_since[p] >= self.process_grace_s and p not in self._dead:
                self._dead.add(p)
                self.events.append({"t": now, "event": "node_dead", "name": p})
        stale = [s for s, limit in self.streams.items() if last_stream_times.get(s) is None or now - last_stream_times[s] > limit]
        new = self.state
        if self._dead:
            new = "node_dead"
        elif stale:
            new = "sensor_gap"
            self._fresh_since = None
        else:
            if self.state == "sensor_gap":
                self._fresh_since = self._fresh_since if self._fresh_since is not None else now
                new = "ok" if now - self._fresh_since >= self.resume_after_s else "sensor_gap"
            else:
                new = "ok"
        if new != self.state:
            self.events.append({"t": now, "event": "state", "from": self.state, "to": new, "stale": stale, "dead": sorted(self._dead)})
            self.state = new
        return self.state
