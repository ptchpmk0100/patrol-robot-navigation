"""Run a candidate command and measure it from outside: wall time and CPU time of the process and its children."""
import os
import resource
import subprocess
import sys
import time
from pathlib import Path


def run_measured(cmd, env=None, log_path=None, cap_s=3600.0):
    """Returns {"exit", "wall_s", "cpu_s", "timed_out"}. CPU is the delta of RUSAGE_CHILDREN, so run one command at a time."""
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    log = open(log_path, "w") if log_path else subprocess.DEVNULL
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    timed_out = False
    try:
        code = p.wait(timeout=cap_s)
    except subprocess.TimeoutExpired:
        p.kill()
        code = p.wait()
        timed_out = True
    wall = time.perf_counter() - t0
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    if log_path:
        log.close()
    return {"exit": code, "wall_s": wall, "cpu_s": cpu, "timed_out": timed_out}


def candidate_cmd(name, recording, out, root):
    """The command of one candidate (contract in run_candidate.py), run with the project's own python."""
    root = Path(root)
    return [str(root / ".venv" / "bin" / "python"), "-P", "-m", "patrol_bakeoff.run_candidate", name, "--recording", str(recording), "--out", str(out)]


def candidate_env(root):
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "LC_ALL")}
    env["PYTHONPATH"] = str(Path(root) / "src")
    return env
