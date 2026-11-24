#!/usr/bin/env python3
"""The sealed benchmark (ticket 39): a list of world seeds made once, a frozen and tagged stack, each stack on each world with repeats, run once.

  prepare  make the sealed seeds (outside the development ranges) and commit only their hash: .sealed/seeds.json (git-ignored) + benchmarks/sealed_commitment.json
  freeze   refuse a dirty tree, tag the stack (git tag sealed-stack-v1) and write .sealed/freeze.json
  run      refuse unless the tag exists and the stack files are unchanged since it, the seeds match the commitment and no attempt was made before;
           write the attempt marker FIRST (a crashed run is still an attempt), then run every stack on every sealed world with REPEATS repeats
           (tools/benchmark_dev.py), and write the head-to-head tables. The run is not repeated after seeing results.
  check    check-benchmark-sealed: exit nonzero if the tag is missing, the seeds changed, a stack's table is missing or has dropped runs
Stacks compared: the Nav2 baseline, the risk-aware planner plugin (ticket 32), the Voronoi patrol planner (ticket 34). A failed start counts as a failed run.
Output: outputs/sealed/<time>/<stack>/ (campaign folders, table.json, table.md), head_to_head_<stack>.md/json, summary.json.
"""
import argparse, hashlib, json, random, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
SEALED = ROOT / ".sealed"
SEEDS = SEALED / "seeds.json"
FREEZE = SEALED / "freeze.json"
MARKER = SEALED / "attempted.json"
COMMITMENT = ROOT / "benchmarks" / "sealed_commitment.json"
TAG = "sealed-stack-v1"
WORLDS, REPEATS, PARALLEL = 10, 5, 2
EXCLUDED = set(range(1, 10)) | set(range(100, 120)) | set(range(200, 210)) | set(range(300, 310))      # check seeds, dev worlds, scenario seeds
FROZEN_PATHS = ["src", "ros2_ws/src", "tools/benchmark_dev.py", "tools/run_world_once.py", "tools/sealed_benchmark.py", "acceptance"]
STACKS = {
    "baseline": [],
    "risk_planner": ["--command-extra=--launch-arg", f"--command-extra=nav_params:={ROOT / 'ros2_ws/src/patrol_sim/config/stack_risk_planner.yaml'}"],
    "voronoi": ["--command-extra=--voronoi"],
}


def git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True)


def seeds_hash(seeds):
    return hashlib.sha256(json.dumps(sorted(seeds)).encode()).hexdigest()


def prepare():
    if SEEDS.exists() or COMMITMENT.exists():
        sys.exit("sealed: the seeds or the commitment already exist; the list is made once")
    SEALED.mkdir(exist_ok=True)
    rng = random.Random(int(time.time_ns()))                 # not reproducible on purpose: nobody can regenerate the list from a recipe
    seeds = sorted(rng.sample([s for s in range(1000, 100000) if s not in EXCLUDED], WORLDS))
    SEEDS.write_text(json.dumps({"seeds": seeds, "worlds": WORLDS, "repeats": REPEATS}) + "\n")
    COMMITMENT.write_text(json.dumps({"schema": 1, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "worlds": WORLDS, "repeats": REPEATS,
                                      "seeds_sha256": seeds_hash(seeds), "stacks": list(STACKS), "tag": TAG,
                                      "note": "the seeds are stored in .sealed/seeds.json (not in git) and revealed in the results folder after the run"}, indent=1) + "\n")
    print(f"sealed: {WORLDS} seeds written to {SEEDS} (not shown); commitment {seeds_hash(seeds)[:16]} in {COMMITMENT}")


def tracked_dirty():
    return git("status", "--porcelain", "--untracked-files=no").stdout.strip()


def freeze():
    if not COMMITMENT.exists() or not SEEDS.exists():
        sys.exit("sealed: run prepare first")
    if tracked_dirty():
        sys.exit("sealed: commit everything first; a dirty tree cannot be frozen:\n" + tracked_dirty())
    if git("rev-parse", "-q", "--verify", f"refs/tags/{TAG}").returncode == 0:
        sys.exit(f"sealed: the tag {TAG} exists; the stack is frozen once")
    if git("ls-files", "--error-unmatch", "benchmarks/sealed_commitment.json").returncode != 0:
        sys.exit("sealed: commit benchmarks/sealed_commitment.json before freezing (the commitment must precede the run)")
    head = git("rev-parse", "HEAD").stdout.strip()
    r = git("tag", "-a", TAG, "-m", f"sealed benchmark: stack frozen at {head}")
    if r.returncode != 0:
        sys.exit(f"sealed: tagging failed: {r.stderr}")
    FREEZE.write_text(json.dumps({"tag": TAG, "commit": head, "frozen": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    print(f"sealed: stack frozen at {head[:10]} with tag {TAG}")


def preflight():
    problems = []
    if MARKER.exists():
        problems.append(f"the sealed run was already attempted ({MARKER}); it runs once")
    if not FREEZE.exists() or git("rev-parse", "-q", "--verify", f"refs/tags/{TAG}").returncode != 0:
        problems.append(f"the stack is not frozen (no tag {TAG})")
    else:
        if git("diff", "--quiet", TAG, "HEAD", "--", *FROZEN_PATHS).returncode != 0:
            problems.append(f"the stack files changed since the tag {TAG}")
    if tracked_dirty():
        problems.append("the working tree has uncommitted changes")
    if not SEEDS.exists():
        problems.append("no sealed seeds")
    elif seeds_hash(json.loads(SEEDS.read_text())["seeds"]) != json.loads(COMMITMENT.read_text())["seeds_sha256"]:
        problems.append("the seeds do not match the commitment")
    return problems


def run():
    problems = preflight()
    if problems:
        sys.exit("sealed: refusing to run:\n  " + "\n  ".join(problems))
    seeds = json.loads(SEEDS.read_text())["seeds"]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = ROOT / "outputs" / "sealed" / stamp
    out.mkdir(parents=True)
    MARKER.write_text(json.dumps({"started": stamp, "out": str(out), "tag": TAG}) + "\n")      # first: a crashed run still counts
    (out / "seeds.json").write_text(json.dumps({"seeds": seeds, "sha256": seeds_hash(seeds)}) + "\n")
    codes = {}
    for name, extra in STACKS.items():
        cmd = ["python3", str(ROOT / "tools" / "benchmark_dev.py"), "--seed-list", ",".join(map(str, seeds)), "--repeats", str(REPEATS), "--parallel", str(PARALLEL),
               "--min-worlds", str(WORLDS), "--out", str(out / name), *extra]
        print(f"sealed: stack {name} ...", flush=True)
        codes[name] = subprocess.run(cmd).returncode
    summary = report(out, seeds)
    summary["exit_codes"] = codes
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"sealed: results in {out}")
    return 0


def report(out, seeds):
    from patrol_h2h.compare import compare, markdown
    tables = {n: json.loads((out / n / "table.json").read_text()) for n in STACKS if (out / n / "table.json").exists()}
    summary = {"seeds_sha256": seeds_hash(seeds), "stacks": {}}
    for n, t in tables.items():
        summary["stacks"][n] = {k: t["total"][k] for k in ("runs", "passed_runs", "failed_starts", "aborted", "failed", "worlds_passed", "run_pass_rate",
                                                              "mission_time_moving_median", "mission_time_moving_worst", "min_clearance_worst", "collisions_total")}
    if "baseline" in tables:
        for n in tables:
            if n == "baseline":
                continue
            c = compare(tables["baseline"], tables[n])
            (out / f"head_to_head_{n}.json").write_text(json.dumps(c, indent=1) + "\n")
            (out / f"head_to_head_{n}.md").write_text(markdown(c, n))
            summary["stacks"][n]["against_baseline"] = c["total"]
    return summary


def check():
    problems = []
    if git("rev-parse", "-q", "--verify", f"refs/tags/{TAG}").returncode != 0:
        problems.append(f"the tag {TAG} is missing")
    com = json.loads(COMMITMENT.read_text()) if COMMITMENT.exists() else None
    if com is None:
        problems.append("benchmarks/sealed_commitment.json is missing")
    if not MARKER.exists():
        problems.append("the sealed run has not been made (no attempt marker)")
    else:
        out = Path(json.loads(MARKER.read_text())["out"])
        sj = out / "seeds.json"
        if com and (not sj.exists() or json.loads(sj.read_text())["sha256"] != com["seeds_sha256"]):
            problems.append("the seeds of the run do not match the commitment (the seeds changed)")
        if SEEDS.exists() and com and seeds_hash(json.loads(SEEDS.read_text())["seeds"]) != com["seeds_sha256"]:
            problems.append("the sealed seed file no longer matches the commitment")
        for n in STACKS:
            tj = out / n / "table.json"
            if not tj.exists():
                problems.append(f"stack {n}: no table (a stack's runs are missing)")
                continue
            t = json.loads(tj.read_text())["total"]
            if t["runs"] != WORLDS * REPEATS:
                problems.append(f"stack {n}: {t['runs']} runs in the table, {WORLDS * REPEATS} planned (a run was dropped)")
            if t.get("seed_list") is not None and seeds_hash(t["seed_list"]) != (com or {}).get("seeds_sha256"):
                problems.append(f"stack {n}: the table's seeds differ from the commitment")
        if not (out / "summary.json").exists():
            problems.append("no summary.json")
    for p in problems:
        print("FAIL:", p)
    if problems:
        print(f"check-benchmark-sealed: {len(problems)} failure(s)")
        return 1
    print("check-benchmark-sealed: ok")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["prepare", "freeze", "run", "check"])
    a = ap.parse_args()
    {"prepare": lambda: prepare(), "freeze": lambda: freeze(), "run": run, "check": check}[a.action]()
