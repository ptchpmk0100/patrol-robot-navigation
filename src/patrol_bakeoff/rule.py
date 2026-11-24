"""The fixed bake-off rule (acceptance/bakeoff_rule.json): loading, the committed-first check, and the decision function."""
import hashlib
import json
import subprocess
from pathlib import Path

RULE_PATH = Path("acceptance/bakeoff_rule.json")


def load_rule(root):
    return json.loads((Path(root) / RULE_PATH).read_text())


def rule_sha256(root):
    return hashlib.sha256((Path(root) / RULE_PATH).read_bytes()).hexdigest()


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def verify_rule_committed(root, results_root):
    """Returns a list of problems (empty = fine): the rule file is tracked, unchanged since its commit, and older than every file under results_root."""
    problems = []
    tracked = _git(root, "ls-files", "--error-unmatch", str(RULE_PATH))
    if tracked.returncode != 0:
        return [f"{RULE_PATH} is not committed"]
    if _git(root, "diff", "--quiet", "HEAD", "--", str(RULE_PATH)).returncode != 0:
        problems.append(f"{RULE_PATH} differs from its committed version")
    added = _git(root, "log", "--diff-filter=A", "--format=%ct", "--", str(RULE_PATH)).stdout.split()
    if not added:
        return problems + [f"no commit adds {RULE_PATH}"]
    first_commit_time = int(added[-1])
    results_root = Path(results_root)
    if results_root.exists():
        older = [str(p) for p in results_root.rglob("*") if p.is_file() and p.stat().st_mtime < first_commit_time]
        if older:
            problems.append(f"{len(older)} result file(s) are older than the commit of the rule, first: {older[0]}")
    return problems


def decide(per_candidate, rule):
    """per_candidate: {name: {seed: {"ate_rmse", "coverage", "real_time_factor", "cpu_cores"} or None}}.
    Returns {"eligible": [...], "disqualified": {name: reason}, "winner": name or None, "ranking": [(name, mean_ate, mean_cpu)]}."""
    rt = rule["real_time"]
    seeds = [str(s) for s in rule["seeds"]]
    disq, scored = {}, []
    for name, by_seed in per_candidate.items():
        by_seed = {str(k): v for k, v in by_seed.items()}
        reason = None
        for s in seeds:
            r = by_seed.get(s)
            if not r or r.get("ate_rmse") is None or r.get("real_time_factor") is None or r.get("cpu_cores") is None:
                reason = f"seed {s}: no complete result"
            elif r.get("coverage", 0.0) < 0.9:
                reason = f"seed {s}: trajectory covers {r.get('coverage', 0.0):.2f} of the recording (below 0.9)"
            elif r["real_time_factor"] < rt["min_real_time_factor"]:
                reason = f"seed {s}: real-time factor {r['real_time_factor']:.2f} below {rt['min_real_time_factor']}"
            elif r["cpu_cores"] > rt["max_cpu_cores"]:
                reason = f"seed {s}: {r['cpu_cores']:.2f} cores above {rt['max_cpu_cores']}"
            if reason:
                break
        if reason:
            disq[name] = reason
            continue
        mean_ate = sum(by_seed[s]["ate_rmse"] for s in seeds) / len(seeds)
        mean_cpu = sum(by_seed[s]["cpu_cores"] for s in seeds) / len(seeds)
        scored.append((name, mean_ate, mean_cpu))
    scored.sort(key=lambda r: r[1])
    winner = None
    if scored:
        best = scored[0][1]
        near = [r for r in scored if r[1] - best <= rule["tie"]["margin_m"]]
        winner = min(near, key=lambda r: r[2])[0]
    return {"eligible": [r[0] for r in scored], "disqualified": disq, "winner": winner, "ranking": scored}


def glim_status(decision, rule, all_candidates):
    """The rule adds glim only if every candidate fails the real-time test or has a mean error above max_useful_ate_m.
    Returns "triggered", "not triggered" or "undetermined: <candidates without a result>"."""
    missing = [c for c in all_candidates if c not in decision["eligible"] and c not in decision["disqualified"]]
    if missing:
        return f"undetermined: {', '.join(missing)} without a result"
    if not decision["eligible"]:
        return "triggered"
    best_mean = min(m for _, m, _ in decision["ranking"])
    return "triggered" if best_mean > rule["max_useful_ate_m"] else "not triggered"
