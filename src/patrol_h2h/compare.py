"""Compare two benchmark tables (tools/benchmark_dev.py table.json) world by world. Pure functions, tested without a simulator."""
import statistics

TIME_LIMIT_RATIO = 1.2       # ticket thresholds: an own plugin finishes within 1.2 times the baseline mission time on the same worlds


def _med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def compare(base, own, limit=TIME_LIMIT_RATIO):
    """base, own: parsed table.json. Returns {"worlds": [...], "total": {...}, "problems": [...]}.
    A world 'regresses' when every baseline repeat passed and some own repeat did not. A regression is 'harness only' when every own failure is a
    failed start or an abort (never dropped, never hidden: both numbers are reported)."""
    bw = {w["seed"]: w for w in base["worlds"]}
    ow = {w["seed"]: w for w in own["worlds"]}
    problems = []
    if set(bw) != set(ow):
        problems.append(f"the tables cover different worlds: only in baseline {sorted(set(bw) - set(ow))}, only in own {sorted(set(ow) - set(bw))}")
    rows = []
    for seed in sorted(set(bw) & set(ow)):
        b, o = bw[seed], ow[seed]
        n_b = b["passed"] + b["failed"] + b["failed_start"] + b["aborted"]
        n_o = o["passed"] + o["failed"] + o["failed_start"] + o["aborted"]
        ratio = (o["mission_time_moving_median"] / b["mission_time_moving_median"]
                 if o["mission_time_moving_median"] and b["mission_time_moving_median"] else None)
        base_all = b["passed"] == n_b
        own_all = o["passed"] == n_o
        harness_only = (o["failed"] == 0)
        rows.append({"seed": seed, "base_passed": f"{b['passed']}/{n_b}", "own_passed": f"{o['passed']}/{n_o}", "base_all": base_all, "own_all": own_all,
                     "regression": base_all and not own_all, "regression_harness_only": base_all and not own_all and harness_only,
                     "time_ratio": ratio, "within_limit": ratio is not None and ratio <= limit,
                     "clearance_base": b["min_clearance_worst"], "clearance_own": o["min_clearance_worst"],
                     "path_ratio_base": b["path_ratio_median"], "path_ratio_own": o["path_ratio_median"],
                     "collisions_own": o["collisions_total"], "own_failed": o["failed"], "own_failed_start": o["failed_start"], "own_aborted": o["aborted"]})
    ratios = [r["time_ratio"] for r in rows if r["time_ratio"] is not None]
    total = {"worlds": len(rows), "base_worlds_all_pass": sum(r["base_all"] for r in rows), "own_worlds_all_pass": sum(r["own_all"] for r in rows),
             "regressions": sum(r["regression"] for r in rows), "regressions_harness_only": sum(r["regression_harness_only"] for r in rows),
             "time_ratio_median": _med(ratios), "time_ratio_worst": max(ratios) if ratios else None,
             "worlds_over_limit": sum(1 for r in rows if r["time_ratio"] is not None and r["time_ratio"] > limit), "limit": limit,
             "collisions_own": sum(r["collisions_own"] for r in rows),
             "own_failed": sum(r["own_failed"] for r in rows), "own_failed_start": sum(r["own_failed_start"] for r in rows),
             "own_aborted": sum(r["own_aborted"] for r in rows),
             "clearance_worst_base": min([r["clearance_base"] for r in rows if r["clearance_base"] is not None], default=None),
             "clearance_worst_own": min([r["clearance_own"] for r in rows if r["clearance_own"] is not None], default=None),
             "path_ratio_median_base": _med([r["path_ratio_base"] for r in rows]), "path_ratio_median_own": _med([r["path_ratio_own"] for r in rows])}
    return {"worlds": rows, "total": total, "problems": problems}


def markdown(cmp, own_name, base_name="Nav2 baseline"):
    t = cmp["total"]
    f = lambda v, n=2: "-" if v is None else f"{v:.{n}f}"          # noqa: E731
    md = [f"# {own_name} against {base_name} on the development worlds", "",
          f"{t['worlds']} worlds. Worlds where every repeat passed: {base_name} {t['base_worlds_all_pass']}, {own_name} {t['own_worlds_all_pass']}. "
          f"Worlds where the baseline passed everything and {own_name} did not: {t['regressions']} ({t['regressions_harness_only']} of them only through failed starts or aborts). "
          f"{own_name} failures: {t['own_failed']} failed, {t['own_failed_start']} failed starts, {t['own_aborted']} aborts; collisions {t['collisions_own']}.", "",
          f"Mission time ratio (median of runs, own over baseline, per world): median {f(t['time_ratio_median'], 3)}, worst {f(t['time_ratio_worst'], 3)}; "
          f"worlds above the {t['limit']} limit: {t['worlds_over_limit']}. Worst clearance: baseline {f(t['clearance_worst_base'], 3)} m, own {f(t['clearance_worst_own'], 3)} m. "
          f"Median path ratio: baseline {f(t['path_ratio_median_base'], 3)}, own {f(t['path_ratio_median_own'], 3)}.", "",
          f"| seed | baseline | {own_name} | time ratio | clearance base | clearance own | path ratio base | path ratio own | note |", "|---|---|---|---|---|---|---|---|---|"]
    for r in cmp["worlds"]:
        note = ("REGRESSION (harness only)" if r["regression_harness_only"] else "REGRESSION" if r["regression"] else
                "over limit" if r["time_ratio"] is not None and not r["within_limit"] else "")
        md.append(f"| {r['seed']} | {r['base_passed']} | {r['own_passed']} | {f(r['time_ratio'], 3)} | {f(r['clearance_base'], 3)} | {f(r['clearance_own'], 3)} | "
                  f"{f(r['path_ratio_base'], 3)} | {f(r['path_ratio_own'], 3)} | {note} |")
    return "\n".join(md) + "\n"


def voronoi_patrol_failures(cmp):
    """Pass rule of ticket 34 on a compare() result; an empty list means met. The patrol completes (no world where the baseline passed every repeat and
    a Voronoi run failed after starting), keeps at least the baseline's worst clearance over all worlds, takes at most the time limit on every world
    and never collides. Failed starts and aborts are reported by the table, not blamed on the planner."""
    t = cmp["total"]
    out = [f"world {r['seed']}: the patrol did not complete in every run ({r['own_passed']}, baseline {r['base_passed']})"
           for r in cmp["worlds"] if r["regression"] and not r["regression_harness_only"]]
    base, own = t["clearance_worst_base"], t["clearance_worst_own"]
    if base is None or own is None or own < base:
        out.append(f"worst clearance {own} m is below the baseline's {base} m")
    out += [f"world {r['seed']}: mission time ratio {r['time_ratio']} is over the time limit {t['limit']} (or has no value)"
            for r in cmp["worlds"] if not r["within_limit"]]
    if t["collisions_own"]:
        out.append(f"{t['collisions_own']} collision(s)")
    return out


def config_swap_problems(base_cfg, own_override, plugin_names):
    """The own stack config may differ from the baseline only by the planner plugin and that plugin's parameters.
    base_cfg: parsed nav2_patrol.yaml; own_override: parsed override file; plugin_names: class names registered by the own plugin's xml."""
    problems = []
    for node, body in own_override.items():
        if node != "planner_server":
            problems.append(f"the override changes '{node}', not only planner_server")
            continue
        extra = set(body) - {"ros__parameters"}
        if extra:
            problems.append(f"planner_server: unexpected keys {sorted(extra)}")
        params = body.get("ros__parameters", {})
        for key in params:
            if key != "GridBased":
                problems.append(f"planner_server.{key} is changed; only the planner plugin entry may differ")
        grid = params.get("GridBased", {})
        name = grid.get("plugin")
        base_name = base_cfg["planner_server"]["ros__parameters"]["GridBased"]["plugin"]
        if not name:
            problems.append("the override does not name a planner plugin")
        elif name == base_name:
            problems.append(f"the override names the baseline plugin {base_name}")
        elif name not in plugin_names:
            problems.append(f"plugin {name} is not registered by the plugin xml (registered: {sorted(plugin_names)})")
    if not own_override:
        problems.append("the override is empty")
    return problems
