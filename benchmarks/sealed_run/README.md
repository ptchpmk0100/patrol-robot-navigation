# Sealed benchmark evidence

- `summary.json` contains aggregate results for the baseline, risk-aware planner and Voronoi stacks.
- `seeds.json` contains the revealed sealed seeds and their hash.
- `head_to_head_risk_planner.md` and `head_to_head_voronoi.md` contain the per-world comparisons; the matching JSON files contain the same comparison data in machine-readable form.

The two Markdown titles wrongly say "development worlds". Their seeds match the sealed seeds in `seeds.json`.

Per-run records are not committed.

From the repository root, recompute the seed hash and compare it with the commitment:

```bash
python3 -c 'import hashlib,json; load=lambda p: json.load(open(p)); seeds=load("benchmarks/sealed_run/seeds.json")["seeds"]; actual=hashlib.sha256(json.dumps(sorted(seeds)).encode()).hexdigest(); expected=load("benchmarks/sealed_commitment.json")["seeds_sha256"]; assert actual == expected, (actual, expected); print("seed hash matches:", actual)'
```
