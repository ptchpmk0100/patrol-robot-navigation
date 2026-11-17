"""python -m patrol_eval SPEC.json RECORD.jsonl [--out VERDICT.json]  ->  prints the verdict; exit 0 pass, 1 fail."""
import argparse, json, sys

from .core import evaluate

ap = argparse.ArgumentParser(prog="patrol_eval")
ap.add_argument("spec")
ap.add_argument("record")
ap.add_argument("--out", help="also write the verdict here (never overwrites)")
a = ap.parse_args()
with open(a.spec) as f:
    spec = json.load(f)
verdict = evaluate(spec, a.record)
text = json.dumps(verdict, indent=1)
if a.out:
    with open(a.out, "x") as f:
        f.write(text + "\n")
print(text)
sys.exit(0 if verdict["pass"] else 1)
