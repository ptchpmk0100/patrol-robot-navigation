#!/usr/bin/env python3
"""Fetch the open-source Gazebo Fuel models of the factory showcase (ticket F2c) into ros2_ws/src/patrol_sim/models_fuel/.

The meshes are not committed (git ignores models_fuel/); assets/showcase_assets.json pins owner, name, version and licence of each model,
and assets/ATTRIBUTION.md lists the authors. Existing folders are never overwritten or removed. Needs network access to fuel.gazebosim.org
the first time; afterwards the Gazebo cache (~/.gz/fuel) is enough.
usage: python3 tools/fetch_showcase_assets.py
"""
import json, shutil, subprocess, sys
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
manifest = json.loads((ROOT / "assets" / "showcase_assets.json").read_text())
dest = ROOT / "ros2_ws" / "src" / "patrol_sim" / "models_fuel"
dest.mkdir(exist_ok=True)
cache = Path.home() / ".gz" / "fuel" / "fuel.gazebosim.org"
problems = []
for m in manifest["models"]:
    target = dest / m["dir"]
    if target.exists():
        print(f"{m['dir']}: present")
        continue
    url = f"https://fuel.gazebosim.org/1.0/{m['owner']}/models/{quote(m['name'])}/{m['version']}"
    r = subprocess.run(["gz", "fuel", "download", "-u", url], capture_output=True, text=True, timeout=300)
    src = cache / m["owner"].lower() / "models" / m["name"].lower().replace(" ", "%20") / str(m["version"])
    if not (src / "model.sdf").exists():
        problems.append(f"{m['dir']}: download failed ({r.stdout.strip()} {r.stderr.strip()})".strip())
        continue
    shutil.copytree(src, target)
    print(f"{m['dir']}: fetched {m['license']} ({sum(f.stat().st_size for f in target.rglob('*') if f.is_file()) // 1024} KB)")
for p in problems:
    print("FAIL:", p)
sys.exit(1 if problems else 0)
