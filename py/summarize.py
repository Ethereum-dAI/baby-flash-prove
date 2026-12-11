"""Summarize runs/bench/*.json: per variant, n, median and range of prove / verify seconds, proof
size, and median seconds per phase. Usage: python3 py/summarize.py runs/bench"""

import glob
import json
import os
import statistics as st
import sys

d = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(d, "*.json"))):
    r = json.load(open(f))
    runs = [x for x in r["runs"] if x["accepted"]]
    name = os.path.basename(f)[:-5]
    if not runs:
        print(f"{name}: no accepted run")
        continue
    p = [x["prove_s"] for x in runs]
    v = [x["verify_s"] for x in runs]
    print(
        f"{name}: n={len(runs)} prove median {st.median(p):.1f}s [{min(p):.1f}, {max(p):.1f}]"
        f"  verify median {st.median(v):.2f}s [{min(v):.2f}, {max(v):.2f}]"
        f"  proof {runs[0]['proof_bytes'] / 1e6:.1f} MB  commit(one-time) {r['commit_s']:.1f}s"
    )
    phases = {}
    for x in runs:
        for n, s in x["phases"]:
            phases.setdefault(n, []).append(s)
    for n, s in phases.items():
        print(f"    {st.median(s):8.1f}s  {n}")
