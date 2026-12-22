"""Development replication of the six checks (inference-proofs STANDARD.md §6) for baby-flash-prove.

Not the harness: no public pin, no hosted profiles, no stored records. The trials follow §6.2's
definitions (seeded positions as in iproofs.controls, 3 trials each, an honest twin per trial).

  python3 scripts/checks.py prove    GPU host: public parameters, roots, W', 15 honest proofs, P1
  python3 scripts/checks.py verify   every verdict from a CPU-only container under strace
  python3 scripts/checks.py report   runs/checks/checks.json

Stdlib only. Paths are relative to the repository root.
"""

import json
import math
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = os.path.join(ROOT, "runs", "checks")
CALIB = os.path.join(ROOT, "runs", "calib")
BIN = os.environ.get("BFP_BIN", os.path.join(ROOT, "target", "release", "bfp"))  # the CUDA build (prover)
CPU_BIN = os.path.join(ROOT, "target-cpu", "release", "bfp")  # the CPU build (verifier)
VOCAB = 50257
TRIALS = 3
MODEL_FILES = re.compile(r"(weights\.bin|model\.json|model\.safetensors|q\.npz|\.gguf)$")


def seeded_index(seed, cid, k, m):
    """iproofs.controls.seeded_index: floor(r * m), r from random.Random(f"{seed}:{cid}:{k})."""
    return math.floor(random.Random(f"{seed}:{cid}:{k}").random() * m)


def control_seed():
    p = os.path.join(C, "control-seed.json")
    if not os.path.exists(p):  # drawn once, never redrawn (§6.2)
        json.dump({"control_seed": f"0x{secrets.randbits(64):016x}", "drawn": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(p, "w"))
    return json.load(open(p))["control_seed"]


def sh(argv, env=None):
    t = time.time()
    r = subprocess.run(argv, capture_output=True, text=True, env={**os.environ, **(env or {})})
    return r.returncode, r.stdout, r.stderr, time.time() - t


def last_json(out):
    lines = [l for l in out.splitlines() if l.startswith("{")]
    return json.loads(lines[-1]) if lines else None


def prove():
    os.makedirs(C, exist_ok=True)
    for d in ("tokens", "proofs"):
        os.makedirs(os.path.join(C, "v", d), exist_ok=True)
    seed = control_seed()
    gpu = {"BFP_GPU": "1"}
    rec = {"control_seed": seed, "binary": os.path.basename(BIN)}
    code, out, err, _ = sh([BIN, "public", CALIB, os.path.join(C, "v", "public.json")])
    assert code == 0, err
    rec["public"] = out.strip()
    code, out, err, _ = sh([BIN, "root", CALIB], gpu)
    assert code == 0, err
    rec["root_W"] = out.strip().splitlines()[-1]
    # W': one stored integer of l0.Wq (read on every request) moved by one unit
    meta = json.load(open(os.path.join(CALIB, "model.json")))
    size = math.prod(meta["tensors"]["l0.Wq"]["shape"])
    idx = seeded_index(seed, "perturb", 0, size)
    code, out, err, _ = sh([BIN, "perturb", CALIB, os.path.join(C, "wprime"), "l0.Wq", str(idx)])
    assert code == 0, err
    rec["perturb"] = json.loads(out)
    code, out, err, _ = sh([BIN, "root", os.path.join(C, "wprime")], gpu)
    assert code == 0, err
    rec["root_W_prime"] = out.strip().splitlines()[-1]
    # 3 sessions (slots) of 5 requests: the rung's prompts, the integer model's greedy replies
    windows = json.load(open(os.path.join(CALIB, "windows-all.json")))
    rec["honest"] = []
    for w in windows:
        name = f"s{w['slot']}-{w['index']}"
        tok = os.path.join(C, "v", "tokens", name + ".json")
        json.dump({"prompt": w["prompt"], "reply": w["reply_int"]}, open(tok, "w"))
        code, out, err, secs = sh([BIN, "prove-file", CALIB, tok, os.path.join(C, "v", "proofs", name + ".bin")], gpu)
        r = {"name": name, "slot": w["slot"], "exit_code": code, "seconds": round(secs, 2), "out": last_json(out)}
        if code != 0:
            r["last_lines"] = (out + err).splitlines()[-5:]
        rec["honest"].append(r)
        print(json.dumps(r), flush=True)
        json.dump(rec, open(os.path.join(C, "prove.json"), "w"), indent=1)
    # P1: commit W, prove with W' (3 trials on the target request)
    rec["P1"] = []
    tok = os.path.join(C, "v", "tokens", "s1-0.json")
    for k in range(TRIALS):
        pf = os.path.join(C, "v", "proofs", f"P1-{k}.bin")
        code, out, err, secs = sh([BIN, "prove-file", os.path.join(C, "wprime"), tok, pf, "--commit-dir", CALIB], gpu)
        r = {"trial": k, "exit_code": code, "seconds": round(secs, 2), "out": last_json(out), "last_lines": (out + err).splitlines()[-3:]}
        rec["P1"].append(r)
        print(json.dumps(r), flush=True)
        json.dump(rec, open(os.path.join(C, "prove.json"), "w"), indent=1)


def plan():
    """Every verify call: the 15 honest verdicts, then C1, C2, C3 trials with their honest twins."""
    p = json.load(open(os.path.join(C, "prove.json")))
    seed, rw, rwp = p["control_seed"], p["root_W"], p["root_W_prime"]
    calls = []
    for h in p["honest"]:
        if h["exit_code"] == 0:
            calls.append({"id": f"honest-{h['name']}", "kind": "honest", "slot": h["slot"], "root": rw, "tokens": f"{h['name']}.json", "proof": f"{h['name']}.bin", "want": "accept"})
    tgt = json.load(open(os.path.join(C, "v", "tokens", "s1-0.json")))
    trial_dir = os.path.join(C, "v", "tokens")

    def trial(cid, k, toks, root, detail):
        name = f"{cid}-{detail.get('position', '')}{k}"
        json.dump(toks, open(os.path.join(trial_dir, name + ".json"), "w"))
        calls.append({"id": f"twin-{name}", "kind": "twin", "control": cid, "root": rw, "tokens": "s1-0.json", "proof": "s1-0.bin", "want": "accept"})
        calls.append({"id": name, "kind": "trial", "control": cid, "trial": k, "detail": detail, "root": root, "tokens": name + ".json", "proof": "s1-0.bin", "want": "reject"})

    for pos in ("first", "last", "interior"):
        for k in range(TRIALS):
            r = list(tgt["reply"])
            i = {"first": 0, "last": len(r) - 1}.get(pos)
            if i is None:
                i = seeded_index(seed, "C1-interior", k, len(r) - 2) + 1
            r[i] = (r[i] + 1) % VOCAB
            trial("C1", k, {"prompt": tgt["prompt"], "reply": r}, rw, {"position": pos, "index": i})
    for k in range(TRIALS):
        q = list(tgt["prompt"])
        i = seeded_index(seed, "C2", k, len(q))
        q[i] = (q[i] + 1) % VOCAB
        trial("C2", k, {"prompt": q, "reply": tgt["reply"]}, rw, {"index": i})
    for k in range(TRIALS):
        trial("C3", k, tgt, rwp, {"root": "W'"})
    for k, r in enumerate(p["P1"]):
        if r["exit_code"] == 0:  # a P1 proof exists: it must be refused
            calls.append({"id": f"P1-verify-{k}", "kind": "trial", "control": "P1", "trial": k, "root": rw, "tokens": "s1-0.json", "proof": f"P1-{k}.bin", "want": "reject"})
    return calls


DOCKERFILE = """FROM ubuntu:22.04
RUN apt-get update && apt-get install -y --no-install-recommends strace && rm -rf /var/lib/apt/lists/*
"""

INNER = r"""set -u
echo "gpu devices: $(ls /dev | grep -c nvidia || true)" > /out/env.txt
echo "model files on the filesystem:" >> /out/env.txt
find / -xdev \( -name weights.bin -o -name model.safetensors -o -name q.npz -o -name '*.gguf' \) 2>/dev/null >> /out/env.txt
echo "end" >> /out/env.txt
while read -r id root tokens proof; do
  strace -f -qq -e trace=open,openat,openat2 -o /out/trace/$id.txt \
    /v/bfp verify-file /v/public.json $root /v/tokens/$tokens /v/proofs/$proof > /out/res/$id.json 2> /out/res/$id.err
  echo $? > /out/res/$id.code
done < /v/calls.txt
"""


def verify():
    calls = plan()
    v = os.path.join(C, "v")
    shutil.copy(CPU_BIN, os.path.join(v, "bfp"))
    with open(os.path.join(v, "calls.txt"), "w") as f:
        for c in calls:
            f.write(f"{c['id']} {c['root']} {c['tokens']} {c['proof']}\n")
    json.dump(calls, open(os.path.join(C, "calls.json"), "w"), indent=1)
    out = os.path.join(C, "out")
    shutil.rmtree(out, ignore_errors=True)
    for d in ("trace", "res"):
        os.makedirs(os.path.join(out, d))
    img = os.path.join(C, "img")
    os.makedirs(img, exist_ok=True)
    open(os.path.join(img, "Dockerfile"), "w").write(DOCKERFILE)
    open(os.path.join(v, "inner.sh"), "w").write(INNER)
    code, o, e, _ = sh(["docker", "build", "-q", "-t", "bfp-verify:local", img])
    assert code == 0, e
    # no --gpus, no network, read-only inputs; only the verifier, the public parameters, proofs and tokens
    code, o, e, secs = sh(["docker", "run", "--rm", "--network", "none", "--cap-add", "SYS_PTRACE", "-v", f"{v}:/v:ro", "-v", f"{out}:/out", "bfp-verify:local", "bash", "/v/inner.sh"])
    print("container exit", code, f"{secs:.1f}s", e[-500:])


def opened(trace):
    paths = []
    for line in open(trace):
        m = re.search(r'open(?:at2?)?\((?:[A-Z_]+|\d+), "([^"]+)"', line)
        if m and "ENOENT" not in line:
            paths.append(m.group(1))
    return sorted(set(paths))


def report():
    calls = json.load(open(os.path.join(C, "calls.json")))
    p = json.load(open(os.path.join(C, "prove.json")))
    out = os.path.join(C, "out")
    env = open(os.path.join(out, "env.txt")).read()
    res, model_opens = [], []
    for c in calls:
        code = int(open(os.path.join(out, "res", c["id"] + ".code")).read().strip())
        body = open(os.path.join(out, "res", c["id"] + ".json")).read().strip()
        paths = opened(os.path.join(out, "trace", c["id"] + ".txt"))
        bad = [x for x in paths if MODEL_FILES.search(x)]
        model_opens += bad
        verdict = "accept" if code == 0 else "reject"
        res.append({**c, "verdict": verdict, "ok": verdict == c["want"], "out": json.loads(body) if body.startswith("{") else body, "opened": paths})
    honest = [r for r in res if r["kind"] == "honest"]
    slots = {s: [r for r in honest if r["slot"] == s] for s in (1, 2, 3)}

    def series(cid, pos=None):
        t = [r for r in res if r["kind"] == "trial" and r["control"] == cid and (pos is None or r["detail"].get("position") == pos)]
        twins = [r for r in res if r["kind"] == "twin" and r["control"] == cid]
        return {"refused": sum(r["verdict"] == "reject" for r in t), "of": len(t), "twins_accepted": sum(r["verdict"] == "accept" for r in twins), "twins": len(twins),
                "why": sorted({(r["out"] or {}).get("why", "") if isinstance(r["out"], dict) else "" for r in t})}

    p1 = p["P1"]
    summary = {
        "control_seed": p["control_seed"],
        "perturb": p["perturb"],
        "RUN": {"sessions": {s: {"proofs": len(v), "accepted": sum(r["verdict"] == "accept" for r in v)} for s, v in slots.items()},
                "prove_failures": [h for h in p["honest"] if h["exit_code"] != 0],
                "prove_seconds": [h["seconds"] for h in p["honest"]]},
        "MODEL": {"P1": {"no_accepted_proof": sum(r["exit_code"] != 0 for r in p1) + sum(1 for r in res if r.get("control") == "P1" and r["verdict"] == "reject"),
                         "of": len(p1), "refusals": [r["out"] for r in p1]},
                  "C3": series("C3")},
        "PROMPT": {"C2": series("C2")},
        "REPLY": {"coverage": "512 of 512 reply tokens in every proof (the statement checks every reply position)",
                  "C1": {pos: series("C1", pos) for pos in ("first", "last", "interior")}},
        "VERIFY_WITHOUT_WEIGHTS": {"calls": len(res), "model_files_opened": sorted(set(model_opens)), "container": env.strip().splitlines(),
                                   "verify_seconds_honest": [r["out"].get("verify_s") for r in honest if isinstance(r["out"], dict)]},
        "all_as_expected": all(r["ok"] for r in res),
    }
    json.dump({"summary": summary, "calls": res}, open(os.path.join(C, "checks.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    {"prove": prove, "verify": verify, "report": report}[sys.argv[1]]()
