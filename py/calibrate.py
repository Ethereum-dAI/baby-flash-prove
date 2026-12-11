"""Calibrate the integer model on baseline prompts, then compare it with fp32 on slot-1 prompts.

Writes runs/calib/: q.npz (integer weights and shifts), windows.json (per slot-1 prompt: prompt,
fp32 greedy reply, integer greedy reply), report.json (agreement and observed ranges).
Usage: uv run python py/calibrate.py [n_calib] [n_eval]
"""

import json
import os
import sys
import time

import numpy as np

import gpt2ref as G
import intmodel as I

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "calib")


def lines(name):
    with open(os.path.join(ROOT, "prompts", name)) as f:
        return [json.loads(x) for x in f]


def main():
    n_cal = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    n_eval = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    os.makedirs(OUT, exist_ok=True)
    w = G.load(os.path.join(ROOT, "models", "gpt2", "model.safetensors"))
    fp = G.FP32(w)
    stats = {}
    t0 = time.time()
    for pr in lines("baseline.jsonl")[:n_cal]:
        rep = G.greedy(fp, pr, 512)
        fp.forward(np.asarray(pr + rep), stats=stats)
    print(f"calibration on {n_cal} windows: {time.time() - t0:.1f}s", flush=True)
    Q = I.quantize(w, stats)
    im = I.IntModel(Q)
    out, rep_all = [], {"stats": stats, "eval": []}
    for i, pr in enumerate(lines("slot-1.jsonl")[:n_eval]):
        t0 = time.time()
        r_fp = G.greedy(fp, pr, 512)
        win = np.asarray(pr + r_fp)
        lf, _ = fp.forward(win)
        rec = {}
        li, _ = im.forward(win, rec=rec)
        pos = np.arange(511, 1023)
        top_fp = lf[pos].argmax(-1)
        top_int = li[pos].argmax(-1)
        agree = float((top_int == top_fp).mean())
        r_int = I.greedy(im, pr, 512)
        lead = next((j for j in range(512) if r_int[j] != r_fp[j]), 512)
        e = {"prompt": i, "top1_agree_teacher_forced": agree, "leading_match": lead, **rec}
        print(e, f"{time.time() - t0:.1f}s", flush=True)
        rep_all["eval"].append(e)
        out.append({"prompt": pr, "reply_fp32": r_fp, "reply_int": r_int})
    np.savez(os.path.join(OUT, "q.npz"), **flat(Q))
    json.dump(out, open(os.path.join(OUT, "windows.json"), "w"))
    json.dump(rep_all, open(os.path.join(OUT, "report.json"), "w"), indent=1)


def flat(Q):
    d = {k: v for k, v in Q.items() if k != "layers"}
    for l, p in enumerate(Q["layers"]):
        for k, v in p.items():
            d[f"l{l}.{k}"] = np.asarray(v)
    return d


if __name__ == "__main__":
    main()
