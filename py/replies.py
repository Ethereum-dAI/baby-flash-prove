"""Integer greedy replies for the rung's slot-2 and slot-3 prompts, from the calibrated weights
(runs/calib/q.npz; no recalibration). Writes runs/calib/windows-all.json: 15 windows in rung
order (slot 1, 2, 3; 5 prompts each), slot 1 copied from windows.json.
Usage: uv run python py/replies.py
"""

import json
import os
import time

import numpy as np

import intmodel as I

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = os.path.join(ROOT, "runs", "calib")


def main():
    q = dict(np.load(os.path.join(C, "q.npz")))
    Q = {k: v for k, v in q.items() if not k.startswith("l")}
    Q["layers"] = [
        {k.split(".", 1)[1]: (int(v) if v.ndim == 0 else v) for k, v in q.items() if k.startswith(f"l{l}.")}
        for l in range(12)
    ]
    im = I.IntModel(Q)
    out = [dict(w, slot=1, index=i) for i, w in enumerate(json.load(open(os.path.join(C, "windows.json"))))]
    path = os.path.join(C, "windows-all.json")
    for slot in (2, 3):
        prompts = [json.loads(x) for x in open(os.path.join(ROOT, "prompts", f"slot-{slot}.jsonl"))]
        for i, pr in enumerate(prompts[:5]):
            t0 = time.time()
            r = I.greedy(im, pr, 512)
            out.append({"prompt": pr, "reply_int": r, "slot": slot, "index": i})
            print(f"slot {slot} prompt {i}: {time.time() - t0:.1f}s", flush=True)
            json.dump(out, open(path, "w"))
    json.dump(out, open(path, "w"))


if __name__ == "__main__":
    main()
