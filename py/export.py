"""Export runs/calib/q.npz to the Rust prover's format: model.json (shapes, shifts, offsets) and
weights.bin (little-endian int64 arrays, unpadded, row-major). Also writes windows.json reply files
and the reference integer logits of window 0 for the Rust cross-check.
Usage: uv run python py/export.py
"""

import json
import os

import numpy as np

import intmodel as I

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = os.path.join(ROOT, "runs", "calib")


def main():
    q = dict(np.load(os.path.join(C, "q.npz")))
    arrays, meta, off = [], {}, 0
    for k in sorted(q):
        a = np.ascontiguousarray(q[k].astype(np.int64))
        if a.ndim == 0:
            meta[k] = int(a)
            continue
        meta[k] = {"offset": off, "shape": list(a.shape)}
        arrays.append(a.ravel())
        off += a.size
    consts = {n: getattr(I, n) for n in ("SX", "SN", "M_LN", "K_LN", "SE", "RX", "PR", "EPS", "BIG")}
    json.dump({"consts": consts, "tensors": meta}, open(os.path.join(C, "model.json"), "w"), indent=0)
    np.concatenate(arrays).astype("<i8").tofile(os.path.join(C, "weights.bin"))
    # reference: integer logits of window 0 at the checked positions, for the Rust cross-check
    Q = {k: v for k, v in q.items() if not k.startswith("l")}
    Q["layers"] = [
        {k.split(".", 1)[1]: (int(v) if v.ndim == 0 else v) for k, v in q.items() if k.startswith(f"l{l}.")}
        for l in range(12)
    ]
    w = json.load(open(os.path.join(C, "windows.json")))[0]
    win = np.asarray(w["prompt"] + w["reply_int"])
    lg, _ = I.IntModel(Q).forward(win)
    sel = lg[511:1023]
    ref = {"tokens": win.tolist(), "argmax": sel.argmax(-1).tolist(), "row0_head": sel[0, :8].tolist()}
    json.dump(ref, open(os.path.join(C, "ref0.json"), "w"))
    print("exported", off, "int64 values")


if __name__ == "__main__":
    main()
