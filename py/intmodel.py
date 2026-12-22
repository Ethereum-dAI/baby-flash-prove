"""The integer GPT-2 that baby-flash-prove proves (the reference; DESIGN.md "The integer model").

Every value is an integer. rq(a, k) = floor((a + 2^(k-1)) / 2^k). Products are exact: matmuls run in
float64 on integers whose sums stay below 2^53 (asserted), which is exact.

Range conditions: a value outside its declared range makes the model undefined on that request and
the prover refuses it (as FlashProve's section 9). `RangeError` reports which.
"""

import math

import numpy as np

from gpt2ref import D, DH, H, L, T, V, gelu

SX = 8  # residual scale exponent
SN = 14  # LN output scale: w ~ xhat * 2^SN / sqrt(768)
M_LN, K_LN = 30, 16  # LN: Rc = floor(2^M / sigma), w = rq(c * Rc, K); M - K = SN
SE, RX = 14, 6  # softmax table: EX[u] = rne(2^SE exp(-u / 2^RX))
PR = 36  # reciprocal: R = floor(2^PR / den)
WB = 4095  # |weight| bound (13-bit signed)
A16 = 1 << 15  # 16-bit signed activations: [-A16, A16)
HEAD = 1 << 14  # calibration target: observed max at 2^14 (2x headroom)
EPS = round(1e-5 * D * 2 ** (2 * SX))
BIG = 1 << 45  # subtracted from padded vocabulary logits


class RangeError(Exception):
    pass


def rq(a, k):
    if k == 0:
        return a.copy()
    return np.floor_divide(a + (1 << (k - 1)), 1 << k)


def mm(a, b):
    """Exact integer matmul through float64."""
    bound = np.abs(a).max(initial=0) * np.abs(b).max(initial=0) * a.shape[-1]
    assert bound < 2**53, f"matmul bound {bound:.3e} exceeds 2^53"
    return np.rint(a.astype(np.float64) @ b.astype(np.float64)).astype(np.int64)


def check(name, a, lo, hi):
    if a.size and (a.min() < lo or a.max() >= hi):
        raise RangeError(f"{name}: [{a.min()}, {a.max()}] outside [{lo}, {hi})")


def isqrt(a):
    r = np.floor(np.sqrt(a.astype(np.float64))).astype(np.int64)
    r = np.where(r * r > a, r - 1, r)
    r = np.where((r + 1) * (r + 1) <= a, r + 1, r)
    return r


def ex_table():
    u = np.arange(1 << 16)
    return np.rint((2.0**SE) * np.exp(-u / 2.0**RX)).astype(np.int64)


def gelu_table(sh):
    c = np.arange(-A16, A16)
    return np.rint(gelu(c / 2.0**sh) * 2.0**sh).astype(np.int64)


def wexp(w, bound=WB):
    """Largest e with max|round(w 2^e)| <= bound."""
    e = math.floor(math.log2(bound / np.abs(w).max()))
    while np.abs(np.rint(w * 2.0**e)).max() > bound:
        e -= 1
    return e


def aexp(maxabs):
    """Scale exponent putting an observed max at about 2^14."""
    return math.floor(math.log2(HEAD / maxabs))


def quantize(w, stats):
    """Integer weights and shifts from fp32 weights and fp32 value ranges."""
    r = math.sqrt(D)
    Q = {"layers": []}
    Q["E"] = np.rint(w["wte.weight"] * 2.0**SX).astype(np.int64)
    Q["Pe"] = np.rint(w["wpe.weight"] * 2.0**SX).astype(np.int64)
    assert np.abs(Q["E"]).max() < 1 << 20
    for l in range(L):
        g = lambda s: w[f"h.{l}.{s}"]  # noqa: E731
        p = {}
        # attention input projection, LN1 gain folded in; one weight exponent per q, k, v block
        Wa = g("attn.c_attn.weight")
        ba = g("ln_1.bias") @ Wa + g("attn.c_attn.bias")
        Wg = Wa * (g("ln_1.weight") * r)[:, None]
        for i, nm in enumerate("qkv"):
            sl = slice(i * D, (i + 1) * D)
            e = wexp(Wg[:, sl])
            s_out = aexp(stats[f"{nm}{l}"])
            p[f"W{nm}"] = np.rint(Wg[:, sl] * 2.0**e).astype(np.int64)
            p[f"b{nm}"] = np.rint(ba[sl] * 2.0 ** (SN + e)).astype(np.int64)
            p[f"k{nm}"] = SN + e - s_out
            p[f"S{nm.upper()}"] = s_out
            assert p[f"k{nm}"] >= 1
        p["ks"] = p["SQ"] + p["SK"] + 3 - RX
        assert 0 <= p["ks"] <= 18, p["ks"]  # the prover's widest range on attention scores
        sy = aexp(stats[f"y{l}"])
        p["SY"] = sy
        p["ky"] = p["SV"] + PR - sy
        Wo = g("attn.c_proj.weight")
        e = wexp(Wo)
        p["Wo"] = np.rint(Wo * 2.0**e).astype(np.int64)
        p["bo"] = np.rint(g("attn.c_proj.bias") * 2.0 ** (sy + e)).astype(np.int64)
        p["ko"] = sy + e - SX
        Wf = g("mlp.c_fc.weight")
        bf = g("ln_2.bias") @ Wf + g("mlp.c_fc.bias")
        Wf = Wf * (g("ln_2.weight") * r)[:, None]
        e = wexp(Wf)
        sh = aexp(stats[f"h{l}"])
        p["SH"] = sh
        p["Wf"] = np.rint(Wf * 2.0**e).astype(np.int64)
        p["bf"] = np.rint(bf * 2.0 ** (SN + e)).astype(np.int64)
        p["kf"] = SN + e - sh
        p["GT"] = gelu_table(sh)
        Wp = g("mlp.c_proj.weight")
        e = wexp(Wp)
        p["Wp"] = np.rint(Wp * 2.0**e).astype(np.int64)
        p["bp"] = np.rint(g("mlp.c_proj.bias") * 2.0 ** (sh + e)).astype(np.int64)
        p["kp"] = sh + e - SX
        for k in ("ko", "kf", "kp", "ky"):
            assert p[k] >= 1, (l, k, p[k])
        Q["layers"].append(p)
    Wh = w["wte.weight"] * (w["ln_f.weight"] * r)[None, :]
    e = wexp(Wh)
    Q["Wh"] = np.rint(Wh * 2.0**e).astype(np.int64)  # V x D, logits = w Wh^T
    Q["bh"] = np.rint((w["wte.weight"] @ w["ln_f.bias"]) * 2.0 ** (SN + e)).astype(np.int64)
    Q["EX"] = ex_table()
    return Q


def layernorm(x, name):
    S = x.sum(-1)
    mu = np.floor_divide(S + D // 2, D)
    c = x - mu[:, None]
    Vx = (c * c).sum(-1)
    assert Vx.max(initial=0) < 2**62
    sigma = isqrt(Vx + EPS)
    Rc = np.floor_divide(1 << M_LN, sigma)
    out = rq(c * Rc[:, None], K_LN)
    check(name, out, -A16, A16)
    return out


class IntModel:
    def __init__(self, Q):
        self.Q = Q
        self.EX = Q["EX"]

    def forward(self, toks, cache=None, rec=None):
        """Rows for `toks` after `cache`; returns integer logits (no pad term) and the new cache."""
        Q = self.Q
        p0 = 0 if cache is None else cache[0][0].shape[0]
        n = len(toks)
        x = Q["E"][toks] + Q["Pe"][p0 : p0 + n]
        new = []
        for l, p in enumerate(Q["layers"]):
            check(f"x{l}", x, -(1 << 21), 1 << 21)
            a = layernorm(x, f"ln1.{l}")
            q = rq(mm(a, p["Wq"]) + p["bq"], p["kq"])
            k = rq(mm(a, p["Wk"]) + p["bk"], p["kk"])
            v = rq(mm(a, p["Wv"]) + p["bv"], p["kv"])
            for nm, t in (("q", q), ("k", k), ("v", v)):
                check(f"{nm}{l}", t, -A16, A16)
            if cache is not None:
                k = np.concatenate([cache[l][0], k])
                v = np.concatenate([cache[l][1], v])
            new.append((k, v))
            m = k.shape[0]
            qh = q.reshape(n, H, DH).transpose(1, 0, 2)
            kh = k.reshape(m, H, DH).transpose(1, 0, 2)
            vh = v.reshape(m, H, DH).transpose(1, 0, 2)
            acc = mm(qh, kh.transpose(0, 2, 1))  # H x n x m
            mask = (np.arange(p0, p0 + n)[:, None] >= np.arange(m)[None, :])[None]
            mx = np.where(mask, acc, np.iinfo(np.int64).min).max(-1, keepdims=True)
            u = np.floor_divide(mx - acc, 1 << p["ks"])
            u = np.where(mask, u, 0)
            check(f"u{l}", u, 0, 1 << 16)
            ex = np.where(mask, self.EX[u], 0)
            z = mm(ex, vh)  # H x n x DH
            den = ex.sum(-1, keepdims=True)
            R = np.floor_divide(1 << PR, den)
            y = rq(z * R, p["ky"])
            check(f"y{l}", y, -A16, A16)
            y = y.transpose(1, 0, 2).reshape(n, D)
            x = x + rq(mm(y, p["Wo"]) + p["bo"], p["ko"])
            check(f"x{l}m", x, -(1 << 21), 1 << 21)
            a = layernorm(x, f"ln2.{l}")
            h = rq(mm(a, p["Wf"]) + p["bf"], p["kf"])
            check(f"h{l}", h, -A16, A16)
            gg = p["GT"][h + A16]
            x = x + rq(mm(gg, p["Wp"]) + p["bp"], p["kp"])
            if rec is not None:
                upd(rec, f"umax{l}", u.max())
        check("xf", x, -(1 << 21), 1 << 21)
        a = layernorm(x, "lnf")
        logits = mm(a, Q["Wh"].T) + Q["bh"]
        assert np.abs(logits).max() < 1 << 44
        return logits, new


def upd(rec, k, v):
    rec[k] = max(rec.get(k, 0), int(v))


def greedy(model, prompt, n_out):
    logits, cache = model.forward(np.asarray(prompt))
    out = []
    for _ in range(n_out):
        t = int(np.argmax(logits[-1]))
        out.append(t)
        logits, cache = model.forward(np.asarray([t]), cache)
    return out
