"""GPT-2 (124M) in float32 numpy: the floating-point reference the integer model is compared with.

Loads OpenAI's release (openai-community/gpt2 safetensors). Used to (1) generate the fp32 greedy
reply, (2) record value ranges that calibrate the integer model's shifts.
"""

import math

import numpy as np
from safetensors.numpy import load_file

D, H, DH, L, V, T = 768, 12, 64, 12, 50257, 1024


def load(path):
    w = load_file(path)
    return {k.removeprefix("transformer."): v.astype(np.float32) for k, v in w.items()}


def ln(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


def gelu(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


class FP32:
    def __init__(self, w):
        self.w = w

    def forward(self, toks, cache=None, stats=None):
        """Process tokens `toks` after the `cache` (list of (k, v) per layer). Returns logits of
        the new rows and the new cache."""
        w = self.w
        p0 = 0 if cache is None else cache[0][0].shape[0]
        n = len(toks)
        x = w["wte.weight"][toks] + w["wpe.weight"][p0 : p0 + n]
        new = []
        for l in range(L):
            g = lambda s: w[f"h.{l}.{s}"]  # noqa: E731
            a = ln(x, g("ln_1.weight"), g("ln_1.bias"))
            qkv = a @ g("attn.c_attn.weight") + g("attn.c_attn.bias")
            q, k, v = np.split(qkv, 3, axis=-1)
            if cache is not None:
                k = np.concatenate([cache[l][0], k])
                v = np.concatenate([cache[l][1], v])
            new.append((k, v))
            qh = q.reshape(n, H, DH).transpose(1, 0, 2)
            kh = k.reshape(-1, H, DH).transpose(1, 0, 2)
            vh = v.reshape(-1, H, DH).transpose(1, 0, 2)
            s = qh @ kh.transpose(0, 2, 1) / 8.0
            mask = np.arange(p0, p0 + n)[:, None] >= np.arange(k.shape[0])[None, :]
            s = np.where(mask[None], s, -np.inf)
            if stats is not None:
                fin = np.where(mask[None], s, np.nan)
                gap = np.nanmax(fin, -1) - np.nanmin(fin, -1)
                upd(stats, f"gap{l}", gap)
                upd(stats, f"q{l}", q)
                upd(stats, f"k{l}", k)
                upd(stats, f"v{l}", v)
            pr = np.exp(s - s.max(-1, keepdims=True))
            pr /= pr.sum(-1, keepdims=True)
            y = (pr @ vh).transpose(1, 0, 2).reshape(n, D)
            if stats is not None:
                upd(stats, f"y{l}", y)
            x = x + y @ g("attn.c_proj.weight") + g("attn.c_proj.bias")
            a = ln(x, g("ln_2.weight"), g("ln_2.bias"))
            h = a @ g("mlp.c_fc.weight") + g("mlp.c_fc.bias")
            if stats is not None:
                upd(stats, f"h{l}", h)
                upd(stats, f"x{l}", x)
            x = x + gelu(h) @ g("mlp.c_proj.weight") + g("mlp.c_proj.bias")
        if stats is not None:
            upd(stats, "xf", x)
        a = ln(x, w["ln_f.weight"], w["ln_f.bias"])
        return a @ w["wte.weight"].T, new


def upd(stats, k, a):
    stats[k] = max(stats.get(k, 0.0), float(np.nanmax(np.abs(a))))


def greedy(model, prompt, n_out):
    logits, cache = model.forward(np.asarray(prompt))
    out = []
    for _ in range(n_out):
        t = int(np.argmax(logits[-1]))
        out.append(t)
        logits, cache = model.forward(np.asarray([t]), cache)
    return out
