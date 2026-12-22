# baby-flash-prove

A small prover for GPT-2 (124M) built to try simplified versions of
[FlashProve](https://github.com/anthropics/FlashProve)'s mechanisms. One proof covers a whole
512-token reply in one forward pass, and anyone can check it on a CPU without the weights.

It is a research prototype. Nothing here is audited, it has no zero knowledge, and its soundness
bound has no written proof. The figures below are development measurements on one H100 host, not
benchmark results: baby-flash-prove has not run in the [inferenceproofs.ai](https://www.inferenceproofs.ai)
harness and has no place on its ladder.

## What a proof says

Someone publishes a 32-byte fingerprint (a Merkle root) of an integer copy of GPT-2's weights, once.
Later, for a 512-token prompt and a 512-token reply, the prover writes a proof file of about 1 MB.
Anyone holding the fingerprint, the prompt, the reply and that file can check in 0.08 s on a CPU
that every reply token is exactly the token the committed model ranks first (exact match, greedy).
The verifier takes the fingerprint, prompt and reply from its own trusted record, never from the
proof. It needs no weights and no GPU.

## How it works, in four steps

```mermaid
flowchart LR
  W["Weights fingerprint<br/>(Merkle root, published once)"]
  T["Prompt + reply<br/>512 + 512 tokens"]
  subgraph P["Prover: one H100, about 2 s"]
    direction LR
    P1["1. Run the<br/>integer model"] --> P2["2. Seal every number<br/>(~520 million values)"] --> P3["3. Check the arithmetic<br/>at random points"] --> P4["4. Open the seals<br/>(folds + 120 spot checks)"]
  end
  W --> P1
  T --> P1
  P4 --> PR["Proof<br/>~1 MB"]
  PR --> V{"Verifier<br/>any CPU, 0.08 s"}
  W -. "from its own trusted record" .-> V
  T -. "from its own trusted record" .-> V
  V --> R["accept / reject"]
```

1. **An integer GPT-2.** Floating-point GPT-2 is rewritten to use whole numbers only: 13-bit
   weights, 16-bit activations, and lookup tables for the softmax exponential and GELU. Every step is
   then exact arithmetic a proof can pin down. The copy agrees with fp32 GPT-2's top token at
   99.4 to 100% of positions.
2. **Seal every number.** The prover runs the model once and seals about 520 million
   intermediate values. Values that follow from others (remainders, lowest limbs) are not sealed, because
   the layer equations pin them down. Neither are entries the model never uses, such as attention scores
   for later tokens: the verifier fills those in with public constants. It encodes the rest with a Reed–Solomon code and hashes them into a Merkle root.
3. **Check the arithmetic at random points.** Sumcheck turns "every multiplication in this matrix
   product is right" into one equation at a random point. Non-linear steps (exp, GELU, range limits,
   arg-max) are lookups into public tables, all 753 of them checked at once with LogUp-GKR.
4. **Open the seals.** The random checks end in claims about a few sealed values. The prover folds
   the encoded data in half repeatedly (Basefold / FRI style), and the verifier spot-checks 120
   positions through every fold.

The random points come from hashing everything sealed so far (Fiat–Shamir), with proof of work in
front of the challenges so re-rolling them is expensive.

## How the verifier checks a proof

Where each tampered proof from our GPT-2 runs was rejected (✗):

```mermaid
flowchart LR
  S1["1. Replay<br/>hashes + proof of work"] --> S2["2. Lookups<br/>exp, GELU, ranges"] --> S3["3. Value ranges<br/>limbs"] --> S4["4. Layer equations<br/>sumcheck"] --> S5["5. Open the seals<br/>folds + spot checks"] --> S6["6. Bound<br/>≥ 100 bits"] --> OK(["accept"])
  S1 -.-> X1["✗ changed reply token<br/>✗ changed prompt token<br/>✗ other weights root"]
  S2 -.-> X2["✗ changed softmax value<br/>✗ reply token not the arg-max"]
  S4 -.-> X4["✗ changed proof message<br/>✗ weights differ from<br/>the commitment"]
  classDef bad fill:#f8e1e1,stroke:#c23a3a,color:#1b1b19
  class X1,X2,X4 bad
```

| Step | What it checks | Tampered proofs from our GPT-2 runs rejected here |
|---|---|---|
| 1. Replay | hash weights root, prompt, reply and seals; check the proof-of-work nonce | changed reply token, changed prompt token, other weights root |
| 2. Lookups | all lookups against public tables (exp, GELU, ranges) | changed softmax value, reply token not the arg-max |
| 3. Value ranges | wide values split into limbs of at most 18 bits add back up | none of our GPT-2 runs stopped here |
| 4. Layer equations | 12 layers of matrix products, attention and norms, by sumcheck | changed proof message, weights that differ from the commitment |
| 5. Open the seals | weights then witness commitment: folds and 120 spot checks | none of our GPT-2 runs stopped here |
| 6. Bound | soundness tally of at least 100 bits from the parameters and challenges drawn | not rerun on this version (v6 refused a proof with grinding off, 94.7 bits) |

Limbs: a large number is written as pieces of at most 18 bits, so each piece can be checked against a
table that lists exactly the allowed values for its width. Any failing step means reject; all six passing means accept.

## Results (GPT-2, 1,024-token window, v9, rate 1/4)

Development runs on one H100 host (20 CPU cores, 235 GB RAM), wall time. zkvm-inference's figures are
its row on the inferenceproofs.ai board (GPT-2 rung, one H200, read in December 2026), shown for
context only. The units differ (wall seconds against GPU-seconds) and baby-flash-prove has not run in
the board's harness, so this is not a ranking.

| Per request | zkvm-inference (board) | baby-flash-prove v9 |
|---|---|---|
| Proving | 63.41 GPU-s | 2.01 to 2.07 s wall over the rung's 15 prompts, one process each; about 1.9 s once warm |
| Whole prover process (load, commit weights, prove) | | 4.9 to 5.1 s wall (n = 15) |
| Proof size | 1.277 MB | 0.93 to 0.94 MB |
| Verify (CPU) | 0.215 s | 0.08 s, 20 CPUs; 0.16 s on one thread |
| Peak host memory | 38.94 GiB | 6.4 GB, plus about 56 GB on the GPU |

Verifying under `strace` takes 3.5 to 3.8 s with 20 threads: that is tracing overhead, and it is why the
v6 check records below show 3.1 to 3.9 s. In those same records, 11 of the 15 v6 proofs took 81 to
82 s and the last four 115 to 125 s; the cause was not found.

Rate 1/2 (`BFP_RATE=1`) trades size for speed: 1.63 s warm and 1.26 MB (window 0, n = 5).

### How it got there

| Step | Prove | Proof |
|---|---|---|
| v0: Ligero-style commitment opening whole columns, CPU only | 379.0 s | 61.9 MB |
| v1 to v3b: row-order opening, LogUp-GKR, GPU Reed–Solomon encoding, faster sumcheck engine | 266.4 s | 43.0 MB |
| Basefold-style commitment: queries open small cosets, not columns | 274.9 s | 8.67 MB |
| One LogUp tree for all lookups; Merkle multiproofs | 256.5 s | 1.58 MB |
| Rate 1/4, prover engineering, one-pass folds, proof of work before queries | 116.3 s | 0.99 MB |
| Integer score tables, faster index gathers, huge pages | 79.5 s | 0.99 MB |
| v6: proof of work before every fold round and lookup challenge; verifier enforces ≥ 100 bits | 80.0 s | 1.01 MB |
| v8: values fixed by others are no longer sealed (1,680M to 974M values); exact range table | 61.8 s | 0.95 MB |
| Commitment, lookups and openings on the GPU | 33.0 s | 0.95 MB |
| Witness and layer equations on the GPU; faster NTT | 2.6 s | 0.95 MB |
| v9: unused entries are no longer sealed or looked up (974M to 518M values) | 2.0 s | 0.94 MB |

Each step changes how the prover works, not what it proves. The GPU and CPU provers gave the same proof
bytes on window 0. v4 (a zero-knowledge variant of v3b,
264.7 s, 46.8 MB) is described in `DESIGN.md` and is not in the current code.

### A hole in v6, fixed in v8

v6 checked short ranges as `v * 2^(16 - b)` in [0, 2^16). In a prime field that also accepts some
fractions, so a value could sit outside its range: on a small test model, the v6 verifier accepted a proof
with 116 altered softmax steps. Those edits did not change the reply, and no wrong reply was shown to
pass, but v6 did not deliver its stated bound. v8 looks each value up in a table that lists exactly
the allowed (width, value) pairs. The `doctored` tests in `src/protocol.rs` cover this attack and
changes to every tensor, limb, lookup count and reply token. Do not rely on v6 proofs.

## The six checks, run locally (v6)

These records are of v6 and have not been rerun on v9. The integer model is unchanged, so FIDELITY
carries over. On v9, all 15 prompts were proved and accepted, and P1, a wrong reply and three cheating
provers were refused.

We ran the six checks of the benchmark's STANDARD.md §6 ourselves: the GPT-2 rung's 3 prompt
slots × 5 prompts, 3 trials per control, positions drawn with §6.2's seeded rule, every
verification in a CPU-only container with the network off. All came out as expected.

| Check | Result |
|---|---|
| RUN | 15 proofs from one weights commitment, all accepted |
| MODEL | P1 (prove with one weight changed by one unit): 3/3 refused, the prover fails its own sumcheck. C3 (honest proof against the changed weights' root): 3/3 refused |
| PROMPT | C2 (one prompt token changed): 3/3 refused |
| REPLY | 512 of 512 tokens covered; C1 at the first, last and a seeded middle position: 3/3 refused at each |
| VERIFY WITHOUT WEIGHTS | 45 verifications under strace, no model file opened or present |
| FIDELITY | 99.19% [97.59, 99.87], n = 15, scored with the board's own scorer image; bar 66.62% |

Unchanged copies were accepted in every control. Gaps to the real harness: no public pin yet,
not run on the board's hardware profiles, nothing in the board's `results/`.

## Guarantees, by our own reading of the benchmark's §8

| Criterion | baby-flash-prove v9 | Why |
|---|---|---|
| Integrity | Partly met | stated bound 2^−100.4 for any prover, every term ≥ 101.4 bits, enforced by the verifier; basis not proved |
| Confidentiality | Not met | no zero knowledge: the proof leaks values derived from the weights |
| Fidelity | Met | §8.4 on the 15 replies: mean 98.83% against T_green 93.16% |
| Formally verified | Not met | no machine-checked proof |
| Trust assumptions | Met | transparent: hashes and a Reed–Solomon code, no setup secret |

The benchmark has not graded it. Running more proofs can only change Fidelity and the checks;
the other criteria need a written soundness proof, zero knowledge or a machine-checked proof.

## Layout

| Path | What |
|---|---|
| `DESIGN.md` | statement, integer model, proof system, soundness bound term by term |
| `src/` | the prover and verifier (Rust): `protocol.rs`, `pcs.rs`, `sumcheck.rs`, `circuit.rs`, `soundness.rs` |
| `cuda/` | the GPU prover (`--features cuda`, run with `BFP_GPU=1`) |
| `py/` | integer model calibration (`calibrate.py`), export to the prover (`export.py`), replies |
| `scripts/` | `bench.sh` (variants, n runs), `checks.py` (the six checks) |
| `prompts/` | the GPT-2 rung's prompts and calibration texts |

## Build and run

```sh
uv sync                                     # Python: torch, transformers, numpy
uv run python py/calibrate.py               # integer model -> runs/calib/q.npz
uv run python py/export.py                  # -> runs/calib/ (model.json, weights)
cargo build --release                       # CPU; add --features cuda for the GPU prover
BFP_GPU=1 ./target/release/bfp gpt2 runs/calib --window 0 --reps 3 --negatives --out runs/v9.json
```

`bfp prove-file` / `bfp verify-file` write and check standalone proof files; `verify-file` needs
only `public.json`, the weights root, the tokens and the proof. On the GPU,
GPT-2 proving uses about 56 GB of card memory (tested only on an 80 GB H100). The CPU prover gives the same proof but takes minutes (223 s on
20 cores, one run on a busy host).
