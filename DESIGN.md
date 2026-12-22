# baby-flash-prove

A small prover for one forward pass of an integer GPT-2 (124M), built to try out simplified versions of
[FlashProve](https://github.com/anthropics/FlashProve)'s mechanisms (pinned at
`9e2bdd8ff5bf9c62f18263d7dac189b0400b260c` for reading). It is a research toy: nothing here is
audited, and the soundness bound below (100.4 bits on GPT-2) has no proof behind it.

## Statement

Public inputs are the commitment to the integer weights, the public parameters (shapes, shifts,
softmax and GELU tables) and a window of T = 1,024 tokens: 512 prompt tokens and then 512 reply
tokens. A proof says that every reply token at position `512 + i'`, for `i' < 512`, is the
integer model's first arg-max at position `511 + i'`, in one forward pass over the window. This is
FlashProve's exact-match policy with r = P − 1, so every reply token is checked, the first one
included.

The verifier receives the weights root from a trusted record, never from the proof.

## The integer model (`py/intmodel.py`, `src/model.rs`)

- **Weights.** 13-bit signed weights, one power-of-two scale per tensor. LayerNorm gains are
  folded into the next matrix together with √768, and LayerNorm biases are folded into that
  matrix's bias.
- **Activations.** The residual stream uses scale 2^8 with |x| < 2^21. Matmul outputs are
  `rq(a, k) = floor((a + 2^(k−1)) / 2^k)`, with 16-bit q, k, v, attention outputs and GELU keys.
- **LayerNorm.** Integer mean with remainder, `isqrt` of the sum of squares,
  `Rc = floor(2^30 / σ)`, then `w = rq(c·Rc, 16)`.
- **Softmax.** `u = floor((max − acc) / 2^ks)` in 1/64-nat steps,
  `ex = EX[u] = rne(2^14 exp(−u/64))`, `den = Σ ex`, `R = floor(2^36 / den)`, and
  `y = rq((ex·v)·R, ky)`. The divide happens once per row, after `ex·v`.
- **GELU.** A 2^16-entry lookup table per layer.
- **Logits.** `logit = w_f·Whᵀ + bh`, with padded vocabulary entries pushed down by 2^45.
- **Range conditions.** A value outside its range makes the model undefined on that request, and
  the prover refuses it, as FlashProve does.
- **Calibration.** Shifts are calibrated on two `baseline.jsonl` windows, not on the evaluated
  prompts.
- **Fidelity against fp32** on the rung's slot-1 prompts: teacher-forced top-1 agreement is
  99.4–100% (5 prompts). The integer greedy reply equals the fp32 reply on 3 of the 5 prompts
  and diverges at token 12 and token 9 on the other two. Each proof covers the integer model's own
  reply.

## The proof system (v9)

| Piece | Kept from FlashProve | Simplification |
|---|---|---|
| Field | 64-bit prime field (here Goldilocks) | challenges in the quadratic extension E, about 2^128 |
| Commitment | Reed–Solomon code + Merkle tree | Basefold-style: interleaved Reed–Solomon rows, FRI folds fused with the opening sumcheck, Merkle multiproofs; no code switching, no OOD samples |
| Fiat–Shamir | hash chain | BLAKE3 (FlashProve: BLAKE2b) |
| Reductions | sumcheck for matmuls and products; lookups for non-linear functions | all 753 lookups in one LogUp fraction tree proved by GKR |
| Proof of work | yes | 20 bits before the commitment queries; 12 bits before every fold round and before the lookup challenges |
| Hiding (zero knowledge) | masks, salts | **none** in v9 (v4 had it; see below) |
| Policy | exact match and clipped gap | exact match only |
| Batching | many requests per proof | one request per proof |
| Formal proofs | Lean soundness theorem | none |

The witness commitment (W1, 2^29 values, 518M in use) holds the intermediate tensors that are not determined by others;
the weights have their own (W0, 2^29). Every constraint reduces to claims "committed tensor's MLE at p equals v";
one sumcheck per commitment batches them into a single opening.

**Virtual tensors.** Rounding remainders, the softmax remainder and the lowest limb of each split value
equal a formula in committed values, so they are not committed. The lookups run first and leave one claim
on each; the layer equation that defines it then proves that claim. The verifier refuses if any claim is
left over.

**Unused entries (`Shape` in `src/ctx.rs`).** Layer equations read tensors padded to powers of two, but
only entries in use are committed and looked up. The rest are public constants.
- *Trimmed tensors.* Three quarters of the columns (768 of 1,024), MLP neurons (3,072 of 4,096) and pairs of
  heads (6 of 8) are stored, and seven eighths of the vocabulary (57,344 of 65,536, which covers the 50,257
  real entries). A trimmed tensor becomes two or three aligned blocks.
- *Attention tensors.* `u`, `o`, `ex` and `rs` are only defined for j ≤ i. Heads 2p and 2p + 1 share one T × T
  square: 2p on and below the diagonal, 2p + 1 above it, mirrored by (i, j) → (T−1−i, T−1−j). The diagonal of
  2p + 1 is stored separately.
- *Claims.* A claim on a padded tensor is a sum over its stored entries plus a constant part the verifier
  computes. In the batched opening this only changes the public weights: eq on a block, or eq restricted to a
  triangle, which has a closed form evaluated bit by bit (`tri_eval`).
- *Lookups.* The blocks of a tensor sit at the same low point of the lookup tree. The prover sends the tensor's
  value there for each stored value of the trimmed bits; those give every block's leaf value, and one more
  random point for the trimmed bits leaves a single claim per tensor.
- *Softmax.* The claims on the remainder `rs` weigh exactly the stored causal entries, so the softmax sumcheck
  uses those weights in place of a causal mask. The four unused heads hold zeros and a constant denominator.

**Ranges.** One public table lists the pairs (b, v) with v < 2^b for b up to 18. A range check looks up
the constant width with the value; wider values are split into limbs of at most 18 bits. v6 instead checked
`v * 2^(16 - b)` in [0, 2^16), which also accepts fractions mod p and was unsound.

**GPU prover (`cuda/`, `src/gpu.rs`).** With `BFP_GPU=1` the witness, commitment, lookups, layer
equations and openings run on the GPU. The witness is computed from the committed weights, while a CPU
thread checks that they equal the model's; the prover refuses if they differ.

**Commitment (`src/pcs.rs`).** A vector of 2^n values is R = 2^r rows by C = 2^c columns. Each row is
Reed–Solomon encoded at rate 2^−BFP_RATE (on the GPU or CPU). Merkle leaf t holds all R
rows at the 2^a0 positions of one coset. The opening sumcheck folds the row variables first, then
the column variables low bit first; the prover folds the codeword with the same challenge (FRI) and
commits the folded codeword after each group of folds. The last 2^BFP_FINAL coefficients go in the
clear. Then the prover grinds BFP_POW bits and Q queries walk every layer. Q = ceil((101 − pow) /
b) with b = −log2(1 − (1 − ρ)/2) bits per query (unique decoding): with pow = 20, Q = 196 at rate 1/2
and Q = 120 at rate 1/4.

**LogUp (`src/ctx.rs`, `logup_merged`).** All lookups share one fraction tree of 2^29 leaves (497M in use). Each
block of a lookup's entries holds 1/(α − γ(table + 1) − f), padding is 1/1 and the public pad count is
subtracted. The table side sends one sum per table; their total must equal the root.

**Prover-only speedups (no change to what is proved or checked).** Everything on the GPU; Gruen's eq split in
the GKR and eq-first sumchecks; fused fold-and-round; coset-wise folding that builds each committed
layer in one pass; integer score tables per head.

**Configuration used for the results.** The defaults with `BFP_GPU=1`; `BFP_RATE=1` for rate 1/2
(less memory, larger proof).

## Soundness: the stated bound (v9)

**Statement.** For any prover, the probability that `bfp verify` accepts a proof of a reply that is
not the integer model's arg-max reply for the committed weights and the given prompt is at most
**2^−100**, for one request per proof, under the default parameters below. Expression: the sum of
the terms in the table, total = −log2(Σ 2^−tᵢ). **Basis: not proved.** Each term applies a published
bound to one step; nobody has written the composition for this verifier, and Fiat–Shamir is taken in
the random-oracle model without further analysis. Proof-of-work bits are counted as bits of the term
they precede, as stwo and ethSTARK count them.

**The verifier enforces it.** `verify` computes the tally from the spec, the parameters and the
challenges it actually drew (`src/soundness.rs`), and refuses to accept when any term or the total is
under 100 bits. It also refuses to run while the test-only LENIENT switch is on. Each run's JSON
records the tally.

**Terms on GPT-2** (window 0; the same on every window, since sizes are fixed):

| Term | Bits | Basis |
|---|---|---|
| Queries, weights commitment | 101.4 | unique decoding: a word δ-far (δ < (1 − ρ)/2) passes one query w.p. ≤ 1 − δ; 120 queries × 0.678 + 20 bits of proof of work |
| Queries, witness commitment | 101.4 | same |
| Folds, weights commitment | 109.0 | proximity gaps in the unique-decoding radius (BCIKS20): a fold of a length-L codeword errs w.p. ≤ L/\|E\|; 12 bits of proof of work before every row and column round |
| Folds, witness commitment | 109.0 | same; codewords of 2^29 |
| Lookup identity | 111.0 | Schwartz–Zippel on the cleared LogUp identity, degree (2^29 leaves + table rows) × (columns − 1); 12 bits of proof of work before α, β and before γ |
| Sumcheck, GKR and random points | 113.7 | Schwartz–Zippel, degree ≤ 4 per challenge drawn |
| Claim batching | 117.6 | (claims − 1)/\|E\| per batch |
| Hash collisions | 128.0 | BLAKE3, 256-bit output |
| **Total** | **100.4** | |

\|E\| = p² ≈ 2^128 (Goldilocks quadratic extension).

**Default parameters (the benchmark's).** `BFP_ROWS=2 BFP_RATE=2 BFP_A0=3 BFP_A=4 BFP_FINAL=9
BFP_POW=20 BFP_GRIND=12`; lookup grinding is fixed at 12 bits. Changing a parameter changes the
tally; a verifier set under 100 bits refuses to accept (tested with `BFP_GRIND=0` on GPT-2).

**Trust assumptions.** baby-flash-prove is transparent: no setup step produces a secret. Proving and
verifying use public parameters only (shapes, shifts, the softmax and GELU tables in
`public.json`), the weights commitment is a Merkle root anyone with the weights can recompute, and
soundness rests on BLAKE3 (modelled as a random oracle) and the Reed–Solomon code, nothing else.
Proofs are publicly checkable: `bfp verify-file PUBLIC.json ROOT TOKENS.json PROOF.bin` needs no
key, no weights and no GPU.

**Refusals.** `prove` refuses, with no proof, when one of its own checks fails on the witness, for
example when the weights it computes with differ from the committed ones ("prover failed its own
check"). That is the expected outcome of STANDARD.md's P1 control.

**What is not claimed.** No machine-checked or written proof; no analysis beyond the random-oracle
model; no audit. Under STANDARD.md §8.2 a bound that is not proved grades at most Partly met.

Results: `report/results.html` (v0–v3b), raw runs in `runs/bench/`; v5 runs are `runs/bench/final-*`.
Snapshots of earlier versions: `runs/snapshots/` (v3b Ligero, v4 zero knowledge, v5n).

## Zero knowledge (v4 only; not in v9)

This section describes `runs/snapshots/v4-src.tar.gz`, built on the v3b Ligero commitment. v5 drops
it to work on proving time and proof size.

Of the systems on the GPT-2 rung, only FlashProve claims zero knowledge. The claim cards of SASH and
DeepProve record it as "not stated". What all three share is that the verifier does not hold the
weights: it gets a commitment. v4 keeps that and adds hiding, following FlashProve's design
(`blocks/iop/hp.h`, `blocks/iop/psc.h`, protocol §5.1–5.3). The hiding is **designed and argued
here, not proved**, and the code has not been audited.

**Goal.** Honest-verifier zero knowledge, made non-interactive by Fiat–Shamir with salted
commitments. A simulator that never sees the weights or the witness should be able to produce the
proof's distribution from the public inputs. Masks come from OS entropy stretched by BLAKE3, so
the hiding is computational at best.

**Not hidden, by design.**
- the architecture and padded shapes, the quantization shifts, and the softmax and GELU tables;
- the prompt and the reply, and the fact that a proof exists (the model's reply is the arg-max);
- proof size and timing;
- the number of proofs made against one weights commitment (each proof states its index).

**Mechanisms.**
1. **Hiding commitments.**
   - Each row's Reed–Solomon message is its C data values followed by t random values, a random
     tail, so the polynomial has degree < C + t. Any t positions of the codeword are then uniform
     whatever the data.
   - Each Merkle leaf hashes a column with a 32-byte random salt.
   - Opened columns are counted per commitment: the weights commitment allows B proofs of Q
     queries each, with t ≥ Q·B. `prove` refuses the (B+1)-th proof. FlashProve re-encodes its
     weight table into linked "leaf tables" to lift this limit; v4 has no leaf tables.
2. **Masks over the extension field.** Challenges live in E = F[w]/(w² − 7). A mask over F would
   leave the component of a value off the line it spans exposed. Every mask is therefore a pair of
   F entries (re + w·im). The witness commitment holds a mask tensor `zk.mask` drawn at random
   before any challenge. Every mask entry is allocated once, in a fixed order that prover and
   verifier share. Its size is fixed by a dry run of the verifier, and the prover checks at the end
   that it used exactly that many.
3. **Nothing is sent in the clear except the reply.** A tensor evaluation is never sent. It stays
   an unknown in a linear relation with a public target. Such relations are collected and
   discharged at the end by the batched opening.
   - Linear checks (residual adds, limb sums, softmax denominators, one arg-max per row, the LogUp
     leaf identities) become linear relations directly.
   - Products go through the masked sumcheck.
4. **Masked sumcheck** (FlashProve's PSC). It proves Σₓ S(x) = t₀ + σ, where σ is a linear form in
   the unknowns. It runs the sumcheck on H = U + ε·(S′ − σ·Πψ).
   - **U** is the hiding polynomial: U = Σₗ wₗ(Xₗ)·Π_{j>l} ψⱼ(Xⱼ), with ψ = X for a summed variable
     and ψ = 1 for Y. Its coefficients are fresh masks. The prover sends ΣU before the verifier draws
     ε. The round polynomials of H are then uniform among those that pass the verifier's checks.
   - **S′** replaces each shown map F (a committed tensor, a lookup combination, or a virtual value
     such as attention scores or a GKR layer) with F + c·Y. Here c is a fresh mask and Y is an
     extra variable summed at Y = 0, so the X rounds are unchanged.
   - After Y's challenge β ≠ 0, the prover sends e = F(γ) + β·c, which is uniform. The verifier
     evaluates S at the e's.
   - What is left is one linear relation in the masks and σ: U(γ, β) − ε·Πψ(γ)·σ =
     final − ε·S(γ, e). There is also one relation F(γ) + β·c = e per committed map. A virtual map
     passes e − β·c on as the next step's target.
5. **LogUp-GKR without division.** The root fractions of the 774 lookup trees and the table side
   Σⱼ mⱼ/(α − tⱼ) go into one more fraction tree. Each table side is a linear form in its committed
   multiplicities, entered as the fraction (−S_t, 1). The statement is then "the root numerator is
   0". Root values are sent masked (e = v + c).
6. **Batched, hiding opening.** All linear relations are combined with powers of a challenge λ.
   - **Weights.** A masked sumcheck over the weights commitment reduces their part to an
     evaluation. The rest, now a linear form on the witness commitment, becomes its σ. Its masks are
     in `zk.mask`.
   - **Witness.** A masked sumcheck over the witness commitment reduces everything to one
     evaluation. Its hiding coefficients cannot sit in the data it opens, so they are kept in a
     dedicated extra row m_U of the witness matrix.
   - **Combinations of rows.** The evaluations are opened by combinations of rows, each masked by a
     fresh random row of the witness matrix. Both matrices have the same C and the same query
     positions.

     | Row combination | Proves |
     |---|---|
     | eq(γ_row)·rows(weights) + β·m_W | the weights' masked end value |
     | eq(γ′_row)·rows(witness) + β′·m_1 | the witness's masked end value |
     | m_U + β″·m_2 | the hiding coefficients' value, after y₂ = ⟨m_2, h⟩ is sent |
     | Σ gⁱ·rows(both) + m_0 | proximity |

     Each combination is uniform given the one value it proves. That value is a masked end value,
     uniform too, or public.

**Parameters.** C = 2^18 columns for both commitments and B = 64 proofs per weights commitment. Q
and t are solved together with t = Q·B. The rate is ρ = (C + t)/2C, about 0.53, and each query
contributes −log₂(1 − (1 − ρ)/2) bits. Q = 260 gives at least 100 bits under the unique-decoding
bound. The code computes Q and asserts the 100 bits.

**Tests.**
- **Mask rank.** With fixed challenges, the masked sumcheck's messages are affine in the masks.
  The map from masks to messages, modulo the verifier's checks, must have full rank over F (two
  coordinates per E value).
- **Fresh masks.** Every proof element changes when the masks are redrawn and the witness and the
  challenges are fixed.
- **Verifier without weights.** Verification runs with the weights removed from the model.
- **One-time masks.** Mask entries are used exactly once, and the count matches the plan.
- **Soundness tests.** The eight soundness tests and the per-tensor sweep are rerun on the tiny
  model and on GPT-2.

