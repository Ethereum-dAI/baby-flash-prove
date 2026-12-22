//! Commit, prove, verify.
//!
//! Statement: for the committed integer weights, the public parameters (shapes, shifts, tables)
//! and a public window of T tokens (prompt then reply), each token at positions prompt ..
//! prompt + 2^chk_bits - 1 is the integer model's first arg-max at the position before it, in one
//! forward pass over the window.

use crate::circuit::{Pub, constraints};
use crate::ctx::*;
use crate::field::{E, F};
use crate::model::Model;
use crate::pcs::{self, Committed, Opening};
use crate::sumcheck::{Chan, Res, check};
use rayon::prelude::*;
use std::time::Instant;

pub struct Proof {
    pub root: [u8; 32],
    pub msgs: Vec<E>,
    pub openings: Vec<Opening>,
}

impl Proof {
    pub fn bytes(&self) -> usize {
        32 + self.msgs.len() * 16 + self.openings.iter().map(|o| o.bytes()).sum::<usize>()
    }
}

/// Digest of the public parameters: shapes, shifts and tables.
pub fn params_digest(m: &Model) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(format!("{:?}|{:?}", m.cfg, m.shifts).as_bytes());
    for x in m.ex.iter().chain(m.gt.iter().flatten()) {
        h.update(&x.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

pub struct WeightCommitment {
    pub data: Vec<F>,
    pub cm: Committed,
    pub root: [u8; 32],
}

/// The commitment ID: hash of the parameters' digest and the weights root.
pub fn commitment_id(m: &Model, root: &[u8; 32]) -> String {
    let mut h = blake3::Hasher::new();
    h.update(&params_digest(m));
    h.update(root);
    h.finalize().to_hex().to_string()
}

pub fn commit_weights(m: &Model, sp: &Spec) -> WeightCommitment {
    let mut data = crate::field::par_filled(sp.size(WT), F::ZERO);
    for d in sp.tensors.iter().filter(|d| d.commit == WT) {
        let src = &m.w[&d.name];
        assert_eq!(src.len(), 1 << d.bits, "{}", d.name);
        data[d.off..d.off + src.len()].par_iter_mut().zip(src.par_iter()).for_each(|(o, &x)| *o = F::from_i64(x));
    }
    let cm = pcs::commit(&data, sp.nbits[WT]);
    let root = cm.root();
    WeightCommitment { data, cm, root }
}

fn start(ch: &mut Chan, m: &Model, wroot: &[u8; 32], toks: &[usize]) {
    ch.tr.absorb_bytes(&params_digest(m));
    ch.tr.absorb_bytes(wroot);
    let tb: Vec<u8> = toks.iter().flat_map(|&t| (t as u32).to_le_bytes()).collect();
    ch.tr.absorb_bytes(&tb);
}

pub struct Timings(pub Vec<(String, f64)>);

pub fn prove(m: &Model, sp: &Spec, wc: WeightCommitment, toks: &[usize]) -> Result<(Proof, Timings, WeightCommitment), String> {
    check_window(m, toks)?;
    if crate::mech::get().gpu {
        if let Some(why) = pcs::gpu_blocker(sp.nbits[W1]).filter(|w| !w.starts_with("small")) {
            static WARN: std::sync::Once = std::sync::Once::new();
            WARN.call_once(|| eprintln!("warning: BFP_GPU=1, but the CPU prover runs: {why}"));
        }
    }
    #[cfg(feature = "cuda")]
    if wc.cm.dev.is_some() && pcs::on_gpu(sp.nbits[W1]) && !crate::sumcheck::lenient() {
        return prove_gpu(m, sp, wc, toks);
    }
    prove_with(m, sp, wc, toks, |_| {})
}

/// A window is T tokens, each a real vocabulary id. Ids are bound only through their low v_bits
/// bits, so a larger id must be refused here, by prover and verifier alike.
pub fn check_window(m: &Model, toks: &[usize]) -> Res<()> {
    let c = &m.cfg;
    check(toks.len() == c.t(), &format!("the window has {} tokens, not {}", toks.len(), c.t()))?;
    match toks.iter().position(|&t| t >= c.v_real) {
        Some(i) => Err(format!("token {} at position {i} is not below the vocabulary size {}", toks[i], c.v_real)),
        None => Ok(()),
    }
}

/// The matrices whose products the GPU computes in f64; their entries must stay under 2^24.
fn f64_matrix(name: &str) -> bool {
    matches!(name.rsplit('.').next(), Some("Wq" | "Wk" | "Wv" | "Wo" | "Wf" | "Wp" | "Wh"))
}

/// The model's weights are the committed ones, and the matrices are small enough for the GPU's
/// exact f64 products. Biases and embeddings are added as integers and have no such bound.
pub(crate) fn weights_match(m: &Model, sp: &Spec, data: &[F]) -> Res<()> {
    let same = sp.tensors.par_iter().filter(|d| d.commit == WT).all(|d| {
        let w = &m.w[&d.name];
        w.len() == 1 << d.bits && w.par_chunks(1 << 16).zip(data[d.off..d.off + w.len()].par_chunks(1 << 16)).all(|(a, b)| a.iter().zip(b).all(|(&x, y)| F::from_i64(x) == *y))
    });
    check(same, "the model's weights are not the committed ones")?;
    for d in sp.tensors.iter().filter(|d| d.commit == WT && f64_matrix(&d.name)) {
        let top = m.w[&d.name].par_iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
        check(top < 1 << 24, &format!("{} has an entry of 2^{:.2}; the GPU prover needs matrix entries under 2^24 (the CPU prover has no such limit)", d.name, (top as f64).log2()))?;
    }
    Ok(())
}

/// The whole prover on the GPU: the same proof as `prove_with`, byte for byte.
#[cfg(feature = "cuda")]
fn prove_gpu(m: &Model, sp: &Spec, wc: WeightCommitment, toks: &[usize]) -> Result<(Proof, Timings, WeightCommitment), String> {
    let t = Instant::now();
    // the GPU computes with the committed weights; the CPU meanwhile checks that they are the
    // model's, so a prover handed other weights refuses instead of proving the committed model
    let (r, same): (Result<_, String>, Res<()>) = std::thread::scope(|s| {
        let h = s.spawn(|| weights_match(m, sp, &wc.data));
        let r = crate::gpu::witness(m, sp, &wc.cm.dev.as_ref().unwrap().data, toks).map(|(w1, vt, w1p, vtp)| {
            let t_wit = t.elapsed().as_secs_f64();
            (pcs::commit_buf(w1p, sp.nbits[W1]), w1, vt, vtp, t_wit)
        });
        (r, h.join().unwrap())
    });
    same.map_err(|e| format!("prover failed its own check: {e}"))?;
    let (c1, w1, vt, vtp, t_wit) = r?;
    let tm = vec![("witness".to_string(), t_wit), ("commit: witness (W1)".to_string(), t.elapsed().as_secs_f64() - t_wit)];
    let root = wc.root;
    let data = Data { cv: [wc.data, vec![], vec![]], pk: [vec![], vec![], vec![]], cm: [Some(wc.cm), Some(c1), None], vt: Some(vt), w1: Some(w1), vtp: Some(vtp) };
    prove_committed(m, sp, data, root, toks, tm)
}

/// `tamper` edits the witness before it is committed (cheating-prover tests only).
pub fn prove_with(
    m: &Model,
    sp: &Spec,
    wc: WeightCommitment,
    toks: &[usize],
    tamper: impl FnOnce(&mut crate::model::Tensors),
) -> Result<(Proof, Timings, WeightCommitment), String> {
    prove_doctored(m, sp, wc, toks, tamper, |_| {}, |_| {})
}

/// `prove_with`, and `doctor` edits every value the prover holds (limbs and virtual tensors too)
/// before the lookups are counted, `doctor_counts` after (cheating-prover tests only).
fn prove_doctored(
    m: &Model,
    sp: &Spec,
    wc: WeightCommitment,
    toks: &[usize],
    tamper: impl FnOnce(&mut crate::model::Tensors),
    doctor: impl FnOnce(&mut Data),
    doctor_counts: impl FnOnce(&mut Data),
) -> Result<(Proof, Timings, WeightCommitment), String> {
    let mut tm = vec![];
    let mut t0 = Instant::now();
    let mut lap = |name: &str, tm: &mut Vec<(String, f64)>| {
        tm.push((name.to_string(), t0.elapsed().as_secs_f64()));
        t0 = Instant::now();
    };
    let mut fwd = m.forward(toks).map_err(|e| e.0)?;
    tamper(&mut fwd);
    lap("witness: forward pass", &mut tm);
    let WeightCommitment { data: wdata, cm: wcm, root: wroot } = wc;
    let mut data = build_w1(sp, &fwd, wdata)?;
    doctor(&mut data);
    pack(sp, &mut data)?;
    count_multiplicities(sp, &mut data)?;
    doctor_counts(&mut data);
    sp.tables.iter().try_for_each(|t| pack_tensor(sp, &mut data, t.mult))?;
    drop(fwd);
    lap("witness: limbs, multiplicities", &mut tm);
    let c1 = pcs::commit(&data.pk[W1], sp.nbits[W1]);
    #[cfg(feature = "cuda")]
    if c1.dev.is_some() && wcm.dev.is_some() {
        data.vt = Some(crate::gpu::Buf::from(&data.cv[VT]));
        data.w1 = Some(crate::gpu::Buf::from(&data.cv[W1]));
        data.vtp = Some(crate::gpu::Buf::from(&data.pk[VT]));
    }
    data.cm = [Some(wcm), Some(c1), None];
    // a cheating prover's weights must reach the GPU too, which otherwise computes with the
    // committed copy (and so proves the honest statement)
    #[cfg(feature = "cuda")]
    if crate::sumcheck::lenient() {
        if let Some(d) = data.cm[WT].as_mut().unwrap().dev.as_mut() {
            d.data = crate::gpu::Buf::from(&data.cv[WT]);
        }
    }
    lap("commit: witness (W1)", &mut tm);
    prove_committed(m, sp, data, wroot, toks, tm)
}

/// Everything after the witness commitment.
fn prove_committed(m: &Model, sp: &Spec, data: Data, wroot: [u8; 32], toks: &[usize], tm: Vec<(String, f64)>) -> Result<(Proof, Timings, WeightCommitment), String> {
    let r1 = data.cm[W1].as_ref().unwrap().root();
    let mut ch = Chan::new(true, vec![]);
    start(&mut ch, m, &wroot, toks);
    ch.tr.absorb_bytes(&r1);
    ch.grind(crate::soundness::LOOKUP_GRIND)?;
    let (alpha, beta) = (ch.challenge(), ch.challenge());
    let mut ctx = Ctx::new(sp, ch, Some(&data));
    ctx.alpha = alpha;
    ctx.beta = beta;
    let pb = Pub { m, toks };
    let fail = |e: String| format!("prover failed its own check: {e}");
    // lookups first: they leave one claim on each virtual tensor, which the layer equations prove
    check_lookups(&mut ctx).map_err(fail)?;
    check_limbs(&mut ctx).map_err(fail)?;
    ctx.mark("constraints: limbs");
    constraints(&mut ctx, &pb).map_err(fail)?;
    ctx.no_virtual_claims().map_err(fail)?;
    let mut openings = vec![];
    let commits = [(WT, wroot), (W1, r1)];
    for (cm, root) in commits {
        openings.push(open_commitment(&mut ctx, cm, &root, None).map_err(fail)?.unwrap());
        ctx.mark(&format!("opening: commitment {cm}"));
    }
    let mut timings = tm;
    timings.extend(ctx.timing.iter().cloned());
    let proof = Proof { root: r1, msgs: ctx.ch.msgs, openings };
    let Data { cv: [wdata, _, _], cm: [wcm, _, _], .. } = data;
    let wc = WeightCommitment { data: wdata, cm: wcm.unwrap(), root: wroot };
    Ok((proof, Timings(merge(timings)), wc))
}

/// Sum repeated phase names, keep first-seen order.
fn merge(v: Vec<(String, f64)>) -> Vec<(String, f64)> {
    let mut out: Vec<(String, f64)> = vec![];
    for (n, t) in v {
        if let Some(e) = out.iter_mut().find(|e| e.0 == n) {
            e.1 += t;
        } else {
            out.push((n, t));
        }
    }
    out
}

/// Verify with the weights root from a trusted record (never from the proof).
pub fn verify(m: &Model, sp: &Spec, wroot: &[u8; 32], toks: &[usize], proof: &Proof) -> Res<()> {
    verify_tally(m, sp, wroot, toks, proof).map(|_| ())
}

/// Verify, and return the soundness tally of this verification (computed from the spec, the
/// parameters and the challenges actually drawn). A tally under 100 bits is a rejection.
pub fn verify_tally(m: &Model, sp: &Spec, wroot: &[u8; 32], toks: &[usize], proof: &Proof) -> Res<crate::soundness::Tally> {
    if crate::sumcheck::lenient() {
        return Err("refused: the test-only LENIENT switch is on".into());
    }
    check_window(m, toks)?;
    check(proof.openings.len() == 2, "proof has the wrong number of openings")?;
    let mut ch = Chan::new(false, proof.msgs.clone());
    start(&mut ch, m, wroot, toks);
    ch.tr.absorb_bytes(&proof.root);
    ch.grind(crate::soundness::LOOKUP_GRIND)?;
    let (alpha, beta) = (ch.challenge(), ch.challenge());
    let mut ctx = Ctx::new(sp, ch, None);
    ctx.alpha = alpha;
    ctx.beta = beta;
    let pb = Pub { m, toks };
    check_lookups(&mut ctx)?;
    check_limbs(&mut ctx)?;
    constraints(&mut ctx, &pb)?;
    ctx.no_virtual_claims()?;
    let commits = [(WT, *wroot), (W1, proof.root)];
    for (k, (cm, root)) in commits.into_iter().enumerate() {
        open_commitment(&mut ctx, cm, &root, Some(proof.openings.get(k).ok_or("missing opening")?))?;
    }
    if ctx.ch.pos != proof.msgs.len() {
        return Err("proof has trailing messages".into());
    }
    let t = crate::soundness::tally(sp, ctx.ch.tr.draws, &ctx.batches);
    if t.min() < crate::soundness::TARGET || t.total < crate::soundness::TARGET {
        return Err(format!("refused: soundness tally below {} bits: {}", crate::soundness::TARGET, t.line()));
    }
    Ok(t)
}

/// Doctored proofs must never be accepted. Each prover here keeps its transcript consistent and
/// ignores its own failed checks (LENIENT), so only the verifier stands in the way.
#[cfg(test)]
mod doctored {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;

    struct Case {
        m: Model,
        sp: Spec,
        toks: Vec<usize>,
        root: [u8; 32],
    }

    /// The tiny model with 17-bit softmax remainders, as GPT-2 has in 9 of its 12 layers.
    fn case() -> Case {
        let mut m = crate::model::tiny_model(1);
        m.shifts.iter_mut().for_each(|s| s.ks = 17);
        let sp = crate::circuit::spec(&m);
        let prompt: Vec<usize> = (0..m.cfg.prompt).map(|i| (i * 7 + 3) % m.cfg.v_real).collect();
        let toks = [prompt.clone(), m.greedy(&prompt).ok().unwrap()].concat();
        let root = commit_weights(&m, &sp).root;
        Case { m, sp, toks, root }
    }

    /// Prove with every doctor in parallel under LENIENT, then return the names of the doctored
    /// proofs that the (strict) verifier accepts.
    fn accepted<D: Fn(&mut Data) + Sync>(c: &Case, doctors: &[(String, bool, D)]) -> Vec<String> {
        LENIENT.store(true, Relaxed);
        let proofs: Vec<Result<Proof, String>> = doctors
            .par_iter()
            .map(|(_, after_counts, d)| {
                let wc = commit_weights(&c.m, &c.sp);
                let (before, after) = (|x: &mut Data| if !after_counts { d(x) }, |x: &mut Data| if *after_counts { d(x) });
                prove_doctored(&c.m, &c.sp, wc, &c.toks, |_| {}, before, after).map(|r| r.0)
            })
            .collect();
        LENIENT.store(false, Relaxed);
        doctors
            .iter()
            .zip(&proofs)
            .filter(|(_, p)| verify(&c.m, &c.sp, &c.root, &c.toks, p.as_ref().expect("lenient prover")).is_ok())
            .map(|(d, _)| d.0.clone())
            .collect()
    }
    use crate::sumcheck::LENIENT;

    fn at(sp: &Spec, name: &str) -> (usize, usize, usize) {
        let d = &sp.tensors[sp.id(name)];
        (d.commit, d.off, 1 << d.bits)
    }

    #[test]
    fn honest_proof_is_accepted() {
        let _l = crate::sumcheck::test_lock();
        let c = case();
        let (p, _, _) = prove(&c.m, &c.sp, commit_weights(&c.m, &c.sp), &c.toks).unwrap();
        verify(&c.m, &c.sp, &c.root, &c.toks, &p).unwrap();
    }

    /// Every tensor (weights, values, limbs, virtual remainders, lookup counts), one entry moved
    /// by one in every block that is stored: large blocks, tail blocks and diagonals (layers after
    /// the first repeat its shapes, so there one block each). The weights commitment stays the
    /// published one.
    #[test]
    fn any_changed_value_is_refused() {
        let _l = crate::sumcheck::test_lock();
        let c = case();
        let mut doctors = vec![];
        let (mut tails, mut diagonals) = (0, 0);
        for (i, d) in c.sp.tensors.iter().enumerate() {
            let blocks: Vec<_> = d.parts.iter().enumerate().flat_map(|(k, p)| p.blocks.iter().map(move |b| (k, p, b))).collect();
            let later = d.name.starts_with('l') && !d.name.starts_with("l0.") && !d.name.starts_with("lnf");
            for (n, (k, p, b)) in blocks.iter().enumerate() {
                if later && n != i % blocks.len() {
                    continue;
                }
                tails += (b.c0 > 0) as usize;
                diagonals += (*k == 1) as usize;
                let x = d.dense(*k, (b.c0 << p.low()) + (i * 7919 + 1) % (1 << b.bits));
                let (cm, at) = (d.commit, d.off + x);
                doctors.push((format!("{} part {k} block {n}", d.name), d.name.starts_with("mult."), move |x: &mut Data| x.cv[cm][at] += F::ONE));
            }
        }
        assert!(doctors.len() > 250 && tails > 50 && diagonals > 5, "{} {tails} {diagonals}", doctors.len());
        assert_eq!(accepted(&c, &doctors), Vec::<String>::new());
    }

    /// Entries that are not stored are public constants. A prover that holds something else there
    /// is refused, or sends the honest proof (it never used the entry).
    #[test]
    fn unstored_entries_cannot_change_a_proof() {
        let _l = crate::sumcheck::test_lock();
        let c = case();
        let honest = crate::io::encode(&prove(&c.m, &c.sp, commit_weights(&c.m, &c.sp), &c.toks).unwrap().0);
        let cases: Vec<(String, usize, usize)> = c.sp.tensors.iter().enumerate().filter(|(_, d)| d.shape != FULL).map(|(i, d)| {
            let mut stored = vec![false; 1 << d.bits];
            for (k, p) in d.parts.iter().enumerate() {
                (0..p.m << p.low()).for_each(|y| assert!(!std::mem::replace(&mut stored[d.dense(k, y)], true), "{} stores an entry twice", d.name));
            }
            let free: Vec<usize> = (0..stored.len()).filter(|&x| !stored[x]).collect();
            (d.name.clone(), d.commit, d.off + free[i * 7919 % free.len()])
        }).collect();
        assert!(cases.len() > 60);
        LENIENT.store(true, Relaxed);
        let proofs: Vec<Proof> = cases.par_iter().map(|&(_, cm, at)| {
            prove_doctored(&c.m, &c.sp, commit_weights(&c.m, &c.sp), &c.toks, |_| {}, |x| x.cv[cm][at] += F::ONE, |_| {}).expect("lenient prover").0
        }).collect();
        LENIENT.store(false, Relaxed);
        let mut same = 0;
        for ((name, _, _), p) in cases.iter().zip(&proofs) {
            if verify(&c.m, &c.sp, &c.root, &c.toks, p).is_ok() {
                assert!(crate::io::encode(p) == honest, "{name}: a different proof was accepted");
                same += 1;
            }
        }
        assert!(same < cases.len());
    }

    /// The folded tensors store exactly the causal entries of the heads in use.
    #[test]
    fn folding_stores_the_causal_entries() {
        let c = case();
        let d = &c.sp.tensors[c.sp.id("l0.u")];
        let (t, hs) = (c.m.cfg.t(), c.m.cfg.h_cov());
        assert!(hs * c.m.cfg.dh() >= c.m.cfg.d_real && hs < c.m.cfg.hp());
        let mut at: Vec<usize> = d.parts.iter().enumerate().flat_map(|(k, p)| (0..p.m << p.low()).map(move |y| (k, y))).map(|(k, y)| d.dense(k, y)).collect();
        at.sort();
        let want: Vec<usize> = (0..hs * t * t).filter(|x| x % t <= (x / t) % t).collect();
        assert_eq!(at, want);
    }

    /// A prover that assumes another padding value than the published one. Where the
    /// protocol never evaluates the padding, that prover sends exactly the honest proof; nothing
    /// else passes.
    #[test]
    fn wrong_padding_is_refused() {
        let _l = crate::sumcheck::test_lock();
        let c = case();
        let honest = crate::io::encode(&prove(&c.m, &c.sp, commit_weights(&c.m, &c.sp), &c.toks).unwrap().0);
        let names: Vec<&str> = vec!["x1", "l0.q", "l0.q.r", "l0.ln1.w", "l0.ln1.rw", "l0.h", "l0.h.r", "l0.g", "l0.ao.r", "d.lb0", "d.lb2"];
        LENIENT.store(true, Relaxed);
        let proofs: Vec<Proof> = names.par_iter().map(|n| {
            let mut sp = crate::circuit::spec(&c.m);
            let i = sp.id(n);
            assert_ne!(sp.tensors[i].shape, FULL);
            sp.tensors[i].pad += F::ONE;
            let d = sp.tensors[i].clone();
            let Shape::Trim { s, t, m } = d.shape else { panic!() };
            // its padded tensor holds that value too
            let doctor = |x: &mut Data| (0..1usize << d.bits).filter(|y| (y >> s) & ((1 << t) - 1) >= m).for_each(|y| x.cv[d.commit][d.off + y] = d.pad);
            prove_doctored(&c.m, &sp, commit_weights(&c.m, &sp), &c.toks, |_| {}, doctor, |_| {}).expect("lenient prover").0
        }).collect();
        LENIENT.store(false, Relaxed);
        let ok: Vec<&str> = names.iter().zip(&proofs).filter(|(_, p)| verify(&c.m, &c.sp, &c.root, &c.toks, p).is_ok()).map(|(n, p)| {
            assert!(crate::io::encode(p) == honest, "{n}: a different proof was accepted");
            *n
        }).collect();
        // these are only evaluated through their stored values
        assert_eq!(ok, ["l0.q.r", "l0.ln1.rw", "l0.h", "l0.h.r", "l0.ao.r"]);
    }

    /// A reply token that is not the model's top choice, at every reply position.
    #[test]
    fn wrong_reply_is_refused() {
        let _l = crate::sumcheck::test_lock();
        let c = case();
        for p in c.m.cfg.prompt..c.toks.len() {
            let mut toks = c.toks.clone();
            toks[p] = (toks[p] + 1) % c.m.cfg.v_real;
            LENIENT.store(true, Relaxed);
            let r = prove_with(&c.m, &c.sp, commit_weights(&c.m, &c.sp), &toks, |_| {});
            LENIENT.store(false, Relaxed);
            let (proof, _, _) = r.expect("lenient prover");
            assert!(verify(&c.m, &c.sp, &c.root, &toks, &proof).is_err(), "reply position {p}");
        }
    }

    /// A window of the wrong length, or an id past the vocabulary, is refused by the verifier
    /// (ids are bound only through their low bits, so id + 2^v_bits would alias id) and by the prover.
    #[test]
    fn malformed_windows_are_refused() {
        let _l = crate::sumcheck::test_lock();
        let c = case();
        let (p, _, _) = prove(&c.m, &c.sp, commit_weights(&c.m, &c.sp), &c.toks).unwrap();
        let (vr, alias) = (c.m.cfg.v_real, 1usize << c.m.cfg.v_bits);
        let mut bad: Vec<Vec<usize>> = vec![c.toks[1..].to_vec(), [c.toks.clone(), vec![0]].concat()];
        for p in [1, c.m.cfg.prompt, c.toks.len() - 1] {
            for t in [vr, c.toks[p] + alias] {
                let mut w = c.toks.clone();
                w[p] = t;
                bad.push(w);
            }
        }
        for w in &bad {
            let e = verify(&c.m, &c.sp, &c.root, w, &p).unwrap_err();
            assert!(e.contains("window has") || e.contains("vocabulary size"), "{e}");
            let e = prove(&c.m, &c.sp, commit_weights(&c.m, &c.sp), w).err().expect("prover refuses");
            assert!(e.contains("window has") || e.contains("vocabulary size"), "{e}");
        }
    }

    /// An accepted proof with an extra opening, or an extra root in an opening, is refused.
    #[test]
    fn padded_proofs_are_refused() {
        let _l = crate::sumcheck::test_lock();
        let c = case();
        let (p, _, _) = prove(&c.m, &c.sp, commit_weights(&c.m, &c.sp), &c.toks).unwrap();
        let mut more = Proof { root: p.root, msgs: p.msgs.clone(), openings: p.openings.clone() };
        more.openings.push(p.openings[0].clone());
        assert!(verify(&c.m, &c.sp, &c.root, &c.toks, &more).is_err());
        for k in 0..2 {
            let mut q = crate::io::decode(&crate::io::encode(&p)).unwrap();
            q.openings[k].roots.push([7; 32]);
            assert!(verify(&c.m, &c.sp, &c.root, &c.toks, &q).is_err(), "opening {k}");
        }
    }

    /// The prover's weights check: other weights are refused; large biases are fine; matrix entries
    /// at 2^24 or more are refused (the GPU's f64 products would not be exact).
    #[test]
    fn weights_check() {
        let _l = crate::sumcheck::test_lock();
        let c = case();
        let wc = commit_weights(&c.m, &c.sp);
        weights_match(&c.m, &c.sp, &wc.data).unwrap();
        let with = |name: &str, v: i64| {
            let mut m = Model { cfg: c.m.cfg.clone(), shifts: c.m.shifts.clone(), w: c.m.w.clone(), ex: c.m.ex.clone(), gt: c.m.gt.clone() };
            m.w.get_mut(name).unwrap()[0] = v;
            let data = commit_weights(&m, &c.sp).data;
            (m, data)
        };
        let (m, data) = with("l0.bv", 1 << 25);
        weights_match(&m, &c.sp, &data).unwrap();
        let (m, data) = with("l0.Wv", 1 << 24);
        assert!(weights_match(&m, &c.sp, &data).unwrap_err().contains("2^24"));
        let (m, _) = with("l0.Wv", c.m.w["l0.Wv"][0] + 1);
        assert!(weights_match(&m, &c.sp, &wc.data).unwrap_err().contains("not the committed"));
    }

    /// The hole in v6: an upper limb holding a fraction mod p (here h + 1/2), with the lowest limb
    /// adjusted so the limbs still add up. Tried on every split value.
    #[test]
    fn fractional_limbs_are_refused() {
        let _l = crate::sumcheck::test_lock();
        let c = case();
        let half = F::new(2).inv();
        let doctors: Vec<_> = c
            .sp
            .limbs
            .iter()
            .filter(|l| l.limbs.len() > 1)
            .map(|l| {
                let name = |j: usize| c.sp.tensors[l.limbs[j]].name.clone();
                let ((c0, o0, n), (c1, o1, _)) = (at(&c.sp, &name(0)), at(&c.sp, &name(1)));
                let d = move |x: &mut Data| {
                    // an entry whose lowest limb can give up 2^(RB-1) and stay in range
                    let k = (0..n).find(|&k| x.cv[c0][o0 + k].0 >= 1 << (RB - 1)).unwrap_or(0);
                    x.cv[c1][o1 + k] += half;
                    x.cv[c0][o0 + k] -= F::pow2(RB as u32 - 1);
                };
                (l.name.clone(), false, d)
            })
            .collect();
        assert!(doctors.len() > 10);
        assert_eq!(accepted(&c, &doctors), Vec::<String>::new());
    }

    /// The attack v6 accepted: softmax steps moved down by one, 2^17 added to their remainders.
    #[test]
    fn moved_softmax_steps_are_refused() {
        let _l = crate::sumcheck::test_lock();
        let c = case();
        let ((cu, ou, n), (cr, or, _)) = (at(&c.sp, "l0.u"), at(&c.sp, "l0.rs"));
        let (t, ex) = (c.m.cfg.t(), c.m.ex.clone());
        let moved = std::sync::atomic::AtomicUsize::new(0);
        let d = |x: &mut Data| {
            for i in 0..n {
                let (row, col, u) = ((i / t) % t, i % t, x.cv[cu][ou + i].0 as usize);
                if col <= row && u > 0 && ex[u] == ex[u - 1] && x.cv[cr][or + i].0 < 65000 {
                    x.cv[cu][ou + i] -= F::ONE;
                    x.cv[cr][or + i] += F::pow2(17);
                    moved.fetch_add(1, Relaxed);
                }
            }
        };
        assert_eq!(accepted(&c, &[("softmax steps".to_string(), false, d)]), Vec::<String>::new());
        assert!(moved.load(Relaxed) > 0);
    }

    /// One byte changed anywhere in the proof file.
    #[test]
    fn any_changed_byte_is_refused() {
        let _l = crate::sumcheck::test_lock();
        let c = case();
        let (p, _, _) = prove(&c.m, &c.sp, commit_weights(&c.m, &c.sp), &c.toks).unwrap();
        let b = crate::io::encode(&p);
        let ok: Vec<usize> = (0..400usize)
            .into_par_iter()
            .map(|i| i * (b.len() - 1) / 399)
            .filter(|&k| {
                let mut d = b.clone();
                d[k] ^= 1;
                crate::io::decode(&d).and_then(|q| verify(&c.m, &c.sp, &c.root, &c.toks, &q)).is_ok()
            })
            .collect();
        assert_eq!(ok, Vec::<usize>::new());
    }

    /// The range table holds (b, v) exactly for v < 2^b.
    #[test]
    fn range_table_is_exact() {
        let t = range_table();
        let mut n = vec![0usize; RB + 1];
        for (b, v) in t[0].iter().zip(&t[1]).skip(1) {
            assert!(v.0 < 1 << b.0);
            n[b.0 as usize] += 1;
        }
        assert!(n.iter().enumerate().all(|(b, &c)| c == 1 << b));
        assert_eq!((t[0][0], t[1][0]), (t[0][1], t[1][1]));
    }
}
