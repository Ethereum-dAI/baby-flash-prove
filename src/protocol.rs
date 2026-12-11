//! Commit, prove, verify.
//!
//! Statement: for the committed integer weights, the public parameters (shapes, shifts, tables)
//! and a public window of T tokens (prompt then reply), each token at positions prompt ..
//! prompt + 2^chk_bits - 1 is the integer model's first arg-max at the position before it, in one
//! forward pass over the window.

use crate::circuit::{Pub, constraints, spec};
use crate::ctx::*;
use crate::field::{E, F};
use crate::model::Model;
use crate::pcs::{self, Committed, Opening};
use crate::sumcheck::{Chan, Res};
use rayon::prelude::*;
use std::time::Instant;

pub struct Proof {
    pub roots: [[u8; 32]; 2],
    pub msgs: Vec<E>,
    pub openings: Vec<Opening>,
}

impl Proof {
    pub fn bytes(&self) -> usize {
        64 + self.msgs.len() * 16 + self.openings.iter().map(|o| o.bytes()).sum::<usize>()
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
    prove_with(m, sp, wc, toks, |_| {})
}

/// `tamper` edits the witness before it is committed (cheating-prover tests only).
pub fn prove_with(
    m: &Model,
    sp: &Spec,
    wc: WeightCommitment,
    toks: &[usize],
    tamper: impl FnOnce(&mut crate::model::Tensors),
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
    drop(fwd);
    lap("witness: limbs, multiplicities", &mut tm);
    let c1 = pcs::commit(&data.cv[W1], sp.nbits[W1]);
    let r1 = c1.root();
    data.cm = [Some(wcm), Some(c1), None];
    lap("commit: witness (W1)", &mut tm);
    let mut ch = Chan::new(true, vec![]);
    start(&mut ch, m, &wroot, toks);
    ch.tr.absorb_bytes(&r1);
    ch.grind(crate::soundness::LOOKUP_GRIND)?;
    let (alpha, beta) = (ch.challenge(), ch.challenge());
    let gkr = crate::mech::get().logup_gkr;
    let mut r2 = [0u8; 32];
    if !gkr {
        data.cv[W2] = build_w2(sp, &data, alpha, beta);
        lap("logup: inverses", &mut tm);
        let c2 = pcs::commit(&data.cv[W2], sp.nbits[W2]);
        r2 = c2.root();
        data.cm[W2] = Some(c2);
        lap("commit: logup inverses (W2)", &mut tm);
        ch.tr.absorb_bytes(&r2);
    }
    let mut ctx = Ctx::new(sp, ch, Some(&data));
    ctx.alpha = alpha;
    ctx.beta = beta;
    let pb = Pub { m, toks };
    let fail = |e: String| format!("prover failed its own check: {e}");
    constraints(&mut ctx, &pb).map_err(fail)?;
    check_limbs(&mut ctx).map_err(fail)?;
    ctx.mark("constraints: limbs");
    check_lookups(&mut ctx).map_err(fail)?;
    let mut openings = vec![];
    let commits: Vec<(usize, [u8; 32])> = if gkr { vec![(WT, wroot), (W1, r1)] } else { vec![(WT, wroot), (W1, r1), (W2, r2)] };
    for (cm, root) in commits {
        openings.push(open_commitment(&mut ctx, cm, &root, None).map_err(fail)?.unwrap());
        ctx.mark(&format!("opening: commitment {cm}"));
    }
    let mut timings = tm;
    timings.extend(ctx.timing.iter().cloned());
    let proof = Proof { roots: [r1, r2], msgs: ctx.ch.msgs, openings };
    let Data { cv: [wdata, _, _], cm: [wcm, _, _] } = data;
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
    let mut ch = Chan::new(false, proof.msgs.clone());
    start(&mut ch, m, wroot, toks);
    ch.tr.absorb_bytes(&proof.roots[0]);
    ch.grind(crate::soundness::LOOKUP_GRIND)?;
    let (alpha, beta) = (ch.challenge(), ch.challenge());
    let gkr = crate::mech::get().logup_gkr;
    if !gkr {
        ch.tr.absorb_bytes(&proof.roots[1]);
    }
    let mut ctx = Ctx::new(sp, ch, None);
    ctx.alpha = alpha;
    ctx.beta = beta;
    let pb = Pub { m, toks };
    constraints(&mut ctx, &pb)?;
    check_limbs(&mut ctx)?;
    check_lookups(&mut ctx)?;
    let commits: Vec<(usize, [u8; 32])> = if gkr { vec![(WT, *wroot), (W1, proof.roots[0])] } else { vec![(WT, *wroot), (W1, proof.roots[0]), (W2, proof.roots[1])] };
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
