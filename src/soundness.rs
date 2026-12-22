//! Soundness tally: every term of the bound on a false reply being accepted, computed from the
//! spec, the commitment parameters and the challenges a verification actually drew.
//!
//! This is an estimate, not a proof. Each term applies a published bound to one step; nobody has
//! written the composition for this verifier. Proof-of-work bits are counted as bits of the
//! term they precede (as stwo and ethSTARK count them). Fiat-Shamir is taken in the random-oracle
//! model and has not been analysed further. Every term is a bound for any prover.

use crate::ctx::{Spec, W1, WT};
use crate::field::P;
use crate::pcs::{bits_per_query, cfg, groups, layout};

/// The verifier refuses to accept when any term, or the total, is under this.
pub const TARGET: f64 = 100.0;
/// Proof-of-work bits before the lookup challenges (alpha, beta together, then gamma).
pub const LOOKUP_GRIND: u32 = 12;

#[derive(Debug, Clone, serde::Serialize)]
pub struct Term {
    pub name: String,
    pub bits: f64,
    pub basis: &'static str,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Tally {
    pub terms: Vec<Term>,
    pub total: f64,
}

impl Tally {
    pub fn min(&self) -> f64 {
        self.terms.iter().map(|t| t.bits).fold(f64::INFINITY, f64::min)
    }
    pub fn line(&self) -> String {
        let t: Vec<String> = self.terms.iter().map(|t| format!("{} {:.1}", t.name, t.bits)).collect();
        format!("total {:.1} bits; {}", self.total, t.join(", "))
    }
}

fn log_e() -> f64 {
    2.0 * (P as f64).log2()
}

/// -log2 of (count / |E|), with `grind` bits of proof of work in front.
fn over_e(count: f64, grind: u32) -> f64 {
    log_e() - count.log2() + grind as f64
}

pub fn tally(spec: &Spec, draws: u64, batches: &[usize]) -> Tally {
    let c = cfg();
    let mut terms = vec![];
    for (cm, name) in [(WT, "weights"), (W1, "witness")] {
        let n = spec.nbits[cm];
        terms.push(Term {
            name: format!("queries, {name} commitment"),
            bits: c.q as f64 * bits_per_query(c.rate) + c.pow as f64,
            basis: "unique decoding: a word delta-far, delta < (1 - rate)/2, passes a query w.p. at most 1 - delta; plus proof-of-work bits",
        });
        // row rounds fold full-length codewords; column rounds halve the length each time
        let (rb, cb) = layout(n);
        let l = (1u64 << (cb + c.rate)) as f64;
        let (g, _) = groups(cb);
        let cols: usize = g.iter().sum();
        let mut sum = rb as f64 * l;
        for k in 0..cols {
            sum += l / (1u64 << k) as f64;
        }
        terms.push(Term {
            name: format!("folds, {name} commitment"),
            bits: over_e(sum, c.grind),
            basis: "proximity gaps in the unique-decoding radius (BCIKS20): each fold of a length-L codeword errs w.p. at most L/|E|; plus proof-of-work bits per round",
        });
    }
    // lookups: after clearing denominators, a polynomial identity in (alpha, beta, gamma) of
    // degree (leaves + table rows) x (largest column count - 1, at least 1)
    let (_, nb) = crate::ctx::merged_layout(spec);
    let rows = (1u64 << nb) as f64 + spec.tables.iter().map(|t| (1u64 << t.bits) as f64).sum::<f64>();
    let k = spec.lookups.iter().map(|l| l.cols.len()).chain(spec.tables.iter().map(|t| t.cols.len())).max().unwrap_or(1);
    terms.push(Term {
        name: "lookup identity".into(),
        bits: over_e(rows * (k.max(2) - 1) as f64, LOOKUP_GRIND),
        basis: "Schwartz-Zippel on the cleared LogUp identity; plus proof-of-work bits",
    });
    terms.push(Term {
        name: "sumcheck, GKR and random points".into(),
        bits: over_e(4.0 * draws as f64, 0),
        basis: "Schwartz-Zippel: every challenge drawn errs w.p. at most (degree <= 4)/|E|",
    });
    terms.push(Term {
        name: "claim batching".into(),
        bits: over_e(batches.iter().map(|&b| b.max(2) as f64 - 1.0).sum(), 0),
        basis: "Schwartz-Zippel on a batch of b claims combined with powers of one challenge: (b - 1)/|E|",
    });
    terms.push(Term {
        name: "hash collisions (BLAKE3, 256-bit)".into(),
        bits: 128.0,
        basis: "generic collision bound for a 256-bit hash",
    });
    let total = -terms.iter().map(|t| (-t.bits).exp2()).sum::<f64>().log2();
    Tally { terms, total }
}
