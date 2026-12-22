//! The proof channel and a generic sumcheck over products of multilinear tables.

use crate::field::{E, F};
use crate::transcript::Transcript;
use rayon::prelude::*;

pub type Res<T> = Result<T, String>;

pub struct Chan {
    pub tr: Transcript,
    pub prover: bool,
    pub msgs: Vec<E>,
    pub pos: usize,
}

impl Chan {
    pub fn new(prover: bool, msgs: Vec<E>) -> Self {
        Chan { tr: Transcript::new(b"baby-flash-prove/0"), prover, msgs, pos: 0 }
    }
    /// A prover message: computed by `f` on the prover, read from the proof on the verifier.
    pub fn msg(&mut self, f: impl FnOnce() -> E) -> Res<E> {
        let v = if self.prover {
            let v = f();
            self.msgs.push(v);
            v
        } else {
            let v = *self.msgs.get(self.pos).ok_or("proof stream too short")?;
            self.pos += 1;
            v
        };
        self.tr.absorb_e(v);
        Ok(v)
    }
    pub fn msgs_n(&mut self, n: usize, f: impl FnOnce() -> Vec<E>) -> Res<Vec<E>> {
        let vs = if self.prover {
            let v = f();
            assert_eq!(v.len(), n);
            self.msgs.extend_from_slice(&v);
            v
        } else {
            let v = self.msgs.get(self.pos..self.pos + n).ok_or("proof stream too short")?.to_vec();
            self.pos += n;
            v
        };
        for x in &vs {
            self.tr.absorb_e(*x);
        }
        Ok(vs)
    }
    pub fn challenge(&mut self) -> E {
        self.tr.challenge()
    }
    /// Proof of work before the next challenge: the prover finds a nonce whose hash with the
    /// transcript state has `bits` trailing zero bits; it travels as a message (nonce, 0). The
    /// check is never relaxed by the test-only LENIENT switch.
    pub fn grind(&mut self, bits: u32) -> Res<()> {
        if bits == 0 {
            return Ok(());
        }
        let n = if self.prover {
            let n = self.tr.grind(bits);
            self.msgs.push(E(F(n), F::ZERO));
            n
        } else {
            let v = *self.msgs.get(self.pos).ok_or("proof stream too short")?;
            self.pos += 1;
            if v.1 != F::ZERO {
                return Err("check failed: proof-of-work nonce malformed".into());
            }
            v.0.0
        };
        if self.tr.check_pow(bits, n) { Ok(()) } else { Err("check failed: proof of work".into()) }
    }
    pub fn challenges(&mut self, n: usize) -> Vec<E> {
        (0..n).map(|_| self.tr.challenge()).collect()
    }
}

/// Test-only: a cheating prover ignores its own failed checks and keeps going.
pub static LENIENT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tests that set LENIENT, or that verify, hold this lock: the switch is global.
#[cfg(test)]
pub fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn lenient() -> bool {
    LENIENT.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn check(ok: bool, what: &str) -> Res<()> {
    if ok || lenient() { Ok(()) } else { Err(format!("check failed: {what}")) }
}

/// A term c * prod_{i in ops} table_i(x).
#[derive(Clone, Debug)]
pub struct Term {
    pub c: E,
    pub ops: Vec<usize>,
}

pub fn term(c: E, ops: &[usize]) -> Term {
    Term { c, ops: ops.to_vec() }
}

/// Lagrange interpolation of evaluations at 0..d, evaluated at r.
pub fn interp(ev: &[E], r: E) -> E {
    let d = ev.len();
    let mut acc = E::ZERO;
    for i in 0..d {
        let mut num = E::ONE;
        let mut den = F::ONE;
        for j in 0..d {
            if i != j {
                num *= r - E::from_i64(j as i64);
                den *= F::from_i64(i as i64 - j as i64);
            }
        }
        acc += ev[i] * num * E::from_f(den.inv());
    }
    acc
}

/// A prover table, on the CPU or the GPU.
pub enum Tab {
    H(Vec<E>),
    #[cfg(feature = "cuda")]
    D(crate::gpu::Buf<E>),
}

/// Host tables, if they all are.
fn host_tabs(tabs: Vec<Tab>) -> Result<Vec<Vec<E>>, Vec<Tab>> {
    if tabs.iter().all(|t| matches!(t, Tab::H(_))) {
        #[allow(unreachable_patterns, clippy::unnecessary_filter_map)]
        return Ok(tabs.into_iter().filter_map(|t| match t { Tab::H(v) => Some(v), _ => None }).collect());
    }
    Err(tabs)
}

/// Rounds stay on the GPU while more than this many variables are left.
#[cfg(feature = "cuda")]
const GPU_VARS: usize = 10;

/// `sumcheck_keep` for tables on either side: the same messages.
pub fn sumcheck_tabs(ch: &mut Chan, n: usize, deg: usize, claim: E, tabs: Option<Vec<Tab>>, terms: &[Term]) -> Res<(Vec<E>, E, Vec<E>)> {
    let Some(tabs) = tabs else { return sumcheck_keep(ch, n, deg, claim, None, terms) };
    match host_tabs(tabs) {
        Ok(h) => sumcheck_keep(ch, n, deg, claim, Some(h), terms),
        #[cfg(feature = "cuda")]
        Err(t) => {
            let mut t = to_device(t);
            // the value at 1 is the claim minus the value at 0
            let pts: Vec<usize> = std::iter::once(0).chain(2..=deg).collect();
            let (mut point, mut claim) = (vec![], claim);
            while n - point.len() > GPU_VARS {
                let mut ev = crate::gpu::round(&t, terms, &pts, None);
                ev.insert(1, claim - ev[0]);
                let ev = ch.msgs_n(deg + 1, || ev)?;
                check(ev[0] + ev[1] == claim, &format!("sumcheck round {}", point.len()))?;
                let r = ch.challenge();
                claim = interp(&ev, r);
                point.push(r);
                t = t.iter().map(|b| crate::gpu::fold(b, r)).collect();
            }
            let h = t.iter().map(|b| b.get(0, b.n)).collect();
            let (rest, fin, finals) = sumcheck_keep(ch, n - point.len(), deg, claim, Some(h), terms)?;
            point.extend(rest);
            Ok((point, fin, finals))
        }
        #[cfg(not(feature = "cuda"))]
        Err(_) => unreachable!(),
    }
}

#[cfg(feature = "cuda")]
fn to_device(t: Vec<Tab>) -> Vec<crate::gpu::Buf<E>> {
    t.into_iter().map(|t| match t { Tab::H(v) => crate::gpu::Buf::from(&v), Tab::D(b) => b }).collect()
}

/// Proves (or verifies) sum_x sum_t c_t prod tables(x) = claim over n variables.
/// Returns the point (bit 0 first) and the claimed value of the summand at that point.
/// The prover passes the tables; the verifier passes None.
pub fn sumcheck(
    ch: &mut Chan,
    n: usize,
    deg: usize,
    claim: E,
    tables: Option<Vec<Vec<E>>>,
    terms: &[Term],
) -> Res<(Vec<E>, E)> {
    sumcheck_keep(ch, n, deg, claim, tables, terms).map(|(p, c, _)| (p, c))
}

/// As `sumcheck`, also returning each table's value at the final point (prover only).
pub fn sumcheck_keep(
    ch: &mut Chan,
    n: usize,
    deg: usize,
    mut claim: E,
    tables: Option<Vec<Vec<E>>>,
    terms: &[Term],
) -> Res<(Vec<E>, E, Vec<E>)> {
    let mut tabs = tables.unwrap_or_default();
    let mut point = Vec::with_capacity(n);
    let fused = std::env::var("BFP_FUSE").map(|v| v != "0").unwrap_or(true);
    let mut next: Option<Vec<E>> = None;
    for round in 0..n {
        let ev = ch.msgs_n(deg + 1, || next.take().unwrap_or_else(|| round_poly(&tabs, terms, deg)))?;
        check(ev[0] + ev[1] == claim, &format!("sumcheck round {round}"))?;
        let r = ch.challenge();
        claim = interp(&ev, r);
        point.push(r);
        if ch.prover {
            if fused && round + 1 < n && tabs[0].len() >= 1 << 14 {
                let (t, e) = fold_and_round(&tabs, r, terms, deg);
                tabs = t;
                next = Some(e);
            } else if tabs[0].len() >= 1 << 14 {
                tabs = tabs.into_par_iter().map(|t| crate::mle::fold(&t, r)).collect();
            } else {
                tabs = tabs.iter().map(|t| t.chunks(2).map(|c| c[0] + r * (c[1] - c[0])).collect()).collect();
            }
        }
    }
    let finals = tabs.iter().map(|t| t[0]).collect();
    Ok((point, claim, finals))
}

/// Prover for sum_x eq(z, x) G(x), G = sum of `terms` over `tabs` (no eq table), low variable
/// first. Round j's polynomial is pref eq(z_j, X) h(X) with deg h = deg - 1: h is evaluated at
/// 0, 2, .., deg - 1 and h(1) comes from the claim (Gruen). The messages equal the generic
/// sumcheck's on [eq(z), tabs..] with every term multiplied by table 0, so the verifier is the
/// generic one. Returns (point, final claim, [eq(z, point), table finals..]).
pub fn sumcheck_eq_prove(ch: &mut Chan, z: &[E], deg: usize, claim: E, tabs: Vec<Tab>, terms: &[Term]) -> Res<(Vec<E>, E, Vec<E>)> {
    match host_tabs(tabs) {
        Ok(h) => eq_rounds(ch, z, deg, (claim, E::ONE, vec![]), h, terms),
        #[cfg(feature = "cuda")]
        Err(t) => {
            let mut t = to_device(t);
            let pts: Vec<usize> = std::iter::once(0).chain(2..deg).collect();
            let mut st = (claim, E::ONE, vec![]);
            while z.len() - st.2.len() > GPU_VARS {
                let j = st.2.len();
                let hv = crate::gpu::round(&t, terms, &pts, Some(&z[j + 1..]));
                let x = eq_round(ch, z[j], deg, &mut st, &hv)?;
                t = t.iter().map(|b| crate::gpu::fold(b, x)).collect();
            }
            let h = t.iter().map(|b| b.get(0, b.n)).collect();
            eq_rounds(ch, z, deg, st, h, terms)
        }
        #[cfg(not(feature = "cuda"))]
        Err(_) => unreachable!(),
    }
}

/// (claim, eq prefix, point) of a sumcheck with a split-off eq factor.
type EqState = (E, E, Vec<E>);

/// Send one round's polynomial from h at 0, 2, .., deg - 1; returns the challenge.
fn eq_round(ch: &mut Chan, zj: E, deg: usize, (claim, pref, point): &mut EqState, hv: &[E]) -> Res<E> {
    let h0 = hv[0];
    let h1 = (*claim * pref.inv() - (E::ONE - zj) * h0) * zj.inv();
    let mut h = vec![h0, h1];
    h.extend_from_slice(&hv[1..]);
    let eqx = |x: i64| (E::ONE - zj) * E::from_i64(1 - x) + zj * E::from_i64(x);
    let ev: Vec<E> = (0..=deg).map(|s| *pref * eqx(s as i64) * if s < h.len() { h[s] } else { interp(&h, E::from_i64(s as i64)) }).collect();
    let ev = ch.msgs_n(deg + 1, || ev)?;
    check(ev[0] + ev[1] == *claim, &format!("sumcheck round {}", point.len()))?;
    let x = ch.challenge();
    *claim = interp(&ev, x);
    point.push(x);
    *pref *= (E::ONE - zj) * (E::ONE - x) + zj * x;
    Ok(x)
}

/// The remaining rounds on the CPU, from tables folded by the point so far.
fn eq_rounds(ch: &mut Chan, z_all: &[E], deg: usize, mut st: EqState, mut tabs: Vec<Vec<E>>, terms: &[Term]) -> Res<(Vec<E>, E, Vec<E>)> {
    let z = &z_all[st.2.len()..];
    let n = z.len();
    let nt = tabs.len();
    let mut es: Vec<Vec<E>> = vec![vec![]; n];
    if n > 0 {
        es[n - 1] = vec![E::ONE];
        for j in (0..n - 1).rev() {
            let (zj, prev) = (z[j + 1], &es[j + 1]);
            let mut nx = crate::field::par_filled(prev.len() * 2, E::ZERO);
            nx.par_chunks_mut(2).zip(prev.par_iter()).for_each(|(c, &v)| {
                let hi = v * zj;
                c[0] = v - hi;
                c[1] = hi;
            });
            es[j] = nx;
        }
    }
    let pts: Vec<usize> = std::iter::once(0).chain(2..deg).collect(); // h at these points
    let eval = |tabs: &Vec<Vec<E>>, e: &[E]| -> Vec<E> {
        let half = tabs[0].len() / 2;
        let np = pts.len();
        let chunk = 1usize << 11;
        (0..half.div_ceil(chunk))
            .into_par_iter()
            .map(|c| {
                let mut acc = vec![E::ZERO; np];
                let mut vals = vec![E::ZERO; nt * np];
                for i in c * chunk..((c + 1) * chunk).min(half) {
                    for (k, t) in tabs.iter().enumerate() {
                        let lo = t[2 * i];
                        let d = t[2 * i + 1] - lo;
                        for (pi, &s) in pts.iter().enumerate() {
                            vals[k * np + pi] = lo + d * E::from_i64(s as i64);
                        }
                    }
                    let ei = e[i];
                    for (pi, a) in acc.iter_mut().enumerate() {
                        let mut g = E::ZERO;
                        for tm in terms {
                            let mut p = tm.c;
                            for &o in &tm.ops {
                                p *= vals[o * np + pi];
                            }
                            g += p;
                        }
                        *a += ei * g;
                    }
                }
                acc
            })
            .reduce(|| vec![E::ZERO; np], |a, b| a.iter().zip(&b).map(|(x, y)| *x + *y).collect())
    };
    for j in 0..n {
        let hv = eval(&tabs, &es[j]);
        let x = eq_round(ch, z[j], deg, &mut st, &hv)?;
        tabs = if tabs[0].len() >= 1 << 14 {
            tabs.into_par_iter().map(|t| crate::mle::fold(&t, x)).collect()
        } else {
            tabs.iter().map(|t| t.chunks(2).map(|c| c[0] + x * (c[1] - c[0])).collect()).collect()
        };
    }
    let mut finals = vec![st.1];
    finals.extend(tabs.iter().map(|t| t[0]));
    Ok((st.2, st.0, finals))
}

/// Fold every table with r and, in the same pass, evaluate the next round's polynomial on the
/// folded pairs: entries 4i..4i+3 give the folded pair (2i, 2i+1).
fn fold_and_round(tabs: &[Vec<E>], r: E, terms: &[Term], deg: usize) -> (Vec<Vec<E>>, Vec<E>) {
    let nt = tabs.len();
    let half = tabs[0].len() / 2;
    let quarter = half / 2;
    let mut out: Vec<Vec<E>> = (0..nt).map(|_| Vec::with_capacity(half)).collect();
    // SAFETY: every index below `half` of every output is written exactly once before set_len
    let ptrs: Vec<usize> = out.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
    let chunk = 1usize << 11;
    let ev = (0..quarter.div_ceil(chunk))
        .into_par_iter()
        .map(|c| {
            let (lo_i, hi_i) = (c * chunk, ((c + 1) * chunk).min(quarter));
            let mut acc = vec![E::ZERO; deg + 1];
            let mut vals = vec![E::ZERO; nt * (deg + 1)];
            for i in lo_i..hi_i {
                for (k, t) in tabs.iter().enumerate() {
                    let a = t[4 * i] + r * (t[4 * i + 1] - t[4 * i]);
                    let b = t[4 * i + 2] + r * (t[4 * i + 3] - t[4 * i + 2]);
                    unsafe {
                        let p = ptrs[k] as *mut E;
                        *p.add(2 * i) = a;
                        *p.add(2 * i + 1) = b;
                    }
                    let d = b - a;
                    let mut v = a;
                    for s in 0..=deg {
                        vals[k * (deg + 1) + s] = v;
                        v += d;
                    }
                }
                for tm in terms {
                    for s in 0..=deg {
                        let mut p = tm.c;
                        for &o in &tm.ops {
                            p *= vals[o * (deg + 1) + s];
                        }
                        acc[s] += p;
                    }
                }
            }
            acc
        })
        .reduce(|| vec![E::ZERO; deg + 1], |a, b| a.iter().zip(&b).map(|(x, y)| *x + *y).collect());
    for v in out.iter_mut() {
        unsafe { v.set_len(half) };
    }
    (out, ev)
}

fn round_poly(tabs: &[Vec<E>], terms: &[Term], deg: usize) -> Vec<E> {
    let half = tabs[0].len() / 2;
    if half < 1 << 12 {
        return round_chunk(tabs, terms, deg, 0, half);
    }
    let chunk = 1 << 12;
    let sums = (0..half.div_ceil(chunk))
        .into_par_iter()
        .map(|c| round_chunk(tabs, terms, deg, c * chunk, ((c + 1) * chunk).min(half)))
        .reduce(
            || vec![E::ZERO; deg + 1],
            |a, b| a.iter().zip(&b).map(|(x, y)| *x + *y).collect(),
        );
    sums
}

fn round_chunk(tabs: &[Vec<E>], terms: &[Term], deg: usize, lo_i: usize, hi_i: usize) -> Vec<E> {
    let nt = tabs.len();
    {
        {
            let mut acc = vec![E::ZERO; deg + 1];
            let mut vals = vec![E::ZERO; nt * (deg + 1)];
            for i in lo_i..hi_i {
                for (k, t) in tabs.iter().enumerate() {
                    let lo = t[2 * i];
                    let d = t[2 * i + 1] - lo;
                    let mut v = lo;
                    for s in 0..=deg {
                        vals[k * (deg + 1) + s] = v;
                        v += d;
                    }
                }
                for tm in terms {
                    for s in 0..=deg {
                        let mut p = tm.c;
                        for &o in &tm.ops {
                            p *= vals[o * (deg + 1) + s];
                        }
                        acc[s] += p;
                    }
                }
            }
            acc
        }
    }
}

/// Evaluate the summand given operand values at the final point.
pub fn eval_terms(terms: &[Term], vals: &[E]) -> E {
    terms.iter().fold(E::ZERO, |acc, t| acc + t.ops.iter().fold(t.c, |p, &o| p * vals[o]))
}

#[cfg(test)]
mod tests {
    #[test]
    fn grind_binds_and_checks() {
        let _l = test_lock();
        // honest: prover grinds 10 bits, verifier with the same setting accepts and draws the same challenge
        let mut p = Chan::new(true, vec![]);
        p.grind(10).unwrap();
        let cp = p.challenge();
        let mut v = Chan::new(false, p.msgs.clone());
        v.grind(10).unwrap();
        assert_eq!(v.challenge(), cp);
        // a changed nonce is refused (the first valid nonce is the smallest, so n - 1 fails... use n + 1 unless it also passes)
        let n = p.msgs[0].0.0;
        let mut bad = p.msgs.clone();
        bad[0] = E(F(n + 1), F::ZERO);
        let ok_next = Chan::new(false, bad.clone()).grind(10).is_ok();
        let mut bad2 = p.msgs.clone();
        bad2[0] = E(F(n), F::ONE);
        assert!(Chan::new(false, bad2).grind(10).is_err(), "malformed nonce accepted");
        if !ok_next {
            assert!(Chan::new(false, bad).grind(10).is_err());
        }
        // a prover that did not grind: the verifier with grinding on refuses (w.p. 1 - 2^-10 per try)
        let mut p0 = Chan::new(true, vec![]);
        p0.grind(0).unwrap();
        p0.msgs.push(E(F(0), F::ZERO));
        let r = Chan::new(false, p0.msgs.clone()).grind(10);
        let first_ok = { let t = Chan::new(true, vec![]).tr; t.clone().check_pow(10, 0) };
        assert_eq!(r.is_ok(), first_ok);
        // LENIENT never relaxes the proof-of-work check
        LENIENT.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut bad3 = p.msgs.clone();
        bad3[0] = E(F(n), F::ONE);
        let r3 = Chan::new(false, bad3).grind(10);
        LENIENT.store(false, std::sync::atomic::Ordering::Relaxed);
        assert!(r3.is_err());
    }

    use super::*;
    use crate::mle::eval_e;
    #[test]
    fn product_sumcheck() {
        let _l = test_lock();
        let n = 5;
        let a: Vec<E> = (0..32u64).map(|i| E(F(i + 1), F(2 * i))).collect();
        let b: Vec<E> = (0..32u64).map(|i| E(F(3 * i + 7), F(1))).collect();
        let terms = vec![term(E::ONE, &[0, 1]), term(E::from_i64(5), &[0])];
        let claim = a.iter().zip(&b).fold(E::ZERO, |s, (x, y)| s + *x * *y + E::from_i64(5) * *x);
        let mut p = Chan::new(true, vec![]);
        let (pt, fin) = sumcheck(&mut p, n, 2, claim, Some(vec![a.clone(), b.clone()]), &terms).unwrap();
        assert_eq!(fin, eval_terms(&terms, &[eval_e(&a, &pt), eval_e(&b, &pt)]));
        let mut v = Chan::new(false, p.msgs.clone());
        let (pt2, fin2) = sumcheck(&mut v, n, 2, claim, None, &terms).unwrap();
        assert_eq!(pt, pt2);
        assert_eq!(fin, fin2);
        let mut v = Chan::new(false, p.msgs.clone());
        assert!(sumcheck(&mut v, n, 2, claim + E::ONE, None, &terms).is_err());
    }
}
