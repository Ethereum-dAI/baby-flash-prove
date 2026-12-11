//! The constraint spec (committed tensors, lookups, limb decompositions) and the context that
//! prover and verifier share: the same code runs on both; the prover computes messages from its
//! data, the verifier reads them from the proof. Every claim about a committed tensor is stored
//! and discharged at the end by one batched opening per commitment.

use crate::field::{E, F, batch_inv};
use crate::mle::{eq_eval, eq_index, eq_table, eval_f};
use crate::pcs;
use crate::sumcheck::{Chan, Res, Term, check, sumcheck, term};
use rayon::prelude::*;
use std::collections::HashMap;

pub const WT: usize = 0; // weights
pub const W1: usize = 1; // witness
pub const W2: usize = 2; // LogUp inverses (after the lookup challenges)

#[derive(Clone, Debug)]
pub struct TDecl {
    pub name: String,
    pub bits: usize,
    pub commit: usize,
    pub off: usize,
}

/// A tensor read in a larger index space: tensor bit b is space bit map[b].
#[derive(Clone, Debug)]
pub struct View {
    pub t: usize,
    pub map: Vec<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct Lin {
    pub terms: Vec<(F, View)>,
    pub c: F,
}

impl Lin {
    pub fn of(v: View) -> Lin {
        Lin { terms: vec![(F::ONE, v)], c: F::ZERO }
    }
    pub fn add(mut self, k: i64, v: View) -> Lin {
        self.terms.push((F::from_i64(k), v));
        self
    }
    pub fn cst(mut self, k: i64) -> Lin {
        self.c += F::from_i64(k);
        self
    }
    pub fn scale(mut self, k: F) -> Lin {
        for t in &mut self.terms {
            t.0 *= k;
        }
        self.c *= k;
        self
    }
}

pub struct TableDef {
    pub name: String,
    pub cols: Vec<Vec<F>>, // public columns, 2^16 rows
    pub mult: usize,       // multiplicity tensor (W1)
}

pub struct Lookup {
    pub name: String,
    pub table: usize,
    pub cols: Vec<Lin>,
    pub bits: usize,
    pub h: (usize, usize), // W2 tensors: real and w parts of 1 / (alpha - f)
}

pub enum LimbSrc {
    Lin(Lin),
    Aux(String),
}

pub struct Limbs {
    pub name: String,
    pub src: LimbSrc,
    pub space: usize,
    pub limbs: Vec<usize>,
}

pub struct Spec {
    pub tensors: Vec<TDecl>,
    pub idx: HashMap<String, usize>,
    pub tables: Vec<TableDef>,
    pub lookups: Vec<Lookup>,
    pub limbs: Vec<Limbs>,
    pub nbits: [usize; 3],
}

pub const TB: usize = 16; // table index bits

impl Spec {
    pub fn new() -> Spec {
        Spec { tensors: vec![], idx: HashMap::new(), tables: vec![], lookups: vec![], limbs: vec![], nbits: [0; 3] }
    }
    pub fn t(&mut self, name: &str, bits: usize, commit: usize) -> usize {
        assert!(!self.idx.contains_key(name), "duplicate tensor {name}");
        self.tensors.push(TDecl { name: name.into(), bits, commit, off: 0 });
        self.idx.insert(name.into(), self.tensors.len() - 1);
        self.tensors.len() - 1
    }
    pub fn id(&self, name: &str) -> usize {
        *self.idx.get(name).unwrap_or_else(|| panic!("no tensor {name}"))
    }
    pub fn v(&self, name: &str) -> View {
        let t = self.id(name);
        View { t, map: (0..self.tensors[t].bits).collect() }
    }
    pub fn vm(&self, name: &str, map: &[usize]) -> View {
        let t = self.id(name);
        assert_eq!(map.len(), self.tensors[t].bits, "view map of {name}");
        View { t, map: map.to_vec() }
    }
    pub fn table(&mut self, name: &str, cols: Vec<Vec<F>>) -> usize {
        let mult = self.t(&format!("mult.{name}"), TB, W1);
        self.tables.push(TableDef { name: name.into(), cols, mult });
        self.tables.len() - 1
    }
    pub fn lookup(&mut self, name: &str, table: usize, cols: Vec<Lin>, bits: usize) {
        self.lookups.push(Lookup { name: name.into(), table, cols, bits, h: (0, 0) });
    }
    /// value in [0, 2^bits) over a space of `space` bits.
    pub fn range(&mut self, name: &str, lin: Lin, bits: usize, space: usize) {
        if bits <= 16 {
            let l = lin.scale(F::pow2((16 - bits) as u32));
            self.lookup(&format!("range.{name}"), 0, vec![l], space);
        } else {
            self.limbs(name, LimbSrc::Lin(lin), bits, space);
        }
    }
    pub fn limbs(&mut self, name: &str, src: LimbSrc, bits: usize, space: usize) -> Vec<usize> {
        let m = bits.div_ceil(16);
        let mut ids = vec![];
        for j in 0..m {
            let n = format!("{name}.lb{j}");
            ids.push(self.t(&n, space, W1));
            let b = if j + 1 < m { 16 } else { bits - 16 * (m - 1) };
            let v = self.v(&n);
            self.lookup(&format!("range.{n}"), 0, vec![Lin::of(v).scale(F::pow2((16 - b) as u32))], space);
        }
        self.limbs.push(Limbs { name: name.into(), src, space, limbs: ids.clone() });
        ids
    }
    /// Declare the W2 tensors and lay out the three commitments.
    pub fn finish(&mut self) {
        for i in 0..self.lookups.len() {
            if crate::mech::get().logup_gkr {
                break;
            }
            let (n, b) = (self.lookups[i].name.clone(), self.lookups[i].bits);
            let a = self.t(&format!("h.{n}.re"), b, W2);
            let c = self.t(&format!("h.{n}.im"), b, W2);
            self.lookups[i].h = (a, c);
        }
        for cm in 0..3 {
            let mut ids: Vec<usize> = (0..self.tensors.len()).filter(|&i| self.tensors[i].commit == cm).collect();
            ids.sort_by_key(|&i| std::cmp::Reverse(self.tensors[i].bits));
            let mut off = 0usize;
            for i in ids {
                self.tensors[i].off = off;
                off += 1 << self.tensors[i].bits;
            }
            self.nbits[cm] = off.next_power_of_two().trailing_zeros() as usize;
        }
    }
    pub fn size(&self, cm: usize) -> usize {
        1 << self.nbits[cm]
    }
}

impl Default for Spec {
    fn default() -> Self {
        Self::new()
    }
}

/// The prover's committed vectors.
pub struct Data {
    pub cv: [Vec<F>; 3],
    pub cm: [Option<pcs::Committed>; 3],
}

pub struct Claim {
    pub t: usize,
    pub pt: Vec<E>,
    pub v: E,
}

pub struct Ctx<'a> {
    pub spec: &'a Spec,
    pub ch: Chan,
    pub data: Option<&'a Data>,
    pub claims: Vec<Claim>,
    pub alpha: E,
    pub beta: E,
    pub timing: Vec<(String, f64)>,
    /// claims batched into each commitment opening (for the soundness tally)
    pub batches: Vec<usize>,
    t0: std::time::Instant,
}

#[cfg(test)]
pub fn gather_index(x: usize, map: &[usize]) -> usize {
    let mut idx = 0;
    for (b, &s) in map.iter().enumerate() {
        idx |= ((x >> s) & 1) << b;
    }
    idx
}

/// gather_index as runs of consecutive bits: (source shift, destination shift, mask).
struct Gather(Vec<(usize, usize, usize)>);

impl Gather {
    fn new(map: &[usize]) -> Self {
        let mut runs: Vec<(usize, usize, usize)> = vec![];
        for (b, &s) in map.iter().enumerate() {
            match runs.last_mut() {
                Some((rs, rb, len)) if *rs + *len == s && *rb + *len == b => *len += 1,
                _ => runs.push((s, b, 1)),
            }
        }
        Gather(runs.into_iter().map(|(s, b, l)| (s, b, (1usize << l) - 1)).collect())
    }
    #[inline]
    fn at(&self, x: usize) -> usize {
        self.0.iter().fold(0, |a, &(s, b, m)| a | (((x >> s) & m) << b))
    }
}

impl<'a> Ctx<'a> {
    pub fn new(spec: &'a Spec, ch: Chan, data: Option<&'a Data>) -> Self {
        Ctx { spec, ch, data, claims: vec![], alpha: E::ZERO, beta: E::ZERO, timing: vec![], batches: vec![], t0: std::time::Instant::now() }
    }
    pub fn prover(&self) -> bool {
        self.data.is_some()
    }
    /// Close a timed phase (prover-side profiling).
    pub fn mark(&mut self, name: &str) {
        let now = std::time::Instant::now();
        let dt = (now - self.t0).as_secs_f64();
        if self.prover() && std::env::var("BFP_QUIET").is_err() {
            eprintln!("    [{dt:8.2}s] {name}");
        }
        self.timing.push((name.to_string(), dt));
        self.t0 = now;
    }
    pub fn tensor(&self, t: usize) -> &[F] {
        let d = &self.spec.tensors[t];
        &self.data.unwrap().cv[d.commit][d.off..d.off + (1 << d.bits)]
    }
    pub fn rand(&mut self, n: usize) -> Vec<E> {
        self.ch.challenges(n)
    }
    pub fn claim(&mut self, t: usize, pt: &[E]) -> Res<E> {
        assert_eq!(pt.len(), self.spec.tensors[t].bits, "claim point of {}", self.spec.tensors[t].name);
        let v = if self.prover() { Some(eval_f(self.tensor(t), pt)) } else { None };
        let v = self.ch.msg(|| v.unwrap())?;
        self.claims.push(Claim { t, pt: pt.to_vec(), v });
        Ok(v)
    }
    pub fn claim_n(&mut self, name: &str, pt: &[E]) -> Res<E> {
        let t = self.spec.id(name);
        self.claim(t, pt)
    }
    pub fn claim_view(&mut self, v: &View, pt: &[E]) -> Res<E> {
        let p: Vec<E> = v.map.iter().map(|&s| pt[s]).collect();
        self.claim(v.t, &p)
    }
    pub fn claim_lin(&mut self, l: &Lin, pt: &[E]) -> Res<E> {
        let mut acc = E::from_f(l.c);
        for (k, v) in &l.terms {
            acc += self.claim_view(v, pt)?.mul_f(*k);
        }
        Ok(acc)
    }
    /// Prover: a view as a table over `n` space bits.
    pub fn mat_view(&self, v: &View, n: usize) -> Vec<E> {
        let d = self.tensor(v.t);
        if v.map.iter().enumerate().all(|(b, &s)| b == s) && v.map.len() == n {
            return d.par_iter().map(|&x| E::from_f(x)).collect();
        }
        let g = Gather::new(&v.map);
        (0..1usize << n).into_par_iter().map(|x| E::from_f(d[g.at(x)])).collect()
    }
    pub fn mat_lin(&self, l: &Lin, n: usize) -> Vec<F> {
        let mut out = vec![l.c; 1 << n];
        for (k, v) in &l.terms {
            let d = self.tensor(v.t);
            let g = Gather::new(&v.map);
            out.par_iter_mut().enumerate().for_each(|(x, o)| *o += *k * d[g.at(x)]);
        }
        out
    }
    /// Sumcheck of sum_x terms(tables)(x) = claim; tables built only on the prover.
    pub fn sc(&mut self, n: usize, deg: usize, claim: E, tables: impl FnOnce(&Self) -> Vec<Vec<E>>, terms: &[Term]) -> Res<(Vec<E>, E)> {
        let tabs = if self.prover() { Some(tables(self)) } else { None };
        sumcheck(&mut self.ch, n, deg, claim, tabs, terms)
    }
    /// A sumcheck whose every term has table 0 = eq(z, .) as a factor (exactly once). `tables`
    /// builds the other tables; term op k > 0 is table k - 1. The prover splits eq off (Gruen).
    pub fn sc_eq(&mut self, z: &[E], deg: usize, claim: E, tables: impl FnOnce(&Self) -> Vec<Vec<E>>, terms: &[Term]) -> Res<(Vec<E>, E, Vec<E>)> {
        let n = z.len();
        let gruen = std::env::var("BFP_GRUEN").map(|v| v != "0").unwrap_or(true);
        let ok = terms.iter().all(|t| t.ops.iter().filter(|&&o| o == 0).count() == 1);
        if self.prover() && gruen && ok {
            let tabs = tables(self);
            let inner: Vec<Term> = terms.iter().map(|t| Term { c: t.c, ops: t.ops.iter().filter(|&&o| o != 0).map(|o| o - 1).collect() }).collect();
            return crate::sumcheck::sumcheck_eq_prove(&mut self.ch, z, deg, claim, tabs, &inner);
        }
        let tabs = if self.prover() {
            let mut t = vec![eq_table(z)];
            t.extend(tables(self));
            Some(t)
        } else {
            None
        };
        crate::sumcheck::sumcheck_keep(&mut self.ch, n, deg, claim, tabs, terms)
    }
    /// As `sc`, also returning each table's value at the final point (prover; empty otherwise).
    pub fn sc_keep(&mut self, n: usize, deg: usize, claim: E, tables: impl FnOnce(&Self) -> Vec<Vec<E>>, terms: &[Term]) -> Res<(Vec<E>, E, Vec<E>)> {
        let tabs = if self.prover() { Some(tables(self)) } else { None };
        crate::sumcheck::sumcheck_keep(&mut self.ch, n, deg, claim, tabs, terms)
    }
}

// ------------------------------------------------------------------ prover data building

/// Fill W1 from the forward pass, limbs and multiplicities.
pub fn build_w1(spec: &Spec, fwd: &HashMap<String, Vec<i64>>, wt: Vec<F>) -> Result<Data, String> {
    let mut cv1 = crate::field::par_filled(spec.size(W1), F::ZERO);
    let limb_ids: std::collections::HashSet<usize> = spec.limbs.iter().flat_map(|l| l.limbs.clone()).collect();
    let mult_ids: std::collections::HashSet<usize> = spec.tables.iter().map(|t| t.mult).collect();
    for (i, d) in spec.tensors.iter().enumerate() {
        if d.commit != W1 || limb_ids.contains(&i) || mult_ids.contains(&i) {
            continue;
        }
        let src = fwd.get(&d.name).ok_or(format!("witness has no tensor {}", d.name))?;
        assert_eq!(src.len(), 1 << d.bits, "size of {}", d.name);
        cv1[d.off..d.off + src.len()].par_iter_mut().zip(src.par_iter()).for_each(|(o, &x)| *o = F::from_i64(x));
    }
    let mut data = Data { cv: [wt, cv1, vec![]], cm: [None, None, None] };
    for lb in &spec.limbs {
        let vals: Vec<i64> = match &lb.src {
            LimbSrc::Aux(n) => fwd[n].clone(),
            LimbSrc::Lin(l) => {
                let tmp = Ctx::new(spec, Chan::new(true, vec![]), Some(&data));
                tmp.mat_lin(l, lb.space).iter().map(|x| x.to_i64()).collect()
            }
        };
        let m = lb.limbs.len();
        for (j, &t) in lb.limbs.iter().enumerate() {
            let d = &spec.tensors[t];
            let dst = &mut data.cv[W1][d.off..d.off + (1 << d.bits)];
            dst.par_iter_mut().zip(vals.par_iter()).for_each(|(o, &v)| {
                let x = if j + 1 < m { (v >> (16 * j)) & 0xffff } else { v >> (16 * j) };
                *o = F::from_i64(x);
            });
        }
    }
    // multiplicities
    let mut counts: Vec<Vec<u64>> = spec.tables.iter().map(|_| vec![0u64; 1 << TB]).collect();
    for lk in &spec.lookups {
        let tmp = Ctx::new(spec, Chan::new(true, vec![]), Some(&data));
        let cols: Vec<Vec<F>> = lk.cols.iter().map(|l| tmp.mat_lin(l, lk.bits)).collect();
        let tab = &spec.tables[lk.table];
        for i in 0..1usize << lk.bits {
            let key = cols[0][i].0;
            if key >= 1 << TB {
                if crate::sumcheck::lenient() {
                    continue;
                }
                return Err(format!("lookup {}: entry {i} key {} out of table", lk.name, cols[0][i].to_i64()));
            }
            for c in 1..cols.len() {
                if cols[c][i] != tab.cols[c][key as usize] && !crate::sumcheck::lenient() {
                    return Err(format!("lookup {}: entry {i} not in table {}", lk.name, tab.name));
                }
            }
            counts[lk.table][key as usize] += 1;
        }
    }
    for (ti, tab) in spec.tables.iter().enumerate() {
        let d = &spec.tensors[tab.mult];
        for (j, &c) in counts[ti].iter().enumerate() {
            data.cv[W1][d.off + j] = F::new(c);
        }
    }
    Ok(data)
}

/// f = sum_c beta^c col_c for one lookup (prover).
fn lookup_f(ctx: &Ctx, lk: &Lookup) -> Vec<E> {
    let mut f = vec![E::ZERO; 1 << lk.bits];
    let mut bp = E::ONE;
    for l in &lk.cols {
        let col = ctx.mat_lin(l, lk.bits);
        f.par_iter_mut().zip(col.par_iter()).for_each(|(a, &x)| *a += bp.mul_f(x));
        bp *= ctx.beta;
    }
    f
}

pub fn build_w2(spec: &Spec, data: &Data, alpha: E, beta: E) -> Vec<F> {
    let mut cv2 = vec![F::ZERO; spec.size(W2)];
    let mut ctx = Ctx::new(spec, Chan::new(true, vec![]), Some(data));
    ctx.alpha = alpha;
    ctx.beta = beta;
    for lk in &spec.lookups {
        let mut h: Vec<E> = lookup_f(&ctx, lk).into_par_iter().map(|f| alpha - f).collect();
        batch_inv(&mut h);
        let (a, b) = (&spec.tensors[lk.h.0], &spec.tensors[lk.h.1]);
        for (i, x) in h.iter().enumerate() {
            cv2[a.off + i] = x.0;
            cv2[b.off + i] = x.1;
        }
    }
    cv2
}

// ------------------------------------------------------------------ generic checks

/// Limb decompositions with a linear source: source = sum_j 2^(16 j) limb_j at a random point.
pub fn check_limbs(ctx: &mut Ctx) -> Res<()> {
    for lb in &ctx.spec.limbs {
        let LimbSrc::Lin(l) = &lb.src else { continue };
        let z = ctx.rand(lb.space);
        let s = ctx.claim_lin(l, &z)?;
        let mut acc = E::ZERO;
        for (j, &t) in lb.limbs.iter().enumerate() {
            acc += ctx.claim(t, &z)?.mul_f(F::pow2(16 * j as u32));
        }
        check(s == acc, &format!("limbs of {}", lb.name))?;
    }
    Ok(())
}

fn h_value(re: E, im: E) -> E {
    re + im * E(F::ZERO, F::ONE)
}

/// LogUp: per lookup, h (alpha - f) = 1 on every entry and sum h = S; per table,
/// sum_j m_j / (alpha - t_j) = sum of its lookups' S.
pub fn check_lookups(ctx: &mut Ctx) -> Res<()> {
    let spec = ctx.spec;
    let mut tsum = vec![E::ZERO; spec.tables.len()];
    if std::env::var("BFP_MERGE").map(|v| v != "0").unwrap_or(true) && crate::mech::get().logup_gkr {
        ctx.ch.grind(crate::soundness::LOOKUP_GRIND)?;
        let gamma = ctx.ch.challenge();
        let total = logup_merged(ctx, gamma)?;
        ctx.mark("logup: witness side");
        return table_side_tagged(ctx, gamma, total);
    }
    if crate::mech::get().logup_gkr {
        for lk in &spec.lookups {
            tsum[lk.table] += logup_gkr(ctx, lk)?;
        }
    } else {
        witness_inv(ctx, &mut tsum)?;
    }
    ctx.mark("logup: witness side");
    table_side(ctx, &tsum)
}

/// v2: sum_x 1 / (alpha - f(x)) by a GKR over the binary tree of fractions (p, q):
/// p_k[x] = p[2x] q[2x+1] + p[2x+1] q[2x], q_k[x] = q[2x] q[2x+1]; leaves p = 1, q = alpha - f.
/// Returns p_0 / q_0. No commitment: the leaves are a combination of committed columns.
fn logup_gkr(ctx: &mut Ctx, lk: &Lookup) -> Res<E> {
    let n = lk.bits;
    // prover: all layers, leaves first
    let layers: Vec<(Vec<E>, Vec<E>)> = if ctx.prover() {
        let q: Vec<E> = lookup_f(ctx, lk).into_par_iter().map(|f| ctx.alpha - f).collect();
        let mut ls = vec![(vec![E::ONE; 1 << n], q)];
        for _ in 0..n {
            let (p, q) = ls.last().unwrap();
            let (np, nq): (Vec<E>, Vec<E>) =
                p.par_chunks(2).zip(q.par_chunks(2)).map(|(a, b)| (a[0] * b[1] + a[1] * b[0], b[0] * b[1])).unzip();
            ls.push((np, nq));
        }
        ls.reverse(); // ls[k] has 2^k entries
        ls
    } else {
        vec![]
    };
    let p0 = ctx.ch.msg(|| layers[0].0[0])?;
    let q0 = ctx.ch.msg(|| layers[0].1[0])?;
    check(q0 != E::ZERO, "logup root denominator")?;
    let (mut r, mut a, mut b): (Vec<E>, E, E) = (vec![], p0, q0);
    // layer k (2^k entries) from layer k + 1. Inner layers: tables 0 eq, 1 P0, 2 P1, 3 Q0, 4 Q1.
    // The leaf layer has P = 1: tables 0 eq, 1 Q0, 2 Q1, and its P values are not sent.
    let gpu_free = |v: &Vec<E>, o: usize| -> Vec<E> { v.iter().skip(o).step_by(2).copied().collect() };
    for k in 0..n {
        let lam = ctx.ch.challenge();
        let leaf = k + 1 == n;
        let terms: Vec<Term> = if leaf {
            vec![term(E::ONE, &[0, 2]), term(E::ONE, &[0, 1]), term(lam, &[0, 1, 2])]
        } else {
            vec![term(E::ONE, &[0, 1, 4]), term(E::ONE, &[0, 2, 3]), term(lam, &[0, 3, 4])]
        };
        let tabs = if ctx.prover() {
            let (p, q) = &layers[k + 1];
            Some(if leaf {
                vec![eq_table(&r), gpu_free(q, 0), gpu_free(q, 1)]
            } else {
                vec![eq_table(&r), gpu_free(p, 0), gpu_free(p, 1), gpu_free(q, 0), gpu_free(q, 1)]
            })
        } else {
            None
        };
        let (rho, fin, finals) = crate::sumcheck::sumcheck_keep(&mut ctx.ch, k, 3, a + lam * b, tabs, &terms)?;
        let (pa, pb, qa, qb) = if leaf {
            let v = ctx.ch.msgs_n(2, || finals[1..3].to_vec())?;
            (E::ONE, E::ONE, v[0], v[1])
        } else {
            let v = ctx.ch.msgs_n(4, || finals[1..5].to_vec())?;
            (v[0], v[1], v[2], v[3])
        };
        let e = eq_eval(&r, &rho);
        check(fin == e * (pa * qb + pb * qa + lam * qa * qb), &format!("logup gkr {} layer {k}", lk.name))?;
        let tau = ctx.ch.challenge();
        r = [vec![tau], rho].concat();
        a = pa + tau * (pb - pa);
        b = qa + tau * (qb - qa);
    }
    check(a == E::ONE, &format!("logup gkr {} numerators", lk.name))?;
    let mut f = E::ZERO;
    let mut bp = E::ONE;
    for l in &lk.cols {
        f += ctx.claim_lin(l, &r)? * bp;
        bp *= ctx.beta;
    }
    check(ctx.alpha - f == b, &format!("logup gkr {} leaves", lk.name))?;
    Ok(p0 * q0.inv())
}

/// v5: every lookup in one fraction tree. Lookup i fills an aligned block of a 2^nt array
/// (largest first) with leaves 1 / (alpha - f_i - gamma (table + 1)); the rest is padding 1 / 1,
/// so every numerator is 1 and the padding adds a public count. Returns the lookups' total.
pub(crate) fn merged_layout(spec: &Spec) -> (Vec<(usize, usize)>, usize) {
    let mut order: Vec<usize> = (0..spec.lookups.len()).collect();
    order.sort_by(|a, b| spec.lookups[*b].bits.cmp(&spec.lookups[*a].bits).then(a.cmp(b)));
    let mut off = 0usize;
    let mut place = vec![(0usize, 0usize); spec.lookups.len()];
    for &i in &order {
        place[i] = (off, spec.lookups[i].bits);
        off += 1 << spec.lookups[i].bits;
    }
    let nt = (off.max(2) - 1).ilog2() as usize + 1;
    (place, nt)
}

fn logup_merged(ctx: &mut Ctx, gamma: E) -> Res<E> {
    let spec = ctx.spec;
    let (place, n) = merged_layout(spec);
    let used: usize = place.iter().map(|p| 1usize << p.1).sum();
    let pad = (1usize << n) - used;
    // prover: leaves q, then layers up; the leaf layer's numerators are all 1 and not stored
    let layers: Vec<(Vec<E>, Vec<E>)> = if ctx.prover() {
        let mut q = crate::field::par_filled(1 << n, E::ONE);
        for (i, lk) in spec.lookups.iter().enumerate() {
            let (o, b) = place[i];
            let tag = ctx.alpha - gamma * E::from_i64(lk.table as i64 + 1);
            let d = &mut q[o..o + (1 << b)];
            d.par_iter_mut().for_each(|d| *d = tag);
            let mut bp = E::ONE;
            for l in &lk.cols {
                let col = ctx.mat_lin(l, lk.bits);
                d.par_iter_mut().zip(col.par_iter()).for_each(|(a, &x)| *a -= bp.mul_f(x));
                bp *= ctx.beta;
            }
        }
        let (np, nq): (Vec<E>, Vec<E>) = q.par_chunks(2).map(|b| (b[0] + b[1], b[0] * b[1])).unzip();
        let mut ls = vec![(vec![], q), (np, nq)];
        for _ in 1..n {
            let (p, q) = ls.last().unwrap();
            let (np, nq): (Vec<E>, Vec<E>) =
                p.par_chunks(2).zip(q.par_chunks(2)).map(|(a, b)| (a[0] * b[1] + a[1] * b[0], b[0] * b[1])).unzip();
            ls.push((np, nq));
        }
        ls.reverse(); // ls[k] has 2^k entries
        ls
    } else {
        vec![]
    };
    ctx.mark("logup: leaves and tree");
    let p0 = ctx.ch.msg(|| layers[0].0[0])?;
    let q0 = ctx.ch.msg(|| layers[0].1[0])?;
    check(q0 != E::ZERO, "logup root denominator")?;
    let (mut r, mut a, mut b): (Vec<E>, E, E) = (vec![], p0, q0);
    let split = |v: &Vec<E>, o: usize| -> Vec<E> { v.par_iter().skip(o).step_by(2).copied().collect() };
    let mut layers = layers;
    for k in 0..n {
        let lam = ctx.ch.challenge();
        let leaf = k + 1 == n;
        let terms: Vec<Term> = if leaf {
            vec![term(E::ONE, &[0, 2]), term(E::ONE, &[0, 1]), term(lam, &[0, 1, 2])]
        } else {
            vec![term(E::ONE, &[0, 1, 4]), term(E::ONE, &[0, 2, 3]), term(lam, &[0, 3, 4])]
        };
        let gruen = std::env::var("BFP_GRUEN").map(|v| v != "0").unwrap_or(true);
        let (rho, fin, finals) = if ctx.prover() && gruen {
            let (p, q) = std::mem::take(&mut layers[k + 1]);
            let t = if leaf { vec![split(&q, 0), split(&q, 1)] } else { vec![split(&p, 0), split(&p, 1), split(&q, 0), split(&q, 1)] };
            drop((p, q));
            gkr_layer_prove(&mut ctx.ch, &r, lam, a + lam * b, t, leaf)?
        } else {
            let tabs = if ctx.prover() {
                let (p, q) = std::mem::take(&mut layers[k + 1]);
                Some(if leaf {
                    vec![eq_table(&r), split(&q, 0), split(&q, 1)]
                } else {
                    vec![eq_table(&r), split(&p, 0), split(&p, 1), split(&q, 0), split(&q, 1)]
                })
            } else {
                None
            };
            crate::sumcheck::sumcheck_keep(&mut ctx.ch, k, 3, a + lam * b, tabs, &terms)?
        };
        let (pa, pb, qa, qb) = if leaf {
            let v = ctx.ch.msgs_n(2, || finals[1..3].to_vec())?;
            (E::ONE, E::ONE, v[0], v[1])
        } else {
            let v = ctx.ch.msgs_n(4, || finals[1..5].to_vec())?;
            (v[0], v[1], v[2], v[3])
        };
        let e = eq_eval(&r, &rho);
        check(fin == e * (pa * qb + pb * qa + lam * qa * qb), &format!("logup gkr layer {k}"))?;
        let tau = ctx.ch.challenge();
        r = [vec![tau], rho].concat();
        a = pa + tau * (pb - pa);
        b = qa + tau * (qb - qa);
    }
    check(a == E::ONE, "logup gkr numerators")?;
    // the leaf denominators at r: each block's (tag - f_i), padding 1
    let mut qv = E::ZERO;
    let mut occ = E::ZERO;
    for (i, lk) in spec.lookups.iter().enumerate() {
        let (o, bits) = place[i];
        let sel = eq_index(&r[bits..], o >> bits);
        let mut f = E::ZERO;
        let mut bp = E::ONE;
        for l in &lk.cols {
            f += ctx.claim_lin(l, &r[..bits])? * bp;
            bp *= ctx.beta;
        }
        qv += sel * (ctx.alpha - gamma * E::from_i64(lk.table as i64 + 1) - f);
        occ += sel;
    }
    qv += E::ONE - occ;
    check(qv == b, "logup gkr leaves")?;
    Ok(p0 * q0.inv() - E::from_i64(pad as i64))
}

/// Prover's GKR layer sumcheck for sum_x eq(r, x) (P0 Q1 + P1 Q0 + lam Q0 Q1)(x) (leaf: P = 1),
/// low variable first. The eq factor is split off (Gruen): round j's polynomial is
/// c eq(r_j, X) h(X) with h quadratic, from h(0), h(2) and the claim. Messages are the same as
/// the generic sumcheck's, so the verifier runs `sumcheck_keep`.
fn gkr_layer_prove(ch: &mut Chan, r: &[E], lam: E, mut claim: E, mut t: Vec<Vec<E>>, leaf: bool) -> Res<(Vec<E>, E, Vec<E>)> {
    let k = r.len();
    let nt = t.len();
    // suffix eq tables: es[j] = eq(r[j+1..], .), size 2^(k-1-j)
    let mut es: Vec<Vec<E>> = vec![vec![]; k];
    if k > 0 {
        es[k - 1] = vec![E::ONE];
        for j in (0..k - 1).rev() {
            let (rj, prev) = (r[j + 1], &es[j + 1]);
            let mut nx = crate::field::par_filled(prev.len() * 2, E::ZERO);
            nx.par_chunks_mut(2).zip(prev.par_iter()).for_each(|(c, &v)| {
                let hi = v * rj;
                c[0] = v - hi;
                c[1] = hi;
            });
            es[j] = nx;
        }
    }
    let f_at = |v: &[E; 4]| -> E { if leaf { v[0] + v[1] + lam * v[0] * v[1] } else { v[0] * v[3] + v[1] * v[2] + lam * v[2] * v[3] } };
    // h(0), h(2) for round j from pairs (2i, 2i+1) of the current tables
    let eval = |t: &Vec<Vec<E>>, e: &[E]| -> (E, E) {
        let half = t[0].len() / 2;
        (0..half)
            .into_par_iter()
            .with_min_len(1 << 10)
            .map(|i| {
                let mut v0 = [E::ZERO; 4];
                let mut v2 = [E::ZERO; 4];
                for c in 0..nt {
                    let (a, b) = (t[c][2 * i], t[c][2 * i + 1]);
                    v0[c] = a;
                    v2[c] = b + b - a;
                }
                (e[i] * f_at(&v0), e[i] * f_at(&v2))
            })
            .reduce(|| (E::ZERO, E::ZERO), |x, y| (x.0 + y.0, x.1 + y.1))
    };
    let mut pref = E::ONE;
    let mut rho = Vec::with_capacity(k);
    let mut h = if k > 0 { Some(eval(&t, &es[0])) } else { None };
    for j in 0..k {
        let (h0, h2) = h.take().unwrap();
        let rj = r[j];
        // claim = pref ((1 - rj) h0 + rj h1)
        let h1 = (claim * pref.inv() - (E::ONE - rj) * h0) * rj.inv();
        let h3 = h0 - h1 * E::from_i64(3) + h2 * E::from_i64(3);
        let eqx = |x: i64| (E::ONE - rj) * E::from_i64(1 - x) + rj * E::from_i64(x);
        let ev = vec![pref * eqx(0) * h0, pref * eqx(1) * h1, pref * eqx(2) * h2, pref * eqx(3) * h3];
        let ev = ch.msgs_n(4, || ev)?;
        check(ev[0] + ev[1] == claim, &format!("sumcheck round {j}"))?;
        let x = ch.challenge();
        claim = crate::sumcheck::interp(&ev, x);
        rho.push(x);
        pref *= (E::ONE - rj) * (E::ONE - x) + rj * x;
        t = t.into_par_iter().map(|tb| crate::mle::fold(&tb, x)).collect();
        if j + 1 < k {
            h = Some(eval(&t, &es[j + 1]));
        }
    }
    let mut finals = vec![pref];
    finals.extend(t.iter().map(|v| v[0]));
    Ok((rho, claim, finals))
}

/// Table side with tags: the prover sends each table's sum; their total must equal the lookups'
/// total, and each is proved by a sumcheck over its multiplicities.
fn table_side_tagged(ctx: &mut Ctx, gamma: E, total: E) -> Res<()> {
    let spec = ctx.spec;
    let mut sums = vec![];
    for (ti, tab) in spec.tables.iter().enumerate() {
        let tag = ctx.alpha - gamma * E::from_i64(ti as i64 + 1);
        let mut inv: Vec<E> = (0..1usize << TB)
            .into_par_iter()
            .map(|j| {
                let mut t = E::ZERO;
                let mut bp = E::ONE;
                for c in &tab.cols {
                    t += bp.mul_f(c[j]);
                    bp *= ctx.beta;
                }
                tag - t
            })
            .collect();
        batch_inv(&mut inv);
        let sv = if ctx.prover() {
            let m = ctx.mat_view(&ctx.spec.v(&format!("mult.{}", tab.name)), TB);
            m.par_iter().zip(inv.par_iter()).map(|(a, b)| *a * *b).reduce(|| E::ZERO, |a, b| a + b)
        } else {
            E::ZERO
        };
        let s = ctx.ch.msg(|| sv)?;
        sums.push(s);
        let terms = [crate::sumcheck::term(E::ONE, &[0, 1])];
        let inv2 = inv.clone();
        let (rho, fin) = ctx.sc(TB, 2, s, |c| vec![c.mat_view(&c.spec.v(&format!("mult.{}", tab.name)), TB), inv2], &terms)?;
        let m = ctx.claim(tab.mult, &rho)?;
        let iv = crate::mle::eval_e(&inv, &rho);
        check(fin == m * iv, &format!("logup table {}", tab.name))?;
    }
    let st = sums.iter().fold(E::ZERO, |a, b| a + *b);
    check(st == total, "logup: tables vs lookups")?;
    ctx.mark("logup: table side");
    Ok(())
}

/// v0/v1: committed inverses h = 1 / (alpha - f).
fn witness_inv(ctx: &mut Ctx, tsum: &mut [E]) -> Res<()> {
    let spec = ctx.spec;
    let half = E::half();
    for lk in &spec.lookups {
        let n = lk.bits;
        // sum of h from its MLE at (1/2, ..., 1/2)
        let hp = vec![half; n];
        let re = ctx.claim(lk.h.0, &hp)?;
        let im = ctx.claim(lk.h.1, &hp)?;
        tsum[lk.table] += h_value(re, im).mul_f(F::pow2(n as u32));
        // zero-check: sum_x eq(z, x) (alpha h - h f - 1) = 0
        let z = ctx.rand(n);
        let al = ctx.alpha;
        let terms = [
            crate::sumcheck::term(al, &[0, 1]),
            crate::sumcheck::term(-E::ONE, &[0, 1, 2]),
            crate::sumcheck::term(-E::ONE, &[0]),
        ];
        let (rho, fin) = ctx.sc(
            n,
            3,
            E::ZERO,
            |c| {
                let hr = c.tensor(lk.h.0);
                let hi = c.tensor(lk.h.1);
                let h: Vec<E> = hr.par_iter().zip(hi.par_iter()).map(|(a, b)| E(*a, *b)).collect();
                vec![eq_table(&z), h, lookup_f(c, lk)]
            },
            &terms,
        )?;
        let re = ctx.claim(lk.h.0, &rho)?;
        let im = ctx.claim(lk.h.1, &rho)?;
        let mut f = E::ZERO;
        let mut bp = E::ONE;
        for l in &lk.cols {
            f += ctx.claim_lin(l, &rho)? * bp;
            bp *= ctx.beta;
        }
        let hv = h_value(re, im);
        let e = eq_eval(&z, &rho);
        check(fin == e * (al * hv - hv * f - E::ONE), &format!("logup zero-check {}", lk.name))?;
    }
    Ok(())
}

fn table_side(ctx: &mut Ctx, tsum: &[E]) -> Res<()> {
    let spec = ctx.spec;
    for (ti, tab) in spec.tables.iter().enumerate() {
        // public 1 / (alpha - t_j)
        let mut inv: Vec<E> = (0..1usize << TB)
            .into_par_iter()
            .map(|j| {
                let mut t = E::ZERO;
                let mut bp = E::ONE;
                for c in &tab.cols {
                    t += bp.mul_f(c[j]);
                    bp *= ctx.beta;
                }
                ctx.alpha - t
            })
            .collect();
        batch_inv(&mut inv);
        let terms = [crate::sumcheck::term(E::ONE, &[0, 1])];
        let inv2 = inv.clone();
        let (rho, fin) = ctx.sc(TB, 2, tsum[ti], |c| vec![c.mat_view(&c.spec.v(&format!("mult.{}", tab.name)), TB), inv2], &terms)?;
        let m = ctx.claim(tab.mult, &rho)?;
        let iv = crate::mle::eval_e(&inv, &rho);
        check(fin == m * iv, &format!("logup table {}", tab.name))?;
    }
    ctx.mark("logup: table side");
    Ok(())
}

// ------------------------------------------------------------------ batched openings

/// Reduce every claim on commitment `cm` to one point, then open it.
pub fn open_commitment(ctx: &mut Ctx, cm: usize, root: &[u8; 32], opening: Option<&pcs::Opening>) -> Res<Option<pcs::Opening>> {
    let spec = ctx.spec;
    let n = spec.nbits[cm];
    let idx: Vec<usize> = (0..ctx.claims.len()).filter(|&i| spec.tensors[ctx.claims[i].t].commit == cm).collect();
    ctx.batches.push(idx.len());
    let lam = ctx.ch.challenge();
    let mut lp = Vec::with_capacity(idx.len());
    let mut acc = E::ONE;
    let mut total = E::ZERO;
    for &i in &idx {
        lp.push(acc);
        total += acc * ctx.claims[i].v;
        acc *= lam;
    }
    // one sumcheck on W . P, fused with the commitment's opening (pcs.rs)
    let (rho, fin, pv, op) = if ctx.prover() {
        // W = sum_k l_k eq(pt_k, .) placed at each claim's tensor; per tensor, eq splits into
        // a low half and a high half, so each block of W is one pass over its claims
        let mut by_t: Vec<(usize, Vec<(E, &[E])>)> = vec![];
        for (k, &i) in idx.iter().enumerate() {
            let c = &ctx.claims[i];
            match by_t.iter_mut().find(|e| e.0 == c.t) {
                Some(e) => e.1.push((lp[k], &c.pt[..])),
                None => by_t.push((c.t, vec![(lp[k], &c.pt[..])])),
            }
        }
        let mut w = crate::field::par_filled(1 << n, E::ZERO);
        for (t, list) in &by_t {
            let d = &spec.tensors[*t];
            let b = d.bits;
            let lo = b / 2;
            let los: Vec<Vec<E>> = list.iter().map(|(_, pt)| eq_table(&pt[..lo])).collect();
            let his: Vec<Vec<E>> = list.iter().map(|(l, pt)| eq_table(&pt[lo..]).into_iter().map(|x| x * *l).collect()).collect();
            w[d.off..d.off + (1 << b)].par_chunks_mut(1 << lo).enumerate().for_each(|(xh, blk)| {
                for (el, eh) in los.iter().zip(&his) {
                    let c = eh[xh];
                    for (x, e) in blk.iter_mut().zip(el) {
                        *x += c * *e;
                    }
                }
            });
        }
        ctx.mark(&format!("opening: claim table {cm}"));
        let d = ctx.data.unwrap();
        pcs::prove_or_verify(&mut ctx.ch, n, total, Some((w, &d.cv[cm][..], d.cm[cm].as_ref().unwrap())), root, None)?
    } else {
        pcs::prove_or_verify(&mut ctx.ch, n, total, None, root, opening)?
    };
    let mut wv = E::ZERO;
    for (k, &i) in idx.iter().enumerate() {
        let c = &ctx.claims[i];
        let d = &spec.tensors[c.t];
        wv += lp[k] * eq_eval(&c.pt, &rho[..d.bits]) * eq_index(&rho[d.bits..], d.off >> d.bits);
    }
    check(fin == wv * pv, &format!("batch opening of commitment {cm}"))?;
    Ok(op)
}

#[cfg(test)]
mod gather_tests {
    use super::*;
    #[test]
    fn runs_match_bitwise() {
        for map in [vec![], vec![0, 1, 2], vec![3, 4, 0, 1, 7], vec![5, 2, 3, 4, 9, 10, 0]] {
            let g = Gather::new(&map);
            for x in 0..2048 {
                assert_eq!(g.at(x), gather_index(x, &map), "{map:?} {x}");
            }
        }
    }
}
