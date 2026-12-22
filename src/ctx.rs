//! The constraint spec (committed tensors, lookups, limb decompositions) and the context that
//! prover and verifier share: the same code runs on both; the prover computes messages from its
//! data, the verifier reads them from the proof. Every claim about a committed tensor is stored
//! and discharged at the end by one batched opening per commitment.

use crate::field::{E, F, batch_inv};
use crate::mle::{eq_eval, eq_index, eq_table, eval_f};
use crate::pcs;
use crate::sumcheck::{Chan, Res, Tab, Term, check, sumcheck_tabs, term};
use rayon::prelude::*;
use std::collections::HashMap;

pub const WT: usize = 0; // weights
pub const W1: usize = 1; // witness
pub const VT: usize = 2; // virtual: determined by committed tensors, never committed (see `Ctx::take`)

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
    pub cols: Vec<Vec<F>>, // public columns, 2^bits rows
    pub bits: usize,
    pub mult: usize, // multiplicity tensor (W1)
}

/// Table 0 is the range table: row 2^b + v holds (b, v), for v < 2^b and b <= RB (row 0 repeats
/// row 1). A lookup of the constant b beside v proves that v is an integer in [0, 2^b), for any
/// field element v. (Looking up v 2^(16-b) in [0, 2^16) does not: v may then be a fraction mod p.)
pub const RANGE: usize = 0;
/// Largest single range lookup; wider values are split into limbs of RB bits.
pub const RB: usize = 18;

pub fn range_table() -> Vec<Vec<F>> {
    let row = |i: usize| -> (u64, u64) { let i = i.max(1); let b = i.ilog2() as u64; (b, i as u64 - (1 << b)) };
    vec![(0..2usize << RB).map(|i| F(row(i).0)).collect(), (0..2usize << RB).map(|i| F(row(i).1)).collect()]
}

pub struct Lookup {
    pub name: String,
    pub table: usize,
    pub cols: Vec<Lin>,
    pub bits: usize,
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

pub const TB: usize = 16; // index bits of the softmax and GELU tables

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
        let bits = cols[0].len().ilog2() as usize;
        let mult = self.t(&format!("mult.{name}"), bits, W1);
        self.tables.push(TableDef { name: name.into(), cols, bits, mult });
        self.tables.len() - 1
    }
    pub fn lookup(&mut self, name: &str, table: usize, cols: Vec<Lin>, bits: usize) {
        self.lookups.push(Lookup { name: name.into(), table, cols, bits });
    }
    /// value in [0, 2^bits) over a space of `space` bits.
    pub fn range(&mut self, name: &str, lin: Lin, bits: usize, space: usize) {
        if bits <= RB {
            self.lookup(&format!("range.{name}"), RANGE, vec![Lin::default().cst(bits as i64), lin], space);
        } else {
            self.limbs(name, LimbSrc::Lin(lin), bits, space);
        }
    }
    /// Split into RB-bit limbs. With a linear source the lowest limb is virtual: it is the source
    /// minus the other limbs, so only the upper limbs are committed.
    pub fn limbs(&mut self, name: &str, src: LimbSrc, bits: usize, space: usize) -> Vec<usize> {
        let m = bits.div_ceil(RB);
        let mut ids = vec![];
        for j in 0..m {
            let n = format!("{name}.lb{j}");
            let virt = j == 0 && matches!(src, LimbSrc::Lin(_));
            ids.push(self.t(&n, space, if virt { VT } else { W1 }));
            let b = if j + 1 < m { RB } else { bits - RB * (m - 1) };
            let v = self.v(&n);
            self.range(&n, Lin::of(v), b, space);
        }
        self.limbs.push(Limbs { name: name.into(), src, space, limbs: ids.clone() });
        ids
    }
    /// Lay out the two commitments and the virtual tensors.
    pub fn finish(&mut self) {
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
        if cm == VT { self.used(cm) } else { 1 << self.nbits[cm] }
    }
    /// Entries in use (before padding to a power of two).
    pub fn used(&self, cm: usize) -> usize {
        self.tensors.iter().filter(|d| d.commit == cm).map(|d| 1usize << d.bits).sum()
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
    /// the virtual tensors on the GPU (committed ones are in their `Committed`)
    #[cfg(feature = "cuda")]
    pub vt: Option<crate::gpu::Buf<F>>,
}

#[cfg(feature = "cuda")]
impl Data {
    /// Every tensor is on the GPU.
    pub fn on_gpu(&self) -> bool {
        self.vt.is_some()
    }
    pub fn dev(&self, d: &TDecl) -> *const F {
        let b = if d.commit == VT { self.vt.as_ref().unwrap() } else { &self.cm[d.commit].as_ref().unwrap().dev.as_ref().unwrap().data };
        assert!(d.off + (1 << d.bits) <= b.n);
        b.at(d.off)
    }
    /// The terms of k (l - constant) for a kernel.
    fn dev_terms(&self, spec: &Spec, l: &Lin, k: E) -> Vec<crate::gpu::Src> {
        l.terms.iter().map(|(c, v)| self.dev_view(spec, v, k.mul_f(*c))).collect()
    }
    pub fn dev_view(&self, spec: &Spec, v: &View, k: E) -> crate::gpu::Src {
        device_src(&v.map, self.dev(&spec.tensors[v.t]), k)
    }
}

/// k p[index bits taken as in a `View` map], for a kernel.
#[cfg(feature = "cuda")]
pub fn device_src(map: &[usize], p: *const F, k: E) -> crate::gpu::Src {
    use crate::gpu::{E16, Run, Src};
    let g = Gather::new(map);
    let mut r = [Run::default(); 6];
    assert!(g.0.len() <= 6);
    for (o, &(s, d, m)) in r.iter_mut().zip(&g.0) {
        *o = Run { s: s as u32, d: d as u32, m: m as u64 };
    }
    Src { p, nr: g.0.len() as i32, pad: 0, r, k: E16(k) }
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

fn dot(row: &[F], e: &[E]) -> E {
    row.iter().zip(e).fold(E::ZERO, |a, (x, ec)| if x.0 != 0 { a + ec.mul_f(*x) } else { a })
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
        // the same tensor at the same point: one value, one message, one claim
        if let Some(c) = self.claims.iter().rev().find(|c| c.t == t && c.pt == pt) {
            return Ok(c.v);
        }
        let v = if self.prover() { Some(self.eval(t, pt)) } else { None };
        let v = self.ch.msg(|| v.unwrap())?;
        self.claims.push(Claim { t, pt: pt.to_vec(), v });
        Ok(v)
    }
    /// The tensors live on the GPU.
    pub fn on_gpu(&self) -> bool {
        #[cfg(feature = "cuda")]
        return self.data.is_some_and(|d| d.on_gpu());
        #[cfg(not(feature = "cuda"))]
        false
    }
    fn eval(&self, t: usize, pt: &[E]) -> E {
        #[cfg(feature = "cuda")]
        if self.on_gpu() {
            return crate::gpu::eval(self.data.unwrap().dev(&self.spec.tensors[t]), pt);
        }
        eval_f(self.tensor(t), pt)
    }
    /// out[y] = sum_i e[i] t[y with the bits of i inserted at `sb`]: tensor index bit b is y bit
    /// map[b] below and above the inserted bits.
    pub fn contract(&self, t: usize, sb: usize, e: &[E]) -> Vec<E> {
        let bits = self.spec.tensors[t].bits;
        let nb = bits - e.len().trailing_zeros() as usize;
        #[cfg(feature = "cuda")]
        if self.on_gpu() {
            // the kept bits: y's low sb bits, then the rest above the summed ones
            let p = self.data.unwrap().dev(&self.spec.tensors[t]);
            let hi = bits - nb + sb;
            let mut s = device_src(&(0..sb).collect::<Vec<_>>(), p, E::ONE);
            if nb > sb {
                s.r[s.nr as usize] = crate::gpu::Run { s: sb as u32, d: hi as u32, m: (1 << (nb - sb)) - 1 };
                s.nr += 1;
            }
            return crate::gpu::contract(s, nb, sb, e);
        }
        let d = self.tensor(t);
        if sb == 0 {
            // rows of |e| values
            return d.par_chunks(e.len()).map(|row| dot(row, e)).collect();
        }
        if nb == sb {
            // summed over the high bits
            let w = 1usize << sb;
            return (0..w).into_par_iter().map(|c| e.iter().enumerate().fold(E::ZERO, |a, (r, er)| { let x = d[c + w * r]; if x.0 != 0 { a + er.mul_f(x) } else { a } })).collect();
        }
        let lo = 1usize << sb;
        (0..1usize << nb)
            .into_par_iter()
            .map(|y| {
                let base = (y & (lo - 1)) + ((y >> sb) << sb) * e.len();
                e.iter().enumerate().fold(E::ZERO, |a, (i, x)| { let v = d[base + i * lo]; if v.0 != 0 { a + x.mul_f(v) } else { a } })
            })
            .collect()
    }
    /// A view as a sumcheck table.
    pub fn view_tab(&self, v: &View, n: usize) -> Tab {
        #[cfg(feature = "cuda")]
        if self.on_gpu() {
            let b = crate::gpu::Buf::new(1 << n);
            crate::gpu::lin(&b, 0, 1 << n, E::ZERO, &[self.data.unwrap().dev_view(self.spec, v, E::ONE)]);
            return if n > 10 { Tab::D(b) } else { Tab::H(b.get(0, 1 << n)) };
        }
        Tab::H(self.mat_view(v, n))
    }
    /// x -> tbl[(x >> sh) mod |tbl|] over n bits.
    pub fn small_tab(&self, n: usize, tbl: &[E], sh: usize) -> Tab {
        #[cfg(feature = "cuda")]
        if self.on_gpu() && n > 10 {
            return Tab::D(crate::gpu::tab(n, tbl, sh));
        }
        Tab::H((0..1usize << n).into_par_iter().map(|x| tbl[(x >> sh) & (tbl.len() - 1)]).collect())
    }
    pub fn eq_tab(&self, p: &[E]) -> Tab {
        #[cfg(feature = "cuda")]
        if self.on_gpu() && p.len() > 10 {
            let b = crate::gpu::Buf::new(1 << p.len());
            crate::gpu::zero(&b);
            crate::gpu::claims(&b, 0, p.len(), &[(E::ONE, p)]);
            return Tab::D(b);
        }
        Tab::H(eq_table(p))
    }
    /// Take the one claim made on a virtual tensor: the caller proves it from the equation that
    /// defines the tensor. Claims left on virtual tensors are refused in `no_virtual_claims`.
    pub fn take(&mut self, name: &str) -> Res<(Vec<E>, E)> {
        let t = self.spec.id(name);
        assert_eq!(self.spec.tensors[t].commit, VT, "{name} is committed");
        let i = self.claims.iter().position(|c| c.t == t).ok_or(format!("no claim on virtual tensor {name}"))?;
        let c = self.claims.remove(i);
        Ok((c.pt, c.v))
    }
    /// A plain error, not a `check`: LENIENT never relaxes it.
    pub fn no_virtual_claims(&self) -> Res<()> {
        match self.claims.iter().find(|c| self.spec.tensors[c.t].commit == VT) {
            Some(c) => Err(format!("unproved claim on virtual tensor {}", self.spec.tensors[c.t].name)),
            None => Ok(()),
        }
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
    pub fn sc(&mut self, n: usize, deg: usize, claim: E, tables: impl FnOnce(&Self) -> Vec<Tab>, terms: &[Term]) -> Res<(Vec<E>, E)> {
        let tabs = if self.prover() { Some(tables(self)) } else { None };
        sumcheck_tabs(&mut self.ch, n, deg, claim, tabs, terms).map(|(p, c, _)| (p, c))
    }
    /// A sumcheck whose every term has table 0 = eq(z, .) as a factor (exactly once). `tables`
    /// builds the other tables; term op k > 0 is table k - 1. The prover splits eq off (Gruen).
    pub fn sc_eq(&mut self, z: &[E], deg: usize, claim: E, tables: impl FnOnce(&Self) -> Vec<Tab>, terms: &[Term]) -> Res<(Vec<E>, E, Vec<E>)> {
        if self.prover() {
            assert!(terms.iter().all(|t| t.ops.iter().filter(|&&o| o == 0).count() == 1));
            let tabs = tables(self);
            let inner: Vec<Term> = terms.iter().map(|t| Term { c: t.c, ops: t.ops.iter().filter(|&&o| o != 0).map(|o| o - 1).collect() }).collect();
            return crate::sumcheck::sumcheck_eq_prove(&mut self.ch, z, deg, claim, tabs, &inner);
        }
        sumcheck_tabs(&mut self.ch, z.len(), deg, claim, None, terms)
    }
}

// ------------------------------------------------------------------ prover data building

/// Fill W1 and the virtual tensors from the forward pass and its limbs (not the multiplicities).
pub fn build_w1(spec: &Spec, fwd: &HashMap<String, Vec<i64>>, wt: Vec<F>) -> Result<Data, String> {
    let mut cv1 = crate::field::par_filled(spec.size(W1), F::ZERO);
    let mut cvv = crate::field::par_filled(spec.size(VT), F::ZERO);
    let limb_ids: std::collections::HashSet<usize> = spec.limbs.iter().flat_map(|l| l.limbs.clone()).collect();
    let mult_ids: std::collections::HashSet<usize> = spec.tables.iter().map(|t| t.mult).collect();
    for (i, d) in spec.tensors.iter().enumerate() {
        if d.commit == WT || limb_ids.contains(&i) || mult_ids.contains(&i) {
            continue;
        }
        let src = fwd.get(&d.name).ok_or(format!("witness has no tensor {}", d.name))?;
        assert_eq!(src.len(), 1 << d.bits, "size of {}", d.name);
        let cv = if d.commit == W1 { &mut cv1 } else { &mut cvv };
        cv[d.off..d.off + src.len()].par_iter_mut().zip(src.par_iter()).for_each(|(o, &x)| *o = F::from_i64(x));
    }
    let mut data = Data { cv: [wt, cv1, cvv], cm: [None, None, None],
        #[cfg(feature = "cuda")]
        vt: None,
    };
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
            let dst = &mut data.cv[d.commit][d.off..d.off + (1 << d.bits)];
            dst.par_iter_mut().zip(vals.par_iter()).for_each(|(o, &v)| {
                let x = if j + 1 < m { (v >> (RB * j)) & ((1 << RB) - 1) } else { v >> (RB * j) };
                *o = F::from_i64(x);
            });
        }
    }
    Ok(data)
}

/// Fill in the multiplicities: how often the lookups hit each table row, counted per chunk.
pub fn count_multiplicities(spec: &Spec, data: &mut Data) -> Result<(), String> {
    let lenient = crate::sumcheck::lenient();
    let mut counts: Vec<Vec<u64>> = spec.tables.iter().map(|t| vec![0u64; 1 << t.bits]).collect();
    for lk in &spec.lookups {
        let tmp = Ctx::new(spec, Chan::new(true, vec![]), Some(&*data));
        let tab = &spec.tables[lk.table];
        let cols: Vec<Vec<F>> = lk.cols.iter().map(|l| if l.terms.is_empty() { vec![] } else { tmp.mat_lin(l, lk.bits) }).collect();
        let at = |c: usize, i: usize| if cols[c].is_empty() { lk.cols[c].c } else { cols[c][i] };
        // the row that must hold entry i
        let key = |i: usize| -> u64 {
            if lk.table != RANGE {
                return at(0, i).0;
            }
            let (b, v) = (lk.cols[0].c.0, at(1, i).0);
            if v < 1 << b { (1 << b) + v } else { u64::MAX }
        };
        let n = 1usize << lk.bits;
        let step = (n / rayon::current_num_threads().max(1)).max(1 << 16);
        let part = |r: std::ops::Range<usize>| -> Result<Vec<u32>, String> {
            let mut c = vec![0u32; 1 << tab.bits];
            for i in r {
                let k = key(i);
                let hit = k < 1 << tab.bits && (0..cols.len()).all(|j| tab.cols[j][k as usize] == at(j, i));
                if !hit && !lenient {
                    return Err(format!("lookup {}: entry {i} not in table {}", lk.name, tab.name));
                }
                if k < 1 << tab.bits {
                    c[k as usize] += 1;
                }
            }
            Ok(c)
        };
        let parts: Vec<Vec<u32>> = (0..n.div_ceil(step)).into_par_iter().map(|p| part(p * step..((p + 1) * step).min(n))).collect::<Result<_, _>>()?;
        for p in parts {
            counts[lk.table].iter_mut().zip(&p).for_each(|(a, &b)| *a += b as u64);
        }
    }
    for (ti, tab) in spec.tables.iter().enumerate() {
        let d = &spec.tensors[tab.mult];
        for (j, &c) in counts[ti].iter().enumerate() {
            data.cv[W1][d.off + j] = F::new(c);
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ generic checks

/// Limb decompositions with a linear source: the virtual lowest limb is source - sum_{j>0}
/// 2^(RB j) limb_j. Its one claim comes from its range lookup.
pub fn check_limbs(ctx: &mut Ctx) -> Res<()> {
    let spec = ctx.spec;
    for lb in &spec.limbs {
        let LimbSrc::Lin(l) = &lb.src else { continue };
        let (z, mut acc) = ctx.take(&spec.tensors[lb.limbs[0]].name)?;
        for (j, &t) in lb.limbs.iter().enumerate().skip(1) {
            acc += ctx.claim(t, &z)?.mul_f(F::pow2((RB * j) as u32));
        }
        let s = ctx.claim_lin(l, &z)?;
        check(s == acc, &format!("limbs of {}", lb.name))?;
    }
    Ok(())
}

/// LogUp over every lookup at once: the lookups' total equals the tables' total.
pub fn check_lookups(ctx: &mut Ctx) -> Res<()> {
    ctx.ch.grind(crate::soundness::LOOKUP_GRIND)?;
    let gamma = ctx.ch.challenge();
    let total = logup_merged(ctx, gamma)?;
    ctx.mark("logup: witness side");
    table_side_tagged(ctx, gamma, total)
}

/// `logup_merged`'s prover on the GPU: the same messages. Returns (root p, root q, r, leaf value).
#[cfg(feature = "cuda")]
fn logup_dev(ctx: &mut Ctx, gamma: E, place: &[(usize, usize)], n: usize) -> Res<(E, E, Vec<E>, E)> {
    use crate::gpu::{self, Buf};
    let spec = ctx.spec;
    let data = ctx.data.unwrap();
    let used: usize = place.iter().map(|p| 1usize << p.1).sum();
    let q = Buf::new(1 << n);
    for (lk, &(o, b)) in spec.lookups.iter().zip(place) {
        let mut c = ctx.alpha - gamma * E::from_i64(lk.table as i64 + 1);
        let mut bp = E::ONE;
        let mut src = vec![];
        for l in &lk.cols {
            c -= bp.mul_f(l.c);
            src.extend(data.dev_terms(spec, l, -bp));
            bp *= ctx.beta;
        }
        gpu::lin(&q, o, 1 << b, c, &src);
    }
    gpu::lin(&q, used, (1 << n) - used, E::ONE, &[]);
    let mut ls: Vec<(Option<Buf<E>>, Buf<E>)> = vec![(None, q)];
    for _ in 0..n {
        let (p, q) = ls.last().unwrap();
        let (np, nq) = gpu::frac_up(p.as_ref(), q);
        ls.push((Some(np), nq));
    }
    gpu::sync();
    ctx.mark("logup: leaves and tree");
    let (rp, rq) = ls.pop().unwrap();
    let p0 = ctx.ch.msg(|| rp.unwrap().get(0, 1)[0])?;
    let q0 = ctx.ch.msg(|| rq.get(0, 1)[0])?;
    check(q0 != E::ZERO, "logup root denominator")?;
    let (mut r, mut a, mut b): (Vec<E>, E, E) = (vec![], p0, q0);
    for k in 0..n {
        let lam = ctx.ch.challenge();
        let leaf = k + 1 == n;
        let (mut p, mut q) = ls.pop().unwrap();
        let mut st = GkrState { claim: a + lam * b, pref: E::ONE, rho: vec![] };
        // rounds with at least 2^10 pairs on the GPU, the rest on the CPU
        while k - st.rho.len() > 10 {
            let j = st.rho.len();
            let h = gpu::gkr_round(p.as_ref(), &q, &r[j + 1..], lam);
            let x = st.round(&mut ctx.ch, r[j], h)?;
            q = gpu::gkr_fold(&q, x);
            // the leaf layer's numerators are 1, so folding leaves them 1
            p = p.map(|p| gpu::gkr_fold(&p, x));
        }
        let split = |v: &Vec<E>, o: usize| -> Vec<E> { v.iter().skip(o).step_by(2).copied().collect() };
        let hq = q.get(0, q.n);
        let mut t = match &p {
            Some(p) => { let hp = p.get(0, p.n); vec![split(&hp, 0), split(&hp, 1)] }
            None => vec![],
        };
        t.extend([split(&hq, 0), split(&hq, 1)]);
        drop((p, q));
        let (rho, _, finals) = gkr_layer_rest(&mut ctx.ch, &r, lam, st, t, leaf)?;
        let (pa, pb, qa, qb) = if leaf {
            let v = ctx.ch.msgs_n(2, || finals[1..3].to_vec())?;
            (E::ONE, E::ONE, v[0], v[1])
        } else {
            let v = ctx.ch.msgs_n(4, || finals[1..5].to_vec())?;
            (v[0], v[1], v[2], v[3])
        };
        let tau = ctx.ch.challenge();
        r = [vec![tau], rho].concat();
        a = pa + tau * (pb - pa);
        b = qa + tau * (qb - qa);
    }
    Ok((p0, q0, r, b))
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
    #[cfg(feature = "cuda")]
    if ctx.data.is_some_and(|d| d.on_gpu()) {
        let (p0, q0, r, b) = logup_dev(ctx, gamma, &place, n)?;
        return logup_leaves(ctx, gamma, &place, &r, b).map(|_| p0 * q0.inv() - E::from_i64(pad as i64));
    }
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
                if l.terms.is_empty() {
                    let k = bp.mul_f(l.c);
                    d.par_iter_mut().for_each(|a| *a -= k);
                    bp *= ctx.beta;
                    continue;
                }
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
    logup_leaves(ctx, gamma, &place, &r, b)?;
    Ok(p0 * q0.inv() - E::from_i64(pad as i64))
}

/// The leaf denominators at r: each block's (tag - f_i), padding 1.
fn logup_leaves(ctx: &mut Ctx, gamma: E, place: &[(usize, usize)], r: &[E], b: E) -> Res<()> {
    let spec = ctx.spec;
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
    check(qv == b, "logup gkr leaves")
}

/// A GKR layer sumcheck in progress.
struct GkrState {
    claim: E,
    pref: E,
    rho: Vec<E>,
}
impl GkrState {
    /// Send round j's polynomial c eq(r_j, X) h(X) from h(0) and h(2); returns the challenge.
    fn round(&mut self, ch: &mut Chan, rj: E, (h0, h2): (E, E)) -> Res<E> {
        // claim = pref ((1 - rj) h0 + rj h1)
        let h1 = (self.claim * self.pref.inv() - (E::ONE - rj) * h0) * rj.inv();
        let h3 = h0 - h1 * E::from_i64(3) + h2 * E::from_i64(3);
        let eqx = |x: i64| (E::ONE - rj) * E::from_i64(1 - x) + rj * E::from_i64(x);
        let ev = vec![self.pref * eqx(0) * h0, self.pref * eqx(1) * h1, self.pref * eqx(2) * h2, self.pref * eqx(3) * h3];
        let ev = ch.msgs_n(4, || ev)?;
        check(ev[0] + ev[1] == self.claim, &format!("sumcheck round {}", self.rho.len()))?;
        let x = ch.challenge();
        self.claim = crate::sumcheck::interp(&ev, x);
        self.rho.push(x);
        self.pref *= (E::ONE - rj) * (E::ONE - x) + rj * x;
        Ok(x)
    }
}

/// Prover's GKR layer sumcheck for sum_x eq(r, x) (P0 Q1 + P1 Q0 + lam Q0 Q1)(x) (leaf: P = 1),
/// low variable first. The eq factor is split off (Gruen): round j's polynomial is
/// c eq(r_j, X) h(X) with h quadratic, from h(0), h(2) and the claim. Messages are the same as
/// the generic sumcheck's, so the verifier runs `sumcheck_keep`.
fn gkr_layer_prove(ch: &mut Chan, r: &[E], lam: E, claim: E, t: Vec<Vec<E>>, leaf: bool) -> Res<(Vec<E>, E, Vec<E>)> {
    gkr_layer_rest(ch, r, lam, GkrState { claim, pref: E::ONE, rho: vec![] }, t, leaf)
}

/// The layer's remaining rounds, from tables already folded by `st.rho`.
fn gkr_layer_rest(ch: &mut Chan, r_all: &[E], lam: E, mut st: GkrState, mut t: Vec<Vec<E>>, leaf: bool) -> Res<(Vec<E>, E, Vec<E>)> {
    let r = &r_all[st.rho.len()..];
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
    let mut h = if k > 0 { Some(eval(&t, &es[0])) } else { None };
    for j in 0..k {
        let x = st.round(ch, r[j], h.take().unwrap())?;
        t = t.into_par_iter().map(|tb| crate::mle::fold(&tb, x)).collect();
        if j + 1 < k {
            h = Some(eval(&t, &es[j + 1]));
        }
    }
    let mut finals = vec![st.pref];
    finals.extend(t.iter().map(|v| v[0]));
    Ok((st.rho, st.claim, finals))
}

/// Table side with tags: the prover sends each table's sum; their total must equal the lookups'
/// total, and each is proved by a sumcheck over its multiplicities.
fn table_side_tagged(ctx: &mut Ctx, gamma: E, total: E) -> Res<()> {
    let spec = ctx.spec;
    let mut sums = vec![];
    for (ti, tab) in spec.tables.iter().enumerate() {
        let tag = ctx.alpha - gamma * E::from_i64(ti as i64 + 1);
        let mut inv: Vec<E> = (0..1usize << tab.bits)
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
            let m = match ctx.view_tab(&ctx.spec.v(&format!("mult.{}", tab.name)), tab.bits) {
                Tab::H(v) => v,
                #[cfg(feature = "cuda")]
                Tab::D(b) => b.get(0, b.n),
            };
            m.par_iter().zip(inv.par_iter()).map(|(a, b)| *a * *b).reduce(|| E::ZERO, |a, b| a + b)
        } else {
            E::ZERO
        };
        let s = ctx.ch.msg(|| sv)?;
        sums.push(s);
        let terms = [crate::sumcheck::term(E::ONE, &[0, 1])];
        let inv2 = inv.clone();
        let (rho, fin) = ctx.sc(tab.bits, 2, s, |c| vec![c.view_tab(&c.spec.v(&format!("mult.{}", tab.name)), tab.bits), Tab::H(inv2)], &terms)?;
        let m = ctx.claim(tab.mult, &rho)?;
        let iv = crate::mle::eval_e(&inv, &rho);
        check(fin == m * iv, &format!("logup table {}", tab.name))?;
    }
    let st = sums.iter().fold(E::ZERO, |a, b| a + *b);
    check(st == total, "logup: tables vs lookups")?;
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
        let d = ctx.data.unwrap();
        #[cfg(feature = "cuda")]
        if let Some(dev) = &d.cm[cm].as_ref().unwrap().dev {
            let w = crate::gpu::Buf::new(1 << n);
            crate::gpu::zero(&w);
            for (t, list) in &by_t {
                let d = &spec.tensors[*t];
                crate::gpu::claims(&w, d.off, d.bits, list);
            }
            crate::gpu::prof("open: claim table");
            let (rho, fin, pv, op) = pcs::prove_dev(&mut ctx.ch, n, total, w, dev)?;
            return Ok(op).and_then(|op| { opened_value(ctx, cm, &idx, &lp, &rho, fin, pv)?; Ok(op) });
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
        pcs::prove_or_verify(&mut ctx.ch, n, total, Some((w, &d.cv[cm][..], d.cm[cm].as_ref().unwrap())), root, None)?
    } else {
        pcs::prove_or_verify(&mut ctx.ch, n, total, None, root, opening)?
    };
    opened_value(ctx, cm, &idx, &lp, &rho, fin, pv)?;
    Ok(op)
}

/// The opening's last value is W~(rho) P~(rho).
fn opened_value(ctx: &Ctx, cm: usize, idx: &[usize], lp: &[E], rho: &[E], fin: E, pv: E) -> Res<()> {
    let mut wv = E::ZERO;
    for (k, &i) in idx.iter().enumerate() {
        let c = &ctx.claims[i];
        let d = &ctx.spec.tensors[c.t];
        wv += lp[k] * eq_eval(&c.pt, &rho[..d.bits]) * eq_index(&rho[d.bits..], d.off >> d.bits);
    }
    check(fin == wv * pv, &format!("batch opening of commitment {cm}"))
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
