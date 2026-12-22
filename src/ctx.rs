//! The constraint spec (committed tensors, lookups, limb decompositions) and the context that
//! prover and verifier share: the same code runs on both; the prover computes messages from its
//! data, the verifier reads them from the proof. Every claim about a committed tensor is stored
//! and discharged at the end by one batched opening per commitment.

use crate::field::{E, F, batch_inv};
use crate::mle::{eq_eval, eq_index, eq_table, eval_f, lt_const_eval, tri_eval};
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
    pub off: usize, // in the padded vector the layer equations read
    pub shape: Shape,
    pub pad: F, // the value of every entry that is not stored
    pub parts: Vec<Part>,
}

/// Which entries of a tensor are stored (committed and looked up). The rest hold the public
/// constant `TDecl::pad`, so prover and verifier account for them without a message.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    /// Index bits s .. s + t take only their first m values.
    Trim { s: usize, t: usize, m: usize },
    /// A causal attention tensor, [h][i][j] with j <= i. Heads 2p and 2p + 1 share one T x T
    /// square: 2p below and on the diagonal, 2p + 1 above it, mirrored ((i, j) -> (~i, ~j)). The
    /// diagonal of 2p + 1 is a part of its own. The top t bits of p take their first m values.
    Fold { tb: usize, t: usize, m: usize },
}
pub const FULL: Shape = Shape::Trim { s: 0, t: 0, m: 1 };

/// A stored piece of a tensor, over `bits` index bits whose top t take their first m values. A
/// trimmed tensor has one part (the trimmed bits moved to the top); a folded one has two, the
/// squares [p][i][j] and the diagonals [p][i].
#[derive(Clone, Debug)]
pub struct Part {
    pub bits: usize,
    pub t: usize,
    pub m: usize,
    pub blocks: Vec<Block>,
}
impl Part {
    /// Bits below the trimmed ones.
    pub fn low(&self) -> usize {
        self.bits - self.t
    }
}
/// An aligned block of the packed vector: the part's entries whose top t bits are c0 .. c0 + 2^e,
/// with bits = low + e.
#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub off: usize,
    pub bits: usize,
    pub c0: usize,
}

/// The trim (t, m) of an index of nb bits with `real` used values: t <= 3, fewest stored entries.
pub fn trim(nb: usize, real: usize) -> (usize, usize) {
    (0..=nb.min(3)).map(|t| (t, real.div_ceil(1 << (nb - t)))).min_by_key(|&(t, m)| (m << (3 - t), t)).unwrap()
}

impl TDecl {
    /// Padded index of entry y of part k.
    pub fn dense(&self, k: usize, y: usize) -> usize {
        match self.shape {
            Shape::Trim { s, t, .. } => {
                let n = self.bits - t;
                let low = y & ((1 << n) - 1);
                (low & ((1 << s) - 1)) | (y >> n) << s | (low >> s) << (s + t)
            }
            Shape::Fold { tb, .. } => {
                let m = (1usize << tb) - 1;
                if k == 1 {
                    let (i, p) = (y & m, y >> tb);
                    return i | i << tb | 1 << (2 * tb) | p << (2 * tb + 1);
                }
                let (j, i, p) = (y & m, (y >> tb) & m, y >> (2 * tb));
                if j <= i { j | i << tb | p << (2 * tb + 1) } else { (!j & m) | (!i & m) << tb | 1 << (2 * tb) | p << (2 * tb + 1) }
            }
        }
    }
    /// Point of a part (trimmed bits on top) as a point of the padded tensor.
    fn dense_point(&self, pt: &[E]) -> Vec<E> {
        let Shape::Trim { s, t, .. } = self.shape else { panic!("{} is folded", self.name) };
        let n = self.bits - t;
        [&pt[..s], &pt[n..], &pt[s..n]].concat()
    }
}

/// eq(z, x) at x = the padded index of part k's entry y, extended multilinearly in y: a claim at z
/// on a folded tensor is a sum over its stored entries with these weights.
fn fold_eval(tb: usize, k: usize, z: &[E], y: &[E]) -> E {
    let (zj, zi, zh, zp) = (&z[..tb], &z[tb..2 * tb], z[2 * tb], &z[2 * tb + 1..]);
    if k == 1 {
        let d = (0..tb).fold(E::ONE, |a, b| a * (zj[b] * zi[b] * y[b] + (E::ONE - zj[b]) * (E::ONE - zi[b]) * (E::ONE - y[b])));
        return eq_eval(zp, &y[tb..]) * zh * d;
    }
    let not = |v: &[E]| -> Vec<E> { v.iter().map(|x| E::ONE - *x).collect() };
    let (yj, yi) = (&y[..tb], &y[tb..2 * tb]);
    let below = tri_eval(zj, yj, zi, yi, true);
    let above = tri_eval(&not(zi), yi, &not(zj), yj, false);
    eq_eval(zp, &y[2 * tb..]) * ((E::ONE - zh) * below + zh * above)
}

/// `fold_eval` on the hypercube: tables of eq over j, i and h.
struct FoldEq {
    tb: usize,
    j: Vec<E>,
    i: Vec<E>,
    h: Vec<E>,
}
impl FoldEq {
    fn new(tb: usize, z: &[E], scale: E) -> Self {
        FoldEq { tb, j: eq_table(&z[..tb]), i: eq_table(&z[tb..2 * tb]), h: eq_table(&z[2 * tb..]).into_iter().map(|x| x * scale).collect() }
    }
    fn at(&self, x: usize) -> E {
        let m = (1 << self.tb) - 1;
        self.j[x & m] * self.i[(x >> self.tb) & m] * self.h[x >> (2 * self.tb)]
    }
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
        self.ts(name, bits, commit, FULL, 0)
    }
    pub fn ts(&mut self, name: &str, bits: usize, commit: usize, shape: Shape, pad: i64) -> usize {
        assert!(!self.idx.contains_key(name), "duplicate tensor {name}");
        self.tensors.push(TDecl { name: name.into(), bits, commit, off: 0, shape, pad: F::from_i64(pad), parts: vec![] });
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
    /// The shape of a lookup column's tensors (they must agree) and the column's padding value.
    pub fn lin_shape(&self, l: &Lin) -> (Shape, F) {
        let sh = l.terms.first().map_or(FULL, |t| self.tensors[t.1.t].shape);
        assert!(l.terms.iter().all(|(_, v)| self.tensors[v.t].shape == sh && v.map.iter().enumerate().all(|(b, &s)| b == s)), "lookup over mixed shapes");
        (sh, l.terms.iter().fold(l.c, |a, (k, v)| a + *k * self.tensors[v.t].pad))
    }
    /// The parts a lookup runs over: those of its tensors.
    pub fn lookup_parts(&self, lk: &Lookup) -> &[Part] {
        &self.tensors[lk.cols.iter().find_map(|l| l.terms.first()).expect("a lookup reads a tensor").1.t].parts
    }
    /// value in [0, 2^bits) over a space of `space` bits.
    pub fn range(&mut self, name: &str, lin: Lin, bits: usize, space: usize) {
        if bits <= RB {
            self.lookup(&format!("range.{name}"), RANGE, vec![Lin::default().cst(bits as i64), lin], space);
        } else {
            let (shape, pad) = self.lin_shape(&lin);
            self.limbs(name, LimbSrc::Lin(lin), bits, space, shape, pad);
        }
    }
    /// Split into RB-bit limbs. With a linear source the lowest limb is virtual: it is the source
    /// minus the other limbs, so only the upper limbs are committed.
    pub fn limbs(&mut self, name: &str, src: LimbSrc, bits: usize, space: usize, shape: Shape, pad: F) -> Vec<usize> {
        let m = bits.div_ceil(RB);
        // `check_limbs` takes one claim on the source, and a folded tensor has one per part
        let folded = matches!((&src, shape), (LimbSrc::Lin(_), Shape::Fold { .. }));
        assert!(!folded || m == 1, "{name}: a {bits}-bit range on a folded tensor; at most {RB} bits are supported (a softmax shift ks above {RB} needs a recalibration)");
        let pad = if shape == FULL { 0 } else { pad.to_i64() };
        assert!(pad >= 0 && pad < 1 << bits, "padding of {name}");
        let mut ids = vec![];
        for j in 0..m {
            let n = format!("{name}.lb{j}");
            let virt = j == 0 && matches!(src, LimbSrc::Lin(_));
            let p = if j + 1 < m { (pad >> (RB * j)) & ((1 << RB) - 1) } else { pad >> (RB * j) };
            ids.push(self.ts(&n, space, if virt { VT } else { W1 }, shape, p));
            let b = if j + 1 < m { RB } else { bits - RB * (m - 1) };
            let v = self.v(&n);
            self.range(&n, Lin::of(v), b, space);
        }
        self.limbs.push(Limbs { name: name.into(), src, space, limbs: ids.clone() });
        ids
    }
    /// Lay out the padded vectors, then the packed ones (the two commitments, and the virtual
    /// tensors as the lookups read them): blocks in order of size, so each is aligned.
    pub fn finish(&mut self) {
        for cm in 0..3 {
            let mut ids: Vec<usize> = (0..self.tensors.len()).filter(|&i| self.tensors[i].commit == cm).collect();
            ids.sort_by_key(|&i| std::cmp::Reverse(self.tensors[i].bits));
            let mut off = 0usize;
            for i in ids {
                self.tensors[i].off = off;
                off += 1 << self.tensors[i].bits;
            }
        }
        for d in &mut self.tensors {
            let sizes = match d.shape {
                Shape::Trim { s, t, m } => { assert!(s + t <= d.bits); vec![(d.bits, t, m)] }
                Shape::Fold { tb, t, m } => { assert!(d.pad == F::ZERO && t < d.bits - 2 * tb); vec![(d.bits - 1, t, m), (d.bits - 1 - tb, t, m)] }
            };
            d.parts = sizes.into_iter().map(|(bits, t, m)| {
                assert!(m >= 1 && m <= 1 << t);
                let mut c0 = 0;
                let blocks = (0..=t).rev().filter(|e| (m >> e) & 1 == 1).map(|e| { let b = Block { off: 0, bits: bits - t + e, c0 }; c0 += 1 << e; b }).collect();
                Part { bits, t, m, blocks }
            }).collect();
        }
        for cm in 0..3 {
            let mut v: Vec<&mut Block> = self.tensors.iter_mut().filter(|d| d.commit == cm).flat_map(|d| d.parts.iter_mut().flat_map(|p| p.blocks.iter_mut())).collect();
            v.sort_by_key(|b| std::cmp::Reverse(b.bits));
            let mut off = 0usize;
            for b in v {
                b.off = off;
                off += 1 << b.bits;
            }
            self.nbits[cm] = off.next_power_of_two().trailing_zeros() as usize;
        }
        // nothing is packed in the weights: their root does not depend on any of this
        assert!(self.tensors.iter().filter(|d| d.commit == WT).all(|d| d.shape == FULL && d.parts[0].blocks[0].off == d.off));
    }
    /// Length of the padded vector.
    pub fn size(&self, cm: usize) -> usize {
        if cm == WT { 1 << self.nbits[cm] } else { self.tensors.iter().filter(|d| d.commit == cm).map(|d| 1usize << d.bits).sum() }
    }
    /// Length of the packed vector.
    pub fn packed_size(&self, cm: usize) -> usize {
        if cm == VT { self.used(cm) } else { 1 << self.nbits[cm] }
    }
    /// Entries stored (before the packed vector is padded to a power of two).
    pub fn used(&self, cm: usize) -> usize {
        self.tensors.iter().filter(|d| d.commit == cm).flat_map(|d| &d.parts).flat_map(|p| &p.blocks).map(|b| 1usize << b.bits).sum()
    }
}

impl Default for Spec {
    fn default() -> Self {
        Self::new()
    }
}

/// The prover's committed vectors.
pub struct Data {
    /// the padded vectors, which the layer equations read
    pub cv: [Vec<F>; 3],
    /// the packed witness and virtual tensors, which are committed and looked up (the weights'
    /// packed vector is the padded one)
    pub pk: [Vec<F>; 3],
    pub cm: [Option<pcs::Committed>; 3],
    /// on the GPU: the padded virtual tensors and witness, and the packed virtual tensors (the
    /// packed witness is in its `Committed`)
    #[cfg(feature = "cuda")]
    pub vt: Option<crate::gpu::Buf<F>>,
    #[cfg(feature = "cuda")]
    pub w1: Option<crate::gpu::Buf<F>>,
    #[cfg(feature = "cuda")]
    pub vtp: Option<crate::gpu::Buf<F>>,
}

#[cfg(feature = "cuda")]
impl Data {
    /// Every tensor is on the GPU.
    pub fn on_gpu(&self) -> bool {
        self.vt.is_some()
    }
    pub fn dev(&self, d: &TDecl) -> *const F {
        let b = match d.commit {
            WT => &self.cm[WT].as_ref().unwrap().dev.as_ref().unwrap().data,
            W1 => self.w1.as_ref().unwrap(),
            _ => self.vt.as_ref().unwrap(),
        };
        assert!(d.off + (1 << d.bits) <= b.n);
        b.at(d.off)
    }
    /// n values of a packed vector.
    pub fn dev_packed(&self, cm: usize, off: usize, n: usize) -> *const F {
        let b = if cm == VT { self.vtp.as_ref().unwrap() } else { &self.cm[cm].as_ref().unwrap().dev.as_ref().unwrap().data };
        assert!(off + n <= b.n);
        b.at(off)
    }
    /// The terms of k (l - constant) over one block of a lookup.
    fn dev_block(&self, spec: &Spec, l: &Lin, p: &Place, k: E) -> Vec<crate::gpu::Src> {
        let id: Vec<usize> = (0..p.bits).collect();
        l.terms.iter().map(|(c, v)| {
            let d = &spec.tensors[v.t];
            device_src(&id, self.dev_packed(d.commit, d.parts[p.part].blocks[p.block].off, 1 << p.bits), k.mul_f(*c))
        }).collect()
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

impl Data {
    pub fn packed(&self, cm: usize) -> &[F] {
        if cm == WT { &self.cv[WT] } else { &self.pk[cm] }
    }
}

/// A tensor's value at a point, or (for a folded tensor) the value of one of its parts.
pub struct Claim {
    pub t: usize,
    pub part: Option<usize>,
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
        if let Some(c) = self.claims.iter().rev().find(|c| c.t == t && c.part.is_none() && c.pt == pt) {
            return Ok(c.v);
        }
        let v = if self.prover() { Some(self.eval(t, pt)) } else { None };
        let v = self.ch.msg(|| v.unwrap())?;
        self.claims.push(Claim { t, part: None, pt: pt.to_vec(), v });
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
    /// `take` for a folded tensor: the claims on its squares and on its diagonals.
    pub fn take_fold(&mut self, name: &str) -> Res<[(Vec<E>, E); 2]> {
        let t = self.spec.id(name);
        assert_eq!(self.spec.tensors[t].commit, VT, "{name} is committed");
        let mut one = |k: usize| -> Res<(Vec<E>, E)> {
            let i = self.claims.iter().position(|c| c.t == t && c.part == Some(k)).ok_or(format!("no claim on part {k} of virtual tensor {name}"))?;
            let c = self.claims.remove(i);
            Ok((c.pt, c.v))
        };
        Ok([one(0)?, one(1)?])
    }
    /// The weights of `claim 0 + c claim 1` on a folded tensor's parts, as a table over its padded
    /// index: zero where nothing is stored.
    pub fn fold_tab(&self, n: usize, tb: usize, sq: &[E], di: &[E], c: E) -> Tab {
        #[cfg(feature = "cuda")]
        if self.on_gpu() {
            return Tab::D(crate::gpu::fold_tab(n, tb, sq, di, c));
        }
        let (t, m) = (1usize << tb, (1usize << tb) - 1);
        let (ej, ei, ep) = (eq_table(&sq[..tb]), eq_table(&sq[tb..2 * tb]), eq_table(&sq[2 * tb..]));
        let (di, dp) = (eq_table(&di[..tb]), eq_table(&di[tb..]));
        Tab::H((0..1usize << n).into_par_iter().map(|x| {
            let (j, i, h) = (x % t, (x >> tb) % t, x >> (2 * tb));
            match (h & 1, j.cmp(&i)) {
                (0, std::cmp::Ordering::Greater) | (1, std::cmp::Ordering::Greater) => E::ZERO,
                (0, _) => ej[j] * ei[i] * ep[h >> 1],
                (_, std::cmp::Ordering::Less) => ej[!j & m] * ei[!i & m] * ep[h >> 1],
                _ => di[i] * dp[h >> 1] * c,
            }
        }).collect())
    }
    /// `fold_tab`'s value at a point.
    pub fn fold_tab_eval(tb: usize, sq: &[E], di: &[E], c: E, x: &[E]) -> E {
        fold_eval(tb, 0, x, sq) + c * fold_eval(tb, 1, x, di)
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
    /// `sc`, also returning each table's value at the point (prover only).
    pub fn sc_keep(&mut self, n: usize, deg: usize, claim: E, tables: impl FnOnce(&Self) -> Vec<Tab>, terms: &[Term]) -> Res<(Vec<E>, E, Vec<E>)> {
        let tabs = if self.prover() { Some(tables(self)) } else { None };
        sumcheck_tabs(&mut self.ch, n, deg, claim, tabs, terms)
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

/// Copy tensor i's stored entries from the padded vector to the packed one. Honest witnesses hold
/// the padding value everywhere else.
pub fn pack_tensor(spec: &Spec, data: &mut Data, i: usize) -> Result<(), String> {
    let d = &spec.tensors[i];
    let src = &data.cv[d.commit][d.off..d.off + (1 << d.bits)];
    if let Shape::Trim { s, t, m } = d.shape {
        let bad = src.par_iter().enumerate().any(|(x, v)| (x >> s) & ((1 << t) - 1) >= m && *v != d.pad);
        if bad && !crate::sumcheck::lenient() {
            return Err(format!("{}: an unused entry does not hold the padding value", d.name));
        }
    }
    for (k, p) in d.parts.iter().enumerate() {
        for b in &p.blocks {
            data.pk[d.commit][b.off..b.off + (1 << b.bits)].par_iter_mut().enumerate().for_each(|(y, o)| *o = src[d.dense(k, y + (b.c0 << p.low()))]);
        }
    }
    Ok(())
}

pub fn pack(spec: &Spec, data: &mut Data) -> Result<(), String> {
    data.pk = [vec![], crate::field::par_filled(spec.packed_size(W1), F::ZERO), crate::field::par_filled(spec.packed_size(VT), F::ZERO)];
    (0..spec.tensors.len()).filter(|&i| spec.tensors[i].commit != WT).try_for_each(|i| pack_tensor(spec, data, i))
}

/// A lookup column over one block of the lookup's entries.
fn lin_block(spec: &Spec, data: &Data, l: &Lin, p: &Place) -> Vec<F> {
    let mut out = vec![l.c; 1 << p.bits];
    for (k, v) in &l.terms {
        let d = &spec.tensors[v.t];
        let off = d.parts[p.part].blocks[p.block].off;
        out.par_iter_mut().zip(data.packed(d.commit)[off..off + (1 << p.bits)].par_iter()).for_each(|(o, x)| *o += *k * *x);
    }
    out
}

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
    let mut data = Data { cv: [wt, cv1, cvv], pk: [vec![], vec![], vec![]], cm: [None, None, None],
        #[cfg(feature = "cuda")]
        vt: None,
        #[cfg(feature = "cuda")]
        w1: None,
        #[cfg(feature = "cuda")]
        vtp: None,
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
    for pl in &merged_layout(spec).0 {
        let lk = &spec.lookups[pl.lookup];
        let tab = &spec.tables[lk.table];
        let cols: Vec<Vec<F>> = lk.cols.iter().map(|l| if l.terms.is_empty() { vec![] } else { lin_block(spec, data, l, pl) }).collect();
        let at = |c: usize, i: usize| if cols[c].is_empty() { lk.cols[c].c } else { cols[c][i] };
        // the row that must hold entry i
        let key = |i: usize| -> u64 {
            if lk.table != RANGE {
                return at(0, i).0;
            }
            let (b, v) = (lk.cols[0].c.0, at(1, i).0);
            if v < 1 << b { (1 << b) + v } else { u64::MAX }
        };
        let n = 1usize << pl.bits;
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
    spec.tables.iter().try_for_each(|t| pack_tensor(spec, data, t.mult))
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
fn logup_dev(ctx: &mut Ctx, gamma: E, place: &[Place], n: usize) -> Res<(E, E, Vec<E>, E)> {
    use crate::gpu::{self, Buf};
    let spec = ctx.spec;
    let data = ctx.data.unwrap();
    let used: usize = place.iter().map(|p| 1usize << p.bits).sum();
    let q = Buf::new(1 << n);
    for pl in place {
        let lk = &spec.lookups[pl.lookup];
        let mut c = ctx.alpha - gamma * E::from_i64(lk.table as i64 + 1);
        let mut bp = E::ONE;
        let mut src = vec![];
        for l in &lk.cols {
            c -= bp.mul_f(l.c);
            src.extend(data.dev_block(spec, l, pl, -bp));
            bp *= ctx.beta;
        }
        gpu::lin(&q, pl.off, 1 << pl.bits, c, &src);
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
pub fn merged_layout(spec: &Spec) -> (Vec<Place>, usize) {
    let mut place = vec![];
    for (i, lk) in spec.lookups.iter().enumerate() {
        for (k, p) in spec.lookup_parts(lk).iter().enumerate() {
            place.extend(p.blocks.iter().enumerate().map(|(b, bl)| Place { lookup: i, part: k, block: b, off: 0, bits: bl.bits }));
        }
    }
    place.sort_by_key(|p| std::cmp::Reverse(p.bits));
    let mut off = 0usize;
    for p in &mut place {
        p.off = off;
        off += 1 << p.bits;
    }
    let nt = (off.max(2) - 1).ilog2() as usize + 1;
    (place, nt)
}

/// Where one block of a lookup's entries sits among the leaves.
pub struct Place {
    pub lookup: usize,
    pub part: usize,
    pub block: usize,
    pub off: usize,
    pub bits: usize,
}

fn logup_merged(ctx: &mut Ctx, gamma: E) -> Res<E> {
    let spec = ctx.spec;
    let (place, n) = merged_layout(spec);
    let used: usize = place.iter().map(|p| 1usize << p.bits).sum();
    let pad = (1usize << n) - used;
    #[cfg(feature = "cuda")]
    if ctx.data.is_some_and(|d| d.on_gpu()) {
        let (p0, q0, r, b) = logup_dev(ctx, gamma, &place, n)?;
        return logup_leaves(ctx, gamma, &place, &r, b).map(|_| p0 * q0.inv() - E::from_i64(pad as i64));
    }
    // prover: leaves q, then layers up; the leaf layer's numerators are all 1 and not stored
    let layers: Vec<(Vec<E>, Vec<E>)> = if ctx.prover() {
        let mut q = crate::field::par_filled(1 << n, E::ONE);
        for pl in &place {
            let lk = &spec.lookups[pl.lookup];
            let tag = ctx.alpha - gamma * E::from_i64(lk.table as i64 + 1);
            let d = &mut q[pl.off..pl.off + (1 << pl.bits)];
            d.par_iter_mut().for_each(|d| *d = tag);
            let mut bp = E::ONE;
            for l in &lk.cols {
                if l.terms.is_empty() {
                    let k = bp.mul_f(l.c);
                    d.par_iter_mut().for_each(|a| *a -= k);
                    bp *= ctx.beta;
                    continue;
                }
                let col = lin_block(spec, ctx.data.unwrap(), l, pl);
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

/// Prover: a part's values at the point `low` for each value c < m of its trimmed bits.
fn corners(ctx: &Ctx, want: &[(usize, usize)], r: &[E]) -> Vec<Vec<E>> {
    let (spec, data) = (ctx.spec, ctx.data.unwrap());
    // (length, position) of every slice
    let slices: Vec<Vec<(usize, usize)>> = want.iter().map(|&(t, k)| {
        let p = &spec.tensors[t].parts[k];
        p.blocks.iter().flat_map(|b| (0..1usize << (b.bits - p.low())).map(|c| (p.low(), b.off + (c << p.low())))).collect()
    }).collect();
    #[cfg(feature = "cuda")]
    if ctx.on_gpu() {
        let mut by_len: std::collections::BTreeMap<usize, Vec<(usize, usize, *const F)>> = Default::default();
        for (i, (v, &(t, _))) in slices.iter().zip(want).enumerate() {
            for (c, &(n, off)) in v.iter().enumerate() {
                by_len.entry(n).or_default().push((i, c, data.dev_packed(spec.tensors[t].commit, off, 1 << n)));
            }
        }
        let mut out: Vec<Vec<E>> = slices.iter().map(|v| vec![E::ZERO; v.len()]).collect();
        for (n, l) in by_len {
            let ptrs: Vec<*const F> = l.iter().map(|x| x.2).collect();
            for ((i, c, _), v) in l.iter().zip(crate::gpu::evals(&ptrs, &r[..n])) {
                out[*i][*c] = v;
            }
        }
        return out;
    }
    slices.par_iter().zip(want).map(|(v, &(t, _))| v.iter().map(|&(n, off)| eval_f(&data.packed(spec.tensors[t].commit)[off..off + (1 << n)], &r[..n])).collect()).collect()
}

/// The leaf denominators at r: each block's (tag - f_i), padding 1.
///
/// All blocks of a part sit at the same low point, so the prover sends the part's value there for
/// each value of the trimmed bits. Those give every block's leaf value, and one random point for
/// the trimmed bits leaves a single claim per part.
fn logup_leaves(ctx: &mut Ctx, gamma: E, place: &[Place], r: &[E], b: E) -> Res<()> {
    let spec = ctx.spec;
    let mut want: Vec<(usize, usize)> = vec![];
    let mut at: HashMap<(usize, usize), usize> = HashMap::new();
    for lk in &spec.lookups {
        for v in lk.cols.iter().flat_map(|l| &l.terms) {
            for k in 0..spec.tensors[v.1.t].parts.len() {
                at.entry((v.1.t, k)).or_insert_with(|| { want.push((v.1.t, k)); want.len() - 1 });
            }
        }
    }
    let part = |i: usize| -> &Part { &spec.tensors[want[i].0].parts[want[i].1] };
    let total: usize = (0..want.len()).map(|i| part(i).m).sum();
    let sent = if ctx.prover() { corners(ctx, &want, r).concat() } else { vec![] };
    let sent = ctx.ch.msgs_n(total, || sent)?;
    let mut vals: Vec<&[E]> = vec![];
    let mut o = 0;
    for i in 0..want.len() {
        vals.push(&sent[o..o + part(i).m]);
        o += part(i).m;
    }
    let mut qv = E::ZERO;
    let mut occ = E::ZERO;
    for pl in place {
        let lk = &spec.lookups[pl.lookup];
        let sel = eq_index(&r[pl.bits..], pl.off >> pl.bits);
        let mut f = E::ZERO;
        let mut bp = E::ONE;
        for l in &lk.cols {
            let mut c = E::from_f(l.c);
            for (k, v) in &l.terms {
                let i = at[&(v.t, pl.part)];
                let (p, low) = (part(i), part(i).low());
                let c0 = p.blocks[pl.block].c0;
                c += vals[i][c0..c0 + (1 << (pl.bits - low))].iter().enumerate().fold(E::ZERO, |a, (c, x)| a + eq_index(&r[low..pl.bits], c) * *x).mul_f(*k);
            }
            f += c * bp;
            bp *= ctx.beta;
        }
        qv += sel * (ctx.alpha - gamma * E::from_i64(lk.table as i64 + 1) - f);
        occ += sel;
    }
    qv += E::ONE - occ;
    check(qv == b, "logup gkr leaves")?;
    let top = ctx.rand(3);
    for (i, &(t, k)) in want.iter().enumerate() {
        let (p, d) = (part(i), &spec.tensors[t]);
        let v = (0..1usize << p.t).fold(E::ZERO, |a, c| a + eq_index(&top[..p.t], c) * if c < p.m { vals[i][c] } else { E::from_f(d.pad) });
        let pt = [&r[..p.low()], &top[..p.t]].concat();
        ctx.claims.push(match d.shape {
            Shape::Trim { .. } => Claim { t, part: None, pt: d.dense_point(&pt), v },
            Shape::Fold { .. } => Claim { t, part: Some(k), pt, v },
        });
    }
    Ok(())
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

/// What the entries that are not stored add to a claim's value.
fn pad_value(d: &TDecl, c: &Claim) -> E {
    match d.shape {
        Shape::Trim { s, t, m } if m < 1 << t => (E::ONE - lt_const_eval(&c.pt[s..s + t], m)).mul_f(d.pad),
        _ => E::ZERO, // a folded tensor's padding is 0
    }
}

/// A claim's weights on one block of the packed vector: scale eq(point, .), or `fold_eval`.
enum Weights {
    Box(E, Vec<E>),
    Fold(usize),
}

fn claim_weights<'s>(d: &'s TDecl, c: &Claim) -> Vec<(&'s Block, Weights)> {
    let boxes = |p: &'s Part, pt: Vec<E>| -> Vec<(&'s Block, Weights)> {
        p.blocks.iter().map(|b| (b, Weights::Box(eq_index(&pt[b.bits..], b.c0 >> (b.bits - p.low())), pt[..b.bits].to_vec()))).collect()
    };
    match (d.shape, c.part) {
        (Shape::Trim { s, t, .. }, _) => boxes(&d.parts[0], [&c.pt[..s], &c.pt[s + t..], &c.pt[s..s + t]].concat()),
        (Shape::Fold { .. }, Some(k)) => boxes(&d.parts[k], c.pt.clone()),
        (Shape::Fold { .. }, None) => d.parts.iter().enumerate().flat_map(|(k, p)| p.blocks.iter().map(move |b| (b, Weights::Fold(k)))).collect(),
    }
}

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
        total += acc * (ctx.claims[i].v - pad_value(&spec.tensors[ctx.claims[i].t], &ctx.claims[i]));
        acc *= lam;
    }
    // one sumcheck on W . P, fused with the commitment's opening (pcs.rs)
    let (rho, fin, pv, op) = if ctx.prover() {
        // W = sum_k l_k (claim k's weights); on a block, eq splits into a low half and a high
        // half, so each block of W is one pass over its claims
        let mut by_b: std::collections::BTreeMap<usize, (usize, Vec<(E, Vec<E>)>)> = Default::default();
        // (tensor, part, block, claims (scale, padded point)) of the folded tensors
        let mut folds: std::collections::BTreeMap<(usize, usize), Vec<(E, &[E])>> = Default::default();
        for (k, &i) in idx.iter().enumerate() {
            let c = &ctx.claims[i];
            for (b, w) in claim_weights(&spec.tensors[c.t], c) {
                match w {
                    Weights::Box(e, pt) => by_b.entry(b.off).or_insert((b.bits, vec![])).1.push((lp[k] * e, pt)),
                    Weights::Fold(part) => {
                        let l = folds.entry((c.t, part)).or_default();
                        if l.last() != Some(&(lp[k], &c.pt[..])) {
                            l.push((lp[k], &c.pt[..]));
                        }
                    }
                }
            }
        }
        let d = ctx.data.unwrap();
        #[cfg(feature = "cuda")]
        if let Some(dev) = &d.cm[cm].as_ref().unwrap().dev {
            let w = crate::gpu::Buf::new(1 << n);
            crate::gpu::zero(&w);
            for (off, (bits, list)) in &by_b {
                let l: Vec<(E, &[E])> = list.iter().map(|(e, p)| (*e, &p[..])).collect();
                crate::gpu::claims(&w, *off, *bits, &l);
            }
            for (&(t, k), list) in &folds {
                let d = &spec.tensors[t];
                let Shape::Fold { tb, .. } = d.shape else { unreachable!() };
                for b in &d.parts[k].blocks {
                    crate::gpu::fold_claims(&w, b.off, b.bits, b.c0 << d.parts[k].low(), tb, k, list);
                }
            }
            crate::gpu::prof("open: claim table");
            let (rho, fin, pv, op) = pcs::prove_dev(&mut ctx.ch, n, total, w, dev)?;
            return Ok(op).and_then(|op| { opened_value(ctx, cm, &idx, &lp, &rho, fin, pv)?; Ok(op) });
        }
        let mut w = crate::field::par_filled(1 << n, E::ZERO);
        for (&off, (b, list)) in &by_b {
            let b = *b;
            let lo = b / 2;
            let los: Vec<Vec<E>> = list.iter().map(|(_, pt)| eq_table(&pt[..lo])).collect();
            let his: Vec<Vec<E>> = list.iter().map(|(l, pt)| eq_table(&pt[lo..]).into_iter().map(|x| x * *l).collect()).collect();
            w[off..off + (1 << b)].par_chunks_mut(1 << lo).enumerate().for_each(|(xh, blk)| {
                for (el, eh) in los.iter().zip(&his) {
                    let c = eh[xh];
                    for (x, e) in blk.iter_mut().zip(el) {
                        *x += c * *e;
                    }
                }
            });
        }
        for (&(t, k), list) in &folds {
            let d = &spec.tensors[t];
            let Shape::Fold { tb, .. } = d.shape else { unreachable!() };
            let eqs: Vec<FoldEq> = list.iter().map(|(l, z)| FoldEq::new(tb, z, *l)).collect();
            for b in &d.parts[k].blocks {
                let c0 = b.c0 << d.parts[k].low();
                w[b.off..b.off + (1 << b.bits)].par_iter_mut().enumerate().for_each(|(y, o)| {
                    let x = d.dense(k, y + c0);
                    *o += eqs.iter().fold(E::ZERO, |a, e| a + e.at(x));
                });
            }
        }
        ctx.mark(&format!("opening: claim table {cm}"));
        pcs::prove_or_verify(&mut ctx.ch, n, total, Some((w, d.packed(cm), d.cm[cm].as_ref().unwrap())), root, None)?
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
        for (b, w) in claim_weights(d, c) {
            let at = &rho[..b.bits];
            let v = match w {
                Weights::Box(e, pt) => e * eq_eval(&pt, at),
                Weights::Fold(part) => {
                    let (Shape::Fold { tb, .. }, p) = (d.shape, &d.parts[part]) else { unreachable!() };
                    // the block fixes the top bits of the part's index
                    let e = b.bits - p.low();
                    let fixed = (e..p.t).map(|j| if (b.c0 >> j) & 1 == 1 { E::ONE } else { E::ZERO });
                    fold_eval(tb, part, &c.pt, &at.iter().copied().chain(fixed).collect::<Vec<_>>())
                }
            };
            wv += lp[k] * v * eq_index(&rho[b.bits..], b.off >> b.bits);
        }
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
