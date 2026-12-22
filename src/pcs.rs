//! Basefold-style multilinear commitment over an interleaved Reed-Solomon code (v5).
//!
//! A vector P of N = 2^n base-field values is a matrix of R = 2^r rows (the high r index bits)
//! and C = 2^c columns. Each row's C values are the coefficients of a polynomial of degree < C,
//! evaluated on the subgroup of size L = C * 2^rate (natural order); the commitment is a Merkle
//! tree whose leaf t holds all R rows at the positions t + s L / 2^a0 (s < 2^a0).
//!
//! Opening is fused with the sumcheck that reduces a batch of claims to sum_b W(b) P(b):
//! - the first r rounds fold the row variables; P becomes u = sum_k eq(rho_row, k) row_k, whose
//!   codeword is the same combination of the committed rows (the verifier forms it at a query);
//! - the c column rounds fold u's coefficients low variable first, and the prover folds the
//!   codeword with the same challenge (FRI): f'(x^2) = (1-r)(f(x)+f(-x))/2 + r(f(x)-f(-x))/(2x).
//!   After each group of folds but the last, the prover commits the folded codeword (leaves are
//!   cosets of the next group's size);
//! - the last m <= BFP_FINAL coefficients are sent in the clear and the sumcheck finishes on them;
//! - Q queries walk every layer and check each fold, ending at the clear coefficients.
//! Parameters (env, read once): BFP_ROWS (log2 R, default 2), BFP_RATE (log2 1/rate, default 2),
//! BFP_A0 (first fold group, default 3), BFP_A (later groups, default 4), BFP_FINAL (default 9),
//! BFP_POW (proof-of-work bits before the queries, default 20; each bit replaces one bit of queries),
//! BFP_GRIND (proof-of-work bits before every row and column round challenge, default 12).

use crate::field::{E, F};
use crate::mle::eq_table;
use crate::ntt::Ntt;
use crate::sumcheck::{Chan, Res, check};
use rayon::prelude::*;
use std::sync::OnceLock;

pub type H = [u8; 32];

/// Query bits per commitment: 101, so the two commitments' query terms together stay at 100 or more.
pub const TARGET_BITS: f64 = 101.0;

#[derive(Debug, Clone)]
pub struct Cfg {
    pub rows: usize,
    pub rate: usize,
    pub a0: usize,
    pub a: usize,
    pub fin: usize,
    pub q: usize,
    /// proof-of-work bits ground before the queries are drawn
    pub pow: u32,
    /// proof-of-work bits ground before each row and column round challenge (the fold terms)
    pub grind: u32,
}

/// Bits per query under the unique-decoding bound: -log2(1 - (1 - rho) / 2).
pub fn bits_per_query(rate: usize) -> f64 {
    let rho = 1.0 / (1u64 << rate) as f64;
    -(1.0 - (1.0 - rho) / 2.0).log2()
}

pub fn cfg() -> &'static Cfg {
    static C: OnceLock<Cfg> = OnceLock::new();
    C.get_or_init(|| {
        let v = |k: &str, d: usize| std::env::var(k).ok().map(|x| x.parse().unwrap()).unwrap_or(d);
        let rate = v("BFP_RATE", 2);
        let pow = v("BFP_POW", 20) as u32;
        let q = ((TARGET_BITS - pow as f64) / bits_per_query(rate)).ceil() as usize;
        let c = Cfg {
            rows: v("BFP_ROWS", 2),
            rate,
            a0: v("BFP_A0", 3),
            a: v("BFP_A", 4),
            fin: v("BFP_FINAL", 9),
            q,
            pow,
            grind: v("BFP_GRIND", 12) as u32,
        };
        eprintln!(
            "pcs: {c:?}; query bits {:.1} = {q} x {:.3} + {pow} proof of work",
            q as f64 * bits_per_query(rate) + pow as f64,
            bits_per_query(rate)
        );
        c
    })
}

/// (row bits, column bits) for a commitment of 2^n values.
pub fn layout(n: usize) -> (usize, usize) {
    let c = cfg();
    let r = c.rows.min(n.saturating_sub(c.fin + 1));
    (r, n - r)
}

/// Fold groups for the c column variables: the codeword is committed before each group;
/// the variables left after the last group (m <= fin) are sent in the clear.
pub fn groups(cb: usize) -> (Vec<usize>, usize) {
    let c = cfg();
    let mut g = vec![];
    let mut rem = cb;
    let mut k = c.a0;
    while rem > c.fin {
        let s = k.min(rem - c.fin);
        g.push(s);
        rem -= s;
        k = c.a;
    }
    if g.is_empty() {
        let s = rem.min(c.a0).max(1);
        g.push(s);
        rem -= s;
    }
    (g, rem)
}

fn bytes_f(v: &[F]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) }
}
fn hash_e(v: &[E]) -> H {
    let b: &[u8] = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 16) };
    *blake3::hash(b).as_bytes()
}
fn hash2(a: &H, b: &H) -> H {
    let mut h = blake3::Hasher::new();
    h.update(a);
    h.update(b);
    *h.finalize().as_bytes()
}

fn tree(leaves: Vec<H>) -> Vec<Vec<H>> {
    let mut t = vec![leaves];
    while t.last().unwrap().len() > 1 {
        let l = t.last().unwrap();
        let n: Vec<H> = l.par_chunks(2).map(|p| hash2(&p[0], &p[1])).collect();
        t.push(n);
    }
    t
}

pub struct Committed {
    pub nbits: usize,
    pub rbits: usize,
    pub lbits: usize,
    cw: Vec<F>, // position-major: position t holds the R rows at cw[t R .. (t + 1) R]
    tree: Vec<Vec<H>>,
    #[cfg(feature = "cuda")]
    pub dev: Option<Dev>,
}

/// A commitment held on the GPU: the values and the Merkle nodes (leaves first). The codeword is
/// not kept; it is encoded again when the queries are known.
#[cfg(feature = "cuda")]
pub struct Dev {
    pub data: crate::gpu::Buf<F>,
    tree: crate::gpu::Buf<H>,
    root: H,
}

/// Whether a commitment of 2^n values goes to the GPU (small ones, as in tests, stay on the CPU).
pub fn on_gpu(n: usize) -> bool {
    crate::mech::get().gpu && gpu_blocker(n).is_none()
}

/// Why a commitment of 2^n values cannot go to the GPU, if it cannot.
pub fn gpu_blocker(n: usize) -> Option<&'static str> {
    let (rb, cb) = layout(n);
    if !cfg!(feature = "cuda") {
        Some("this build has no --features cuda")
    } else if cb < 12 {
        Some("small commitments stay on the CPU")
    } else if rb != 2 {
        Some("the GPU commitment needs BFP_ROWS=2")
    } else if !leaf_fits(rb, groups(cb).0[0]) {
        Some("the GPU commitment needs BFP_A0 from 1 to 5")
    } else {
        None
    }
}

/// Whether the GPU Merkle tree takes leaves of 2^(rbits + a) words (8 to 128, a multiple of 8).
pub fn leaf_fits(rbits: usize, a: usize) -> bool {
    let w = 1usize << (rbits + a);
    w % 8 == 0 && w <= 128
}

impl Committed {
    pub fn root(&self) -> H {
        #[cfg(feature = "cuda")]
        if let Some(d) = &self.dev {
            return d.root;
        }
        self.tree.last().unwrap()[0]
    }
}

pub fn commit(data: &[F], nbits: usize) -> Committed {
    commit_on(data, nbits, on_gpu(nbits))
}

/// `commit` on the CPU whatever BFP_GPU says: the opening by `prove_or_verify` reads its codeword.
pub fn commit_cpu(data: &[F], nbits: usize) -> Committed {
    commit_on(data, nbits, false)
}

fn commit_on(data: &[F], nbits: usize, gpu: bool) -> Committed {
    let _ = gpu;
    assert_eq!(data.len(), 1 << nbits);
    let (rb, cb) = layout(nbits);
    let lb = cb + cfg().rate;
    let (r, c, l) = (1usize << rb, 1usize << cb, 1usize << lb);
    let t0 = std::time::Instant::now();
    #[cfg(feature = "cuda")]
    if gpu {
        let d = crate::gpu::Buf::from(data);
        crate::gpu::sync();
        let up = t0.elapsed().as_secs_f64();
        let dev = commit_dev(d, nbits);
        if std::env::var("BFP_QUIET").is_err() {
            eprintln!("    commit 2^{nbits} on the GPU: upload {up:.2}s, encode + merkle {:.2}s", t0.elapsed().as_secs_f64() - up);
        }
        return Committed { nbits, rbits: rb, lbits: lb, cw: vec![], tree: vec![], dev: Some(dev) };
    }
    let ntt = Ntt::new(lb as u32);
    let ta = t0.elapsed().as_secs_f64();
    let mut cw = crate::field::par_filled(l * r, F::ZERO);
    let tb = t0.elapsed().as_secs_f64();
    if std::env::var("BFP_QUIET").is_err() && nbits > 20 {
        eprintln!("    commit 2^{nbits}: twiddles {ta:.2}s, alloc {:.2}s", tb - ta);
    }
    cpu_encode(data, r, c, l, &ntt, &mut cw);
    drop(ntt);
    let t1 = std::time::Instant::now();
    let a0 = groups(cb).0[0];
    let nl = l >> a0;
    let leaves: Vec<H> = (0..nl)
        .into_par_iter()
        .map(|t| {
            let mut h = blake3::Hasher::new();
            for s in 0..1usize << a0 {
                let p = t + s * nl;
                h.update(bytes_f(&cw[p * r..(p + 1) * r]));
            }
            *h.finalize().as_bytes()
        })
        .collect();
    let tr = tree(leaves);
    if std::env::var("BFP_QUIET").is_err() && nbits > 20 {
        eprintln!("    commit 2^{nbits}: encode {:.2}s, merkle {:.2}s", (t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64());
    }
    Committed {
        nbits,
        rbits: rb,
        lbits: lb,
        cw,
        tree: tr,
        #[cfg(feature = "cuda")]
        dev: None,
    }
}

#[cfg(feature = "cuda")]
pub fn commit_buf(data: crate::gpu::Buf<F>, nbits: usize) -> Committed {
    let (rb, cb) = layout(nbits);
    Committed { nbits, rbits: rb, lbits: cb + cfg().rate, cw: vec![], tree: vec![], dev: Some(commit_dev(data, nbits)) }
}

#[cfg(feature = "cuda")]
pub fn commit_dev(data: crate::gpu::Buf<F>, nbits: usize) -> Dev {
    let (rb, cb) = layout(nbits);
    let lb = cb + cfg().rate;
    crate::gpu::prof("(before commit)");
    let cw = crate::gpu::encode_f(&data, rb, cb, lb);
    crate::gpu::prof("commit: encode");
    let tree = crate::gpu::tree(&cw, rb, lb, groups(cb).0[0]);
    let root = tree.get(tree.n - 1, 1)[0];
    crate::gpu::prof("commit: merkle");
    Dev { data, tree, root }
}

/// `multi_open` on Merkle nodes stored leaves first on the GPU.
#[cfg(feature = "cuda")]
fn multi_open_dev(t: &crate::gpu::Buf<H>, idx: &[usize]) -> Vec<H> {
    let mut at = 0;
    let mut n = t.n.div_ceil(2);
    let mut want = vec![];
    let mut known: Vec<usize> = idx.to_vec();
    while n > 1 {
        let (sib, next) = sibling_step(&known);
        want.extend(sib.iter().map(|&k| (at + k) as u64));
        known = next;
        at += n;
        n /= 2;
    }
    t.gather(&want)
}

fn cpu_encode(data: &[F], r: usize, c: usize, l: usize, ntt: &Ntt, cw: &mut [F]) {
    let cw_ptr = cw.as_mut_ptr() as usize;
    (0..r).into_par_iter().for_each(|k| {
        let mut row = vec![F::ZERO; l];
        row[..c].copy_from_slice(&data[k * c..(k + 1) * c]);
        ntt.forward(&mut row);
        let cw = cw_ptr as *mut F;
        for (t, x) in row.into_iter().enumerate() {
            // SAFETY: each (t, k) cell is written by exactly one row
            unsafe { *cw.add(t * r + k) = x };
        }
    });
}

/// Fold a codeword of `size` k = rs.len() times, one coset per output: output t (of size / 2^k)
/// comes from the values at t + s (size / 2^k), s < 2^k, read through `val`.
fn fold_coset(size: usize, rs: &[E], val: impl Fn(usize) -> E + Sync) -> Vec<E> {
    let k = rs.len();
    let m = size >> k;
    let w = F::root_of_unity(size.trailing_zeros());
    let wi = w.inv();
    let inv2 = F::new(2).inv();
    // c[j][s] = w^(-2^j s m) / 2 for the first half of fold j's coset
    let c: Vec<Vec<F>> = (0..k)
        .map(|j| {
            let base = wi.pow(((1u64 << j) * m as u64) % size as u64);
            let mut v = Vec::with_capacity(1 << (k - j - 1));
            let mut x = inv2;
            for _ in 0..1usize << (k - j - 1) {
                v.push(x);
                x *= base;
            }
            v
        })
        .collect();
    let one_r: Vec<E> = rs.iter().map(|r| (E::ONE - *r).mul_f(inv2)).collect();
    let mut out = crate::field::par_filled(m, E::ZERO);
    let blk = 1usize << 12;
    out.par_chunks_mut(blk).enumerate().for_each(|(b, o)| {
        let t0 = b * blk;
        let mut wt = wi.pow(t0 as u64); // w^(-t)
        let mut vals = vec![E::ZERO; 1 << k];
        for (dt, y) in o.iter_mut().enumerate() {
            let t = t0 + dt;
            for (s, v) in vals.iter_mut().enumerate() {
                *v = val(t + s * m);
            }
            let mut xt = wt; // w^(-2^j t)
            for j in 0..k {
                let half = 1usize << (k - j - 1);
                for s in 0..half {
                    let (a, cc) = (vals[s], vals[s + half]);
                    vals[s] = (a + cc) * one_r[j] + (a - cc).mul_f(xt * c[j][s]) * rs[j];
                }
                xt *= xt;
            }
            *y = vals[0];
            wt *= wi;
        }
    });
    out
}

fn fold_one(a: E, c: E, x: F, r: E) -> E {
    let inv2 = F::new(2).inv();
    (a + c) * (E::ONE - r).mul_f(inv2) + (a - c).mul_f((x + x).inv()) * r
}


#[derive(Clone, Default)]
pub struct Opening {
    pub roots: Vec<H>,
    pub fin: Vec<E>,
    /// layer 0: the opened leaves (2^a0 positions x R rows), sorted by index, each once
    pub l0: Vec<Vec<F>>,
    /// later layers: opened leaves, sorted by index, each once
    pub ls: Vec<Vec<Vec<E>>>,
    /// per layer: the sibling nodes the opened leaves do not determine (multiproof)
    pub sibs: Vec<Vec<H>>,
    /// proof-of-work nonce
    pub nonce: u64,
}

impl Opening {
    pub fn bytes(&self) -> usize {
        8 + 32 * self.roots.len()
            + 16 * self.fin.len()
            + self.l0.iter().map(|v| 8 * v.len()).sum::<usize>()
            + self.ls.iter().flatten().map(|v| 16 * v.len()).sum::<usize>()
            + self.sibs.iter().map(|p| 32 * p.len()).sum::<usize>()
    }
}

/// Siblings needed to recompute the root from the leaves at `idx` (sorted, unique).
fn multi_open(t: &[Vec<H>], idx: &[usize]) -> Vec<H> {
    let mut out = vec![];
    let mut known: Vec<usize> = idx.to_vec();
    for lvl in &t[..t.len() - 1] {
        let (sib, next) = sibling_step(&known);
        out.extend(sib.iter().map(|&k| lvl[k]));
        known = next;
    }
    out
}

/// One level up: the siblings `known` (sorted, unique) does not contain, and the parents.
fn sibling_step(known: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut sib = vec![];
    let mut next = Vec::with_capacity(known.len());
    let mut i = 0;
    while i < known.len() {
        let k = known[i];
        if i + 1 < known.len() && known[i + 1] == k ^ 1 {
            i += 2;
        } else {
            sib.push(k ^ 1);
            i += 1;
        }
        next.push(k >> 1);
    }
    next.dedup();
    (sib, next)
}

fn multi_verify(root: &H, depth: usize, mut nodes: Vec<(usize, H)>, sibs: &[H], what: &str) -> Res<()> {
    let mut si = sibs.iter();
    for _ in 0..depth {
        let mut next = Vec::with_capacity(nodes.len());
        let mut i = 0;
        while i < nodes.len() {
            let (k, h) = nodes[i];
            let (l, r) = if i + 1 < nodes.len() && nodes[i + 1].0 == k ^ 1 {
                i += 2;
                (h, nodes[i - 1].1)
            } else {
                i += 1;
                let s = *si.next().ok_or(format!("pcs: multiproof too short ({what})"))?;
                if k & 1 == 0 { (h, s) } else { (s, h) }
            };
            next.push((k >> 1, hash2(&l, &r)));
        }
        nodes = next;
    }
    check(si.next().is_none(), &format!("pcs: multiproof too long ({what})"))?;
    check(nodes.len() == 1 && nodes[0].0 == 0 && &nodes[0].1 == root, &format!("pcs: merkle root ({what})"))
}

/// Leaf index per query and layer: layer 0 is t0; layer j + 1 is t_j mod (its leaf count).
fn query_chain(t0: usize, leaf_counts: &[usize]) -> Vec<usize> {
    let mut v = vec![t0];
    for &nl in &leaf_counts[1..] {
        let t = *v.last().unwrap() % nl;
        v.push(t);
    }
    v
}

fn sorted_unique(v: impl Iterator<Item = usize>) -> Vec<usize> {
    let mut u: Vec<usize> = v.collect();
    u.sort_unstable();
    u.dedup();
    u
}

fn round3(w: &[E], p: &[E], hi: bool) -> Vec<E> {
    let h = w.len() / 2;
    let r = (0..h)
        .into_par_iter()
        .fold(
            || [E::ZERO; 3],
            |mut a, i| {
                let (i0, i1) = if hi { (i, i + h) } else { (2 * i, 2 * i + 1) };
                let (w0, w1, p0, p1) = (w[i0], w[i1], p[i0], p[i1]);
                a[0] += w0 * p0;
                a[1] += w1 * p1;
                a[2] += (w1 + w1 - w0) * (p1 + p1 - p0);
                a
            },
        )
        .reduce(|| [E::ZERO; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
    r.to_vec()
}

fn fold_hi(t: &[E], r: E) -> Vec<E> {
    let h = t.len() / 2;
    (0..h).into_par_iter().map(|i| t[i] + r * (t[i + h] - t[i])).collect()
}

/// `prove_or_verify` for a prover whose commitment is on the GPU: the same messages. Each layer's
/// codeword is encoded from the folded coefficients, which equals folding the previous codeword.
#[cfg(feature = "cuda")]
pub fn prove_dev(ch: &mut Chan, n: usize, mut claim: E, mut w: crate::gpu::Buf<E>, cm: &Dev) -> Res<(Vec<E>, E, E, Option<Opening>)> {
    use crate::gpu::{self, P};
    let cf = cfg();
    let (rb, cb) = layout(n);
    let (grp, m) = groups(cb);
    let mut rho = vec![E::ZERO; n];
    let mut op = Opening::default();
    let mut pe: Option<gpu::Buf<E>> = None;
    let mut step = |ch: &mut Chan, g: Vec<E>, var: usize, grind: u32| -> Res<E> {
        let g = ch.msgs_n(3, || g)?;
        check(g[0] + g[1] == claim, &format!("pcs sumcheck variable {var}"))?;
        ch.grind(grind)?;
        let r = ch.challenge();
        claim = crate::sumcheck::interp(&g, r);
        rho[var] = r;
        Ok(r)
    };
    for i in 0..rb {
        let p = |pe: &Option<gpu::Buf<E>>, f: &dyn Fn(P) -> Vec<E>| match pe { Some(b) => f(P::E(b)), None => f(P::F(&cm.data)) };
        let r = step(ch, p(&pe, &|p| gpu::round3(&w, p, true)), n - 1 - i, cf.grind)?;
        w = gpu::fold_hi(P::E(&w), r);
        pe = Some(match &pe { Some(b) => gpu::fold_hi(P::E(b), r), None => gpu::fold_hi(P::F(&cm.data), r) });
    }
    gpu::prof("open: row rounds");
    let mut pe = pe.ok_or("pcs: the GPU path needs a row round")?;
    // layers >= 1: small ones move to the CPU
    enum Layer {
        Dev(gpu::Buf<F>, gpu::Buf<H>, usize), // two rows of 2^lbits, nodes, lbits
        Host(Vec<E>, Vec<Vec<H>>),
    }
    let mut layers: Vec<Layer> = vec![];
    let mut var = 0;
    for (gi, &k) in grp.iter().enumerate() {
        for _ in 0..k {
            let r = step(ch, gpu::round3(&w, P::E(&pe), false), var, cf.grind)?;
            w = gpu::fold(&w, r);
            pe = gpu::fold(&pe, r);
            var += 1;
        }
        gpu::prof("open: column rounds");
        if gi + 1 < grp.len() {
            let (cbits, a) = (cb - var, grp[gi + 1]);
            let lb = cbits + cf.rate;
            let root = if lb >= 12 && leaf_fits(1, a) {
                let cw = gpu::encode_e(&pe, cbits, lb);
                let t = gpu::tree(&cw, 1, lb, a);
                let root = t.get(t.n - 1, 1)[0];
                layers.push(Layer::Dev(cw, t, lb));
                root
            } else {
                let co = pe.get(0, pe.n);
                let ntt = Ntt::new(lb as u32);
                let mut c0: Vec<F> = co.iter().map(|x| x.0).collect();
                let mut c1: Vec<F> = co.iter().map(|x| x.1).collect();
                for c in [&mut c0, &mut c1] {
                    c.resize(1 << lb, F::ZERO);
                    ntt.forward(c);
                }
                let f: Vec<E> = c0.into_iter().zip(c1).map(|(a, b)| E(a, b)).collect();
                let nl = f.len() >> a;
                let t = tree((0..nl).map(|t| hash_e(&(0..1 << a).map(|s| f[t + s * nl]).collect::<Vec<E>>())).collect());
                let root = t.last().unwrap()[0];
                layers.push(Layer::Host(f, t));
                root
            };
            op.roots.push(root);
            ch.tr.absorb_bytes(&root);
            gpu::prof("open: layer codeword + tree");
        }
    }
    gpu::prof("open: last layer");
    op.fin = pe.get(0, 1 << m);
    for x in &op.fin {
        ch.tr.absorb_e(*x);
    }
    let (mut hw, mut ft) = (w.get(0, 1 << m), op.fin.clone());
    drop((w, pe));
    for _ in 0..m {
        let r = step(ch, round3(&hw, &ft, false), var, 0)?;
        hw = crate::mle::fold(&hw, r);
        ft = crate::mle::fold(&ft, r);
        var += 1;
    }
    let counts = leaf_counts(cb + cf.rate, &grp);
    op.nonce = ch.tr.grind(cf.pow);
    check(ch.tr.check_pow(cf.pow, op.nonce), "pcs: proof of work")?;
    let uniq = opened_leaves(ch, cf.q, &counts);
    let lb = cb + cf.rate;
    let r = 1usize << rb;
    gpu::prof("open: final rounds + proof of work");
    let (a0, nl0) = (1usize << grp[0], counts[0]);
    let want: Vec<u64> = uniq[0].iter().flat_map(|&t| (0..a0).map(move |s| (t + s * nl0) as u64)).collect();
    let cw = gpu::encode_f_at(&cm.data, rb, cb, lb, &want);
    let mut at: Vec<u64> = vec![];
    for &t in &uniq[0] {
        for s in 0..a0 {
            at.extend((0..r).map(|k| ((k << lb) + t + s * nl0) as u64));
        }
    }
    op.l0 = cw.gather(&at).chunks(r << grp[0]).map(|c| c.to_vec()).collect();
    drop(cw);
    gpu::prof("open: codeword again for queries");
    op.sibs.push(multi_open_dev(&cm.tree, &uniq[0]));
    for (j, l) in layers.iter().enumerate() {
        let (nl, ar) = (counts[j + 1], 1usize << grp[j + 1]);
        match l {
            Layer::Dev(cw, t, lb) => {
                let at: Vec<u64> = uniq[j + 1].iter().flat_map(|&t| (0..ar).flat_map(move |s| [t + s * nl, (1usize << lb) + t + s * nl])).map(|x| x as u64).collect();
                op.ls.push(cw.gather(&at).chunks(2 * ar).map(|c| c.chunks(2).map(|x| E(x[0], x[1])).collect()).collect());
                op.sibs.push(multi_open_dev(t, &uniq[j + 1]));
            }
            Layer::Host(f, t) => {
                op.ls.push(uniq[j + 1].iter().map(|&t| (0..ar).map(|s| f[t + s * nl]).collect()).collect());
                op.sibs.push(multi_open(t, &uniq[j + 1]));
            }
        }
    }
    Ok((rho, claim, ft[0], Some(op)))
}

/// Leaves per committed layer.
fn leaf_counts(lb: usize, grp: &[usize]) -> Vec<usize> {
    let mut size = 1usize << lb;
    grp.iter().map(|&k| { size >>= k; size }).collect()
}

/// Draw the queries: the distinct leaves opened in each layer.
#[cfg(feature = "cuda")]
fn opened_leaves(ch: &mut Chan, q: usize, counts: &[usize]) -> Vec<Vec<usize>> {
    let chains: Vec<Vec<usize>> = ch.tr.indices(q, counts[0]).iter().map(|&t0| query_chain(t0, counts)).collect();
    (0..counts.len()).map(|j| sorted_unique(chains.iter().map(|c| c[j]))).collect()
}

/// The fused sumcheck and opening: proves sum_b W(b) P(b) = `claim` for the committed P.
/// Returns (rho, final claim, P~(rho), opening); the caller checks final claim = W~(rho) P~(rho).
/// The prover passes Some((W, P, commitment)); the verifier passes the opening.
pub fn prove_or_verify(
    ch: &mut Chan,
    n: usize,
    mut claim: E,
    prover: Option<(Vec<E>, &[F], &Committed)>,
    root: &H,
    op_in: Option<&Opening>,
) -> Res<(Vec<E>, E, E, Option<Opening>)> {
    let cf = cfg();
    let (rb, cb) = layout(n);
    let (grp, m) = groups(cb);
    let tm0 = std::time::Instant::now();
    let mut tms: Vec<(&str, f64)> = vec![];
    let mut rho = vec![E::ZERO; n];
    let mut op = Opening::default();
    let (mut w, mut p, cm) = match prover {
        Some((w, p, cm)) => (w, Some(p), Some(cm)),
        None => (vec![], None, None),
    };
    let mut pe: Vec<E> = vec![];
    // row rounds (high variables first)
    for i in 0..rb {
        let var = n - 1 - i;
        let g = ch.msgs_n(3, || {
            if i == 0 {
                let pf = p.unwrap();
                let h = w.len() / 2;
                let r = (0..h)
                    .into_par_iter()
                    .fold(
                        || [E::ZERO; 3],
                        |mut a, j| {
                            let (w0, w1, p0, p1) = (w[j], w[j + h], pf[j], pf[j + h]);
                            a[0] += w0.mul_f(p0);
                            a[1] += w1.mul_f(p1);
                            a[2] += (w1 + w1 - w0).mul_f(p1 + p1 - p0);
                            a
                        },
                    )
                    .reduce(|| [E::ZERO; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
                r.to_vec()
            } else {
                round3(&w, &pe, true)
            }
        })?;
        check(g[0] + g[1] == claim, &format!("pcs sumcheck row round {i}"))?;
        ch.grind(cf.grind)?;
        let r = ch.challenge();
        claim = crate::sumcheck::interp(&g, r);
        rho[var] = r;
        if ch.prover {
            w = fold_hi(&w, r);
            pe = if i == 0 {
                let pf = p.take().unwrap();
                let h = pf.len() / 2;
                (0..h).into_par_iter().map(|j| E::from_f(pf[j]) + r.mul_f(pf[j + h] - pf[j])).collect()
            } else {
                fold_hi(&pe, r)
            };
        }
    }
    if ch.prover && rb == 0 {
        pe = p.take().unwrap().par_iter().map(|x| E::from_f(*x)).collect();
    }
    tms.push(("row rounds", tm0.elapsed().as_secs_f64()));
    let rw = eq_table(&rho[cb..]);
    let r = 1usize << rb;
    // prover: the codeword of u, as the same combination of the committed rows
    tms.push(("combined codeword", tm0.elapsed().as_secs_f64()));
    // committed layers >= 1: the codeword and its tree (leaf t = positions t + s * leaves)
    let mut layers: Vec<(Vec<E>, Vec<Vec<H>>)> = vec![];
    let mut size = 1usize << (cb + cf.rate);
    // column rounds (low variables first), in groups; commit after each group but the last
    let mut var = 0;
    for (gi, &k) in grp.iter().enumerate() {
        let mut rs = Vec::with_capacity(k);
        for _ in 0..k {
            let g = ch.msgs_n(3, || round3(&w, &pe, false))?;
            check(g[0] + g[1] == claim, &format!("pcs sumcheck column round {var}"))?;
            ch.grind(cf.grind)?;
            let rr = ch.challenge();
            claim = crate::sumcheck::interp(&g, rr);
            rho[var] = rr;
            rs.push(rr);
            if ch.prover {
                w = crate::mle::fold(&w, rr);
                pe = crate::mle::fold(&pe, rr);
            }
            var += 1;
        }
        if gi + 1 < grp.len() {
            let root_j = if ch.prover {
                // the next layer, folded coset by coset from this one (layer 0: from the rows)
                let next = match layers.last() {
                    None => fold_coset(size, &rs, |p| {
                        let c = &cm.unwrap().cw[p * r..(p + 1) * r];
                        c.iter().zip(&rw).fold(E::ZERO, |a, (x, e)| a + e.mul_f(*x))
                    }),
                    Some((f, _)) => fold_coset(size, &rs, |p| f[p]),
                };
                let nl = next.len() >> grp[gi + 1];
                let ar = 1usize << grp[gi + 1];
                let hs: Vec<H> = (0..nl)
                    .into_par_iter()
                    .map(|t| {
                        let v: Vec<E> = (0..ar).map(|s| next[t + s * nl]).collect();
                        hash_e(&v)
                    })
                    .collect();
                let t = tree(hs);
                let rt = t.last().unwrap()[0];
                layers.push((next, t));
                op.roots.push(rt);
                rt
            } else {
                *op_in.unwrap().roots.get(gi).ok_or("pcs: missing layer root")?
            };
            ch.tr.absorb_bytes(&root_j);
        }
        size >>= k;
    }
    tms.push(("column rounds + layers", tm0.elapsed().as_secs_f64()));
    // the last m variables: coefficients in the clear, then ordinary sumcheck rounds
    let fin: Vec<E> = if ch.prover { pe.clone() } else { op_in.unwrap().fin.clone() };
    check(fin.len() == 1 << m, "pcs: final length")?;
    for x in &fin {
        ch.tr.absorb_e(*x);
    }
    let mut ft = fin.clone();
    for _ in 0..m {
        let g = ch.msgs_n(3, || round3(&w, &pe, false))?;
        check(g[0] + g[1] == claim, &format!("pcs sumcheck final round {var}"))?;
        let rr = ch.challenge();
        claim = crate::sumcheck::interp(&g, rr);
        rho[var] = rr;
        if ch.prover {
            w = crate::mle::fold(&w, rr);
            pe = crate::mle::fold(&pe, rr);
        }
        ft = crate::mle::fold(&ft, rr);
        var += 1;
    }
    let pv = ft[0];
    // queries: leaf counts per layer, then the leaf index chain of each query
    let lb = cb + cf.rate;
    let counts = leaf_counts(lb, &grp);
    let nonce = if ch.prover { ch.tr.grind(cf.pow) } else { op_in.unwrap().nonce };
    check(ch.tr.check_pow(cf.pow, nonce), "pcs: proof of work")?;
    if ch.prover {
        op.nonce = nonce;
    }
    let idx = ch.tr.indices(cf.q, counts[0]);
    let chains: Vec<Vec<usize>> = idx.iter().map(|&t0| query_chain(t0, &counts)).collect();
    let uniq: Vec<Vec<usize>> = (0..grp.len()).map(|j| sorted_unique(chains.iter().map(|c| c[j]))).collect();
    if let Some(cm) = cm {
        assert!(!cm.cw.is_empty(), "a commitment held on the GPU is opened by prove_dev, not here");
        op.fin = fin;
        tms.push(("final rounds", tm0.elapsed().as_secs_f64()));
        for &t0 in &uniq[0] {
            let mut v = Vec::with_capacity(r << grp[0]);
            for s in 0..1usize << grp[0] {
                let pos = t0 + s * counts[0];
                v.extend_from_slice(&cm.cw[pos * r..(pos + 1) * r]);
            }
            op.l0.push(v);
        }
        op.sibs.push(multi_open(&cm.tree, &uniq[0]));
        for (j, (f, tr)) in layers.iter().enumerate() {
            let nl = counts[j + 1];
            let ar = f.len() / nl;
            op.ls.push(uniq[j + 1].iter().map(|&t| (0..ar).map(|s| f[t + s * nl]).collect()).collect());
            op.sibs.push(multi_open(tr, &uniq[j + 1]));
        }
        tms.push(("queries", tm0.elapsed().as_secs_f64()));
        if std::env::var("BFP_QUIET").is_err() && n > 20 {
            eprintln!("    pcs open 2^{n}: {}", tms.iter().map(|(a, b)| format!("{a} {b:.2}s")).collect::<Vec<_>>().join(", "));
        }
        return Ok((rho, claim, pv, Some(op)));
    }
    // verifier: the multiproofs, then every query through the layers
    let o = op_in.unwrap();
    check(o.l0.len() == uniq[0].len() && o.ls.len() + 1 == grp.len() && o.sibs.len() == grp.len() && o.roots.len() + 1 == grp.len(), "pcs: opening shape")?;
    let mut nodes = vec![];
    for (v, &t) in o.l0.iter().zip(&uniq[0]) {
        check(v.len() == r << grp[0], "pcs: layer-0 leaf size")?;
        nodes.push((t, *blake3::hash(bytes_f(v)).as_bytes()));
    }
    multi_verify(root, counts[0].trailing_zeros() as usize, nodes, &o.sibs[0], "layer 0")?;
    for j in 1..grp.len() {
        check(o.ls[j - 1].len() == uniq[j].len(), "pcs: leaf count")?;
        let mut nodes = vec![];
        for (v, &t) in o.ls[j - 1].iter().zip(&uniq[j]) {
            check(v.len() == 1 << grp[j], "pcs: leaf size")?;
            nodes.push((t, hash_e(v)));
        }
        multi_verify(&o.roots[j - 1], counts[j].trailing_zeros() as usize, nodes, &o.sibs[j], "layer")?;
    }
    let find = |j: usize, t: usize| uniq[j].binary_search(&t).unwrap();
    for ch_q in &chains {
        let leaf0 = &o.l0[find(0, ch_q[0])];
        let mut vals: Vec<E> = leaf0.chunks(r).map(|c| c.iter().zip(&rw).fold(E::ZERO, |a, (x, e)| a + e.mul_f(*x))).collect();
        let mut size = 1usize << lb;
        let mut ci = 0;
        for (j, &k) in grp.iter().enumerate() {
            let t = ch_q[j];
            for kk in (1..=k).rev() {
                let half = vals.len() / 2;
                let w0 = F::root_of_unity(size.trailing_zeros());
                let step = size >> kk;
                vals = (0..half).map(|s| fold_one(vals[s], vals[s + half], w0.pow((t + s * step) as u64), rho[ci])).collect();
                ci += 1;
                size /= 2;
            }
            let v = vals[0];
            if j + 1 < grp.len() {
                let lv = &o.ls[j][find(j + 1, ch_q[j + 1])];
                let slot = t / counts[j + 1];
                check(lv[slot] == v, &format!("pcs: fold consistency, layer {}", j + 1))?;
                vals = lv.clone();
            } else {
                let x = F::root_of_unity(size.trailing_zeros()).pow(t as u64);
                let mut acc = E::ZERO;
                for c in fin.iter().rev() {
                    acc = acc.mul_f(x) + *c;
                }
                check(acc == v, "pcs: final layer")?;
            }
        }
    }
    Ok((rho, claim, pv, None))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mle::eval_f;
    fn run(n: usize, tamper: impl Fn(&mut Opening)) -> Res<()> {
        let data: Vec<F> = (0..1u64 << n).map(|i| F::new(i.wrapping_mul(0x9e37_79b9_7f4a_7c15))).collect();
        let cm = commit_cpu(&data, n);
        let pt: Vec<E> = (0..n as u64).map(|i| E(F(i + 9), F(3 * i + 1))).collect();
        let val = eval_f(&data, &pt);
        let mut p = Chan::new(true, vec![]);
        let (rp, fp, pvp, op) = prove_or_verify(&mut p, n, val, Some((eq_table(&pt), &data, &cm)), &cm.root(), None)?;
        assert_eq!(fp, crate::mle::eq_eval(&pt, &rp) * pvp);
        assert_eq!(pvp, eval_f(&data, &rp));
        let mut op = op.unwrap();
        tamper(&mut op);
        let mut v = Chan::new(false, p.msgs.clone());
        let (rv, fv, pvv, _) = prove_or_verify(&mut v, n, val, None, &cm.root(), Some(&op))?;
        check(fv == crate::mle::eq_eval(&pt, &rv) * pvv, "final")
    }
    #[cfg(feature = "cuda")]
    #[test]
    fn gpu_grind_is_the_smallest_nonce() {
        let _l = crate::sumcheck::test_lock();
        for b in [1u8, 7, 200] {
            let st = [b; 32];
            let ok = |n: u64| {
                let h = blake3::Hasher::new().update(&st).update(&n.to_le_bytes()).finalize();
                u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap()).trailing_zeros() >= 18
            };
            assert_eq!(crate::gpu::grind(&st, 18), (0u64..).find(|&n| ok(n)).unwrap());
        }
    }

    #[test]
    fn leaves_the_gpu_tree_takes() {
        assert!(leaf_fits(2, 1) && leaf_fits(2, 5) && leaf_fits(1, 2) && leaf_fits(1, 6));
        assert!(!leaf_fits(2, 0) && !leaf_fits(2, 6) && !leaf_fits(1, 1) && !leaf_fits(1, 7));
    }

    /// Commitments from many threads at once equal the same commitments made one at a time.
    #[cfg(feature = "cuda")]
    #[test]
    fn gpu_commits_from_many_threads() {
        use rayon::prelude::*;
        let _l = crate::sumcheck::test_lock();
        if !on_gpu(17) {
            return;
        }
        let data: Vec<Vec<F>> = (0..8u64).map(|s| (0..1u64 << 17).map(|i| F::new((i ^ s).wrapping_mul(0x9e37_79b9_7f4a_7c15))).collect()).collect();
        let one: Vec<H> = data.iter().map(|d| commit(d, 17).root()).collect();
        let many: Vec<H> = data.par_iter().map(|d| commit(d, 17).root()).collect();
        assert_eq!(one, many);
    }

    /// Same root, messages and opening from the GPU and the CPU prover.
    #[cfg(feature = "cuda")]
    #[test]
    fn gpu_matches_cpu() {
        let _l = crate::sumcheck::test_lock();
        for n in [14usize, 17, 20, 23] {
            let data: Vec<F> = (0..1u64 << n).map(|i| F::new(i.wrapping_mul(0x9e37_79b9_7f4a_7c15))).collect();
            let pt: Vec<E> = (0..n as u64).map(|i| E(F(i + 9), F(3 * i + 1))).collect();
            let val = eval_f(&data, &pt);
            let cm = commit_cpu(&data, n);
            let mut a = Chan::new(true, vec![]);
            let (ra, fa, pa, oa) = prove_or_verify(&mut a, n, val, Some((eq_table(&pt), &data, &cm)), &cm.root(), None).unwrap();
            let dev = commit_dev(crate::gpu::Buf::from(&data), n);
            assert_eq!(dev.root, cm.root(), "root at {n}");
            let w = crate::gpu::Buf::new(1 << n);
            crate::gpu::claims(&w, 0, n, &[(E::ONE, &pt[..])]);
            assert!(w.get(0, 1 << n) == eq_table(&pt));
            let mut b = Chan::new(true, vec![]);
            let (rb, fb, pb, ob) = prove_dev(&mut b, n, val, w, &dev).unwrap();
            assert_eq!((ra, fa, pa), (rb, fb, pb));
            assert!(a.msgs == b.msgs, "messages at {n}");
            let (oa, ob) = (oa.unwrap(), ob.unwrap());
            assert!(oa.roots == ob.roots && oa.fin == ob.fin && oa.l0 == ob.l0 && oa.ls == ob.ls && oa.sibs == ob.sibs && oa.nonce == ob.nonce, "opening at {n}");
        }
    }
    #[test]
    fn open_verify() {
        let _l = crate::sumcheck::test_lock();
        for n in [8, 12, 16] {
            run(n, |_| {}).unwrap();
            assert!(run(n, |o| o.l0[0][1] += F::ONE).is_err());
            if run(n, |_| {}).is_ok() && n > 8 {
                assert!(run(n, |o| o.sibs.iter_mut().find(|s| !s.is_empty()).unwrap()[0][0] ^= 1).is_err());
            }
            assert!(run(n, |o| o.fin[0] += E::ONE).is_err());
            if groups(layout(n).1).0.len() > 1 {
                assert!(run(n, |o| o.ls[0][0][0] += E::ONE).is_err());
            }
        }
    }
}
