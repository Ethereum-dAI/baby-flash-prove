//! Safe wrappers over cuda/prover.cu. Everything here has a CPU counterpart that sends the same
//! messages; `BFP_GPU=0` runs that one, and the two proofs must be equal byte for byte.

use crate::field::{E, F};
use std::ffi::c_void;
use std::marker::PhantomData;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Run {
    pub s: u32,
    pub d: u32,
    pub m: u64,
}
/// A linear term of `lin`: k p[gather(x)].
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Src {
    pub p: *const F,
    pub nr: i32,
    pub pad: i32,
    pub r: [Run; 6],
    pub k: E16,
}
/// E with the 16-byte alignment the kernels expect.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct E16(pub E);

unsafe extern "C" {
    fn g_init(free: *mut u64) -> i32;
    fn g_alloc(p: *mut *mut c_void, bytes: u64) -> i32;
    fn g_free(p: *mut c_void) -> i32;
    fn g_zero(p: *mut c_void, bytes: u64) -> i32;
    fn g_get(h: *mut c_void, d: *const c_void, bytes: u64) -> i32;
    fn g_put(d: *mut c_void, h: *const c_void, bytes: u64) -> i32;
    fn g_sync() -> i32;
    fn g_encode(inp: *const F, stride: i32, nrows: u64, cbits: i32, lbits: i32, out: *mut F) -> i32;
    fn g_encode_at(inp: *const F, stride: i32, nrows: u64, cbits: i32, lbits: i32, out: *mut F, want: *const u64, nwant: u64) -> i32;
    fn g_grind(state: *const u8, bits: i32, nonce: *mut u64) -> i32;
    fn g_tree(cw: *const F, rbits: i32, lbits: i32, a: i32, tree: *mut [u8; 32]) -> i32;
    fn g_gather(a: *const c_void, idx: *const u64, n: u64, w: i32, out: *mut c_void) -> i32;
    fn g_lin(out: *mut E, n: u64, c: *const E16, src: *const Src, ns: i32) -> i32;
    fn g_fold(a: *const E, out: *mut E, half: u64, r: *const E16) -> i32;
    fn g_frac_up(p: *const E, q: *const E, np: *mut E, nq: *mut E, n: u64) -> i32;
    fn g_gkr_fold(a: *const E, out: *mut E, n: u64, r: *const E16) -> i32;
    fn g_gkr_round(p: *const E, q: *const E, m: i32, pt: *const E, lam: *const E16, out: *mut E) -> i32;
    fn g_claims(w: *mut E, off: u64, bits: i32, nc: i32, pts: *const E, scale: *const E) -> i32;
    fn g_round3(w: *const E, p: *const E, pf: *const F, half: u64, hi: i32, out: *mut E) -> i32;
    fn g_round(tabs: *const *const E, nt: i32, half: u64, terms: *const TermC, ntm: i32, pts: i32, eqpt: *const E, m: i32, out: *mut E) -> i32;
    fn g_tab(out: *mut E, n: u64, tbl: *const E, len: u64, sh: i32) -> i32;
    fn g_fold_tab(out: *mut E, n: u64, tb: i32, hb: i32, sq: *const E, di: *const E, c: *const E16) -> i32;
    fn g_fold_claims(w: *mut E, n: u64, base: u64, tb: i32, hb: i32, diag: i32, nc: i32, pts: *const E, scale: *const E) -> i32;
    fn g_evals(f: *const *const F, nf: i32, bits: i32, pt: *const E, out: *mut E) -> i32;
    fn g_pack(d: *const Src, out: *mut F, n: u64) -> i32;
    fn g_pack_fold(d: *const F, out: *mut F, n: u64, base: u64, tb: i32, diag: i32) -> i32;
    fn g_eval(f: *const F, bits: i32, pt: *const E, out: *mut E) -> i32;
    fn g_contract(s: *const Src, ny: u64, sb: i32, ns: u64, e: *const E, out: *mut E) -> i32;
    fn g_score(q: *const F, k: *const F, out: *mut E, tb: i32, db: i32, dhb: i32) -> i32;
    fn g_mixed(ex: *const F, v: *const F, out: *mut E, tb: i32, db: i32, dhb: i32) -> i32;
    fn g_bad_reset() -> i32;
    fn g_bad(out: *mut u32) -> i32;
    fn g_embed(e: *const F, pe: *const F, tok: *const u32, x: *mut F, tb: i32, db: i32) -> i32;
    fn g_addx(a: *const F, b: *const F, o: *mut F, n: u64) -> i32;
    fn g_lut(h: *const F, tab: *const F, g: *mut F, n: u64) -> i32;
    fn g_layernorm(x: *const F, outs: *const *mut F, c: *const LnC) -> i32;
    fn g_matmul(a: *const F, w: *const F, b: *const F, y: *mut F, r: *mut F, tb: i32, kb: i32, nb: i32, k: i32, ybits: i32) -> i32;
    fn g_attention(q: *const F, k: *const F, v: *const F, ex: *const F, outs: *const *mut F, c: *const AttC) -> i32;
    fn g_logits(wsel: *const F, wh: *const F, bh: *const F, y: *const u32, g: *mut F, d: *mut F, cb: i32, vb: i32, db: i32, vreal: u64, vcov: u64, big: i64) -> i32;
    fn g_limbs(c: F, s: *const Src, ns: i32, n: u64, rb: i32, m: i32, out: *const *mut F) -> i32;
    fn g_hist(c0: F, s0: *const Src, n0: i32, c1: F, s1: *const Src, n1: i32, rng: i32, t1: *const F, rows: u64, n: u64, cnt: *mut u32) -> i32;
    fn g_widen(a: *const u32, o: *mut F, n: u64) -> i32;
    fn g_fold_hi(a: *const E, af: *const F, out: *mut E, half: u64, r: *const E16) -> i32;
}

fn ok(rc: i32, what: &str) {
    assert_eq!(rc, 0, "gpu: {what} failed");
}

/// `n` values of T in device memory.
pub struct Buf<T> {
    ptr: *mut c_void,
    pub n: usize,
    _t: PhantomData<T>,
}
// SAFETY: a device pointer; the runtime calls are thread-safe, the C++ side keeps its scratch
// state per thread, and Buf is not shared for writing
unsafe impl<T> Send for Buf<T> {}
unsafe impl<T> Sync for Buf<T> {}

impl<T: Copy> Buf<T> {
    pub fn new(n: usize) -> Self {
        static INIT: std::sync::Once = std::sync::Once::new();
        INIT.call_once(|| {
            let mut f = 0;
            ok(unsafe { g_init(&mut f) }, "init");
        });
        let mut ptr = std::ptr::null_mut();
        ok(unsafe { g_alloc(&mut ptr, (n * size_of::<T>()) as u64) }, &format!("alloc of {} MB", (n * size_of::<T>()) >> 20));
        Buf { ptr, n, _t: PhantomData }
    }
    pub fn from(h: &[T]) -> Self {
        let b = Self::new(h.len());
        ok(unsafe { g_put(b.ptr, h.as_ptr() as *const c_void, std::mem::size_of_val(h) as u64) }, "put");
        b
    }
    pub fn at(&self, off: usize) -> *mut T {
        assert!(off <= self.n);
        unsafe { (self.ptr as *mut T).add(off) }
    }
    pub fn get(&self, off: usize, n: usize) -> Vec<T> {
        assert!(off + n <= self.n);
        let mut v = Vec::with_capacity(n);
        // SAFETY: g_get writes all n values
        unsafe {
            ok(g_get(v.as_mut_ptr() as *mut c_void, self.at(off) as *const c_void, (n * size_of::<T>()) as u64), "get");
            v.set_len(n);
        }
        v
    }
    /// The w-value items at `idx`, concatenated. An item is w values of T; T is a multiple of 8 bytes.
    pub fn gather(&self, idx: &[u64]) -> Vec<T> {
        assert!(idx.iter().all(|&i| (i as usize) < self.n));
        let mut v = Vec::with_capacity(idx.len());
        unsafe {
            ok(g_gather(self.ptr, idx.as_ptr(), idx.len() as u64, (size_of::<T>() / 8) as i32, v.as_mut_ptr() as *mut c_void), "gather");
            v.set_len(idx.len());
        }
        v
    }
}
impl<T> Drop for Buf<T> {
    fn drop(&mut self) {
        unsafe { g_free(self.ptr) };
    }
}

pub fn zero<T: Copy>(b: &Buf<T>) {
    ok(unsafe { g_zero(b.ptr, (b.n * size_of::<T>()) as u64) }, "zero");
}

/// With BFP_PROF set: finish the queued work and print the time since the last call.
pub fn prof(what: &str) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    if *ON.get_or_init(|| std::env::var_os("BFP_PROF").is_some()) {
        sync();
        let now = std::time::Instant::now();
        if let Some(l) = LAST.lock().unwrap().replace(now) {
            eprintln!("      prof {:7.1} ms  {what}", (now - l).as_secs_f64() * 1e3);
        }
    }
}

pub fn sync() {
    ok(unsafe { g_sync() }, "sync");
}

/// `Transcript::grind` for a state: the smallest nonce that passes.
pub fn grind(state: &[u8; 32], bits: u32) -> u64 {
    let mut n = 0;
    ok(unsafe { g_grind(state.as_ptr(), bits as i32, &mut n) }, "grind");
    n
}

/// Rows of 2^cbits coefficients to rows of 2^lbits evaluations (row-major).
pub fn encode_f(data: &Buf<F>, rbits: usize, cbits: usize, lbits: usize) -> Buf<F> {
    assert!(data.n >= 1 << (rbits + cbits));
    let out = Buf::new(1 << (rbits + lbits));
    ok(unsafe { g_encode(data.at(0), 1, 1 << rbits, cbits as i32, lbits as i32, out.at(0)) }, "encode");
    out
}
/// `encode_f`, complete only at positions `want` of each row: the last pass skips the rest.
pub fn encode_f_at(data: &Buf<F>, rbits: usize, cbits: usize, lbits: usize, want: &[u64]) -> Buf<F> {
    assert!(data.n >= 1 << (rbits + cbits) && want.iter().all(|&p| p < 1 << lbits));
    let out = Buf::new(1 << (rbits + lbits));
    ok(unsafe { g_encode_at(data.at(0), 1, 1 << rbits, cbits as i32, lbits as i32, out.at(0), want.as_ptr(), want.len() as u64) }, "encode_at");
    out
}
/// A codeword over E as two rows over F.
pub fn encode_e(p: &Buf<E>, cbits: usize, lbits: usize) -> Buf<F> {
    assert!(p.n >= 1 << cbits);
    let out = Buf::<F>::new(2 << lbits);
    for c in 0..2 {
        ok(unsafe { g_encode((p.at(0) as *const F).add(c), 2, 1, cbits as i32, lbits as i32, out.at(c << lbits)) }, "encode");
    }
    out
}
/// Merkle nodes, leaves first (2 x leaves - 1 of them), of a row-major codeword.
pub fn tree(cw: &Buf<F>, rbits: usize, lbits: usize, a: usize) -> Buf<[u8; 32]> {
    assert_eq!(cw.n, 1 << (rbits + lbits));
    let t = Buf::new((2 << (lbits - a)) - 1);
    ok(unsafe { g_tree(cw.at(0), rbits as i32, lbits as i32, a as i32, t.at(0)) }, "tree");
    t
}
/// out[off + x] = c + sum of the terms at x, x < n.
pub fn lin(out: &Buf<E>, off: usize, n: usize, c: E, src: &[Src]) {
    assert!(off + n <= out.n);
    ok(unsafe { g_lin(out.at(off), n as u64, &E16(c), src.as_ptr(), src.len() as i32) }, "lin");
}
pub fn fold(a: &Buf<E>, r: E) -> Buf<E> {
    let o = Buf::new(a.n / 2);
    ok(unsafe { g_fold(a.at(0), o.at(0), o.n as u64, &E16(r)) }, "fold");
    o
}
pub fn frac_up(p: Option<&Buf<E>>, q: &Buf<E>) -> (Buf<E>, Buf<E>) {
    let (np, nq) = (Buf::new(q.n / 2), Buf::new(q.n / 2));
    ok(unsafe { g_frac_up(p.map_or(std::ptr::null(), |p| p.at(0)), q.at(0), np.at(0), nq.at(0), np.n as u64) }, "frac_up");
    (np, nq)
}
pub fn gkr_fold(a: &Buf<E>, r: E) -> Buf<E> {
    let o = Buf::new(a.n / 2);
    ok(unsafe { g_gkr_fold(a.at(0), o.at(0), o.n as u64, &E16(r)) }, "gkr_fold");
    o
}
/// h(0), h(2) of a GKR layer round; `pt` is eq's point on the remaining variables.
pub fn gkr_round(p: Option<&Buf<E>>, q: &Buf<E>, pt: &[E], lam: E) -> (E, E) {
    assert_eq!(q.n, 4 << pt.len());
    let mut o = [E::ZERO; 2];
    ok(unsafe { g_gkr_round(p.map_or(std::ptr::null(), |p| p.at(0)), q.at(0), pt.len() as i32, pt.as_ptr(), &E16(lam), o.as_mut_ptr()) }, "gkr_round");
    (o[0], o[1])
}
/// w[off + x] = sum over claims of scale eq(pt, x).
pub fn claims(w: &Buf<E>, off: usize, bits: usize, list: &[(E, &[E])]) {
    assert!(off + (1 << bits) <= w.n);
    let pts: Vec<E> = list.iter().flat_map(|c| c.1.iter().copied()).collect();
    let sc: Vec<E> = list.iter().map(|c| c.0).collect();
    assert_eq!(pts.len(), bits * sc.len());
    ok(unsafe { g_claims(w.at(0), off as u64, bits as i32, sc.len() as i32, pts.as_ptr(), sc.as_ptr()) }, "claims");
}
pub enum P<'a> {
    F(&'a Buf<F>),
    E(&'a Buf<E>),
}
impl P<'_> {
    fn ptrs(&self) -> (*const E, *const F, usize) {
        match self {
            P::F(b) => (std::ptr::null(), b.at(0), b.n),
            P::E(b) => (b.at(0), std::ptr::null(), b.n),
        }
    }
}
pub fn round3(w: &Buf<E>, p: P, hi: bool) -> Vec<E> {
    let (pe, pf, n) = p.ptrs();
    assert_eq!(n, w.n);
    let mut o = vec![E::ZERO; 3];
    ok(unsafe { g_round3(w.at(0), pe, pf, (n / 2) as u64, hi as i32, o.as_mut_ptr()) }, "round3");
    o
}
pub fn fold_hi(p: P, r: E) -> Buf<E> {
    let (pe, pf, n) = p.ptrs();
    let o = Buf::new(n / 2);
    ok(unsafe { g_fold_hi(pe, pf, o.at(0), o.n as u64, &E16(r)) }, "fold_hi");
    o
}

// ------------------------------------------------------------------ constraint sumchecks

#[repr(C, align(16))]
struct TermC {
    c: E16,
    n: i32,
    o: [i32; 7],
}
/// Sums over i of [eq(pt, i)] sum of terms(tables) at the points s in `pts` on each pair (2i, 2i+1).
pub fn round(tabs: &[Buf<E>], terms: &[crate::sumcheck::Term], pts: &[usize], eq: Option<&[E]>) -> Vec<E> {
    let half = tabs[0].n / 2;
    assert!(tabs.iter().all(|t| t.n == 2 * half));
    let ptrs: Vec<*const E> = tabs.iter().map(|t| t.at(0) as *const E).collect();
    let tc: Vec<TermC> = terms
        .iter()
        .map(|t| {
            let mut o = [0; 7];
            t.ops.iter().enumerate().for_each(|(i, &x)| o[i] = x as i32);
            assert!(t.ops.iter().all(|&x| x < tabs.len()));
            TermC { c: E16(t.c), n: t.ops.len() as i32, o }
        })
        .collect();
    let mask = pts.iter().fold(0, |m, &p| m | 1 << p);
    let mut out = vec![E::ZERO; pts.len()];
    if let Some(p) = eq {
        assert_eq!(1 << p.len(), half);
    }
    let (ep, m) = eq.map_or((std::ptr::null(), 0), |p| (p.as_ptr(), p.len()));
    ok(unsafe { g_round(ptrs.as_ptr(), tabs.len() as i32, half as u64, tc.as_ptr(), tc.len() as i32, mask, ep, m as i32, out.as_mut_ptr()) }, "round");
    out
}
/// out[x] = tbl[(x >> sh) mod len].
pub fn tab(n: usize, tbl: &[E], sh: usize) -> Buf<E> {
    assert!(tbl.len().is_power_of_two());
    let o = Buf::new(1 << n);
    ok(unsafe { g_tab(o.at(0), o.n as u64, tbl.as_ptr(), tbl.len() as u64, sh as i32) }, "tab");
    o
}
/// 1 at the listed positions, 0 elsewhere.
pub fn hot(n: usize, at: impl Iterator<Item = usize>) -> Buf<E> {
    let o = Buf::<E>::new(1 << n);
    zero(&o);
    for x in at {
        assert!(x < o.n);
        ok(unsafe { g_put(o.at(x) as *mut c_void, &E::ONE as *const E as *const c_void, 16) }, "put");
    }
    o
}
/// `Ctx::fold_tab` on the GPU.
pub fn fold_tab(n: usize, tb: usize, sq: &[E], di: &[E], c: E) -> Buf<E> {
    assert!(sq.len() == n - 1 && di.len() == n - 1 - tb);
    let o = Buf::new(1 << n);
    ok(unsafe { g_fold_tab(o.at(0), o.n as u64, tb as i32, (n - 2 * tb) as i32, sq.as_ptr(), di.as_ptr(), &E16(c)) }, "fold_tab");
    o
}
/// w[off + y] += the weights of claims (scale, padded point) on a folded tensor's entry base + y
/// of its squares (part 0) or diagonals (part 1).
pub fn fold_claims(w: &Buf<E>, off: usize, bits: usize, base: usize, tb: usize, part: usize, list: &[(E, &[E])]) {
    assert!(off + (1 << bits) <= w.n);
    let n = list[0].1.len();
    assert!(list.iter().all(|c| c.1.len() == n) && base + (1 << bits) <= 1 << (n - 1 - if part == 1 { tb } else { 0 }));
    let pts: Vec<E> = list.iter().flat_map(|c| c.1.iter().copied()).collect();
    let sc: Vec<E> = list.iter().map(|c| c.0).collect();
    ok(unsafe { g_fold_claims(w.at(off), 1 << bits, base as u64, tb as i32, (n - 2 * tb) as i32, part as i32, sc.len() as i32, pts.as_ptr(), sc.as_ptr()) }, "fold_claims");
}
/// SAFETY for the raw-pointer functions below: pointers come from `Data::dev` or `Buf::at`, and
/// the shapes are the tensors' own.
pub fn eval(f: *const F, pt: &[E]) -> E {
    let mut o = E::ZERO;
    ok(unsafe { g_eval(f, pt.len() as i32, pt.as_ptr(), &mut o) }, "eval");
    o
}
/// `eval` of several tensors of one size at one point.
pub fn evals(f: &[*const F], pt: &[E]) -> Vec<E> {
    let mut o = vec![E::ZERO; f.len()];
    ok(unsafe { g_evals(f.as_ptr(), f.len() as i32, pt.len() as i32, pt.as_ptr(), o.as_mut_ptr()) }, "evals");
    o
}
/// out[y] = sum_i e[i] p[gather(y) + (i << sb)], y < 2^nb.
pub fn contract(s: Src, nb: usize, sb: usize, e: &[E]) -> Vec<E> {
    let mut o = vec![E::ZERO; 1 << nb];
    ok(unsafe { g_contract(&s, 1 << nb, sb as i32, e.len() as u64, e.as_ptr(), o.as_mut_ptr()) }, "contract");
    o
}
pub fn score(q: *const F, k: *const F, tb: usize, db: usize, dhb: usize) -> Buf<E> {
    let o = Buf::new(1 << (2 * tb + db - dhb));
    ok(unsafe { g_score(q, k, o.at(0), tb as i32, db as i32, dhb as i32) }, "score");
    o
}
pub fn mixed(ex: *const F, v: *const F, tb: usize, db: usize, dhb: usize) -> Buf<E> {
    let o = Buf::new(1 << (tb + db));
    ok(unsafe { g_mixed(ex, v, o.at(0), tb as i32, db as i32, dhb as i32) }, "mixed");
    o
}

// ------------------------------------------------------------------ witness

#[repr(C)]
struct LnC {
    tb: i32,
    db: i32,
    dr: i32,
    mln: i32,
    kln: i32,
    eps: i64,
}
#[repr(C)]
struct AttC {
    tb: i32,
    db: i32,
    dhb: i32,
    ks: i32,
    ky: i32,
    pr: i32,
    hcov: i32,
    denpad: i32,
}

/// `Model::forward`, `build_w1` and `pack` on the GPU: the padded witness and virtual tensors, then
/// the packed ones. `wt` holds the weights. Refuses what the CPU version refuses.
pub fn witness(m: &crate::model::Model, sp: &crate::ctx::Spec, wt: &Buf<F>, toks: &[usize]) -> Result<(Buf<F>, Buf<F>, Buf<F>, Buf<F>), String> {
    use crate::ctx::{LimbSrc, RANGE, RB, Shape, VT, View, W1, WT, device_src};
    let c = &m.cfg;
    let (tb, db, fb, hb) = (c.t_bits, c.d_bits, c.f_bits, c.h_bits());
    // the kernels read 2^tb token ids and index the embedding by them
    crate::protocol::check_window(m, toks)?;
    let w1 = Buf::<F>::new(sp.size(W1));
    let vt = Buf::<F>::new(sp.size(VT));
    let w1p = Buf::<F>::new(sp.packed_size(W1));
    let vtp = Buf::<F>::new(sp.packed_size(VT));
    zero(&w1);
    zero(&w1p);
    let p = |n: &str| -> *mut F {
        let d = &sp.tensors[sp.id(n)];
        [wt, &w1, &vt][d.commit].at(d.off)
    };
    let view = |v: &View, k: E| device_src(&v.map, p(&sp.tensors[v.t].name), k);
    let field = |v: &[i64]| -> Vec<F> { v.iter().map(|&x| F::from_i64(x)).collect() };
    let ex = Buf::from(&field(&m.ex));
    // f64 matmuls are exact: |a| < 2^16, at most 2^12 terms, |W| < 2^24 (`weights_match`)
    assert!(m.gt.iter().flatten().all(|x| x.unsigned_abs() < 1 << 16));
    let t32: Vec<u32> = toks.iter().map(|&t| t as u32).collect();
    let ln = LnC { tb: tb as i32, db: db as i32, dr: c.d_real as i32, mln: c.m_ln as i32, kln: c.k_ln as i32, eps: c.eps };
    let act = 1u64 << (tb + db);
    let i = |x: usize| x as i32;
    // SAFETY: every pointer is a tensor of the shape its kernel uses
    unsafe {
        ok(g_bad_reset(), "bad_reset");
        ok(g_embed(p("E"), p("Pe"), t32.as_ptr(), p("x0"), i(tb), i(db)), "embed");
        let layernorm = |x: &str, n: &str| {
            let o: Vec<*mut F> = ["mu", "rmu", "V", "sigma", "e1", "Rc", "rho2", "w", "rw"].iter().map(|s| p(&format!("{n}.{s}"))).collect();
            ok(g_layernorm(p(x), o.as_ptr(), &ln), "layernorm");
        };
        let matmul = |a: &str, w: &str, b: &str, y: &str, kb: usize, nb: usize, k: u32, bits: i32| {
            ok(g_matmul(p(a), p(w), p(b), p(y), p(&format!("{y}.r")), i(tb), i(kb), i(nb), k as i32, bits), "matmul");
        };
        for l in 0..c.layers {
            let s = &m.shifts[l];
            let n = |x: &str| format!("l{l}.{x}");
            layernorm(&format!("x{l}"), &n("ln1"));
            for (y, w, b, k) in [("q", "Wq", "bq", s.kq), ("k", "Wk", "bk", s.kk), ("v", "Wv", "bv", s.kv)] {
                matmul(&n("ln1.w"), &n(w), &n(b), &n(y), db, db, k, 16);
            }
            let o: Vec<*mut F> = ["u", "rs", "o", "ex", "mx", "den", "R", "rR", "y", "y.r"].iter().map(|x| p(&n(x))).collect();
            let ac = AttC { tb: i(tb), db: i(db), dhb: i(db - hb), ks: s.ks as i32, ky: s.ky as i32, pr: c.pr as i32, hcov: i(c.h_cov()), denpad: crate::model::DEN_PAD as i32 };
            ok(g_attention(p(&n("q")), p(&n("k")), p(&n("v")), ex.at(0), o.as_ptr(), &ac), "attention");
            matmul(&n("y"), &n("Wo"), &n("bo"), &n("ao"), db, db, s.ko, 22);
            ok(g_addx(p(&format!("x{l}")), p(&n("ao")), p(&n("xm")), act), "add");
            layernorm(&n("xm"), &n("ln2"));
            matmul(&n("ln2.w"), &n("Wf"), &n("bf"), &n("h"), db, fb, s.kf, 16);
            let gt = Buf::from(&field(&m.gt[l]));
            ok(g_lut(p(&n("h")), gt.at(0), p(&n("g")), 1 << (tb + fb)), "gelu");
            matmul(&n("g"), &n("Wp"), &n("bp"), &n("mo"), fb, db, s.kp, 22);
            ok(g_addx(p(&n("xm")), p(&n("mo")), p(&format!("x{}", l + 1)), act), "add");
        }
        prof("witness: layers");
        layernorm(&format!("x{}", c.layers), "lnf");
        let r0 = c.chk_start();
        let ys: Vec<u32> = (0..1usize << c.chk_bits).map(|j| t32[r0 + j + 1]).collect();
        let d = Buf::<F>::new(1 << (c.v_bits + c.chk_bits));
        ok(g_logits(p("lnf.w").add(r0 << db), p("Wh"), p("bh"), ys.as_ptr(), p("g"), d.at(0), i(c.chk_bits), i(c.v_bits), i(db), c.v_real as u64, c.v_cov() as u64, c.big), "logits");
        prof("witness: logits");
        for lb in &sp.limbs {
            let (k0, src): (F, Vec<Src>) = match &lb.src {
                LimbSrc::Aux(_) => (F::ZERO, vec![device_src(&(0..lb.space).collect::<Vec<_>>(), d.at(0), E::ONE)]),
                LimbSrc::Lin(l) => (l.c, l.terms.iter().map(|(k, v)| view(v, E::from_f(*k))).collect()),
            };
            let o: Vec<*mut F> = lb.limbs.iter().map(|&t| p(&sp.tensors[t].name)).collect();
            ok(g_limbs(k0, src.as_ptr(), src.len() as i32, 1 << lb.space, RB as i32, o.len() as i32, o.as_ptr()), "limbs");
        }
        prof("witness: limbs");
        let cnt: Vec<Buf<u32>> = sp.tables.iter().map(|t| { let b = Buf::new(1 << t.bits); zero(&b); b }).collect();
        let t1: Vec<Buf<F>> = sp.tables.iter().map(|t| Buf::from(&t.cols[1])).collect();
        let mults: Vec<usize> = sp.tables.iter().map(|t| t.mult).collect();
        for (i, d) in sp.tensors.iter().enumerate().filter(|(i, d)| d.commit != WT && !mults.contains(i)) {
            let dst = if d.commit == W1 { &w1p } else { &vtp };
            for (k, part) in d.parts.iter().enumerate() {
                for b in &part.blocks {
                    assert!(b.off + (1 << b.bits) <= dst.n);
                    match d.shape {
                        Shape::Trim { s, t, .. } => {
                            // block bits: s low ones, the rest above the trimmed ones, then the free trimmed ones
                            let (low, e) = (part.low(), b.bits - part.low());
                            let mut src = device_src(&[], p(&sp.tensors[i].name).add(b.c0 << s), E::ONE);
                            for (from, to, len) in [(0, 0, s), (s, s + t, low - s), (low, s, e)] {
                                if len > 0 {
                                    src.r[src.nr as usize] = Run { s: from as u32, d: to as u32, m: (1 << len) - 1 };
                                    src.nr += 1;
                                }
                            }
                            ok(g_pack(&src, dst.at(b.off), 1 << b.bits), "pack");
                        }
                        Shape::Fold { tb, .. } => ok(g_pack_fold(p(&d.name), dst.at(b.off), 1 << b.bits, (b.c0 << part.low()) as u64, tb as i32, k as i32), "pack_fold"),
                    }
                }
            }
        }
        prof("witness: pack");
        for pl in &crate::ctx::merged_layout(sp).0 {
            let lk = &sp.lookups[pl.lookup];
            assert_eq!(lk.cols.len(), 2);
            let id: Vec<usize> = (0..pl.bits).collect();
            let s: Vec<Vec<Src>> = lk.cols.iter().map(|l| l.terms.iter().map(|(k, v)| {
                let d = &sp.tensors[v.t];
                device_src(&id, [wt, &w1p, &vtp][d.commit].at(d.parts[pl.part].blocks[pl.block].off), E::from_f(*k))
            }).collect()).collect();
            let rng = if lk.table == RANGE { assert!(s[0].is_empty()); lk.cols[0].c.0 as i32 } else { -1 };
            let rows = 1u64 << sp.tables[lk.table].bits;
            ok(g_hist(lk.cols[0].c, s[0].as_ptr(), s[0].len() as i32, lk.cols[1].c, s[1].as_ptr(), s[1].len() as i32, rng, t1[lk.table].at(0), rows, 1 << pl.bits, cnt[lk.table].at(0)), "hist");
        }
        for (t, b) in sp.tables.iter().zip(&cnt) {
            let d = &sp.tensors[t.mult];
            ok(g_widen(b.at(0), p(&d.name), b.n as u64), "widen");
            ok(g_widen(b.at(0), w1p.at(d.parts[0].blocks[0].off), b.n as u64), "widen");
        }
        prof("witness: multiplicities");
        let mut bad = 0;
        ok(g_bad(&mut bad), "bad");
        if bad > 0 {
            return Err(format!("the integer model refuses this request: {bad} range or lookup conditions fail (a value out of range, or a reply token that is not the top choice)"));
        }
    }
    Ok((w1, vt, w1p, vtp))
}
