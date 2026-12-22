//! The integer GPT-2 (same function as py/intmodel.py, on padded power-of-two shapes) and the
//! witness its forward pass produces. Padded entries of weights are zero; padded heads are the
//! padded columns of the q, k, v matrices.

use rayon::prelude::*;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct Cfg {
    pub t_bits: usize,
    pub d_real: usize,
    pub d_bits: usize,
    pub dh_bits: usize,
    pub f_bits: usize,
    pub v_real: usize,
    pub v_bits: usize,
    pub layers: usize,
    pub prompt: usize,
    pub chk_bits: usize,
    // constants
    pub sx: u32,
    pub m_ln: u32,
    pub k_ln: u32,
    pub pr: u32,
    pub eps: i64,
    pub big: i64,
}

impl Cfg {
    pub fn gpt2() -> Cfg {
        Cfg {
            t_bits: 10,
            d_real: 768,
            d_bits: 10,
            dh_bits: 6,
            f_bits: 12,
            v_real: 50257,
            v_bits: 16,
            layers: 12,
            prompt: 512,
            chk_bits: 9,
            sx: 8,
            m_ln: 30,
            k_ln: 16,
            pr: 36,
            eps: 503,
            big: 1 << 45,
        }
    }
    pub fn tiny() -> Cfg {
        Cfg {
            t_bits: 4,
            // 6 of 8 heads used, so that every kind of trimmed tensor occurs
            d_real: 24,
            d_bits: 5,
            dh_bits: 2,
            f_bits: 6,
            v_real: 50,
            v_bits: 6,
            layers: 2,
            prompt: 8,
            chk_bits: 3,
            sx: 8,
            m_ln: 30,
            k_ln: 16,
            pr: 36,
            eps: 503,
            big: 1 << 45,
        }
    }
    pub fn t(&self) -> usize {
        1 << self.t_bits
    }
    pub fn dp(&self) -> usize {
        1 << self.d_bits
    }
    pub fn fp(&self) -> usize {
        1 << self.f_bits
    }
    pub fn vp(&self) -> usize {
        1 << self.v_bits
    }
    pub fn dh(&self) -> usize {
        1 << self.dh_bits
    }
    pub fn h_bits(&self) -> usize {
        self.d_bits - self.dh_bits
    }
    pub fn hp(&self) -> usize {
        1 << self.h_bits()
    }
    /// Used MLP neurons: three quarters of the padded size, in GPT-2 and in the tiny model.
    pub fn f_real(&self) -> usize {
        self.fp() / 4 * 3
    }
    /// How the pairs of heads (2p, 2p + 1) are trimmed: see `ctx::Shape::Fold`.
    pub fn pair_trim(&self) -> (usize, usize) {
        crate::ctx::trim(self.h_bits() - 1, self.d_real.div_ceil(self.dh()).div_ceil(2))
    }
    /// Heads whose attention entries are stored; the others hold constants.
    pub fn h_cov(&self) -> usize {
        let (t, m) = self.pair_trim();
        2 * (m << (self.h_bits() - 1 - t))
    }
    /// Vocabulary entries whose logit gap is stored; the others hold 0.
    pub fn v_cov(&self) -> usize {
        let (t, m) = crate::ctx::trim(self.v_bits, self.v_real);
        m << (self.v_bits - t)
    }
    pub fn chk_start(&self) -> usize {
        self.prompt - 1
    }
}

#[derive(Clone, Debug, Default)]
pub struct Shifts {
    pub kq: u32,
    pub kk: u32,
    pub kv: u32,
    pub ks: u32,
    pub ky: u32,
    pub ko: u32,
    pub kf: u32,
    pub kp: u32,
}

pub struct Model {
    pub cfg: Cfg,
    pub shifts: Vec<Shifts>,
    /// Committed weights by name, padded (see `weight_shapes`).
    pub w: HashMap<String, Vec<i64>>,
    /// Public tables: EX (2^16) and per-layer GELU tables l{l}.GT (2^16, key h + 2^15).
    pub ex: Vec<i64>,
    pub gt: Vec<Vec<i64>>,
}

/// (name, bits) of every committed weight tensor, in commitment order.
pub fn weight_shapes(c: &Cfg) -> Vec<(String, usize)> {
    let (d, f) = (c.d_bits, c.f_bits);
    let mut v = vec![];
    for l in 0..c.layers {
        for n in ["Wq", "Wk", "Wv", "Wo"] {
            v.push((format!("l{l}.{n}"), 2 * d));
        }
        for n in ["bq", "bk", "bv", "bo", "bp"] {
            v.push((format!("l{l}.{n}"), d));
        }
        v.push((format!("l{l}.Wf"), d + f));
        v.push((format!("l{l}.bf"), f));
        v.push((format!("l{l}.Wp"), d + f));
    }
    v.push(("E".into(), c.v_bits + d));
    v.push(("Pe".into(), c.t_bits + d));
    v.push(("Wh".into(), c.v_bits + d));
    v.push(("bh".into(), c.v_bits));
    v
}

pub fn rq(a: i64, k: u32) -> i64 {
    (a + (1i64 << (k - 1))).div_euclid(1i64 << k)
}

fn isqrt(a: i64) -> i64 {
    let mut r = (a as f64).sqrt() as i64;
    while r * r > a {
        r -= 1;
    }
    while (r + 1) * (r + 1) <= a {
        r += 1;
    }
    r
}

/// Exact integer matmul through f64: a (n x k) times b (k x m), row-major.
pub fn mm(a: &[i64], b: &[i64], n: usize, k: usize, m: usize) -> Vec<i64> {
    let ma = a.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0) as f64;
    let mb = b.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0) as f64;
    assert!(ma * mb * (k as f64) < 9.0e15, "matmul exceeds f64 exact range");
    let af: Vec<f64> = a.iter().map(|&x| x as f64).collect();
    let bf: Vec<f64> = b.iter().map(|&x| x as f64).collect();
    let mut c = vec![0f64; n * m];
    // split rows across threads
    let rows = 64.max(n / rayon::current_num_threads().max(1));
    c.par_chunks_mut(rows * m).enumerate().for_each(|(ci, cc)| {
        let r0 = ci * rows;
        let nr = cc.len() / m;
        unsafe {
            matrixmultiply::dgemm(
                nr,
                k,
                m,
                1.0,
                af[r0 * k..].as_ptr(),
                k as isize,
                1,
                bf.as_ptr(),
                m as isize,
                1,
                0.0,
                cc.as_mut_ptr(),
                m as isize,
                1,
            )
        }
    });
    c.into_iter().map(|x| x.round() as i64).collect()
}

fn transpose(a: &[i64], r: usize, c: usize) -> Vec<i64> {
    let mut t = vec![0; r * c];
    for i in 0..r {
        for j in 0..c {
            t[j * r + i] = a[i * c + j];
        }
    }
    t
}

pub type Tensors = HashMap<String, Vec<i64>>;

pub struct Refuse(pub String);

/// Softmax denominator of the heads whose attention entries are not stored (`Cfg::h_cov`).
pub const DEN_PAD: i64 = 1 << 14;

fn range(name: &str, v: &[i64], lo: i64, hi: i64) -> Result<(), Refuse> {
    if let Some(x) = v.iter().find(|&&x| x < lo || x >= hi) {
        return Err(Refuse(format!("range condition {name}: {x} outside [{lo}, {hi})")));
    }
    Ok(())
}

impl Model {
    /// Layer norm over rows of x (T x Dp, real columns < d_real); records its witness under `p`.
    fn layernorm(&self, x: &[i64], p: &str, out: &mut Tensors) -> Result<Vec<i64>, Refuse> {
        let c = &self.cfg;
        let (t, dp, dr) = (c.t(), c.dp(), c.d_real as i64);
        let mut mu = vec![0; t];
        let mut rmu = vec![0; t];
        let mut vv = vec![0; t];
        let mut sg = vec![0; t];
        let mut e1 = vec![0; t];
        let mut rc = vec![0; t];
        let mut r2 = vec![0; t];
        let mut w = vec![0; t * dp];
        let mut rw = vec![0; t * dp];
        let half = 1i64 << (c.k_ln - 1);
        for i in 0..t {
            let row = &x[i * dp..(i + 1) * dp];
            let s: i64 = row[..c.d_real].iter().sum();
            mu[i] = (s + dr / 2).div_euclid(dr);
            rmu[i] = s + dr / 2 - dr * mu[i];
            let v: i128 = row[..c.d_real].iter().map(|&a| ((a - mu[i]) as i128).pow(2)).sum();
            if v >= 1 << 60 {
                return Err(Refuse(format!("{p}: variance {v}")));
            }
            vv[i] = v as i64;
            sg[i] = isqrt(vv[i] + c.eps);
            e1[i] = vv[i] + c.eps - sg[i] * sg[i];
            rc[i] = (1i64 << c.m_ln) / sg[i];
            r2[i] = (1i64 << c.m_ln) - rc[i] * sg[i];
            for k in 0..dp {
                let cv = if k < c.d_real { row[k] - mu[i] } else { 0 };
                let a = cv as i128 * rc[i] as i128;
                assert!(a.abs() < 1 << 60);
                let a = a as i64;
                w[i * dp + k] = rq(a, c.k_ln);
                rw[i * dp + k] = a + half - (w[i * dp + k] << c.k_ln);
            }
        }
        range(&format!("{p}.w"), &w, -(1 << 15), 1 << 15)?;
        range(&format!("{p}.mu"), &mu, -(1 << 21), 1 << 21)?;
        range(&format!("{p}.sigma"), &sg, 0, 1 << 28)?;
        range(&format!("{p}.Rc"), &rc, 0, 1 << 30)?;
        for (n, v) in [("mu", mu), ("rmu", rmu), ("V", vv), ("sigma", sg), ("e1", e1), ("Rc", rc), ("rho2", r2), ("w", w.clone()), ("rw", rw)] {
            out.insert(format!("{p}.{n}"), v);
        }
        Ok(w)
    }

    /// y = rq(a W + b, k), recording y and its remainder under `name`. a: T x kin, W: kin x n.
    fn rq_matmul(&self, a: &[i64], wn: &str, bn: &str, kin: usize, n: usize, k: u32, name: &str, out: &mut Tensors) -> Vec<i64> {
        let t = self.cfg.t();
        let acc = mm(a, &self.w[wn], t, kin, n);
        let b = &self.w[bn];
        let half = 1i64 << (k - 1);
        let mut y = vec![0; t * n];
        let mut r = vec![0; t * n];
        for i in 0..t {
            for j in 0..n {
                let s = acc[i * n + j] + b[j];
                y[i * n + j] = rq(s, k);
                r[i * n + j] = s + half - (y[i * n + j] << k);
            }
        }
        out.insert(name.to_string(), y.clone());
        out.insert(format!("{name}.r"), r);
        y
    }

    /// The forward pass over a full window of T tokens; returns the witness tensors.
    pub fn forward(&self, toks: &[usize]) -> Result<Tensors, Refuse> {
        let (mut out, wf) = self.layers(toks)?;
        self.logits(toks, &wf, &mut out)?;
        Ok(out)
    }

    /// All layers and the final norm; returns the witness so far and the final norm's output.
    pub fn layers(&self, toks: &[usize]) -> Result<(Tensors, Vec<i64>), Refuse> {
        let c = &self.cfg;
        let (t, dp, fp, dh, hp) = (c.t(), c.dp(), c.fp(), c.dh(), c.hp());
        assert_eq!(toks.len(), t);
        let mut out: Tensors = HashMap::new();
        let mut x = vec![0i64; t * dp];
        for i in 0..t {
            for k in 0..dp {
                x[i * dp + k] = self.w["E"][toks[i] * dp + k] + self.w["Pe"][i * dp + k];
            }
        }
        out.insert("x0".into(), x.clone());
        for l in 0..c.layers {
            let s = &self.shifts[l];
            let p = format!("l{l}");
            range(&format!("{p}.x"), &x, -(1 << 21), 1 << 21)?;
            let w = self.layernorm(&x, &format!("{p}.ln1"), &mut out)?;
            let q = self.rq_matmul(&w, &format!("{p}.Wq"), &format!("{p}.bq"), dp, dp, s.kq, &format!("{p}.q"), &mut out);
            let kk = self.rq_matmul(&w, &format!("{p}.Wk"), &format!("{p}.bk"), dp, dp, s.kk, &format!("{p}.k"), &mut out);
            let v = self.rq_matmul(&w, &format!("{p}.Wv"), &format!("{p}.bv"), dp, dp, s.kv, &format!("{p}.v"), &mut out);
            for (n, a) in [("q", &q), ("k", &kk), ("v", &v)] {
                range(&format!("{p}.{n}"), a, -(1 << 15), 1 << 15)?;
            }
            // attention, layout [h][i][j]
            let na = hp * t * t;
            let mut u = vec![0i64; na];
            let mut rs = vec![0i64; na];
            let mut o = vec![0i64; na];
            let mut ex = vec![0i64; na];
            let mut mx = vec![0i64; hp * t];
            let mut z = vec![0i64; t * dp];
            let ks = s.ks;
            let res: Vec<_> = (0..hp)
                .into_par_iter()
                .map(|h| {
                    let qh: Vec<i64> = (0..t).flat_map(|i| q[i * dp + h * dh..i * dp + (h + 1) * dh].to_vec()).collect();
                    let kh: Vec<i64> = (0..t).flat_map(|j| kk[j * dp + h * dh..j * dp + (h + 1) * dh].to_vec()).collect();
                    let vh: Vec<i64> = (0..t).flat_map(|j| v[j * dp + h * dh..j * dp + (h + 1) * dh].to_vec()).collect();
                    let acc = mm(&qh, &transpose(&kh, t, dh), t, dh, t);
                    let mut u = vec![0i64; t * t];
                    let mut rs = vec![0i64; t * t];
                    let mut o = vec![0i64; t * t];
                    let mut mx = vec![0i64; t];
                    // heads that are not stored hold zeros, as do entries above the diagonal
                    for i in if h < c.h_cov() { 0..t } else { 0..0 } {
                        let row = &acc[i * t..(i + 1) * t];
                        let (mut bj, mut bm) = (0, row[0]);
                        for (j, &a) in row.iter().enumerate().take(i + 1) {
                            if a > bm {
                                bm = a;
                                bj = j;
                            }
                        }
                        mx[i] = bm;
                        o[i * t + bj] = 1;
                        for j in 0..t {
                            if j <= i {
                                let dlt = bm - row[j];
                                u[i * t + j] = dlt >> ks;
                                rs[i * t + j] = dlt - (u[i * t + j] << ks);
                            }
                        }
                    }
                    (h, acc, u, rs, o, mx, vh)
                })
                .collect();
            let mut den = vec![0i64; hp * t];
            let mut rr = vec![0i64; hp * t];
            let mut rrr = vec![0i64; hp * t];
            let mut ywide = vec![0i128; t * dp];
            for (h, _acc, uh, rsh, oh, mxh, vh) in res {
                if let Some(&bad) = uh.iter().find(|&&x| !(0..65536).contains(&x)) {
                    return Err(Refuse(format!("range condition {p}.u: {bad}")));
                }
                let exh: Vec<i64> = uh.iter().enumerate().map(|(x, &a)| if h < c.h_cov() && x % t <= x / t { self.ex[a as usize] } else { 0 }).collect();
                let zh = mm(&exh, &vh, t, t, dh);
                for i in 0..t {
                    let dn: i64 = if h < c.h_cov() { exh[i * t..(i + 1) * t].iter().sum() } else { DEN_PAD };
                    den[h * t + i] = dn;
                    rr[h * t + i] = (1i64 << c.pr) / dn;
                    rrr[h * t + i] = (1i64 << c.pr) - rr[h * t + i] * dn;
                    for cc in 0..dh {
                        z[i * dp + h * dh + cc] = zh[i * dh + cc];
                        ywide[i * dp + h * dh + cc] = zh[i * dh + cc] as i128 * rr[h * t + i] as i128;
                    }
                }
                let o0 = h * t * t;
                u[o0..o0 + t * t].copy_from_slice(&uh);
                rs[o0..o0 + t * t].copy_from_slice(&rsh);
                o[o0..o0 + t * t].copy_from_slice(&oh);
                ex[o0..o0 + t * t].copy_from_slice(&exh);
                mx[h * t..(h + 1) * t].copy_from_slice(&mxh);
            }
            let half = 1i128 << (s.ky - 1);
            let mut y = vec![0i64; t * dp];
            let mut ry = vec![0i64; t * dp];
            for i in 0..t * dp {
                let a = ywide[i];
                assert!(a.abs() < 1 << 62);
                let yy = (a + half).div_euclid(1i128 << s.ky);
                y[i] = yy as i64;
                ry[i] = (a + half - (yy << s.ky)) as i64;
            }
            range(&format!("{p}.y"), &y, -(1 << 15), 1 << 15)?;
            for (n, val) in [("u", u), ("rs", rs), ("o", o), ("ex", ex), ("mx", mx), ("den", den), ("R", rr), ("rR", rrr), ("y", y.clone()), ("y.r", ry)] {
                out.insert(format!("{p}.{n}"), val);
            }
            let ao = self.rq_matmul(&y, &format!("{p}.Wo"), &format!("{p}.bo"), dp, dp, s.ko, &format!("{p}.ao"), &mut out);
            range(&format!("{p}.ao"), &ao, -(1 << 21), 1 << 21)?;
            for i in 0..t * dp {
                x[i] += ao[i];
            }
            out.insert(format!("{p}.xm"), x.clone());
            range(&format!("{p}.xm"), &x, -(1 << 21), 1 << 21)?;
            let w2 = self.layernorm(&x, &format!("{p}.ln2"), &mut out)?;
            let hh = self.rq_matmul(&w2, &format!("{p}.Wf"), &format!("{p}.bf"), dp, fp, s.kf, &format!("{p}.h"), &mut out);
            range(&format!("{p}.h"), &hh, -(1 << 15), 1 << 15)?;
            let g: Vec<i64> = hh.iter().map(|&a| self.gt[l][(a + (1 << 15)) as usize]).collect();
            out.insert(format!("{p}.g"), g.clone());
            let mo = self.rq_matmul(&g, &format!("{p}.Wp"), &format!("{p}.bp"), fp, dp, s.kp, &format!("{p}.mo"), &mut out);
            range(&format!("{p}.mo"), &mo, -(1 << 21), 1 << 21)?;
            for i in 0..t * dp {
                x[i] += mo[i];
            }
            out.insert(format!("x{}", l + 1), x.clone());
        }
        range("xf", &x, -(1 << 21), 1 << 21)?;
        let wf = self.layernorm(&x, "lnf", &mut out)?;
        Ok((out, wf))
    }

    fn logit_fn<'a>(&'a self, wf: &'a [i64], row: usize) -> impl Fn(usize) -> i64 + 'a {
        let dp = self.cfg.dp();
        move |v: usize| {
            let a: i64 = (0..dp).map(|k| wf[row * dp + k] * self.w["Wh"][v * dp + k]).sum();
            a + self.w["bh"][v] - if v >= self.cfg.v_real { self.cfg.big } else { 0 }
        }
    }

    /// The top token after row `row` (first arg-max).
    pub fn top(&self, wf: &[i64], row: usize) -> usize {
        let lg = self.logit_fn(wf, row);
        (0..self.cfg.vp()).max_by_key(|&v| (lg(v), std::cmp::Reverse(v))).unwrap()
    }

    fn logits(&self, toks: &[usize], wf: &[i64], out: &mut Tensors) -> Result<(), Refuse> {
        let c = &self.cfg;
        let dp = c.dp();
        // logits of the checked rows: [i'][v], i' < 2^chk_bits, row chk_start + i'
        let (nc, vp) = (1usize << c.chk_bits, c.vp());
        let r0 = c.chk_start();
        let wsel = &wf[r0 * dp..(r0 + nc) * dp];
        let wh_t = transpose(&self.w["Wh"], vp, dp);
        let acc = mm(wsel, &wh_t, nc, dp, vp);
        let mut gsel = vec![0i64; nc];
        let mut d = vec![0i64; nc * vp];
        for ip in 0..nc {
            let y = toks[r0 + ip + 1];
            let lg = |v: usize| acc[ip * vp + v] + self.w["bh"][v] - if v >= c.v_real { c.big } else { 0 };
            let best = (0..vp).max_by_key(|&v| (lg(v), std::cmp::Reverse(v))).unwrap();
            if best != y && !crate::sumcheck::lenient() {
                return Err(Refuse(format!("token at position {} is not the integer model's top choice ({best})", r0 + ip + 1)));
            }
            gsel[ip] = lg(y);
            for v in 0..c.v_cov() {
                d[ip * vp + v] = gsel[ip] - lg(v) - (v < y) as i64;
            }
        }
        if !crate::sumcheck::lenient() {
            range("d", &d, 0, 1 << 48)?;
        }
        out.insert("g".into(), gsel);
        out.insert("d".into(), d);
        Ok(())
    }

    /// Greedy reply by repeated prefill (small models only).
    pub fn greedy(&self, prompt: &[usize]) -> Result<Vec<usize>, Refuse> {
        let mut toks = prompt.to_vec();
        while toks.len() < self.cfg.t() {
            let n = toks.len();
            let mut win = toks.clone();
            win.resize(self.cfg.t(), 0);
            let (_, wf) = self.layers(&win)?;
            toks.push(self.top(&wf, n - 1));
        }
        Ok(toks[self.cfg.prompt..].to_vec())
    }
}

// ---------------------------------------------------------------- loading

pub fn load_gpt2(dir: &str) -> Model {
    let cfg = Cfg::gpt2();
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/model.json")).unwrap()).unwrap();
    let raw = std::fs::read(format!("{dir}/weights.bin")).unwrap();
    let all: Vec<i64> = raw.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect();
    let tens = &meta["tensors"];
    let get = |n: &str| -> (Vec<i64>, Vec<usize>) {
        let m = &tens[n];
        let off = m["offset"].as_u64().unwrap() as usize;
        let shape: Vec<usize> = m["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let n: usize = shape.iter().product();
        (all[off..off + n].to_vec(), shape)
    };
    let scal = |n: &str| get(n).0[0] as u32;
    let pad2 = |(a, s): (Vec<i64>, Vec<usize>), rb: usize, cb: usize| -> Vec<i64> {
        let (r, c) = (s[0], s[1]);
        let mut o = vec![0; 1 << (rb + cb)];
        for i in 0..r {
            o[i << cb..(i << cb) + c].copy_from_slice(&a[i * c..(i + 1) * c]);
        }
        o
    };
    let pad1 = |(a, _): (Vec<i64>, Vec<usize>), b: usize| -> Vec<i64> {
        let mut o = vec![0; 1 << b];
        o[..a.len()].copy_from_slice(&a);
        o
    };
    let (d, f) = (cfg.d_bits, cfg.f_bits);
    let mut w = HashMap::new();
    let mut shifts = vec![];
    let mut gt = vec![];
    for l in 0..cfg.layers {
        let p = format!("l{l}");
        for n in ["Wq", "Wk", "Wv", "Wo"] {
            w.insert(format!("{p}.{n}"), pad2(get(&format!("{p}.{n}")), d, d));
        }
        for n in ["bq", "bk", "bv", "bo", "bp"] {
            w.insert(format!("{p}.{n}"), pad1(get(&format!("{p}.{n}")), d));
        }
        w.insert(format!("{p}.Wf"), pad2(get(&format!("{p}.Wf")), d, f));
        w.insert(format!("{p}.bf"), pad1(get(&format!("{p}.bf")), f));
        w.insert(format!("{p}.Wp"), pad2(get(&format!("{p}.Wp")), f, d));
        gt.push(get(&format!("{p}.GT")).0);
        shifts.push(Shifts {
            kq: scal(&format!("{p}.kq")),
            kk: scal(&format!("{p}.kk")),
            kv: scal(&format!("{p}.kv")),
            ks: scal(&format!("{p}.ks")),
            ky: scal(&format!("{p}.ky")),
            ko: scal(&format!("{p}.ko")),
            kf: scal(&format!("{p}.kf")),
            kp: scal(&format!("{p}.kp")),
        });
    }
    w.insert("E".into(), pad2(get("E"), cfg.v_bits, d));
    w.insert("Pe".into(), pad2(get("Pe"), cfg.t_bits, d));
    w.insert("Wh".into(), pad2(get("Wh"), cfg.v_bits, d));
    w.insert("bh".into(), pad1(get("bh"), cfg.v_bits));
    let ex = get("EX").0;
    Model { cfg, shifts, w, ex, gt }
}

/// A small random model for tests (weights from a fixed LCG).
pub fn tiny_model(seed: u64) -> Model {
    let cfg = Cfg::tiny();
    let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut rnd = |a: i64| {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 33) % (2 * a as u64 + 1)) as i64 - a
    };
    let mut w = HashMap::new();
    let (dp, fp) = (cfg.dp(), cfg.fp());
    let dr = cfg.d_real;
    let fr = fp * 3 / 4;
    for (name, bits) in weight_shapes(&cfg) {
        let n = 1usize << bits;
        let mut v = vec![0i64; n];
        let short = name.rsplit('.').next().unwrap().to_string();
        for (idx, x) in v.iter_mut().enumerate() {
            let (lo, hi) = (idx % dp, idx / dp);
            *x = match short.as_str() {
                "Wq" | "Wk" | "Wv" | "Wo" => {
                    if idx % dp < dr && idx / dp < dr { rnd(2000) } else { 0 }
                }
                "Wf" => {
                    let (n_, k_) = (idx % fp, idx / fp);
                    if n_ < fr && k_ < dr { rnd(2000) } else { 0 }
                }
                "Wp" => {
                    let (n_, k_) = (idx % dp, idx / dp);
                    if n_ < dr && k_ < fr { rnd(2000) } else { 0 }
                }
                "bq" | "bk" | "bv" | "bo" | "bp" => {
                    if idx < dr { rnd(1 << 20) } else { 0 }
                }
                "bf" => {
                    if idx < fr { rnd(1 << 20) } else { 0 }
                }
                "E" | "Wh" => {
                    if lo < dr && hi < cfg.v_real { rnd(if short == "E" { 3000 } else { 2000 }) } else { 0 }
                }
                "Pe" => {
                    if lo < dr { rnd(300) } else { 0 }
                }
                "bh" => {
                    if idx < cfg.v_real { rnd(1 << 20) } else { 0 }
                }
                _ => unreachable!("{name}"),
            };
        }
        w.insert(name, v);
    }
    let sh = Shifts { kq: 12, kk: 12, kv: 12, ks: 14, ky: 38, ko: 14, kf: 12, kp: 14 };
    let ex: Vec<i64> = (0..65536).map(|u| ((1u64 << 14) as f64 * (-(u as f64) / 64.0).exp()).round() as i64).collect();
    let gt1: Vec<i64> = (0..65536i64)
        .map(|c| {
            let x = (c - 32768) as f64 / 1024.0;
            (0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh()) * 1024.0).round() as i64
        })
        .collect();
    Model { cfg: cfg.clone(), shifts: vec![sh; cfg.layers], w, ex, gt: vec![gt1; cfg.layers] }
}
