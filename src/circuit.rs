//! The GPT-2 constraint system: which tensors are committed, which lookups and ranges hold, and
//! the checks (run identically by prover and verifier) that tie them to the integer model.
//!
//! Layouts (bit 0 least significant): activations T x Dp, index k + Dp i; rows, index i;
//! attention [h][i][j], index j + T i + T^2 h; row-head tensors, index i + T h; q/k/v columns
//! c + dh h. Logit-side tensors [i'][v], index v + Vp i', row i = prompt - 1 + i'.

use crate::ctx::*;
use crate::field::{E, F};
use crate::mle::{eq_eval, eq_index, eq_table, lt_const_eval};
use crate::model::{Cfg, Model, weight_shapes};
use crate::sumcheck::{Res, Tab, Term, check, eval_terms, term};
use rayon::prelude::*;

fn ef(k: i64) -> E {
    E::from_i64(k)
}
fn p2(k: u32) -> E {
    E::from_f(F::pow2(k))
}
fn halfs(n: usize) -> Vec<E> {
    vec![E::half(); n]
}
fn cat(a: &[E], b: &[E]) -> Vec<E> {
    [a, b].concat()
}
fn seq(a: usize, n: usize) -> Vec<usize> {
    (a..a + n).collect()
}

// ------------------------------------------------------------------ spec

pub fn spec(m: &Model) -> Spec {
    let c = &m.cfg;
    let (tb, db, fb, vb, hb, cb) = (c.t_bits, c.d_bits, c.f_bits, c.v_bits, c.h_bits(), c.chk_bits);
    let mut sp = Spec::new();
    assert_eq!(sp.table("range", range_table()), RANGE);
    sp.table("ex", vec![(0..1u64 << TB).map(F).collect(), m.ex.iter().map(|&x| F::from_i64(x)).collect()]);
    for l in 0..c.layers {
        sp.table(&format!("gelu{l}"), vec![(0..1u64 << TB).map(F).collect(), m.gt[l].iter().map(|&x| F::from_i64(x)).collect()]);
    }
    for (n, b) in weight_shapes(c) {
        sp.t(&n, b, WT);
    }
    let act = tb + db;
    // only the used columns, neurons, heads and vocabulary entries are stored
    let (dc, fc) = (cols(db, c.d_real), cols(fb, c.f_real()));
    let att = { let (t, m) = c.pair_trim(); Shape::Fold { tb, t, m } };
    sp.ts("x0", act, W1, dc, 0);
    for l in 0..c.layers {
        let p = format!("l{l}");
        let s = &m.shifts[l];
        ln_spec(&mut sp, c, &format!("{p}.ln1"));
        for (n, k) in [("q", s.kq), ("k", s.kk), ("v", s.kv)] {
            rq_spec(&mut sp, &format!("{p}.{n}"), act, k, 16, dc);
        }
        let na = 2 * tb + hb;
        for n in ["u", "o", "ex"] {
            sp.ts(&format!("{p}.{n}"), na, W1, att, 0);
        }
        // rs = [j <= i] (mx - acc - 2^ks u): determined, so virtual
        sp.ts(&format!("{p}.rs"), na, VT, att, 0);
        for n in ["mx", "den", "R", "rR"] {
            sp.t(&format!("{p}.{n}"), tb + hb, W1);
        }
        let (u, ex) = (sp.v(&format!("{p}.u")), sp.v(&format!("{p}.ex")));
        sp.lookup(&format!("{p}.ex"), 1, vec![Lin::of(u), Lin::of(ex)], na);
        let rs = sp.v(&format!("{p}.rs"));
        sp.range(&format!("{p}.rs"), Lin::of(rs), s.ks as usize, na);
        let (r, rr, den) = (sp.v(&format!("{p}.R")), sp.v(&format!("{p}.rR")), sp.v(&format!("{p}.den")));
        sp.range(&format!("{p}.R"), Lin::of(r), 23, tb + hb);
        sp.range(&format!("{p}.rR"), Lin::of(rr.clone()), 25, tb + hb);
        sp.range(&format!("{p}.den-rR"), Lin::of(den).add(-1, rr).cst(-1), 25, tb + hb);
        rq_spec(&mut sp, &format!("{p}.y"), act, s.ky, 16, dc);
        rq_spec(&mut sp, &format!("{p}.ao"), act, s.ko, 22, dc);
        sp.ts(&format!("{p}.xm"), act, W1, dc, 0);
        ln_spec(&mut sp, c, &format!("{p}.ln2"));
        rq_spec(&mut sp, &format!("{p}.h"), tb + fb, s.kf, 0, fc);
        sp.ts(&format!("{p}.g"), tb + fb, W1, fc, m.gt[l][1 << 15]);
        let (h, g) = (sp.v(&format!("{p}.h")), sp.v(&format!("{p}.g")));
        sp.lookup(&format!("{p}.gelu"), 2 + l, vec![Lin::of(h).cst(1 << 15), Lin::of(g)], tb + fb);
        rq_spec(&mut sp, &format!("{p}.mo"), act, s.kp, 22, dc);
        sp.ts(&format!("x{}", l + 1), act, W1, dc, 0);
    }
    ln_spec(&mut sp, c, "lnf");
    sp.t("g", cb, W1);
    sp.limbs("d", LimbSrc::Aux("d".into()), 48, vb + cb, cols(vb, c.v_real), F::ZERO);
    sp.finish();
    sp
}

/// Index bits 0 .. nb with `real` used values.
fn cols(nb: usize, real: usize) -> Shape {
    let (t, m) = trim(nb, real);
    Shape::Trim { s: nb - t, t, m }
}

/// y = rq(.., k) with y signed in `ybits` bits (0: no range, a lookup bounds it) and r in [0, 2^k).
fn rq_spec(sp: &mut Spec, y: &str, bits: usize, k: u32, ybits: usize, shape: Shape) {
    sp.ts(y, bits, W1, shape, 0);
    // the remainder is a w + b + 2^(k-1) - 2^k y: determined, so virtual
    // (unused columns have a w + b = 0)
    sp.ts(&format!("{y}.r"), bits, VT, shape, 1 << (k - 1));
    if ybits > 0 {
        let v = sp.v(y);
        sp.range(y, Lin::of(v).cst(1 << (ybits - 1)), ybits, bits);
    }
    let r = sp.v(&format!("{y}.r"));
    sp.range(&format!("{y}.r"), Lin::of(r), k as usize, bits);
}

fn ln_spec(sp: &mut Spec, c: &Cfg, p: &str) {
    let (tb, db) = (c.t_bits, c.d_bits);
    for n in ["mu", "rmu", "V", "sigma", "e1", "Rc", "rho2"] {
        sp.t(&format!("{p}.{n}"), tb, W1);
    }
    let dc = cols(db, c.d_real);
    sp.ts(&format!("{p}.w"), tb + db, W1, dc, 0);
    sp.ts(&format!("{p}.rw"), tb + db, VT, dc, 1 << (c.k_ln - 1));
    let v = |sp: &Spec, n: &str| sp.v(&format!("{p}.{n}"));
    let (rmu, mu, sg, e1, rc, r2) = (v(sp, "rmu"), v(sp, "mu"), v(sp, "sigma"), v(sp, "e1"), v(sp, "Rc"), v(sp, "rho2"));
    sp.range(&format!("{p}.rmu"), Lin::of(rmu.clone()), 16, tb);
    sp.range(&format!("{p}.rmu-top"), Lin::default().add(-1, rmu).cst(c.d_real as i64 - 1), 16, tb);
    sp.range(&format!("{p}.mu"), Lin::of(mu).cst(1 << 21), 22, tb);
    sp.range(&format!("{p}.sigma"), Lin::of(sg.clone()), 28, tb);
    sp.range(&format!("{p}.e1"), Lin::of(e1.clone()), 29, tb);
    sp.range(&format!("{p}.e2"), Lin::default().add(2, sg.clone()).add(-1, e1), 29, tb);
    sp.range(&format!("{p}.Rc"), Lin::of(rc), 30, tb);
    sp.range(&format!("{p}.rho2"), Lin::of(r2.clone()), 28, tb);
    sp.range(&format!("{p}.sigma-rho2"), Lin::of(sg).add(-1, r2).cst(-1), 28, tb);
    let (w, rw) = (v(sp, "w"), v(sp, "rw"));
    sp.range(&format!("{p}.w"), Lin::of(w).cst(1 << 15), 16, tb + db);
    sp.range(&format!("{p}.rw"), Lin::of(rw), c.k_ln as usize, tb + db);
}

// ------------------------------------------------------------------ prover folds

/// [t, H, dh] (rows of width dp) to head-major i64: out[(h t + i) dh + c].
fn head_major(x: &[F], t: usize, dp: usize, dh: usize) -> Vec<i64> {
    let hp = dp / dh;
    let mut out = vec![0i64; hp * t * dh];
    out.par_chunks_mut(t * dh).enumerate().for_each(|(h, o)| {
        for i in 0..t {
            for c in 0..dh {
                o[i * dh + c] = x[i * dp + h * dh + c].to_i64();
            }
        }
    });
    out
}

/// A table over n bits from a function of the index.
fn tab(n: usize, f: impl Fn(usize) -> E + Sync + Send) -> Vec<E> {
    (0..1usize << n).into_par_iter().map(f).collect()
}

/// [v = ys[i]] over [i][v].
fn hot_tab(cx: &Ctx, vb: usize, ys: &[usize]) -> Tab {
    let n = vb + ys.len().trailing_zeros() as usize;
    #[cfg(feature = "cuda")]
    if cx.on_gpu() {
        return Tab::D(crate::gpu::hot(n, ys.iter().enumerate().map(|(i, &y)| (i << vb) + y)));
    }
    let _ = cx;
    Tab::H(tab(n, |x| if x & ((1 << vb) - 1) == ys[x >> vb] { E::ONE } else { E::ZERO }))
}

// ------------------------------------------------------------------ checks

pub struct Pub<'a> {
    pub m: &'a Model,
    pub toks: &'a [usize],
}

pub fn constraints(ctx: &mut Ctx, pb: &Pub) -> Res<()> {
    let c = &pb.m.cfg;
    embed(ctx, pb)?;
    ctx.mark("constraints: embedding");
    for l in 0..c.layers {
        let p = format!("l{l}");
        let s = &pb.m.shifts[l];
        let act = c.t_bits + c.d_bits;
        layernorm(ctx, c, &format!("{p}.ln1"), &if l == 0 { "x0".into() } else { format!("x{l}") })?;
        for (n, w, b, k) in [("q", "Wq", "bq", s.kq), ("k", "Wk", "bk", s.kk), ("v", "Wv", "bv", s.kv)] {
            rq_matmul(ctx, c, &format!("{p}.ln1.w"), c.d_bits, &format!("{p}.{w}"), &format!("{p}.{b}"), &format!("{p}.{n}"), c.d_bits, k)?;
        }
        ctx.mark("constraints: ln1 + qkv");
        attention(ctx, c, &p, s.ks, s.ky)?;
        ctx.mark("constraints: attention");
        rq_matmul(ctx, c, &format!("{p}.y"), c.d_bits, &format!("{p}.Wo"), &format!("{p}.bo"), &format!("{p}.ao"), c.d_bits, s.ko)?;
        let xin = if l == 0 { "x0".to_string() } else { format!("x{l}") };
        residual(ctx, &format!("{p}.xm"), &xin, &format!("{p}.ao"), act)?;
        layernorm(ctx, c, &format!("{p}.ln2"), &format!("{p}.xm"))?;
        rq_matmul(ctx, c, &format!("{p}.ln2.w"), c.d_bits, &format!("{p}.Wf"), &format!("{p}.bf"), &format!("{p}.h"), c.f_bits, s.kf)?;
        rq_matmul(ctx, c, &format!("{p}.g"), c.f_bits, &format!("{p}.Wp"), &format!("{p}.bp"), &format!("{p}.mo"), c.d_bits, s.kp)?;
        residual(ctx, &format!("x{}", l + 1), &format!("{p}.xm"), &format!("{p}.mo"), act)?;
        ctx.mark("constraints: proj + ln2 + mlp");
    }
    layernorm(ctx, c, "lnf", &format!("x{}", c.layers))?;
    logits(ctx, pb)?;
    ctx.mark("constraints: final norm + logits");
    Ok(())
}

/// out = a + b at a random point.
fn residual(ctx: &mut Ctx, out: &str, a: &str, b: &str, n: usize) -> Res<()> {
    let z = ctx.rand(n);
    let vo = ctx.claim_n(out, &z)?;
    let va = ctx.claim_n(a, &z)?;
    let vb = ctx.claim_n(b, &z)?;
    check(vo == va + vb, &format!("residual {out}"))
}

/// x0 = E[tok] + Pe.
fn embed(ctx: &mut Ctx, pb: &Pub) -> Res<()> {
    let c = &pb.m.cfg;
    let (tb, db, vb) = (c.t_bits, c.d_bits, c.v_bits);
    let z = ctx.rand(db + tb);
    let (zk, zi) = z.split_at(db);
    let vx = ctx.claim_n("x0", &z)?;
    let vp = ctx.claim_n("Pe", &z)?;
    let eqi = eq_table(zi);
    let toks = pb.toks;
    let (rho, fin) = ctx.sc(
        vb,
        2,
        vx - vp,
        |cx| {
            let mut oh = vec![E::ZERO; 1 << vb];
            for (i, &t) in toks.iter().enumerate() {
                oh[t] += eqi[i];
            }
            vec![Tab::H(oh), Tab::H(cx.contract(cx.spec.id("E"), 0, &eq_table(zk)))]
        },
        &[term(E::ONE, &[0, 1])],
    )?;
    let ve = ctx.claim_n("E", &cat(zk, &rho))?;
    let oh: E = toks.iter().enumerate().fold(E::ZERO, |a, (i, &t)| a + eqi[i] * eq_index(&rho, t));
    check(fin == oh * ve, "embedding")
}

/// y = rq(a W + b, k): a is T x 2^kb, W is 2^kb x 2^nb, y is T x 2^nb.
#[allow(clippy::too_many_arguments)]
fn rq_matmul(ctx: &mut Ctx, _: &Cfg, a: &str, kb: usize, w: &str, b: &str, y: &str, nb: usize, k: u32) -> Res<()> {
    // the claim on the virtual remainder, at the point its range lookup chose
    let (z, vr) = ctx.take(&format!("{y}.r"))?;
    let (zn, zi) = z.split_at(nb);
    let vy = ctx.claim_n(y, &z)?;
    let vb = ctx.claim_n(b, zn)?;
    let target = p2(k) * vy + vr - p2(k - 1) - vb;
    let (ai, wi) = (ctx.spec.id(a), ctx.spec.id(w));
    let (rho, fin) = ctx.sc(kb, 2, target, |cx| vec![Tab::H(cx.contract(ai, kb, &eq_table(zi))), Tab::H(cx.contract(wi, 0, &eq_table(zn)))], &[term(E::ONE, &[0, 1])])?;
    let va = ctx.claim(ai, &cat(&rho, zi))?;
    let vw = ctx.claim(wi, &cat(zn, &rho))?;
    check(fin == va * vw, &format!("matmul {y}"))
}

/// [x < c], c up to 2^n.
fn stored(p: &[E], c: usize) -> E {
    if c == 1 << p.len() { E::ONE } else { lt_const_eval(p, c) }
}

fn layernorm(ctx: &mut Ctx, c: &Cfg, p: &str, x: &str) -> Res<()> {
    let (tb, db) = (c.t_bits, c.d_bits);
    let n = tb + db;
    let zi = ctx.rand(tb);
    let (z, vrw) = ctx.take(&format!("{p}.rw"))?;
    let g = ctx.ch.challenge();
    let dr = c.d_real as i64;
    let vmu = ctx.claim_n(&format!("{p}.mu"), &zi)?;
    let vrmu = ctx.claim_n(&format!("{p}.rmu"), &zi)?;
    let vv = ctx.claim_n(&format!("{p}.V"), &zi)?;
    let g2 = g * g;
    let claimed = ef(dr) * vmu + vrmu - ef(dr / 2) + g * vv + g2 * vrw;
    // tables: 0 eqI, 1 eqF, 2 dmask, 3 x, 4 mu, 5 Rc, 6 w
    let terms = vec![
        term(E::ONE, &[0, 2, 3]),
        term(g, &[0, 2, 3, 3]),
        term(-ef(2) * g, &[0, 2, 3, 4]),
        term(g, &[0, 2, 4, 4]),
        term(g2, &[1, 2, 3, 5]),
        term(-g2, &[1, 2, 4, 5]),
        term(g2 * p2(c.k_ln - 1), &[1]),
        term(-g2 * p2(c.k_ln), &[1, 6]),
    ];
    let ids: Vec<View> = [x, &format!("{p}.w")].iter().map(|s| ctx.spec.v(s)).collect();
    let rowmap = seq(db, tb);
    let muv = ctx.spec.vm(&format!("{p}.mu"), &rowmap);
    let rcv = ctx.spec.vm(&format!("{p}.Rc"), &rowmap);
    let (rho, fin) = ctx.sc(
        n,
        4,
        claimed,
        |cx| {
            let real: Vec<E> = (0..1usize << db).map(|k| if k < c.d_real { E::ONE } else { E::ZERO }).collect();
            vec![
                cx.small_tab(n, &eq_table(&zi), db),
                cx.eq_tab(&z),
                cx.small_tab(n, &real, 0),
                cx.view_tab(&ids[0], n),
                cx.view_tab(&muv, n),
                cx.view_tab(&rcv, n),
                cx.view_tab(&ids[1], n),
            ]
        },
        &terms,
    )?;
    let (rk, ri) = rho.split_at(db);
    let vals = [
        eq_eval(&zi, ri),
        eq_eval(&z, &rho),
        lt_const_eval(rk, c.d_real),
        ctx.claim_n(x, &rho)?,
        ctx.claim_n(&format!("{p}.mu"), ri)?,
        ctx.claim_n(&format!("{p}.Rc"), ri)?,
        ctx.claim_n(&format!("{p}.w"), &rho)?,
    ];
    check(fin == eval_terms(&terms, &vals), &format!("layernorm {p}"))?;
    // per row: V + eps - sigma^2 = e1, Rc sigma + rho2 = 2^M
    let z2 = ctx.rand(tb);
    let g = ctx.ch.challenge();
    let names = ["V", "sigma", "e1", "Rc", "rho2"].map(|s| format!("{p}.{s}"));
    let terms = vec![
        term(E::ONE, &[0, 1]),
        term(ef(c.eps), &[0]),
        term(-E::ONE, &[0, 2, 2]),
        term(-E::ONE, &[0, 3]),
        term(g, &[0, 4, 2]),
        term(g, &[0, 5]),
        term(-g * p2(c.m_ln), &[0]),
    ];
    let (rho, fin) = ctx.sc(
        tb,
        3,
        E::ZERO,
        |cx| {
            let mut t = vec![cx.eq_tab(&z2)];
            for nm in &names {
                t.push(cx.view_tab(&cx.spec.v(nm), tb));
            }
            t
        },
        &terms,
    )?;
    let mut vals = vec![eq_eval(&z2, &rho)];
    for nm in &names {
        vals.push(ctx.claim_n(nm, &rho)?);
    }
    check(fin == eval_terms(&terms, &vals), &format!("layernorm rows {p}"))
}

fn attention(ctx: &mut Ctx, c: &Cfg, p: &str, ks: u32, ky: u32) -> Res<()> {
    let (tb, hb, dhb, db) = (c.t_bits, c.h_bits(), c.dh_bits, c.d_bits);
    let n = 2 * tb + hb;
    let (t, dp, dh) = (c.t(), c.dp(), c.dh());
    let nm = |s: &str| format!("{p}.{s}");
    let (qi, ki, vi) = (ctx.spec.id(&nm("q")), ctx.spec.id(&nm("k")), ctx.spec.id(&nm("v")));
    // 1. softmax rows: u, rs from mx - acc on the causal part; o selects one arg-max per row
    // the claims on the virtual rs (the remainders) weigh the stored entries, which are exactly the
    // causal ones; the zero-checks on o use the same weights. Entries above the diagonal are
    // public zeros
    let [(z, vsq), (zd, vdi)] = ctx.take_fold(&nm("rs"))?;
    let (cd, g) = (ctx.ch.challenge(), ctx.ch.challenge());
    let g2 = g * g;
    // tables: 0 weights, 1 mx, 2 acc, 3 u, 4 o
    let terms = vec![
        term(E::ONE, &[0, 1]),
        term(-E::ONE, &[0, 2]),
        term(-p2(ks), &[0, 3]),
        term(g, &[0, 4, 4]),
        term(-g, &[0, 4]),
        term(g2, &[0, 4, 1]),
        term(-g2, &[0, 4, 2]),
    ];
    let mxv = ctx.spec.vm(&nm("mx"), &seq(tb, tb + hb));
    // acc[j, i, h] = sum_c q[i, h, c] k[j, h, c]: per (h, i), a row of t dot products
    let acc_tab = |cx: &Ctx| -> Tab {
        #[cfg(feature = "cuda")]
        if cx.on_gpu() {
            let d = cx.data.unwrap();
            return Tab::D(crate::gpu::score(d.dev(&cx.spec.tensors[qi]), d.dev(&cx.spec.tensors[ki]), tb, db, dhb));
        }
        let (qh, kh) = (head_major(cx.tensor(qi), t, dp, dh), head_major(cx.tensor(ki), t, dp, dh));
        let mut out = crate::field::par_filled(1 << n, E::ZERO);
        out.par_chunks_mut(t).enumerate().for_each(|(hi, row)| {
            let (h, i) = (hi / t, hi % t);
            let qr = &qh[(h * t + i) * dh..][..dh];
            for (j, y) in row.iter_mut().enumerate() {
                let kr = &kh[(h * t + j) * dh..][..dh];
                *y = E::from_i64(qr.iter().zip(kr).map(|(a, b)| a * b).sum());
            }
        });
        Tab::H(out)
    };
    let (rho, fin, finals) = ctx.sc_keep(
        n,
        3,
        vsq + cd * vdi,
        |cx| {
            let acc = acc_tab(cx);
            vec![
                cx.fold_tab(n, tb, &z, &zd, cd),
                cx.view_tab(&mxv, n),
                acc,
                cx.view_tab(&cx.spec.v(&nm("u")), n),
                cx.view_tab(&cx.spec.v(&nm("o")), n),
            ]
        },
        &terms,
    )?;
    let (rj, rest) = rho.split_at(tb);
    let (ri, rh) = rest.split_at(tb);
    let vacc = ctx.ch.msg(|| finals[2])?;
    let vals = [
        Ctx::fold_tab_eval(tb, &z, &zd, cd, &rho),
        ctx.claim_n(&nm("mx"), &cat(ri, rh))?,
        vacc,
        ctx.claim_n(&nm("u"), &rho)?,
        ctx.claim_n(&nm("o"), &rho)?,
    ];
    check(fin == eval_terms(&terms, &vals), &format!("softmax rows {p}"))?;
    // acc(rj, ri, rh) = sum_{c,h} eq(rh, h) q~(c, h, ri) k~(c, h, rj)
    let (sg, fin) = ctx.sc(
        db,
        3,
        vacc,
        |cx| vec![Tab::H(tab(db, |x| eq_index(rh, x >> dhb))), Tab::H(cx.contract(qi, db, &eq_table(ri))), Tab::H(cx.contract(ki, db, &eq_table(rj)))],
        &[term(E::ONE, &[0, 1, 2])],
    )?;
    let vq = ctx.claim(qi, &cat(&sg, ri))?;
    let vk = ctx.claim(ki, &cat(&sg, rj))?;
    check(fin == eq_eval(rh, &sg[dhb..]) * vq * vk, &format!("scores {p}"))?;
    // 2. each row of a stored head selects exactly one entry
    let z2 = ctx.rand(tb + hb);
    let vo = ctx.claim_n(&nm("o"), &cat(&halfs(tb), &z2))?;
    check(vo * p2(tb as u32) == stored(&z2[tb..], c.h_cov()), &format!("one arg-max per row {p}"))?;
    // 3. den = sum_j ex; heads that are not stored have a constant denominator
    let z3 = ctx.rand(tb + hb);
    let vd = ctx.claim_n(&nm("den"), &z3)?;
    let ve = ctx.claim_n(&nm("ex"), &cat(&halfs(tb), &z3))?;
    check(vd == ve * p2(tb as u32) + (E::ONE - stored(&z3[tb..], c.h_cov())) * ef(crate::model::DEN_PAD), &format!("softmax denominators {p}"))?;
    // 4. R den + rR = 2^PR
    let z4 = ctx.rand(tb + hb);
    let terms = vec![term(E::ONE, &[0, 1, 2]), term(E::ONE, &[0, 3]), term(-p2(c.pr), &[0])];
    let rn = [nm("R"), nm("den"), nm("rR")];
    let (rho, fin) = ctx.sc(
        tb + hb,
        3,
        E::ZERO,
        |cx| {
            let mut t = vec![cx.eq_tab(&z4)];
            for s in &rn {
                t.push(cx.view_tab(&cx.spec.v(s), tb + hb));
            }
            t
        },
        &terms,
    )?;
    let mut vals = vec![eq_eval(&z4, &rho)];
    for s in &rn {
        vals.push(ctx.claim_n(s, &rho)?);
    }
    check(fin == eval_terms(&terms, &vals), &format!("reciprocals {p}"))?;
    // 5. y = rq(z R, ky) with z = ex v (per head), over [c, h, i]
    let ny = db + tb;
    let (z5, vyr) = ctx.take(&nm("y.r"))?;
    let rmap: Vec<usize> = seq(db, tb).into_iter().chain(seq(dhb, hb)).collect();
    let rv = ctx.spec.vm(&nm("R"), &rmap);
    let exi = ctx.spec.id(&nm("ex"));
    // z[c, h, i] = sum_{j <= i} ex[h, i, j] v[j, h, c]: per i, all heads, one axpy per nonzero ex
    let z_tab = |cx: &Ctx| -> Tab {
        #[cfg(feature = "cuda")]
        if cx.on_gpu() {
            let d = cx.data.unwrap();
            return Tab::D(crate::gpu::mixed(d.dev(&cx.spec.tensors[exi]), d.dev(&cx.spec.tensors[vi]), tb, db, dhb));
        }
        let (ex, vh) = (cx.tensor(exi), head_major(cx.tensor(vi), t, dp, dh));
        let mut out = crate::field::par_filled(1 << ny, E::ZERO);
        out.par_chunks_mut(dp).enumerate().for_each(|(i, row)| {
            let mut a = vec![0i64; dh];
            for (h, y) in row.chunks_mut(dh).enumerate() {
                a.iter_mut().for_each(|x| *x = 0);
                let base = h * t * t + i * t;
                for j in 0..=i {
                    let e = ex[base + j];
                    if e.0 != 0 {
                        let e = e.to_i64();
                        let vr = &vh[(h * t + j) * dh..][..dh];
                        a.iter_mut().zip(vr).for_each(|(x, v)| *x += e * v);
                    }
                }
                y.iter_mut().zip(&a).for_each(|(y, x)| *y = E::from_i64(*x));
            }
        });
        Tab::H(out)
    };
    let terms = vec![term(E::ONE, &[0, 1, 2]), term(p2(ky - 1), &[0]), term(-p2(ky), &[0, 3])];
    let yn = nm("y");
    let (rho, fin, finals) = ctx.sc_eq(
        &z5,
        3,
        vyr,
        |cx| vec![z_tab(cx), cx.view_tab(&rv, ny), cx.view_tab(&cx.spec.v(&yn), ny)],
        &terms,
    )?;
    let vz = ctx.ch.msg(|| finals[1])?;
    let vals = [eq_eval(&z5, &rho), vz, ctx.claim_view(&rv, &rho)?, ctx.claim_n(&yn, &rho)?];
    check(fin == eval_terms(&terms, &vals), &format!("attention output {p}"))?;
    // z(rc, rh, ri) = sum_{j,h} eq(rh, h) ex~(j, ri, h) v~(rc, h, j)
    let (rc, rest) = rho.split_at(dhb);
    let (rh, ri) = rest.split_at(hb);
    let (sg, fin) = ctx.sc(
        tb + hb,
        3,
        vz,
        |cx| {
            // ex is 0 above the diagonal, so summing over every row i is exact
            let exf = cx.contract(exi, tb, &eq_table(ri));
            // by [h][j], from v's rows [j][h][c]
            let vr = cx.contract(vi, 0, &eq_table(rc));
            let hp = 1usize << hb;
            let vf = tab(tb + hb, |x| vr[(x % t) * hp + (x >> tb)]);
            vec![Tab::H(tab(tb + hb, |x| eq_index(rh, x >> tb))), Tab::H(exf), Tab::H(vf)]
        },
        &[term(E::ONE, &[0, 1, 2])],
    )?;
    let (sj, sh) = sg.split_at(tb);
    let vex = ctx.claim(exi, &[sj, ri, sh].concat())?;
    let vv = ctx.claim(vi, &[rc, sh, sj].concat())?;
    check(fin == eq_eval(rh, sh) * vex * vv, &format!("attention values {p}"))
}

fn logits(ctx: &mut Ctx, pb: &Pub) -> Res<()> {
    let c = &pb.m.cfg;
    let (tb, db, vb, cb) = (c.t_bits, c.d_bits, c.v_bits, c.chk_bits);
    let r0 = c.chk_start();
    let ys: Vec<usize> = (0..1usize << cb).map(|ip| pb.toks[r0 + ip + 1]).collect();
    let limbs: Vec<String> = (0..3).map(|j| format!("d.lb{j}")).collect();
    // d = g - (acc + bh - BIG pad) - [v < y] for the stored v, acc = w_f[r0 + i'] Wh^T; beyond them
    // every term is 0 (v_real <= v_cov, and Wh and bh are padded with zeros)
    let z = ctx.rand(vb + cb);
    let (zv, zi) = z.split_at(vb);
    let mut vd = E::ZERO;
    for (j, l) in limbs.iter().enumerate() {
        vd += ctx.claim_n(l, &z)? * p2((RB * j) as u32);
    }
    let vg = ctx.claim_n("g", zi)?;
    let vbh = ctx.claim_n("bh", zv)?;
    let vcov = stored(zv, c.v_cov());
    let vpad = vcov - lt_const_eval(zv, c.v_real);
    let ei = eq_table(zi);
    let vlt = ys.iter().enumerate().fold(E::ZERO, |a, (ip, &y)| a + ei[ip] * lt_const_eval(zv, y));
    let target = vg * vcov - vd - vbh + vpad * E::from_i64(c.big) - vlt;
    let n = db + tb;
    let (wfi, whi) = (ctx.spec.id("lnf.w"), ctx.spec.id("Wh"));
    let sel = |ri: usize| -> E { if ri >= r0 && ri - r0 < 1 << cb { ei[ri - r0] } else { E::ZERO } };
    let (rho, fin) = ctx.sc(
        n,
        3,
        target,
        |cx| {
            let whf = cx.contract(whi, db, &eq_table(zv));
            let rows: Vec<E> = (0..1usize << tb).map(sel).collect();
            vec![cx.small_tab(n, &rows, db), cx.view_tab(&cx.spec.v("lnf.w"), n), cx.small_tab(n, &whf, 0)]
        },
        &[term(E::ONE, &[0, 1, 2])],
    )?;
    let (rk, ri) = rho.split_at(db);
    let vw = ctx.claim(wfi, &rho)?;
    let vwh = ctx.claim(whi, &cat(rk, zv))?;
    let vsel = (0..1usize << cb).fold(E::ZERO, |a, ip| a + ei[ip] * eq_index(ri, r0 + ip));
    check(fin == vsel * vw * vwh, "logits")?;
    // d(y_i', i') = 0
    let z2 = ctx.rand(cb);
    let terms: Vec<Term> = (0..3).map(|j| term(p2((RB * j) as u32), &[0, 1, 2 + j])).collect();
    let (rho, fin) = ctx.sc(
        vb + cb,
        3,
        E::ZERO,
        |cx| {
            let mut t = vec![cx.small_tab(vb + cb, &eq_table(&z2), vb), hot_tab(cx, vb, &ys)];
            for l in &limbs {
                t.push(cx.view_tab(&cx.spec.v(l), vb + cb));
            }
            t
        },
        &terms,
    )?;
    let (rv, ri) = rho.split_at(vb);
    let e2 = eq_table(ri);
    let mut vals = vec![eq_eval(&z2, ri), ys.iter().enumerate().fold(E::ZERO, |a, (ip, &y)| a + e2[ip] * eq_index(rv, y))];
    for l in &limbs {
        vals.push(ctx.claim_n(l, &rho)?);
    }
    check(fin == eval_terms(&terms, &vals), "reply tokens are the arg-max")
}
