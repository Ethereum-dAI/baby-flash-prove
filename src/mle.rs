//! Multilinear extensions. Index bit b of a table pairs with point coordinate b (bit 0 = least
//! significant). eq(p, x) = prod_b (p_b x_b + (1 - p_b)(1 - x_b)).

use crate::field::{E, F};
use rayon::prelude::*;

/// eq(p, x) for all x in {0,1}^n, x = sum x_b 2^b.
pub fn eq_table(p: &[E]) -> Vec<E> {
    let mut t = vec![E::ONE];
    // build from the highest bit down so that bit 0 ends up least significant
    for &pb in p.iter().rev() {
        let mut n = vec![E::ZERO; t.len() * 2];
        let f = |(c, &v): (&mut [E], &E)| {
            let hi = v * pb;
            c[0] = v - hi;
            c[1] = hi;
        };
        if t.len() >= 1 << 14 {
            n.par_chunks_mut(2).zip(t.par_iter()).for_each(f);
        } else {
            n.chunks_mut(2).zip(t.iter()).for_each(f);
        }
        t = n;
    }
    t
}

pub fn eq_eval(p: &[E], q: &[E]) -> E {
    assert_eq!(p.len(), q.len());
    let mut r = E::ONE;
    for (a, b) in p.iter().zip(q) {
        r *= *a * *b + (E::ONE - *a) * (E::ONE - *b);
    }
    r
}

/// eq(p, bits of k).
pub fn eq_index(p: &[E], k: usize) -> E {
    let mut r = E::ONE;
    for (b, &pb) in p.iter().enumerate() {
        r *= if (k >> b) & 1 == 1 { pb } else { E::ONE - pb };
    }
    r
}

/// Evaluate the MLE of a base-field table at p.
pub fn eval_f(t: &[F], p: &[E]) -> E {
    assert_eq!(t.len(), 1 << p.len());
    if p.is_empty() {
        return E::from_f(t[0]);
    }
    // fold the top half of the bits with an eq table, the rest sequentially
    let k = p.len() / 2;
    let lo = eq_table(&p[..k]);
    let hi = eq_table(&p[k..]);
    let w = 1 << k;
    hi.par_iter()
        .enumerate()
        .map(|(h, &eh)| {
            let row = &t[h * w..(h + 1) * w];
            let mut acc = E::ZERO;
            for (x, e) in row.iter().zip(&lo) {
                if x.0 != 0 {
                    acc += e.mul_f(*x);
                }
            }
            acc * eh
        })
        .reduce(|| E::ZERO, |a, b| a + b)
}

pub fn eval_e(t: &[E], p: &[E]) -> E {
    assert_eq!(t.len(), 1 << p.len());
    let mut v = t.to_vec();
    for &r in p {
        v = fold(&v, r);
    }
    v[0]
}

/// Bind the lowest variable to r.
pub fn fold(t: &[E], r: E) -> Vec<E> {
    t.par_chunks(2).map(|c| c[0] + r * (c[1] - c[0])).collect()
}

/// [a <= b] as a function of (a, b) over n bits each; MLE at (pa, pb).
pub fn le_eval(pa: &[E], pb: &[E]) -> E {
    // DP from the most significant bit: probabilities of "equal so far" and "less so far"
    let mut eq = E::ONE;
    let mut lt = E::ZERO;
    for b in (0..pa.len()).rev() {
        let (a1, b1) = (pa[b], pb[b]);
        let (a0, b0) = (E::ONE - a1, E::ONE - b1);
        let same = a0 * b0 + a1 * b1;
        let less = a0 * b1;
        lt = lt + eq * less;
        eq = eq * same;
    }
    eq + lt
}

/// sum over u < v (or u <= v) of eq(a, u) eq(b, u) eq(c, v) eq(d, v).
pub fn tri_eval(a: &[E], b: &[E], c: &[E], d: &[E], or_equal: bool) -> E {
    let (mut eq, mut lt) = (E::ONE, E::ZERO);
    for i in (0..a.len()).rev() {
        let (u1, v1) = (a[i] * b[i], c[i] * d[i]);
        let (u0, v0) = ((E::ONE - a[i]) * (E::ONE - b[i]), (E::ONE - c[i]) * (E::ONE - d[i]));
        lt = lt * (u0 + u1) * (v0 + v1) + eq * u0 * v1;
        eq *= u0 * v0 + u1 * v1;
    }
    if or_equal { eq + lt } else { lt }
}

/// [x < c] for constant c, as a function of x over n bits; MLE at p.
pub fn lt_const_eval(p: &[E], c: usize) -> E {
    let mut eq = E::ONE;
    let mut lt = E::ZERO;
    for b in (0..p.len()).rev() {
        let x1 = p[b];
        let x0 = E::ONE - x1;
        if (c >> b) & 1 == 1 {
            lt = lt + eq * x0;
            eq = eq * x1;
        } else {
            eq = eq * x0;
        }
    }
    lt
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rnd(n: usize, s: u64) -> Vec<E> {
        (0..n).map(|i| E(F(s * 1000 + i as u64 * 7 + 3), F(i as u64 + s))).collect()
    }
    #[test]
    fn eval_agrees() {
        let t: Vec<F> = (0..64u64).map(|i| F(i * i + 1)).collect();
        let p = rnd(6, 1);
        let te: Vec<E> = t.iter().map(|&x| E::from_f(x)).collect();
        assert_eq!(eval_f(&t, &p), eval_e(&te, &p));
        let eq = eq_table(&p);
        let s: E = t.iter().zip(&eq).fold(E::ZERO, |a, (x, e)| a + e.mul_f(*x));
        assert_eq!(s, eval_f(&t, &p));
    }
    #[test]
    fn comparators() {
        let n = 4;
        let pa = rnd(n, 2);
        let pb = rnd(n, 3);
        let ea = eq_table(&pa);
        let eb = eq_table(&pb);
        let mut s = E::ZERO;
        for a in 0..16 {
            for b in 0..16 {
                if a <= b {
                    s += ea[a] * eb[b];
                }
            }
        }
        assert_eq!(s, le_eval(&pa, &pb));
        let mut s2 = E::ZERO;
        for a in 0..16 {
            if a < 11 {
                s2 += ea[a];
            }
        }
        assert_eq!(s2, lt_const_eval(&pa, 11));
    }
}
