//! Goldilocks field F (p = 2^64 - 2^32 + 1) and its quadratic extension E = F[w]/(w^2 - 7).
//! Values are kept canonical (< p). Challenges and all post-challenge values live in E.

use std::fmt;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

pub const P: u64 = 0xffff_ffff_0000_0001;
const EPS: u64 = 0xffff_ffff; // 2^64 mod p

#[derive(Clone, Copy, PartialEq, Eq, Default, Hash)]
#[repr(transparent)]
pub struct F(pub u64);

impl fmt::Debug for F {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[inline(always)]
fn reduce128(x: u128) -> u64 {
    let lo = x as u64;
    let hi = (x >> 64) as u64;
    let hi_hi = hi >> 32;
    let hi_lo = hi & EPS;
    let (mut t0, borrow) = lo.overflowing_sub(hi_hi);
    if borrow {
        t0 = t0.wrapping_sub(EPS);
    }
    let t1 = hi_lo * EPS;
    let (mut r, carry) = t0.overflowing_add(t1);
    if carry {
        r = r.wrapping_add(EPS);
    }
    if r >= P { r - P } else { r }
}

impl F {
    pub const ZERO: F = F(0);
    pub const ONE: F = F(1);
    #[inline(always)]
    pub fn new(v: u64) -> F {
        F(if v >= P { v - P } else { v })
    }
    #[inline(always)]
    pub fn from_i64(v: i64) -> F {
        if v >= 0 { F::new(v as u64) } else { -F::new(v.unsigned_abs()) }
    }
    /// Signed reading: values above p/2 are negative.
    pub fn to_i64(self) -> i64 {
        if self.0 > P / 2 { -((P - self.0) as i64) } else { self.0 as i64 }
    }
    pub fn pow(self, mut e: u64) -> F {
        let mut b = self;
        let mut r = F::ONE;
        while e > 0 {
            if e & 1 == 1 {
                r *= b;
            }
            b *= b;
            e >>= 1;
        }
        r
    }
    pub fn inv(self) -> F {
        assert!(self.0 != 0, "inverse of zero");
        self.pow(P - 2)
    }
    pub fn pow2(k: u32) -> F {
        F::new(2).pow(k as u64)
    }
    /// A primitive 2^k-th root of unity (k <= 32).
    pub fn root_of_unity(k: u32) -> F {
        assert!(k <= 32);
        F(7).pow((P - 1) >> 32).pow(1u64 << (32 - k))
    }
}

impl Add for F {
    type Output = F;
    #[inline(always)]
    fn add(self, o: F) -> F {
        let (s, c) = self.0.overflowing_add(o.0);
        let (s2, c2) = s.overflowing_sub(P);
        if c || !c2 { F(s2) } else { F(s) }
    }
}
impl Sub for F {
    type Output = F;
    #[inline(always)]
    fn sub(self, o: F) -> F {
        let (d, b) = self.0.overflowing_sub(o.0);
        if b { F(d.wrapping_add(P)) } else { F(d) }
    }
}
impl Neg for F {
    type Output = F;
    #[inline(always)]
    fn neg(self) -> F {
        if self.0 == 0 { self } else { F(P - self.0) }
    }
}
impl Mul for F {
    type Output = F;
    #[inline(always)]
    fn mul(self, o: F) -> F {
        F(reduce128(self.0 as u128 * o.0 as u128))
    }
}
impl AddAssign for F {
    fn add_assign(&mut self, o: F) {
        *self = *self + o
    }
}
impl SubAssign for F {
    fn sub_assign(&mut self, o: F) {
        *self = *self - o
    }
}
impl MulAssign for F {
    fn mul_assign(&mut self, o: F) {
        *self = *self * o
    }
}

/// Element of the quadratic extension: a + b w, w^2 = 7. Laid out as the CUDA side's
/// `struct alignas(16) E { u64 a, b; }`, since pointers to it cross into the GPU code.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
#[repr(C, align(16))]
pub struct E(pub F, pub F);
const _: () = assert!(std::mem::size_of::<E>() == 16 && std::mem::align_of::<E>() == 16);

const W: F = F(7);

impl E {
    pub const ZERO: E = E(F::ZERO, F::ZERO);
    pub const ONE: E = E(F::ONE, F::ZERO);
    #[inline(always)]
    pub fn from_f(a: F) -> E {
        E(a, F::ZERO)
    }
    pub fn from_i64(v: i64) -> E {
        E(F::from_i64(v), F::ZERO)
    }
    #[inline(always)]
    pub fn mul_f(self, s: F) -> E {
        E(self.0 * s, self.1 * s)
    }
    pub fn inv(self) -> E {
        let n = self.0 * self.0 - W * self.1 * self.1;
        let ni = n.inv();
        E(self.0 * ni, -(self.1 * ni))
    }
    pub fn pow(self, mut e: u64) -> E {
        let mut b = self;
        let mut r = E::ONE;
        while e > 0 {
            if e & 1 == 1 {
                r = r * b;
            }
            b = b * b;
            e >>= 1;
        }
        r
    }
    pub fn half() -> E {
        E::from_f(F(2).inv())
    }
}

impl Add for E {
    type Output = E;
    #[inline(always)]
    fn add(self, o: E) -> E {
        E(self.0 + o.0, self.1 + o.1)
    }
}
impl Sub for E {
    type Output = E;
    #[inline(always)]
    fn sub(self, o: E) -> E {
        E(self.0 - o.0, self.1 - o.1)
    }
}
impl Neg for E {
    type Output = E;
    fn neg(self) -> E {
        E(-self.0, -self.1)
    }
}
impl Mul for E {
    type Output = E;
    #[inline(always)]
    fn mul(self, o: E) -> E {
        let a = self.0 * o.0;
        let b = self.1 * o.1;
        let c = (self.0 + self.1) * (o.0 + o.1);
        E(a + W * b, c - a - b)
    }
}
impl AddAssign for E {
    #[inline(always)]
    fn add_assign(&mut self, o: E) {
        *self = *self + o
    }
}
impl SubAssign for E {
    fn sub_assign(&mut self, o: E) {
        *self = *self - o
    }
}
impl MulAssign for E {
    fn mul_assign(&mut self, o: E) {
        *self = *self * o
    }
}

/// Montgomery batch inversion (all inputs non-zero).
pub fn batch_inv(v: &mut [E]) {
    use rayon::prelude::*;
    v.par_chunks_mut(1 << 14).for_each(|c| {
        let mut pre = Vec::with_capacity(c.len());
        let mut acc = E::ONE;
        for x in c.iter() {
            pre.push(acc);
            acc = acc * *x;
        }
        let mut inv = acc.inv();
        for i in (0..c.len()).rev() {
            let x = c[i];
            c[i] = inv * pre[i];
            inv = inv * x;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn arith() {
        let a = F::from_i64(-5);
        assert_eq!((a + F(5)).0, 0);
        assert_eq!((a * a).0, 25);
        let x = F(123456789123456789);
        assert_eq!(x * x.inv(), F::ONE);
        let e = E(F(3), F(11));
        assert_eq!(e * e.inv(), E::ONE);
        let r = F::root_of_unity(20);
        assert_eq!(r.pow(1 << 20), F::ONE);
        assert_ne!(r.pow(1 << 19), F::ONE);
        assert_eq!(F(P - 1) * F(P - 1), F::ONE);
    }
}

/// A vector of n copies of v, filled in parallel (a serial fill of tens of GB takes seconds).
pub fn par_filled<T: Copy + Send + Sync>(n: usize, v: T) -> Vec<T> {
    use rayon::prelude::*;
    let mut out: Vec<T> = Vec::with_capacity(n);
    // SAFETY: every element is written below before the vector is read
    unsafe { out.set_len(n) };
    out.par_chunks_mut(1 << 16).for_each(|c| c.fill(v));
    out
}
