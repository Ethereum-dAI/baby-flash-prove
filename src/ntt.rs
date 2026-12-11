//! Radix-2 NTT over Goldilocks: Reed-Solomon encoding of rows (evaluations on a subgroup).

use crate::field::F;

pub struct Ntt {
    pub log_n: u32,
    pub tw: Vec<F>, // twiddles w^0..w^(n/2-1)
}

impl Ntt {
    pub fn new(log_n: u32) -> Ntt {
        let n = 1usize << log_n;
        use rayon::prelude::*;
        let w = F::root_of_unity(log_n);
        let mut tw = crate::field::par_filled(n / 2, F::ONE);
        tw.par_chunks_mut(1 << 14).enumerate().for_each(|(b, ch)| {
            let mut c = w.pow((b << 14) as u64);
            for x in ch.iter_mut() {
                *x = c;
                c *= w;
            }
        });
        Ntt { log_n, tw }
    }

    /// In-place forward transform: coefficients -> evaluations at w^0..w^(n-1).
    pub fn forward(&self, a: &mut [F]) {
        let n = a.len();
        assert_eq!(n, 1 << self.log_n);
        // bit reversal
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                a.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            for s in (0..n).step_by(len) {
                for k in 0..half {
                    let t = self.tw[k * step] * a[s + k + half];
                    let u = a[s + k];
                    a[s + k] = u + t;
                    a[s + k + half] = u - t;
                }
            }
            len <<= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_naive() {
        let n = 16;
        let a: Vec<F> = (0..n as u64).map(|i| F(i * i + 3)).collect();
        let mut b = a.clone();
        Ntt::new(4).forward(&mut b);
        let w = F::root_of_unity(4);
        for (k, bk) in b.iter().enumerate() {
            let x = w.pow(k as u64);
            let mut acc = F::ZERO;
            for c in a.iter().rev() {
                acc = acc * x + *c;
            }
            assert_eq!(acc, *bk);
        }
    }
}
