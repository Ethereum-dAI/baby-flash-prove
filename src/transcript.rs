//! Fiat-Shamir transcript (BLAKE3 chain) and the proof stream shared by prover and verifier.
//!
//! The prover appends each message to `msgs` and absorbs it; the verifier reads the same message
//! from the proof and absorbs it. Both then derive identical challenges.

use crate::field::{E, F, P};

#[derive(Clone)]
pub struct Transcript {
    state: [u8; 32],
    buf: Vec<u8>,
    /// extension-field challenges drawn so far (for the soundness tally)
    pub draws: u64,
}

impl Transcript {
    pub fn new(label: &[u8]) -> Self {
        let mut t = Transcript { state: [0; 32], buf: Vec::new(), draws: 0 };
        t.absorb_bytes(label);
        t
    }
    pub fn absorb_bytes(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(&(b.len() as u64).to_le_bytes());
        self.buf.extend_from_slice(b);
    }
    pub fn absorb_f(&mut self, x: F) {
        self.buf.extend_from_slice(&x.0.to_le_bytes());
    }
    pub fn absorb_e(&mut self, x: E) {
        self.absorb_f(x.0);
        self.absorb_f(x.1);
    }
    fn squeeze(&mut self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(&self.state);
        h.update(&self.buf);
        self.state = *h.finalize().as_bytes();
        self.buf.clear();
        self.state
    }
    fn f_from(b: &[u8]) -> F {
        let v = u128::from_le_bytes(b[..16].try_into().unwrap());
        F((v % P as u128) as u64)
    }
    pub fn challenge(&mut self) -> E {
        self.draws += 1;
        let s = self.squeeze();
        let mut h = blake3::Hasher::new();
        h.update(&s);
        let x = *h.finalize().as_bytes();
        E(Self::f_from(&s[..16]), Self::f_from(&x[..16]))
    }
    fn pow_ok(s: &[u8; 32], bits: u32, nonce: u64) -> bool {
        let mut h = blake3::Hasher::new();
        h.update(s);
        h.update(&nonce.to_le_bytes());
        let d = h.finalize();
        u64::from_le_bytes(d.as_bytes()[..8].try_into().unwrap()).trailing_zeros() >= bits
    }
    /// Prover: a nonce whose hash with the current state has `bits` trailing zero bits.
    pub fn grind(&self, bits: u32) -> u64 {
        use rayon::prelude::*;
        if bits == 0 {
            return 0;
        }
        let s = self.peek();
        #[cfg(feature = "cuda")]
        if crate::mech::get().gpu && bits >= 16 {
            return crate::gpu::grind(&s, bits);
        }
        (0u64..u64::MAX).into_par_iter().find_first(|&n| Self::pow_ok(&s, bits, n)).unwrap()
    }
    /// Both sides: check the nonce against the current state, then absorb it.
    pub fn check_pow(&mut self, bits: u32, nonce: u64) -> bool {
        let ok = bits == 0 || Self::pow_ok(&self.peek(), bits, nonce);
        self.absorb_bytes(&nonce.to_le_bytes());
        ok
    }
    fn peek(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(&self.state);
        h.update(&self.buf);
        *h.finalize().as_bytes()
    }
    /// `n` indices below `bound` (a power of two).
    pub fn indices(&mut self, n: usize, bound: usize) -> Vec<usize> {
        let s = self.squeeze();
        let mut out = Vec::with_capacity(n);
        let mut xof = blake3::Hasher::new().update(&s).finalize_xof();
        let mut b = [0u8; 8];
        for _ in 0..n {
            xof.fill(&mut b);
            out.push((u64::from_le_bytes(b) as usize) & (bound - 1));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pow_grind_and_check() {
        let mut t = Transcript::new(b"pow");
        t.absorb_f(F(7));
        let n = t.grind(14);
        let (mut a, mut b) = (t.clone(), t.clone());
        assert!(a.check_pow(14, n));
        // the first nonce found: every smaller one fails
        assert!((0..n).all(|m| !b.clone().check_pow(14, m)));
        // prover and verifier stay in step after absorbing the nonce
        assert_eq!(a.challenge(), { b.check_pow(14, n); b.challenge() });
    }
}
