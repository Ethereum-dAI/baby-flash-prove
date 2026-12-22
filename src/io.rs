//! Files for the checks: the proof's byte encoding, the public parameters (what a verifier needs
//! instead of the weights), and a one-unit weight perturbation (W', STANDARD.md §6.2).

use crate::field::{E, F, P};
use crate::model::{Cfg, Model, Shifts};
use crate::pcs::{H, Opening};
use crate::protocol::Proof;
use crate::sumcheck::Res;
use std::collections::HashMap;

const MAGIC: &[u8; 8] = b"BFPPRF08";

struct W(Vec<u8>);
impl W {
    fn u32(&mut self, x: usize) {
        self.0.extend_from_slice(&(u32::try_from(x).unwrap()).to_le_bytes());
    }
    fn u64(&mut self, x: u64) {
        self.0.extend_from_slice(&x.to_le_bytes());
    }
    fn f(&mut self, x: F) {
        self.u64(x.0);
    }
    fn e(&mut self, x: E) {
        self.f(x.0);
        self.f(x.1);
    }
    fn h(&mut self, x: &H) {
        self.0.extend_from_slice(x);
    }
}

struct R<'a>(&'a [u8], usize);
impl R<'_> {
    fn take(&mut self, n: usize) -> Res<&[u8]> {
        let s = self.0.get(self.1..self.1.checked_add(n).ok_or("proof: length overflow")?).ok_or("proof: truncated")?;
        self.1 += n;
        Ok(s)
    }
    fn u32(&mut self) -> Res<usize> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize)
    }
    /// A count, bounded by the bytes left (each item at least `min` bytes).
    fn n(&mut self, min: usize) -> Res<usize> {
        let n = self.u32()?;
        if n.saturating_mul(min) > self.0.len() - self.1 {
            return Err("proof: count exceeds the file".into());
        }
        Ok(n)
    }
    fn u64(&mut self) -> Res<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f(&mut self) -> Res<F> {
        let v = self.u64()?;
        if v >= P {
            return Err("proof: field element not canonical".into());
        }
        Ok(F(v))
    }
    fn e(&mut self) -> Res<E> {
        Ok(E(self.f()?, self.f()?))
    }
    fn h(&mut self) -> Res<H> {
        Ok(self.take(32)?.try_into().unwrap())
    }
}

pub fn encode(p: &Proof) -> Vec<u8> {
    let mut w = W(MAGIC.to_vec());
    w.h(&p.root);
    w.u32(p.msgs.len());
    p.msgs.iter().for_each(|x| w.e(*x));
    w.u32(p.openings.len());
    for o in &p.openings {
        w.u32(o.roots.len());
        o.roots.iter().for_each(|x| w.h(x));
        w.u32(o.fin.len());
        o.fin.iter().for_each(|x| w.e(*x));
        w.u64(o.nonce);
        w.u32(o.l0.len());
        for v in &o.l0 {
            w.u32(v.len());
            v.iter().for_each(|x| w.f(*x));
        }
        w.u32(o.ls.len());
        for layer in &o.ls {
            w.u32(layer.len());
            for v in layer {
                w.u32(v.len());
                v.iter().for_each(|x| w.e(*x));
            }
        }
        w.u32(o.sibs.len());
        for s in &o.sibs {
            w.u32(s.len());
            s.iter().for_each(|x| w.h(x));
        }
    }
    w.0
}

pub fn decode(b: &[u8]) -> Res<Proof> {
    let mut r = R(b, 0);
    if r.take(8)? != MAGIC {
        return Err("proof: not in this version's format".into());
    }
    let root = r.h()?;
    let n = r.n(16)?;
    let msgs = (0..n).map(|_| r.e()).collect::<Res<Vec<E>>>()?;
    let no = r.n(4)?;
    let mut openings = Vec::with_capacity(no);
    for _ in 0..no {
        let mut o = Opening::default();
        let n = r.n(32)?;
        o.roots = (0..n).map(|_| r.h()).collect::<Res<_>>()?;
        let n = r.n(16)?;
        o.fin = (0..n).map(|_| r.e()).collect::<Res<_>>()?;
        o.nonce = r.u64()?;
        let n = r.n(4)?;
        for _ in 0..n {
            let k = r.n(8)?;
            o.l0.push((0..k).map(|_| r.f()).collect::<Res<_>>()?);
        }
        let n = r.n(4)?;
        for _ in 0..n {
            let m = r.n(4)?;
            let mut layer = Vec::with_capacity(m);
            for _ in 0..m {
                let k = r.n(16)?;
                layer.push((0..k).map(|_| r.e()).collect::<Res<_>>()?);
            }
            o.ls.push(layer);
        }
        let n = r.n(4)?;
        for _ in 0..n {
            let k = r.n(32)?;
            o.sibs.push((0..k).map(|_| r.h()).collect::<Res<_>>()?);
        }
        openings.push(o);
    }
    if r.1 != b.len() {
        return Err("proof: trailing bytes".into());
    }
    Ok(Proof { root, msgs, openings })
}

/// The public parameters as JSON: per-layer shifts and the softmax and GELU tables. They are
/// derived from calibration, not weights, and the verifier needs nothing else from the model.
pub fn public_json(m: &Model) -> serde_json::Value {
    let sh: Vec<[u32; 8]> = m.shifts.iter().map(|s| [s.kq, s.kk, s.kv, s.ks, s.ky, s.ko, s.kf, s.kp]).collect();
    serde_json::json!({"model": "gpt2", "shifts": sh, "EX": m.ex, "GT": m.gt})
}

pub fn load_public(path: &str) -> Model {
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(v["model"], "gpt2");
    let ints = |x: &serde_json::Value| -> Vec<i64> { x.as_array().unwrap().iter().map(|y| y.as_i64().unwrap()).collect() };
    let shifts = v["shifts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            let k: Vec<u32> = ints(s).into_iter().map(|x| x as u32).collect();
            Shifts { kq: k[0], kk: k[1], kv: k[2], ks: k[3], ky: k[4], ko: k[5], kf: k[6], kp: k[7] }
        })
        .collect();
    let gt = v["GT"].as_array().unwrap().iter().map(ints).collect();
    Model { cfg: Cfg::gpt2(), shifts, w: HashMap::new(), ex: ints(&v["EX"]), gt }
}

/// W': copy `dir` to `out` with one stored integer weight of `tensor` moved by one unit
/// (+1, or -1 at the largest stored value). Returns a log record.
pub fn perturb(dir: &str, out: &str, tensor: &str, index: usize) -> serde_json::Value {
    let meta_s = std::fs::read_to_string(format!("{dir}/model.json")).unwrap();
    let meta: serde_json::Value = serde_json::from_str(&meta_s).unwrap();
    let mut raw = std::fs::read(format!("{dir}/weights.bin")).unwrap();
    let t = &meta["tensors"][tensor];
    let off = t["offset"].as_u64().expect("no such tensor") as usize;
    let size: usize = t["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).product();
    assert!(index < size, "index {index} outside {tensor} ({size})");
    let all: Vec<i64> = raw.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect();
    let max = all[off..off + size].iter().copied().max().unwrap();
    let old = all[off + index];
    let new = if old == max { old - 1 } else { old + 1 };
    raw[(off + index) * 8..(off + index + 1) * 8].copy_from_slice(&new.to_le_bytes());
    std::fs::create_dir_all(out).unwrap();
    std::fs::write(format!("{out}/model.json"), meta_s).unwrap();
    std::fs::write(format!("{out}/weights.bin"), &raw).unwrap();
    let hex = |b: &[u8]| blake3::hash(b).to_hex().to_string();
    serde_json::json!({"tensor": tensor, "index": index, "old": old, "new": new,
        "weights_blake3_before": hex(&std::fs::read(format!("{dir}/weights.bin")).unwrap()), "weights_blake3_after": hex(&raw)})
}

/// The window of a token file {"prompt": [...], "reply": [...]}. Only the positions after
/// `cfg.prompt` are proved to be the model's choice, so a file that splits the window anywhere else
/// is refused: some of its reply would go unchecked.
pub fn window(json: &str, c: &crate::model::Cfg) -> Result<Vec<usize>, String> {
    let v: serde_json::Value = serde_json::from_str(json).map_err(|e| format!("token file: {e}"))?;
    let mut toks = vec![];
    for (k, n) in [("prompt", c.prompt), ("reply", c.t() - c.prompt)] {
        let l = v[k].as_array().ok_or(format!("token file: no list \"{k}\""))?;
        if l.len() != n {
            return Err(format!("token file: {k} has {} tokens, expected {n}", l.len()));
        }
        for x in l {
            toks.push(x.as_u64().ok_or(format!("token file: {k} holds something other than token ids"))? as usize);
        }
    }
    Ok(toks)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same window split anywhere but at the prompt length is refused.
    #[test]
    fn window_split_is_checked() {
        let c = crate::model::tiny_model(1).cfg;
        let toks: Vec<usize> = (0..c.t()).map(|i| i % c.v_real).collect();
        for k in 0..=c.t() {
            let r = window(&serde_json::json!({"prompt": &toks[..k], "reply": &toks[k..]}).to_string(), &c);
            assert_eq!(r.ok(), (k == c.prompt).then(|| toks.clone()), "split at {k}");
        }
        for bad in ["", "{}", "[]", r#"{"prompt": 1, "reply": []}"#] {
            assert!(window(bad, &c).is_err(), "{bad}");
        }
        let mut l: Vec<i64> = vec![1; c.t() - c.prompt];
        l[0] = -1;
        assert!(window(&serde_json::json!({"prompt": &toks[..c.prompt], "reply": l}).to_string(), &c).is_err());
    }

    /// A softmax shift the folded range check cannot handle stops with a clear message.
    #[test]
    #[should_panic(expected = "needs a recalibration")]
    fn wide_softmax_shift_is_refused() {
        let mut m = crate::model::tiny_model(1);
        m.shifts[0].ks = 19;
        spec(&m);
    }
    use crate::circuit::spec;
    use crate::protocol::{commit_weights, prove, verify};

    #[test]
    fn proof_bytes_round_trip() {
        let _l = crate::sumcheck::test_lock();
        let m = crate::model::tiny_model(1);
        let sp = spec(&m);
        let prompt: Vec<usize> = (0..m.cfg.prompt).map(|i| (i * 7 + 3) % m.cfg.v_real).collect();
        let toks = [prompt.clone(), m.greedy(&prompt).ok().expect("tiny reply")].concat();
        let wc = commit_weights(&m, &sp);
        let root = wc.root;
        let (p, _, _) = prove(&m, &sp, wc, &toks).unwrap();
        let b = encode(&p);
        let q = decode(&b).unwrap();
        assert_eq!(encode(&q), b);
        assert!(verify(&m, &sp, &root, &toks, &q).is_ok());
        assert!(decode(&b[..b.len() - 1]).is_err());
        let mut c = b.clone();
        c.push(0);
        assert!(decode(&c).is_err());
        // a flipped byte in the messages: refused by decode or by verify
        let mut d = b.clone();
        d[8 + 32 + 4 + 3] ^= 1;
        assert!(decode(&d).and_then(|q| verify(&m, &sp, &root, &toks, &q)).is_err());
    }
}
