use bfp::circuit::spec;
use bfp::model::{self, Model};
use bfp::protocol::{self, Proof};
use std::time::Instant;

/// Large allocations ask the kernel for transparent huge pages (Linux, THP in madvise mode):
/// fewer page faults when the prover first touches tens of GB.
#[cfg(target_os = "linux")]
mod huge {
    use std::alloc::{GlobalAlloc, Layout, System};
    unsafe extern "C" {
        fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
    }
    const MADV_HUGEPAGE: i32 = 14;
    const BIG: usize = 32 << 20;
    const HP: usize = 2 << 20;
    pub struct Huge;
    fn advise(p: *mut u8, size: usize) {
        if !p.is_null() && size >= BIG && std::env::var_os("BFP_NO_THP").is_none() {
            let a = (p as usize).div_ceil(HP) * HP;
            let e = (p as usize + size) / HP * HP;
            if e > a {
                // SAFETY: the range lies inside the block just returned by the allocator
                unsafe { madvise(a as *mut u8, e - a, MADV_HUGEPAGE) };
            }
        }
    }
    unsafe impl GlobalAlloc for Huge {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            let p = unsafe { System.alloc(l) };
            advise(p, l.size());
            p
        }
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
            let p = unsafe { System.alloc_zeroed(l) };
            advise(p, l.size());
            p
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            unsafe { System.dealloc(p, l) }
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
            let q = unsafe { System.realloc(p, l, n) };
            advise(q, n);
            q
        }
    }
    #[global_allocator]
    static A: Huge = Huge;
}

fn hex(b: &[u8; 32]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> [u8; 32] {
    let v: Vec<u8> = (0..64).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("root: 64 hex digits")).collect();
    v.try_into().unwrap()
}

fn read_tokens(path: &str, c: &model::Cfg) -> Result<Vec<usize>, String> {
    std::fs::read_to_string(path).map_err(|e| e.to_string()).and_then(|s| bfp::io::window(&s, c))
}

fn secs(t: Instant) -> f64 {
    t.elapsed().as_secs_f64()
}

/// Honest proof accepted; changed reply token, changed prompt token, changed weights and a
/// changed proof message rejected.
fn negatives(m: &Model, sp: &bfp::ctx::Spec, root: &[u8; 32], toks: &[usize], proof: &Proof) -> serde_json::Value {
    let c = &m.cfg;
    let mut res = serde_json::Map::new();
    let mut run = |name: &str, toks: &[usize], root: &[u8; 32], proof: &Proof, want_ok: bool| {
        let t = Instant::now();
        let r = protocol::verify(m, sp, root, toks, proof);
        let s = match &r {
            Ok(()) => "accept".to_string(),
            Err(e) => format!("reject: {e}"),
        };
        let pass = r.is_ok() == want_ok;
        println!("  verify [{name}]: {s} ({:.2}s) {}", secs(t), if pass { "AS EXPECTED" } else { "UNEXPECTED" });
        res.insert(name.into(), serde_json::json!({"result": s, "as_expected": pass}));
    };
    run("honest", toks, root, proof, true);
    let mut t2 = toks.to_vec();
    let p = c.prompt + 3;
    t2[p] = (t2[p] + 1) % c.v_real;
    run("reply token changed", &t2, root, proof, false);
    let mut t3 = toks.to_vec();
    t3[1] = (t3[1] + 1) % c.v_real;
    run("prompt token changed", &t3, root, proof, false);
    let mut r2 = *root;
    r2[0] ^= 1;
    run("other weights root", toks, &r2, proof, false);
    let mut p2 = Proof { root: proof.root, msgs: proof.msgs.clone(), openings: proof.openings.clone() };
    let k = p2.msgs.len() / 2;
    p2.msgs[k] = p2.msgs[k] + bfp::field::E::ONE;
    run("one proof message changed", toks, root, &p2, false);
    serde_json::Value::Object(res)
}

/// Cheating provers that keep the transcript consistent; the verifier must reject each.
/// Provers that ignore their own failed checks. Each witness is built on the CPU (`prove_with`):
/// the GPU witness is computed from the committed weights and cannot be doctored.
fn cheats(m: &Model, sp: &bfp::ctx::Spec, wc: protocol::WeightCommitment, toks: &[usize]) -> serde_json::Value {
    use std::sync::atomic::Ordering::Relaxed;
    let c = &m.cfg;
    let mut res = serde_json::Map::new();
    let mut record = |name: &str, r: Result<(), String>| {
        let s = match &r {
            Ok(()) => "accept".to_string(),
            Err(e) => format!("reject: {e}"),
        };
        println!("  cheat [{name}]: {s} {}", if r.is_err() { "AS EXPECTED" } else { "UNEXPECTED" });
        res.insert(name.into(), serde_json::json!({"result": s, "as_expected": r.is_err()}));
    };
    let root = wc.root;
    bfp::sumcheck::LENIENT.store(true, Relaxed);
    // 1. a reply token that is not the arg-max
    let mut t1 = toks.to_vec();
    let p = c.prompt + 2;
    t1[p] = (t1[p] + 1) % c.v_real;
    let (pf, _, wc) = protocol::prove_with(m, sp, wc, &t1, |_| {}).expect("lenient prover");
    bfp::sumcheck::LENIENT.store(false, Relaxed);
    record("reply token not the arg-max", protocol::verify(m, sp, &root, &t1, &pf));
    // 2. one softmax numerator changed in the witness (causal part, layer 0, head 0)
    bfp::sumcheck::LENIENT.store(true, Relaxed);
    let t = c.t();
    let (pf, _, mut wc) = protocol::prove_with(m, sp, wc, toks, |w| {
        let e = w.get_mut("l0.ex").unwrap();
        e[(t - 1) * t + 1] += 1;
    })
    .expect("lenient prover");
    bfp::sumcheck::LENIENT.store(false, Relaxed);
    record("softmax value changed in the witness", protocol::verify(m, sp, &root, toks, &pf));
    // 3. weights differ from the committed copy (one weight of l0.Wv moved by one)
    let mut m2 = Model { cfg: m.cfg.clone(), shifts: m.shifts.clone(), w: m.w.clone(), ex: m.ex.clone(), gt: m.gt.clone() };
    m2.w.get_mut("l0.Wv").unwrap()[0] += 1;
    wc.data[sp.tensors[sp.id("l0.Wv")].off] += bfp::field::F::ONE;
    bfp::sumcheck::LENIENT.store(true, Relaxed);
    let r = protocol::prove_with(&m2, sp, wc, toks, |_| {});
    bfp::sumcheck::LENIENT.store(false, Relaxed);
    match r {
        Ok((pf, _, _)) => record("weights differ from the commitment", protocol::verify(m, sp, &root, toks, &pf)),
        Err(e) => record("weights differ from the commitment", Err(format!("prover could not run: {e}"))),
    }
    serde_json::Value::Object(res)
}

fn run(m: Model, toks: Vec<usize>, out: Option<&str>, reps: usize, neg: bool) {
    let t = Instant::now();
    let sp = spec(&m);
    println!(
        "spec: {} tensors, {} lookups; commitments 2^{} (weights), 2^{} (witness) [{:.2}s]",
        sp.tensors.len(),
        sp.lookups.len(),
        sp.nbits[0],
        sp.nbits[1],
        secs(t)
    );
    let t = Instant::now();
    let mut wc = protocol::commit_weights(&m, &sp);
    let commit_s = secs(t);
    let root = wc.root;
    println!("commit (one-time): {commit_s:.2}s, id {}", protocol::commitment_id(&m, &root));
    let mut runs = vec![];
    for rep in 0..reps {
        let t = Instant::now();
        let (proof, tm, wc2) = match protocol::prove(&m, &sp, wc, &toks) {
            Ok(x) => x,
            Err(e) => {
                println!("prove refused: {e}");
                std::process::exit(2);
            }
        };
        wc = wc2;
        let prove_s = secs(t);
        println!(
            "prove #{rep}: {prove_s:.2}s, proof {:.2} MB (messages {:.2} MB, openings {:?} MB)",
            proof.bytes() as f64 / 1e6,
            proof.msgs.len() as f64 * 16.0 / 1e6,
            proof.openings.iter().map(|o| (o.bytes() as f64 / 1e4).round() / 1e2).collect::<Vec<_>>()
        );
        let digest = blake3::hash(&bfp::io::encode(&proof)).to_hex().to_string();
        println!("proof blake3 {digest}");
        for (n, s) in &tm.0 {
            println!("    {s:8.2}s  {n}");
        }
        let t = Instant::now();
        let ok = protocol::verify_tally(&m, &sp, &root, &toks, &proof);
        let verify_s = secs(t);
        println!("verify #{rep}: {:?} in {verify_s:.2}s", ok.as_ref().map(|_| "accept"));
        if let (Ok(tl), 0) = (&ok, rep) {
            println!("soundness (estimate, not proved): total {:.1} bits", tl.total);
            for x in &tl.terms {
                println!("    {:6.1} bits  {}  [{}]", x.bits, x.name, x.basis);
            }
        }
        let tally = ok.as_ref().ok().cloned();
        let negs = if neg && rep == 0 {
            let inputs = negatives(&m, &sp, &root, &toks, &proof);
            // the cheats use up the commitment (two do not fit on the GPU), so commit again after
            let cheating = cheats(&m, &sp, wc, &toks);
            wc = protocol::commit_weights(&m, &sp);
            serde_json::json!({"inputs": inputs, "cheating_provers": cheating})
        } else {
            serde_json::Value::Null
        };
        runs.push(serde_json::json!({
            "prove_s": prove_s, "verify_s": verify_s, "accepted": ok.is_ok(),
            "proof_bytes": proof.bytes(), "proof_blake3": digest, "phases": tm.0, "negatives": negs, "soundness": tally,
        }));
        if ok.is_err() {
            break;
        }
    }
    if let Some(o) = out {
        let rec = serde_json::json!({
            "commit_s": commit_s, "threads": rayon::current_num_threads(),
            "commitment_nbits": sp.nbits, "lookups": sp.lookups.len(), "runs": runs,
        });
        std::fs::write(o, serde_json::to_string_pretty(&rec).unwrap()).unwrap();
        println!("wrote {o}");
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let flag = |f: &str| a.iter().position(|x| x == f).map(|i| a[i + 1].clone());
    let reps: usize = flag("--reps").map(|x| x.parse().unwrap()).unwrap_or(1);
    let out = flag("--out");
    match a.get(1).map(|s| s.as_str()) {
        Some("tiny") => {
            let m = model::tiny_model(flag("--seed").map(|x| x.parse().unwrap()).unwrap_or(1));
            let prompt: Vec<usize> = (0..m.cfg.prompt).map(|i| (i * 7 + 3) % m.cfg.v_real).collect();
            let reply = match m.greedy(&prompt) {
                Ok(r) => r,
                Err(e) => {
                    println!("tiny model refused: {}", e.0);
                    std::process::exit(2);
                }
            };
            let toks = [prompt, reply].concat();
            println!("tiny window: {toks:?}");
            run(m, toks, out.as_deref(), reps, true);
        }
        // check commands (scripts/checks.py drives them)
        Some("public") => {
            // bfp public CALIB OUT.json: the public parameters, no weights
            let m = model::load_gpt2(&a[2]);
            std::fs::write(&a[3], serde_json::to_string(&bfp::io::public_json(&m)).unwrap()).unwrap();
            let pm = bfp::io::load_public(&a[3]);
            assert_eq!(protocol::params_digest(&m), protocol::params_digest(&pm), "public parameters differ");
            println!("wrote {}: params digest {}", a[3], hex(&protocol::params_digest(&pm)));
        }
        Some("perturb") => {
            // bfp perturb CALIB OUT TENSOR INDEX
            let rec = bfp::io::perturb(&a[2], &a[3], &a[4], a[5].parse().unwrap());
            println!("{rec}");
        }
        Some("prove-file") => {
            // bfp prove-file CALIB TOKENS.json OUT.bin [--commit-dir DIR]: commit the weights of
            // --commit-dir (default CALIB), prove with the weights of CALIB
            let m = model::load_gpt2(&a[2]);
            let sp = spec(&m);
            let toks = read_tokens(&a[3], &m.cfg).unwrap_or_else(|e| {
                println!("{}", serde_json::json!({"refused": e}));
                std::process::exit(3)
            });
            let wc = match flag("--commit-dir") {
                Some(d) => protocol::commit_weights(&model::load_gpt2(&d), &sp),
                None => protocol::commit_weights(&m, &sp),
            };
            let root = wc.root;
            let t = Instant::now();
            match protocol::prove(&m, &sp, wc, &toks) {
                Ok((proof, _, _)) => {
                    let b = bfp::io::encode(&proof);
                    std::fs::write(&a[4], &b).unwrap();
                    println!("{}", serde_json::json!({"root": hex(&root), "prove_s": secs(t), "proof_file_bytes": b.len(), "proof_payload_bytes": proof.bytes()}));
                }
                Err(e) => {
                    println!("{}", serde_json::json!({"root": hex(&root), "refused": e, "prove_s": secs(t)}));
                    std::process::exit(3);
                }
            }
        }
        Some("root") => {
            // bfp root CALIB: the weights commitment root (the commit record)
            let m = model::load_gpt2(&a[2]);
            let sp = spec(&m);
            println!("{}", hex(&protocol::commit_weights(&m, &sp).root));
        }
        Some("verify-file") => {
            // bfp verify-file PUBLIC.json ROOT_HEX TOKENS.json PROOF.bin: exit 0 accept, 1 reject
            let m = bfp::io::load_public(&a[2]);
            let sp = spec(&m);
            let root = unhex(&a[3]);
            let toks = read_tokens(&a[4], &m.cfg);
            let t = Instant::now();
            let r = toks.and_then(|toks| {
                let b = std::fs::read(&a[5]).map_err(|e| e.to_string())?;
                protocol::verify_tally(&m, &sp, &root, &toks, &bfp::io::decode(&b)?)
            });
            match r {
                Ok(tl) => println!("{}", serde_json::json!({"verdict": "accept", "verify_s": secs(t), "soundness_total_bits": tl.total})),
                Err(e) => {
                    println!("{}", serde_json::json!({"verdict": "reject", "why": e, "verify_s": secs(t)}));
                    std::process::exit(1);
                }
            }
        }
        Some("gpt2") => {
            let dir = &a[2];
            let w: usize = flag("--window").map(|x| x.parse().unwrap()).unwrap_or(0);
            let t = Instant::now();
            let m = model::load_gpt2(dir);
            println!("loaded integer GPT-2 in {:.1}s", secs(t));
            let ws: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/windows.json")).unwrap()).unwrap();
            let get = |k: &str| -> Vec<usize> { ws[w][k].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect() };
            let toks = [get("prompt"), get("reply_int")].concat();
            run(m, toks, out.as_deref(), reps, a.iter().any(|x| x == "--negatives"));
        }
        Some("sweep") => {
            // every witness tensor, changed by one at three positions; the verifier must reject.
            // Some positions are not stored: a change there may leave the honest proof as it was
            use std::sync::atomic::Ordering::Relaxed;
            let m = model::tiny_model(flag("--seed").map(|x| x.parse().unwrap()).unwrap_or(1));
            let prompt: Vec<usize> = (0..m.cfg.prompt).map(|i| (i * 7 + 3) % m.cfg.v_real).collect();
            let toks = [prompt.clone(), m.greedy(&prompt).ok().unwrap()].concat();
            let sp = spec(&m);
            let fwd = m.forward(&toks).ok().unwrap();
            let mut names: Vec<String> = fwd.keys().cloned().collect();
            names.sort();
            let (honest, _, mut wc) = protocol::prove(&m, &sp, protocol::commit_weights(&m, &sp), &toks).expect("honest prover");
            let honest = bfp::io::encode(&honest);
            let root = wc.root;
            let (mut rej, mut same, mut acc) = (0, 0, vec![]);
            for n in &names {
                let len = fwd[n].len();
                for idx in [0, len / 2 + 1, len - 1] {
                    bfp::sumcheck::LENIENT.store(true, Relaxed);
                    let r = protocol::prove_with(&m, &sp, wc, &toks, |w| w.get_mut(n).unwrap()[idx] += 1);
                    bfp::sumcheck::LENIENT.store(false, Relaxed);
                    let (pf, _, w2) = r.expect("lenient prover");
                    wc = w2;
                    match protocol::verify(&m, &sp, &root, &toks, &pf) {
                        Err(_) => rej += 1,
                        Ok(()) if bfp::io::encode(&pf) == honest => same += 1,
                        Ok(()) => acc.push(format!("{n}[{idx}]")),
                    }
                }
            }
            println!("sweep: {} tensors x 3 positions: {rej} rejected, {same} unchanged (the honest proof), {} accepted: {:?}", names.len(), acc.len(), acc);
            std::process::exit(!acc.is_empty() as i32);
        }
        Some("spec") => {
            let m = model::load_gpt2(&a[2]);
            let sp = spec(&m);
            let (place, nt) = bfp::ctx::merged_layout(&sp);
            let rows: usize = place.iter().map(|p| 1usize << p.bits).sum();
            println!("tensors {}, lookups {}, nbits {:?}", sp.tensors.len(), sp.lookups.len(), sp.nbits);
            println!("stored {:?} of {:?} entries (weights, witness, virtual)", [0, 1, 2].map(|c| sp.used(c)), [sp.used(0), sp.size(1), sp.size(2)]);
            println!("lookup rows {rows} (tree 2^{nt})");
        }
        _ => eprintln!("usage: bfp tiny [--seed N] | bfp gpt2 DIR [--window I] [--reps N] [--negatives] [--out FILE]"),
    }
}
