// Builds the CUDA kernels when the `cuda` feature is on (needs nvcc on PATH).
use std::process::Command;
fn main() {
    println!("cargo:rerun-if-changed=cuda");
    if std::env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }
    let out = std::env::var("OUT_DIR").unwrap();
    let o = format!("{out}/prover.o");
    let ok = Command::new("nvcc").args(["-O3", "-std=c++17", "-arch=sm_90", "-Xcompiler", "-fPIC", "-c", "cuda/prover.cu", "-o", &o]).status().expect("nvcc").success();
    assert!(ok, "nvcc failed");
    let ok = Command::new("ar").args(["rcs", &format!("{out}/libbfpcuda.a"), &o]).status().unwrap().success();
    assert!(ok);
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static=bfpcuda");
    let cuda = std::env::var("CUDA_HOME").unwrap_or("/usr/local/cuda".into());
    println!("cargo:rustc-link-search=native={cuda}/lib64");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
