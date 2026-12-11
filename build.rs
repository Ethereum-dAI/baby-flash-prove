// Builds the CUDA kernels when the `cuda` feature is on (needs nvcc on PATH).
fn main() {
    println!("cargo:rerun-if-changed=cuda/encode.cu");
    if std::env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }
    let out = std::env::var("OUT_DIR").unwrap();
    let ok = std::process::Command::new("nvcc")
        .args(["-O3", "-arch=sm_90", "-Xcompiler", "-fPIC", "-c", "cuda/encode.cu", "-o", &format!("{out}/encode.o")])
        .status()
        .expect("nvcc")
        .success();
    assert!(ok, "nvcc failed");
    let ok = std::process::Command::new("ar").args(["rcs", &format!("{out}/libbfpcuda.a"), &format!("{out}/encode.o")]).status().unwrap().success();
    assert!(ok);
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static=bfpcuda");
    let cuda = std::env::var("CUDA_HOME").unwrap_or("/usr/local/cuda".into());
    println!("cargo:rustc-link-search=native={cuda}/lib64");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
