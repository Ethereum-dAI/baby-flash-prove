//! Mechanism switches, from the environment. BFP_GPU=1|0 (default 0).

use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct Mech {
    pub gpu: bool,
}

pub fn get() -> &'static Mech {
    static M: OnceLock<Mech> = OnceLock::new();
    M.get_or_init(|| {
        from_env(std::env::var("BFP_GPU").ok().as_deref()).unwrap_or_else(|e| {
            eprintln!("error: {e}");
            std::process::exit(2)
        })
    })
}

/// The switches for a value of BFP_GPU; asking for the GPU in a build without it is an error, not a
/// silent fall-back to the CPU prover.
pub fn from_env(gpu: Option<&str>) -> Result<Mech, String> {
    let gpu = gpu == Some("1");
    if gpu && !cfg!(feature = "cuda") {
        return Err("BFP_GPU=1 needs a build with --features cuda".into());
    }
    Ok(Mech { gpu })
}

#[cfg(test)]
mod tests {
    #[test]
    fn gpu_without_cuda_is_an_error() {
        assert!(!super::from_env(None).unwrap().gpu);
        assert!(!super::from_env(Some("0")).unwrap().gpu);
        assert_eq!(super::from_env(Some("1")).is_ok(), cfg!(feature = "cuda"));
    }
}
