//! Mechanism switches, from the environment, so one binary runs every variant.
//! BFP_OPEN=row|col (default row), BFP_LOGUP=gkr|inv (default gkr), BFP_GPU=1|0 (default 0).

use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct Mech {
    pub open_rowmajor: bool,
    pub logup_gkr: bool,
    pub gpu: bool,
}

pub fn get() -> &'static Mech {
    static M: OnceLock<Mech> = OnceLock::new();
    M.get_or_init(|| {
        let v = |k: &str, d: &str| std::env::var(k).unwrap_or(d.to_string());
        Mech { open_rowmajor: v("BFP_OPEN", "row") == "row", logup_gkr: v("BFP_LOGUP", "gkr") == "gkr", gpu: v("BFP_GPU", "0") == "1" }
    })
}
