//! Mechanism switches, from the environment. BFP_GPU=1|0 (default 0).

use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct Mech {
    pub gpu: bool,
}

pub fn get() -> &'static Mech {
    static M: OnceLock<Mech> = OnceLock::new();
    M.get_or_init(|| Mech { gpu: std::env::var("BFP_GPU").is_ok_and(|v| v == "1") })
}
