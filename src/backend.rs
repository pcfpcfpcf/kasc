//! Seam 3: the reflex backend. Anything that can load a `.kasc` file and map an input vector
//! to a verdict can run modules; the router only talks to this trait.

use std::path::Path;

use crate::kasc::{self, Kasc, KascError, Verdict};

pub trait ReflexBackend: Send + Sync {
    fn load(path: &Path) -> Result<Self, KascError>
    where
        Self: Sized;

    /// Stage 2 gate plus the module body; `x.len()` must equal the module's input width.
    fn forward(&self, x: &[f32]) -> Verdict;

    /// The parsed artifact: ABI, router centroid, receipt and tensor summary.
    fn metadata(&self) -> &Kasc;
}

/// Day 1 backend: the dequantised dense loop on the CPU, no external runtime.
pub struct NativeCpu {
    module: Kasc,
}

impl ReflexBackend for NativeCpu {
    fn load(path: &Path) -> Result<Self, KascError> {
        Ok(NativeCpu { module: kasc::load_kasc(path)? })
    }

    fn forward(&self, x: &[f32]) -> Verdict {
        self.module.decide(x)
    }

    fn metadata(&self) -> &Kasc {
        &self.module
    }
}
