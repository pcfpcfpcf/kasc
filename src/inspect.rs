//! `kascd inspect`: everything a reviewer needs to know about one `.kasc` file.

use std::path::Path;

use crate::kasc::{self, KascError};

const ROUTER_SECTION: &str = "kasc.router";

pub fn run(path: &Path) -> Result<(), KascError> {
    let module = kasc::load_kasc(path)?;
    let pretty = |key: &str| serde_json::to_string_pretty(&module.sections[key]).unwrap_or_default();
    println!("file: {}  ({} bytes, storage {})", path.display(), module.file_bytes, module.abi.storage);
    println!(
        "module: {}  input width {}  outputs {}",
        module.name,
        module.input_width(),
        module.abi.output_columns.len()
    );
    println!("\n== kasc.abi ==\n{}", pretty("kasc.abi"));
    println!("\n== kasc.router (summary) ==");
    if let Some(stages) = module.sections[ROUTER_SECTION].as_object() {
        for (stage, spec) in stages {
            println!("  {stage}: {spec}");
        }
    }
    println!(
        "  stage1 centroid: {} embedding dims, |c| = {:.4}",
        module.centroid.len(),
        kasc::dot(&module.centroid, &module.centroid).sqrt()
    );
    println!("\n== kasc.receipt ==\n{}", pretty("kasc.receipt"));
    println!("\n== tensors ({}) ==", module.tensors.len());
    for tensor in &module.tensors {
        println!("  {:<16} {:<4} {:?}", tensor.name, tensor.dtype, tensor.shape);
    }
    Ok(())
}
