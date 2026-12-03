//! The Python suites under scripts/, run here so `cargo test` covers the compiler's Python side:
//! - test_kasc_sandbox.py: the WSP sandbox fails closed. A rogue synthesis script cannot reach the
//!   network, write or read outside its temp dir, or see kascd's environment, and a script that
//!   tries is rejected.
//! - test_kasc_compile_worker.py: the compile worker refuses a candidate with non-finite tensors.

use std::ffi::OsString;
use std::path::Path;

/// Runs `scripts/<suite>` with the interpreter kascd's compiler runs (discover::python): the
/// repository's venv, else python3.
fn run_suite(suite: &str) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let venv = root.join(".venv/bin/python3");
    let python: OsString = if venv.is_file() { venv.into() } else { "python3".into() };
    let output =
        std::process::Command::new(&python).arg(root.join("scripts").join(suite)).output().expect("python runs");
    let report = String::from_utf8_lossy(&output.stderr);
    println!("{report}");
    assert!(output.status.success(), "{suite} failed:\n{report}");
}

#[test]
fn rogue_wsp_scripts_are_blocked_and_rejected() {
    run_suite("test_kasc_sandbox.py");
}

#[test]
fn the_compile_worker_refuses_non_finite_tensors() {
    run_suite("test_kasc_compile_worker.py");
}
