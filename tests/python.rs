//! The Python suites under scripts/, run here so `cargo test` covers the compiler's Python side:
//! - test_kasc_sandbox.py: the WSP sandbox fails closed. A rogue synthesis script cannot reach the
//!   network, write or read outside its temp dir, or see kascd's environment, and a script that
//!   tries is rejected.
//! - test_kasc_compile_worker.py: the compile worker certifies each module's threshold on samples
//!   it never trained on, recompiles a route on what its module declined, and refuses a candidate
//!   it cannot vouch for (no certificate, no gain over the active module, non-finite tensors).
//! - test_kasc_table.py: a decision table compiles to an INT8 network that answers exactly as the
//!   table does on both sides of every threshold, and a table that cannot be compiled is refused.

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
fn the_compile_worker_certifies_recompiles_and_refuses() {
    run_suite("test_kasc_compile_worker.py");
}

#[test]
fn a_decision_table_compiles_to_a_network_that_answers_as_it_does() {
    run_suite("test_kasc_table.py");
}
