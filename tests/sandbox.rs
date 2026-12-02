//! The WSP sandbox fails closed (scripts/test_kasc_sandbox.py): a rogue synthesis script cannot
//! reach the network, write or read outside its temp dir, or see kascd's environment, and a
//! script that tries is rejected. Run here so `cargo test` covers the Python side too.

use std::ffi::OsString;
use std::path::Path;

#[test]
fn rogue_wsp_scripts_are_blocked_and_rejected() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    // The interpreter kascd's compiler runs (discover::python): the repository's venv, else python3.
    let venv = root.join(".venv/bin/python3");
    let python: OsString = if venv.is_file() { venv.into() } else { "python3".into() };
    let output = std::process::Command::new(&python)
        .arg(root.join("scripts/test_kasc_sandbox.py"))
        .output()
        .expect("python runs");
    let report = String::from_utf8_lossy(&output.stderr);
    println!("{report}");
    assert!(output.status.success(), "sandbox tests failed:\n{report}");
}
