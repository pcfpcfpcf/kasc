//! The WSP sandbox fails closed (scripts/test_kasc_sandbox.py): a rogue synthesis script cannot
//! reach the network, write or read outside its temp dir, or see kascd's environment, and a
//! script that tries is rejected. Run here so `cargo test` covers the Python side too.

#[test]
fn rogue_wsp_scripts_are_blocked_and_rejected() {
    let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/test_kasc_sandbox.py");
    let output = std::process::Command::new("python3").arg(&script).output().expect("python3 runs");
    let report = String::from_utf8_lossy(&output.stderr);
    println!("{report}");
    assert!(output.status.success(), "sandbox tests failed:\n{report}");
}
