//! Finds the two things kascd needs from the host without manual exports: the ONNX Runtime
//! shared library and the cached `BAAI/bge-base-en-v1.5` snapshot. Each search returns the
//! first match, or an error listing every place it looked.

use std::path::{Path, PathBuf};

use crate::embed;
use crate::home::Home;

/// Overrides the ONNX Runtime search when set (the variable `ort` itself reads).
pub const RUNTIME_LIB_ENV: &str = "ORT_DYLIB_PATH";
pub const EMBEDDER_DIR_ENV: &str = "KASC_EMBEDDER_DIR";
pub const COMPILE_WORKER_ENV: &str = "KASC_COMPILE_WORKER";
const COMPILE_WORKER: &str = "scripts/kasc_compile_worker.py";
const RUNTIME_LIB_NAMES: [&str; 3] = ["libonnxruntime.so", "libonnxruntime.so.1", "libonnxruntime.dylib"];
const VENDOR_DIR: &str = "vendor/onnxruntime";
/// How far above the executable to look for `vendor/` (a `target/release/kascd` build is two
/// levels below the repository root).
const EXE_ANCESTOR_LEVELS: usize = 3;
const SYSTEM_LIB_DIRS: [&str; 5] =
    ["/usr/local/lib", "/usr/lib", "/usr/lib64", "/usr/lib/x86_64-linux-gnu", "/opt/homebrew/lib"];
const EMBEDDER_REPO_DIR: &str = "models--BAAI--bge-base-en-v1.5";
const HF_HOME_ENV: &str = "HF_HOME";
const HF_DEFAULT_CACHE: &str = ".cache/huggingface";

/// `$ORT_DYLIB_PATH`, `./vendor/onnxruntime`, `vendor/onnxruntime` above the executable,
/// `$KASC_HOME/lib`, `$LD_LIBRARY_PATH`, then the usual system library directories.
pub fn onnxruntime(home: &Home) -> Result<PathBuf, String> {
    if let Some(explicit) = std::env::var_os(RUNTIME_LIB_ENV).filter(|v| !v.is_empty()) {
        let path = PathBuf::from(explicit);
        return match path.is_file() {
            true => Ok(absolute(&path)),
            false => Err(format!("{RUNTIME_LIB_ENV} is {} but no file is there", path.display())),
        };
    }
    let mut dirs = vec![PathBuf::from(VENDOR_DIR)];
    if let Ok(exe) = std::env::current_exe() {
        dirs.extend(exe.ancestors().skip(1).take(EXE_ANCESTOR_LEVELS).map(|dir| dir.join(VENDOR_DIR)));
    }
    dirs.push(home.lib_dir());
    if let Some(paths) = std::env::var_os("LD_LIBRARY_PATH") {
        dirs.extend(std::env::split_paths(&paths));
    }
    dirs.extend(SYSTEM_LIB_DIRS.iter().map(PathBuf::from));
    let candidates: Vec<PathBuf> =
        dirs.iter().flat_map(|dir| RUNTIME_LIB_NAMES.iter().map(move |name| dir.join(name))).collect();
    candidates.iter().find(|path| path.is_file()).map(|path| absolute(path)).ok_or_else(|| {
        format!(
            "cannot find ONNX Runtime (>= 1.23). Looked in: {}. Run scripts/fetch_onnxruntime.sh, copy \
             libonnxruntime.so into {}, or set {RUNTIME_LIB_ENV}",
            dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", "),
            home.lib_dir().display()
        )
    })
}

/// `configured` (config.toml or `--embedder-dir`) if non-empty, else `$KASC_EMBEDDER_DIR`, else
/// the newest complete bge-base-en-v1.5 snapshot in the Hugging Face cache.
pub fn embedder_dir(configured: &str) -> Result<PathBuf, String> {
    let explicit = Some(configured.to_string())
        .filter(|c| !c.is_empty())
        .or_else(|| std::env::var(EMBEDDER_DIR_ENV).ok().filter(|v| !v.is_empty()));
    if let Some(dir) = explicit {
        let dir = PathBuf::from(dir);
        return match embedder_complete(&dir) {
            true => Ok(absolute(&dir)),
            false => Err(format!(
                "embedder dir {} has no {} and {}",
                dir.display(),
                embed::TOKENIZER_FILE,
                embed::MODEL_FILE
            )),
        };
    }
    let cache = std::env::var_os(HF_HOME_ENV)
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| Path::new(&home).join(HF_DEFAULT_CACHE)))
        .ok_or("cannot locate the Hugging Face cache: HOME is not set")?;
    let snapshots = cache.join("hub").join(EMBEDDER_REPO_DIR).join("snapshots");
    newest_complete_snapshot(&snapshots).ok_or_else(|| {
        format!(
            "no BAAI/bge-base-en-v1.5 snapshot with {} and {} under {}. Run scripts/setup.sh, or set {EMBEDDER_DIR_ENV} \
             or embedder_dir in config.toml",
            embed::TOKENIZER_FILE,
            embed::MODEL_FILE,
            snapshots.display()
        )
    })
}

/// `$KASC_COMPILE_WORKER`, `./scripts/kasc_compile_worker.py`, then `scripts/` above the
/// executable (a `target/release/kascd` build is two levels below the repository root).
pub fn compile_worker() -> Result<PathBuf, String> {
    if let Some(explicit) = std::env::var_os(COMPILE_WORKER_ENV).filter(|v| !v.is_empty()) {
        let path = PathBuf::from(explicit);
        return match path.is_file() {
            true => Ok(absolute(&path)),
            false => Err(format!("{COMPILE_WORKER_ENV} is {} but no file is there", path.display())),
        };
    }
    let mut candidates = vec![PathBuf::from(COMPILE_WORKER)];
    if let Ok(exe) = std::env::current_exe() {
        candidates.extend(exe.ancestors().skip(1).take(EXE_ANCESTOR_LEVELS).map(|dir| dir.join(COMPILE_WORKER)));
    }
    candidates.iter().find(|path| path.is_file()).map(|path| absolute(path)).ok_or_else(|| {
        format!(
            "cannot find {COMPILE_WORKER} (looked in: {}); set {COMPILE_WORKER_ENV}",
            candidates.iter().map(|c| c.display().to_string()).collect::<Vec<_>>().join(", ")
        )
    })
}

fn newest_complete_snapshot(snapshots: &Path) -> Option<PathBuf> {
    let mut complete: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(snapshots)
        .ok()?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|dir| embedder_complete(dir))
        .map(|dir| (dir.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), dir))
        .collect();
    complete.sort();
    complete.pop().map(|(_, dir)| dir)
}

fn embedder_complete(dir: &Path) -> bool {
    dir.join(embed::TOKENIZER_FILE).is_file() && dir.join(embed::MODEL_FILE).is_file()
}

/// Made absolute against the working directory, so a daemon started elsewhere finds it too.
fn absolute(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kasc::tests::scratch_dir;

    #[test]
    fn newest_complete_snapshot_skips_partial_downloads() {
        let snapshots = scratch_dir("discover-snapshots");
        let partial = snapshots.join("aaaa");
        std::fs::create_dir_all(partial.join("onnx")).unwrap();
        std::fs::write(partial.join(embed::TOKENIZER_FILE), "{}").unwrap();
        assert_eq!(newest_complete_snapshot(&snapshots), None, "a snapshot without the model is not usable");
        let full = snapshots.join("bbbb");
        std::fs::create_dir_all(full.join("onnx")).unwrap();
        std::fs::write(full.join(embed::TOKENIZER_FILE), "{}").unwrap();
        std::fs::write(full.join(embed::MODEL_FILE), "").unwrap();
        assert_eq!(newest_complete_snapshot(&snapshots), Some(full));
    }

    #[test]
    fn explicit_embedder_dir_must_be_complete() {
        let dir = scratch_dir("discover-explicit");
        let error = embedder_dir(dir.to_str().unwrap()).unwrap_err();
        assert!(error.contains("has no tokenizer.json"), "{error}");
    }
}
