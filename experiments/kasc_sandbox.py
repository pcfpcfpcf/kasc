"""kasc-sandbox: runs one untrusted WSP script with no network and no writes outside a temp dir.
v1's compile worker ran the scripts its synthesis LLM wrote here; kascd now asks for decision
tables and runs no generated code, so only experiment G3's script arm (experiments/v1_script.py)
uses it.

    run(script_text, payload) -> dict      # raises SandboxRefused; never returns a partial result

The script (written by the compiler LLM) runs as `python -I -S` with an empty environment, its
own temp dir as the working directory, RLIMIT_CPU 30 s, RLIMIT_FSIZE 16 MiB, no core files and a
60 s wall clock. Isolation depends on the platform:

- Linux: `unshare --net --map-root-user` (a fresh network namespace with only a downed loopback),
  then Landlock (Linux >= 5.13): read-only access to the Python installation and nothing else,
  read-write access to the temp dir, applied with no_new_privs before the script is loaded.
  RLIMIT_AS caps memory at 1 GiB.
- macOS: `sandbox-exec` with a Seatbelt profile written for the run. Everything is denied except
  running and reading the Python installation, reading the system libraries the loader maps, and
  reading and writing the temp dir: no network, no new processes. The bootstrap checks it is
  confined before the script is loaded. macOS enforces no address-space limit, so the CPU and
  wall-clock limits bound a runaway script there.
- Anything else: no run.

The script reads the payload as JSON on stdin and must print one JSON object on stdout. Anything
else (a missing primitive, a non-zero exit, a timeout, output that is not one JSON object) raises
SandboxRefused: the sandbox fails closed and the caller falls back to a template that runs no
generated code.

`python experiments/kasc_sandbox.py --inside DIR SCRIPT` is the in-sandbox bootstrap; it is not
meant to be run by hand.
"""

import ctypes
import errno
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CPU_SECONDS = 30
WALL_SECONDS = 60
ADDRESS_SPACE_BYTES = 1 << 30  # Linux only (see the module docstring)
FILE_SIZE_BYTES = 16 << 20
STDERR_TAIL_BYTES = 2048
# The bootstrap's exit status when it cannot confine itself; the script never ran.
EXIT_UNCONFINED = 70
HELPER = Path(__file__).with_name("kasc_wsp.py")
BOOTSTRAP = Path(__file__).resolve()

# Landlock syscalls and flags (linux/landlock.h); the numbers are the same on every architecture.
SYS_CREATE_RULESET, SYS_ADD_RULE, SYS_RESTRICT_SELF = 444, 445, 446
CREATE_RULESET_VERSION = 1
RULE_PATH_BENEATH = 1
PR_SET_NO_NEW_PRIVS = 38
ACCESS_EXECUTE, ACCESS_READ_FILE, ACCESS_READ_DIR = 1 << 0, 1 << 2, 1 << 3
READ_ONLY = ACCESS_EXECUTE | ACCESS_READ_FILE | ACCESS_READ_DIR

# Seatbelt: what a confined interpreter reads besides its installation and the temp dir. The
# loader maps system libraries from these trees and lists "/" while it starts.
SEATBELT_SYSTEM_TREES = ("/usr/lib", "/System")
SEATBELT_DEVICES = ("/dev/null", "/dev/urandom", "/dev/random")
LIBSYSTEM = "/usr/lib/libSystem.B.dylib"


class SandboxRefused(Exception):
    """The script did not run to a clean result inside the sandbox; nothing it produced is used."""


def run(script_text, payload, python=sys.executable):
    parent = Path(tempfile.mkdtemp(prefix="kasc-wsp-")).resolve()
    try:
        work = parent / "work"
        work.mkdir()
        (work / "script.py").write_text(script_text, encoding="utf-8")
        shutil.copy(HELPER, work / HELPER.name)
        command = isolated_command(python, parent, work)
        stdout_path, stderr_path = parent / "stdout", parent / "stderr"
        with open(stdout_path, "wb") as out, open(stderr_path, "wb") as err:
            try:
                done = subprocess.run(command, input=json.dumps(payload).encode(), stdout=out, stderr=err,
                                      cwd=work, env={}, timeout=WALL_SECONDS)
            except subprocess.TimeoutExpired:
                raise SandboxRefused(f"WSP script ran past {WALL_SECONDS} s") from None
        tail = stderr_path.read_bytes()[-STDERR_TAIL_BYTES:].decode("utf-8", "replace").strip()
        if done.returncode != 0:
            raise SandboxRefused(f"WSP script exited {done.returncode}: {tail or 'no stderr'}")
        try:
            result = json.loads(stdout_path.read_bytes())
        except (ValueError, UnicodeDecodeError) as error:
            raise SandboxRefused(f"WSP script did not print one JSON object: {error}") from None
        if not isinstance(result, dict):
            raise SandboxRefused("WSP script printed JSON that is not an object")
        return result
    finally:
        shutil.rmtree(parent, ignore_errors=True)


def isolated_command(python, parent, work):
    """The command that starts the bootstrap under this platform's isolation."""
    bootstrap = ["-I", "-S", str(BOOTSTRAP), "--inside", str(work), "script.py"]
    if sys.platform.startswith("linux"):
        require_tool("unshare", "the WSP path needs util-linux")
        return ["unshare", "--net", "--map-root-user", python, *bootstrap]
    if sys.platform == "darwin":
        require_tool("sandbox-exec", "the WSP path needs macOS's sandbox-exec")
        # The real binary: a venv's symlinks lead through directories the profile does not open,
        # and -I -S needs nothing from the venv.
        interpreter = os.path.realpath(python)
        profile = parent / "profile.sb"
        profile.write_text(seatbelt_profile(work), encoding="utf-8")
        return ["sandbox-exec", "-f", str(profile), interpreter, *bootstrap]
    raise SandboxRefused(f"no WSP sandbox on {sys.platform}; only Linux and macOS have one")


def require_tool(name, why):
    if shutil.which(name) is None:
        raise SandboxRefused(f"{name}(1) not found; {why}")


def seatbelt_profile(work):
    """Deny everything, then allow this interpreter's installation (its prefix and, for a venv,
    the base it was made from), the system libraries, the bootstrap and the temp dir. No rule
    mentions the network or process creation, so both stay denied; an interpreter outside the
    installation is denied too, and the run fails closed."""
    installation = sorted({os.path.realpath(sys.prefix), os.path.realpath(sys.base_prefix)})

    def subpaths(paths):
        return " ".join(f"(subpath {json.dumps(p)})" for p in paths)

    def literals(paths):
        return " ".join(f"(literal {json.dumps(p)})" for p in paths)

    return "\n".join([
        "(version 1)",
        "(deny default)",
        f"(allow process-exec {subpaths(installation)})",
        "(allow file-read-metadata)",
        '(allow file-read-data (literal "/"))',
        f"(allow file-read* {subpaths([*installation, *SEATBELT_SYSTEM_TREES, str(work)])}"
        f" {literals([*SEATBELT_DEVICES, str(BOOTSTRAP)])})",
        f'(allow file-write* {subpaths([str(work)])} (literal "/dev/null"))',
        "(allow sysctl-read)",
        "",
    ])


# --- Inside the sandbox: stdlib only, runs before any untrusted code ---------------------------


def handled_access(abi):
    """Every filesystem right this Landlock ABI knows, so none is left unrestricted."""
    last_bit = 12 if abi == 1 else 13 if abi == 2 else 14 if abi < 5 else 15
    return (1 << (last_bit + 1)) - 1


def restrict_filesystem(writable):
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long

    class RulesetAttr(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64)]

    class PathBeneath(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

    abi = libc.syscall(SYS_CREATE_RULESET, None, ctypes.c_size_t(0), ctypes.c_uint32(CREATE_RULESET_VERSION))
    if abi < 1:
        raise OSError(ctypes.get_errno(), "Landlock is not available")
    everything = handled_access(abi)
    attr = RulesetAttr(everything)
    ruleset = libc.syscall(SYS_CREATE_RULESET, ctypes.byref(attr), ctypes.c_size_t(ctypes.sizeof(attr)),
                           ctypes.c_uint32(0))
    if ruleset < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset")

    def allow(path, access):
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            rule = PathBeneath(access, fd)
            if libc.syscall(SYS_ADD_RULE, ruleset, RULE_PATH_BENEATH, ctypes.byref(rule), ctypes.c_uint32(0)) < 0:
                raise OSError(ctypes.get_errno(), f"landlock_add_rule {path}")
        finally:
            os.close(fd)

    # The interpreter and its standard library; the realpaths cover a /lib -> /usr/lib symlink.
    readable = {os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, os.path.dirname(sys.executable),
                                               "/lib", "/lib64") if os.path.exists(p)}
    for path in readable:
        allow(path, READ_ONLY)
    allow(writable, everything)
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS)")
    if libc.syscall(SYS_RESTRICT_SELF, ruleset, ctypes.c_uint32(0)) != 0:
        raise OSError(ctypes.get_errno(), "landlock_restrict_self")
    os.close(ruleset)


def require_seatbelt():
    """sandbox_check(pid, NULL, 0) is 1 once a Seatbelt profile confines the process. A
    bootstrap started without sandbox-exec must not run the script."""
    libsystem = ctypes.CDLL(LIBSYSTEM, use_errno=True)
    if libsystem.sandbox_check(os.getpid(), None, 0) != 1:
        raise OSError(errno.EPERM, "not confined by sandbox-exec")


def enter(work):
    """Applies every restriction to this process; raises OSError if any cannot be applied."""
    import resource

    limits = [(resource.RLIMIT_CPU, CPU_SECONDS), (resource.RLIMIT_FSIZE, FILE_SIZE_BYTES), (resource.RLIMIT_CORE, 0)]
    if sys.platform.startswith("linux"):
        limits.append((resource.RLIMIT_AS, ADDRESS_SPACE_BYTES))
    for limit, value in limits:
        resource.setrlimit(limit, (value, value))
    # Imported before the filesystem closes, so the helper's own imports resolve.
    import json as _json  # noqa: F401

    if sys.platform.startswith("linux"):
        restrict_filesystem(work)
    elif sys.platform == "darwin":
        require_seatbelt()
    else:
        raise OSError(errno.ENOSYS, f"no sandbox on {sys.platform}")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--inside":
        sys.exit(__doc__)
    work, script = sys.argv[2], sys.argv[3]
    try:
        enter(work)
    except OSError as error:
        print(f"kasc-sandbox: cannot establish the sandbox: {error}", file=sys.stderr)
        sys.exit(EXIT_UNCONFINED)
    import runpy

    # Only now does untrusted code run; whatever it raises is its own failure.
    sys.path.insert(0, work)
    sys.argv = [script]
    runpy.run_path(os.path.join(work, script), run_name="__main__")
