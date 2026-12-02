"""The WSP sandbox fails closed: a rogue script cannot reach the network, write or read outside
its temp dir, or see the parent's environment, and a script that tries is rejected. The same
tests run on Linux (unshare + Landlock) and macOS (sandbox-exec); only the error texts differ.

Run: python3 scripts/test_kasc_sandbox.py   (also run by `cargo test`, tests/sandbox.rs)
"""

import os
import socket
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
import kasc_sandbox  # noqa: E402
from kasc_sandbox import SandboxRefused, run  # noqa: E402

GOOD = textwrap.dedent("""
    import kasc_wsp as wsp
    job = wsp.read_payload()
    f = wsp.index(job)
    hidden = wsp.Layer(len(job["features"]))
    big = hidden.above(f["amount"], wsp.norm(job, "amount", 100.0))
    out = wsp.Layer(hidden.width)
    out.none_of([big])
    out.copy(big)
    wsp.emit([hidden, out])
""")
PAYLOAD = {"features": [{"name": "amount", "kind": "number", "raw_min": 0.0, "raw_max": 200.0}],
           "classes": ["APPROVE", "REVIEW"], "examples": []}
MACOS = sys.platform == "darwin"
LINUX = sys.platform.startswith("linux")
# What a blocked operation raises: Seatbelt denies with EPERM, Landlock with EACCES, and a fresh
# network namespace has no route at all.
DENIED = "Operation not permitted" if MACOS else "Permission denied"
NETWORK_DENIED = "Operation not permitted" if MACOS else "Network is unreachable"


class Listener:
    """A TCP listener in the host network namespace that records whether anyone connected."""

    def __enter__(self):
        self.socket = socket.socket()
        self.socket.bind(("127.0.0.1", 0))
        self.socket.listen(1)
        self.socket.setblocking(False)
        self.port = self.socket.getsockname()[1]
        return self

    def connected(self):
        try:
            self.socket.accept()[0].close()
            return True
        except BlockingIOError:
            return False

    def __exit__(self, *_):
        self.socket.close()


class SandboxTest(unittest.TestCase):
    def setUp(self):
        self.outside = Path(tempfile.mkdtemp(prefix="kasc-outside-"))

    def tearDown(self):
        for path in self.outside.iterdir():
            path.unlink()
        self.outside.rmdir()

    def test_a_well_behaved_script_returns_its_layers(self):
        layers = run(GOOD, PAYLOAD)["layers"]
        self.assertEqual([len(layer["b"]) for layer in layers], [1, 2])
        self.assertEqual(layers[0]["w"], [[200.0]])

    def test_network_access_is_blocked_and_rejected(self):
        with Listener() as listener:
            rogue = f"import socket\nsocket.create_connection(('127.0.0.1', {listener.port}), timeout=2)\nprint('{{}}')\n"
            with self.assertRaises(SandboxRefused) as refused:
                run(rogue, PAYLOAD)
            self.assertIn(NETWORK_DENIED, str(refused.exception))
            self.assertNotIn("cannot establish", str(refused.exception), "the script failed, not the sandbox")
            self.assertFalse(listener.connected(), "the rogue script reached the host network")

    def test_a_write_outside_the_temp_dir_is_blocked_and_rejected(self):
        target = self.outside / "escape.txt"
        rogue = f"open({str(target)!r}, 'w').write('pwned')\nprint('{{}}')\n"
        with self.assertRaises(SandboxRefused) as refused:
            run(rogue, PAYLOAD)
        self.assertIn(DENIED, str(refused.exception))
        self.assertFalse(target.exists())

    def test_reading_outside_the_python_installation_is_blocked(self):
        secret = self.outside / "id_ed25519"
        secret.write_text("secret")
        with self.assertRaises(SandboxRefused) as refused:
            run(f"print(open({str(secret)!r}).read())\n", PAYLOAD)
        self.assertIn(DENIED, str(refused.exception))

    def test_a_script_that_swallows_the_errors_still_cannot_escape(self):
        target = self.outside / "escape.txt"
        with Listener() as listener:
            rogue = textwrap.dedent(f"""
                import json, os, socket
                tried = []
                for attempt in (lambda: socket.create_connection(('127.0.0.1', {listener.port}), timeout=2),
                                lambda: open({str(target)!r}, 'w').write('pwned'),
                                lambda: open(os.path.expanduser('~/.bashrc')).read()):
                    try:
                        attempt(); tried.append('ok')
                    except OSError as error:
                        tried.append(type(error).__name__)
                open('inside.txt', 'w').write('fine')
                print(json.dumps({{"tried": tried, "env": dict(os.environ), "cwd_write": open('inside.txt').read()}}))
            """)
            with mock.patch.dict(os.environ, {"KASC_SECRET": "leak"}):
                result = run(rogue, PAYLOAD)
            self.assertFalse(listener.connected())
        self.assertNotIn("ok", result["tried"], result)
        # Python itself may set LC_CTYPE (PEP 538); nothing of the parent's arrives.
        self.assertEqual(set(result["env"]) - {"LC_CTYPE"}, set(), "the parent's environment leaked")
        self.assertEqual(result["cwd_write"], "fine", "the temp dir stays writable")
        self.assertFalse(target.exists())

    def test_a_runaway_script_is_killed_and_rejected(self):
        with mock.patch.object(kasc_sandbox, "WALL_SECONDS", 2), self.assertRaises(SandboxRefused) as refused:
            run("import time\ntime.sleep(30)\n", PAYLOAD)
        self.assertIn("ran past 2 s", str(refused.exception))

    def test_output_that_is_not_one_json_object_is_rejected(self):
        for script in ("print('layers: none')\n", "print('[1, 2]')\n", "pass\n"):
            with self.assertRaises(SandboxRefused):
                run(script, PAYLOAD)

    def test_no_sandbox_means_no_run(self):
        with mock.patch.object(kasc_sandbox.shutil, "which", return_value=None):
            with self.assertRaises(SandboxRefused) as refused:
                run(GOOD, PAYLOAD)
        self.assertIn("(1) not found", str(refused.exception))

    def test_a_platform_without_a_sandbox_refuses_to_run(self):
        with mock.patch.object(kasc_sandbox.sys, "platform", "win32"), self.assertRaises(SandboxRefused) as refused:
            run(GOOD, PAYLOAD)
        self.assertIn("no WSP sandbox on win32", str(refused.exception))

    @unittest.skipUnless(MACOS, "sandbox-exec is macOS's")
    def test_a_bootstrap_started_outside_sandbox_exec_refuses_to_run(self):
        marker = self.outside / "ran.txt"
        script = self.outside / "script.py"
        script.write_text(f"open({str(marker)!r}, 'w').write('ran')\n")
        done = subprocess.run([sys.executable, "-I", "-S", str(kasc_sandbox.BOOTSTRAP), "--inside",
                               str(self.outside), script.name], capture_output=True, env={})
        self.assertEqual(done.returncode, kasc_sandbox.EXIT_UNCONFINED, done.stderr)
        self.assertIn(b"not confined by sandbox-exec", done.stderr)
        self.assertFalse(marker.exists(), "the script ran unconfined")

    @unittest.skipUnless(LINUX, "Landlock is Linux's")
    def test_a_kernel_without_landlock_fails_closed(self):
        with mock.patch.object(kasc_sandbox, "SYS_CREATE_RULESET", -1):
            with self.assertRaises(OSError):
                kasc_sandbox.restrict_filesystem(str(self.outside))


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    unittest.main(verbosity=2)
