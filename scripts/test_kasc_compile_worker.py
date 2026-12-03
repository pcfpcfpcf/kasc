"""The compile worker refuses a candidate with a non-finite tensor before gating or writing it.

Run: .venv/bin/python3 scripts/test_kasc_compile_worker.py   (also run by `cargo test`, tests/python.rs)
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import kasc_compile_worker as worker  # noqa: E402

PASSING_GATES = [{"name": "heldout_agreement", "value": 1.0, "threshold": ">= 0.93", "passed": True}]
JOB = {"route_key": "sha256:test", "trigger": "full", "examples": [{"text": "a request", "reply": "a reply"}]}


class NonFiniteTensorTest(unittest.TestCase):
    def test_a_candidate_with_a_non_finite_tensor_is_refused(self):
        tensors = {"w0": np.array([[1.0, np.nan]]), "b0": np.zeros(2), "router_tau": np.array([np.inf])}
        candidate = (tensors, {}, {}, PASSING_GATES, "payload")
        with mock.patch.object(worker, "compile_full", return_value=candidate), \
                mock.patch.object(worker, "install") as install:
            with self.assertRaises(worker.Refused) as refused:
                worker.run(JOB, embed=None)
        self.assertIn("non-finite tensors router_tau, w0", str(refused.exception))
        install.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
