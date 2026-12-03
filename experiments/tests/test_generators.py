"""Generated datasets are fixed by their seed alone: the same in every Python process, whatever
its string-hash seed."""

import os
import subprocess
import sys
import unittest

from experiments.paths import REPO

DIGEST = ("import hashlib; from experiments.generators import agent_turns; "
          "print(hashlib.sha256(repr(agent_turns.make().examples).encode()).hexdigest())")


def digest_with_hash_seed(hash_seed):
    environment = os.environ | {"PYTHONHASHSEED": str(hash_seed)}
    return subprocess.run([sys.executable, "-c", DIGEST], cwd=REPO, env=environment, capture_output=True,
                          text=True, check=True).stdout.strip()


class ReproducibleTest(unittest.TestCase):
    def test_a_generated_dataset_does_not_depend_on_the_hash_seed(self):
        self.assertEqual(digest_with_hash_seed(1), digest_with_hash_seed(2))


if __name__ == "__main__":
    unittest.main()
