import copy
import unittest

from scripts.resume_mac_config_run import require_same_lock


class ResumeAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.lock = {
            "runtime_version": "0.00.000.052 I srv  llama_server: initializing ...\n"
            "version: 0.5.0-dev (build 11146, commit 7fe450e19)\ncompiler: AppleClang",
            "files": {"runtime": {"sha256": "original-binary"}},
            "source_hashes": {"runner.py": "original-source"},
            "scheduled": {"single_turn_200": ["one", "two"]},
        }

    def test_only_initialization_clock_may_differ(self):
        observed = copy.deepcopy(self.lock)
        observed["runtime_version"] = observed["runtime_version"].replace(".052", ".091")
        require_same_lock(self.lock, observed)

    def test_version_binary_source_and_task_changes_are_rejected(self):
        for key in ("runtime_version", "files", "source_hashes", "scheduled"):
            with self.subTest(key=key):
                observed = copy.deepcopy(self.lock)
                observed[key] = "changed"
                with self.assertRaises((ValueError, TypeError)):
                    require_same_lock(self.lock, observed)

    def test_other_log_messages_are_not_normalized(self):
        observed = copy.deepcopy(self.lock)
        observed["runtime_version"] = observed["runtime_version"].replace(
            "initializing ...", "different startup warning"
        )
        with self.assertRaises(ValueError):
            require_same_lock(self.lock, observed)
