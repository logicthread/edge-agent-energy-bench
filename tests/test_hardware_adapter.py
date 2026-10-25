"""Hardware selection and staging contracts; no models, GPU, network or installation."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from harness.hardware_adapter import choose, probe, select_models, visible_gpus, write_selection

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gpu(index=0, uuid="GPU-abc", capability="12.0", driver="580.82"):
    return {
        "index": index,
        "uuid": uuid,
        "name": "RTX PRO 5000 Blackwell",
        "compute_cap": capability,
        "driver_version": driver,
        "total_bytes": 48 * 1024**3,
        "free_bytes": 46 * 1024**3,
    }


def linux(gpus=None, visibility=None):
    return {
        "system": "Linux",
        "machine": "x86_64",
        "gpus": [gpu()] if gpus is None else gpus,
        "cuda_visible_devices": visibility,
    }


class HardwareTests(unittest.TestCase):
    def test_blackwell_selects_cu128_without_inferring_a_quota(self):
        selected = choose(linux())
        self.assertEqual(selected["wheel_flavor"], "cu128")
        self.assertIsNone(selected["memory_budget_gib"])

    def test_scheduler_visibility_and_physical_index(self):
        hardware = linux([gpu(0), gpu(3, "GPU-xyz")], "GPU-xyz")
        selected = choose(hardware, device_index=3, memory_budget_gib=6)
        self.assertEqual(selected["device"]["index"], 3)
        self.assertEqual(selected["torch_visible_index"], 0)
        with self.assertRaises(ValueError):
            choose(hardware, device_index=0)

    def test_disabled_or_ambiguous_visibility_never_uses_another_gpu(self):
        for visibility in ["", "-1"]:
            self.assertEqual(visible_gpus(linux(visibility=visibility)), [])
            with self.assertRaises(ValueError):
                choose(linux(visibility=visibility))
        for visibility in ["MIG-abc", "0,0", "GPU-a"]:
            with self.assertRaises(ValueError):
                visible_gpus(linux([gpu(0), gpu(1, "GPU-abd")], visibility))

    def test_old_driver_and_impossible_memory_are_rejected(self):
        for budget in [-1, 0, 49, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                choose(linux(), memory_budget_gib=budget)
        with self.assertRaises(ValueError):
            choose(linux([gpu(driver="550.20")]))

    def test_older_nvidia_runtime_and_explicit_fallback(self):
        device = gpu(capability="8.6", driver="550.20")
        device["name"] = "RTX A5000"
        self.assertEqual(choose(linux([device]))["wheel_flavor"], "cu118")

    def test_apple_uses_native_mlx_with_separate_mps_option(self):
        hardware = {"system": "Darwin", "machine": "arm64", "memory_bytes": 16 * 1024**3}
        self.assertEqual(choose(hardware)["recipes"], ["mlx-bf16", "mlx-q8", "mlx-q4"])
        self.assertEqual(choose(hardware, "mps")["recipes"], ["bf16", "nf4"])
        self.assertIn("observed_only", choose(hardware)["memory_enforcement"])
        with self.assertRaises(ValueError):
            choose(hardware, memory_budget_gib=20)
        with self.assertRaises(ValueError):
            choose(hardware, device_index=0)
        with self.assertRaises(ValueError):
            select_models("qat", "mlx")

    def test_no_gpu_or_other_arm_machine_does_not_fake_support(self):
        with self.assertRaises(ValueError):
            choose(linux([]))
        with self.assertRaises(ValueError):
            choose({**linux(), "machine": "aarch64"})

    def test_nvidia_csv_fallback_and_malformed_data(self):
        def run(argv):
            if "compute_cap" in argv[1]:
                raise subprocess.CalledProcessError(1, argv)
            return "3, GPU-xyz, RTX A5000, 24564, 24000, 580.82"

        hardware = probe(run=run, system="Linux", machine="x86_64", environ={})
        self.assertEqual(hardware["gpus"][0]["total_bytes"], 24564 * 1024**2)
        malformed = probe(run=lambda argv: "bad,row", system="Linux", machine="x86_64", environ={})
        self.assertEqual(malformed["gpus"], [])

    def test_configuration_is_immutable_and_writes_instructions_only(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "selection.json"
            selection = write_selection(output, linux(), choose(linux()), ["smollm3-3b"])
            self.assertEqual(selection["configuration"]["pairs"][0]["recipes"], ["auto16", "nf4"])
            self.assertTrue(output.with_suffix(".setup.sh").is_file())
            self.assertFalse((Path(directory) / ".venv").exists())
            with self.assertRaises(ValueError):
                write_selection(output, linux(), choose(linux()), ["smollm3-3b"])


class StagingAndLaunchTests(unittest.TestCase):
    def test_existing_lock_cannot_silently_change_revision(self):
        stage = load_script("stage_selected")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = root / "expected.json"
            expected.write_text('{"models": {"a": "revision1"}}')
            stage.seed_lock(root / "artifacts", expected)
            expected.write_text('{"models": {"a": "revision2"}}')
            with self.assertRaises(ValueError):
                stage.seed_lock(root / "artifacts", expected)

    def test_apple_bridge_preserves_gold_and_model_revision(self):
        stage = load_script("stage_selected")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "artifacts/data").mkdir(parents=True)
            manifest = {
                "models": {
                    "smollm3-3b": {
                        "ready": True,
                        "revision": "fixed",
                        "model_path": "models/smol",
                        "spec": {"repo": "HuggingFaceTB/SmolLM3-3B"},
                        "files": [],
                    }
                },
                "data": {"datasets": {"arc": {"revision": "fixed-data"}}},
            }
            (root / "artifacts/manifest.json").write_text(json.dumps(manifest))
            (root / "artifacts/data/wikitext2-test.txt").write_text("text")
            (root / "artifacts/data/arc-easy-test.json").write_text(
                json.dumps(
                    [{"id": "q1", "question": "?", "choices": ["wrong", "right"], "target": 1}]
                )
            )
            stage.bridge_apple(root / "artifacts", ["smollm3-3b"], root / "models/repro")
            row = json.loads((root / "models/repro/data/arc_easy_test.jsonl").read_text())
            self.assertEqual(
                row["choices"]["text"][row["choices"]["label"].index(row["answerKey"])], "right"
            )
            self.assertEqual(
                json.loads((root / "models/repro/manifest.json").read_text())[
                    "HuggingFaceTB/SmolLM3-3B"
                ]["revision"],
                "fixed",
            )

    def test_launcher_requires_quota_and_uses_native_b1_source(self):
        launch = load_script("benchmark_selected")
        selection = {"profile": choose(linux()), "models": ["qwen3-4b"]}
        with self.assertRaises(ValueError):
            list(launch.commands(selection, Path("/tmp/run"), Path("/tmp/artifacts"), 60))
        selection["profile"]["memory_budget_gib"] = 6
        job = next(launch.commands(selection, Path("/tmp/run"), Path("/tmp/artifacts"), 60))
        self.assertIn("mixed-precision-b1", job["env"]["PYTHONPATH"])

    def test_apple_commands_use_fresh_output_and_keep_environments_separate(self):
        launch = load_script("benchmark_selected")
        selection = {"profile": {"backend": "mlx", "recipes": ["mlx-q4"]}, "models": ["smollm3-3b"]}
        jobs = list(launch.commands(selection, Path("/tmp/fresh-run"), Path("/tmp/artifacts"), 60))
        self.assertIn(".venv-mlx", jobs[1]["argv"][0])
        self.assertIn(".venv-repro", jobs[2]["argv"][0])
        self.assertEqual(jobs[2]["env"]["EDGE_BENCH_RUN_DIR"], "/tmp/fresh-run")

    def test_bounded_child_is_stopped_at_deadline(self):
        launch = load_script("benchmark_selected")
        with tempfile.TemporaryDirectory() as directory:
            job = {
                "argv": [sys.executable, "-c", "import time; time.sleep(10)"],
                "cwd": directory,
                "env": {},
            }
            start = time.monotonic()
            with self.assertRaises(subprocess.TimeoutExpired):
                launch.run_bounded(job, start + 0.1, Path(directory) / "output.log")
            self.assertLess(time.monotonic() - start, 3)


class CatalogTests(unittest.TestCase):
    def test_imported_scopes_and_replication_units_remain_separate(self):
        from harness.result_catalog import catalog

        rows = catalog(ROOT)
        cuda = [row for row in rows if row["device"].startswith("RTX")]
        apple = [row for row in rows if row["device"] == "Apple M4"]
        self.assertEqual(len(cuda), 103)
        self.assertTrue(any(row["backend"] == "MLX" for row in apple))
        self.assertTrue(any(row["backend"] == "llama.cpp/Metal" for row in apple))
        self.assertEqual({row["energy_window"] for row in cuda}, {"whole_generation_request"})
        self.assertEqual({row["energy_window"] for row in apple}, {"decode_only"})
        self.assertTrue(
            all(row["arc_accuracy"] is None for row in apple if row["backend"] == "llama.cpp/Metal")
        )
        self.assertEqual(len({row["acquisition_id"] for row in cuda}), len(cuda))


if __name__ == "__main__":
    unittest.main()
