"""Staging checks use tiny payloads, not model downloads or remote execution."""

import hashlib
import importlib.util
import io
import json
import tempfile
import threading
import unittest
from contextlib import contextmanager, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@contextmanager
def range_server(payload, honor_range=True):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            lo, hi = (
                int(value) for value in self.headers["Range"].removeprefix("bytes=").split("-")
            )
            requests.append((lo, hi))
            if honor_range:
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(payload)}")
                body = payload[lo : hi + 1]
            else:
                self.send_response(200)
                body = payload
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/weights", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


class StagingTests(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("requests"), "requests is required for HTTP download checks"
    )
    def test_parallel_ranges_preserve_bytes_and_resume_without_refetch(self):
        downloader = module("download_agentic_snapshot")
        payload = bytes(range(256)) * 2048 + b"last partial range"
        expected = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as directory, range_server(payload) as (url, requests):
            target = Path(directory) / "model.safetensors"
            with redirect_stdout(io.StringIO()):
                downloader.ranged_file(
                    url, target, len(payload), expected, workers=3, part_bytes=65536
                )
            self.assertEqual(target.read_bytes(), payload)
            count = len(requests)
            target.unlink()
            with redirect_stdout(io.StringIO()):
                downloader.ranged_file(
                    url, target, len(payload), expected, workers=3, part_bytes=65536
                )
            self.assertEqual(target.read_bytes(), payload)
            self.assertEqual(len(requests), count)

    @unittest.skipUnless(
        importlib.util.find_spec("requests"), "requests is required for HTTP download checks"
    )
    def test_unhonored_range_does_not_publish_a_weight_file(self):
        downloader = module("download_agentic_snapshot")
        payload = b"fixture bytes" * 100
        with tempfile.TemporaryDirectory() as directory, range_server(payload, False) as (url, _):
            target = Path(directory) / "model.safetensors"
            with (
                redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(RuntimeError, "failed after"),
            ):
                downloader.ranged_file(
                    url,
                    target,
                    len(payload),
                    hashlib.sha256(payload).hexdigest(),
                    workers=2,
                    part_bytes=256,
                    retries=1,
                )
            self.assertFalse(target.exists())

    def test_missing_shard_or_custom_code_cannot_be_marked_ready(self):
        downloader = module("download_agentic_snapshot")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(
                json.dumps({"auto_map": {"AutoConfig": "configuration_fixture.Config"}})
            )
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"weight": "second.safetensors"}})
            )
            names = [
                "config.json",
                "model.safetensors.index.json",
                "first.safetensors",
                "tokenizer.json",
            ]
            with self.assertRaisesRegex(ValueError, "missing shards"):
                downloader.verify_snapshot_layout(root, names)
            names.append("second.safetensors")
            with self.assertRaisesRegex(ValueError, "Custom model code missing"):
                downloader.verify_snapshot_layout(root, names)
            names.append("configuration_fixture.py")
            downloader.verify_snapshot_layout(root, names)

    def test_clean_transfer_omits_cache_and_detects_corrupted_payload(self):
        transfer = module("prepare_agentic_transfer")
        model = {"id": "fixture", "repo": "fixture/model", "revision": "fixed"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            (source / "model.safetensors").write_bytes(b"verified weights")
            (source / "modeling_fixture.py").write_text(
                "raise RuntimeError('must never execute')\n"
            )
            (source / ".parts").mkdir()
            (source / ".parts/redundant").write_bytes(b"not part of SCP")
            entries = [
                {
                    "name": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
                for path in source.iterdir()
                if path.is_file()
            ]
            (source / "checkpoint-manifest.json").write_text(
                json.dumps({**model, "files": entries})
            )
            result = transfer.prepare_snapshot(source, root / "ready", model)
            self.assertEqual(result["payload_files"], 2)
            self.assertFalse((root / "ready/.parts").exists())
            self.assertEqual((root / "ready/model.safetensors").read_bytes(), b"verified weights")
            (source / "model.safetensors").write_bytes(b"corrupt! weights")
            with self.assertRaisesRegex(ValueError, "hash differs"):
                transfer.prepare_snapshot(source, root / "bad", model)
            self.assertFalse((root / "bad").exists())

    def test_different_checkpoint_identity_is_rejected_before_copy(self):
        transfer = module("prepare_agentic_transfer")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            (source / "checkpoint-manifest.json").write_text(
                json.dumps({"repo": "a", "revision": "old", "files": []})
            )
            with self.assertRaisesRegex(ValueError, "pinned roster"):
                transfer.prepare_snapshot(source, root / "ready", {"repo": "a", "revision": "new"})


if __name__ == "__main__":
    unittest.main()
