"""Streaming model servers for Phase 1: llama-server (GGUF, Metal) and mlx_serve.py (MLX), one client.

Both speak OpenAI-style /v1/chat/completions with SSE. Every chunk is timestamped on arrival, which gives
TTFT and the inter-token latency distribution. llama-server is asked for timings_per_token so each chunk
carries its exact predicted-token count; mlx_serve.py sends one token per chunk. Prefix (prompt) caching is on
within a task, as both runtimes do by default, and reset at the start of every task (D-085, user 2026-10-27).
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PATH_FILE = os.path.join(ROOT, "third_party", "llama-server.path")  # written by setup_mac.sh / setup_phase1_rtx.sh
LLAMA_DIR = (os.path.dirname(open(_PATH_FILE).read().strip()) if os.path.exists(_PATH_FILE)
             else os.path.join(ROOT, "third_party", "llama-b11146", "llama-b11146"))
def llama_dir(build: Optional[str] = None) -> str:
    """Directory of the llama.cpp binaries. None = the pinned default (b11146); a config may name a newer build
    when its architecture needs it (D-089): Mac prebuilt in third_party/llama-<b>/llama-<b>/, Linux CUDA build in
    third_party/llama.cpp-<b>-src/build-cuda/bin/."""
    if not build:
        return LLAMA_DIR
    d = (os.path.join(ROOT, "third_party", f"llama-{build}", f"llama-{build}") if sys.platform == "darwin"
         else os.path.join(ROOT, "third_party", f"llama.cpp-{build}-src", "build-cuda", "bin"))
    if not os.path.exists(os.path.join(d, "llama-server")):
        raise FileNotFoundError(f"llama.cpp {build} not installed at {d}")
    return d


GPU_DEV = "MTL0" if sys.platform == "darwin" else "CUDA0"  # llama.cpp backend device name (Metal / CUDA)
CTX = 16384  # D-073
D034 = ["--load-mode", "none", "--cache-ram", "0", "--fit", "off", "-fa", "on", "-ctk", "f16", "-ctv", "f16",
        "--cache-reuse", "0"]
D065_TIED = ["-ot", rf"^token_embd\.weight={GPU_DEV}"]  # tied embeddings stay on the GPU (D-065)
SLOT_DIR = os.path.join(ROOT, "work", "phase1", "slots")
os.makedirs(SLOT_DIR, exist_ok=True)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class ContextOverflow(Exception):
    pass


class Server:
    kind = "?"

    def __init__(self, log_path: str):
        self.log_path = log_path
        self.proc: Optional[subprocess.Popen] = None
        self.port = None
        self.cmd: List[str] = []

    def _launch(self, cmd, env=None):
        self.cmd = cmd
        self.log = open(self.log_path, "a")
        self.log.write("CMD: " + " ".join(cmd) + "\n")
        self.log.flush()
        t0 = time.time()
        self.t_launch = t0
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env)
        while time.time() - t0 < 900:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.kind} server exited rc={self.proc.returncode}; see {self.log_path}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as r:
                    if r.status == 200:
                        self.t_ready = time.time()
                        return self.t_ready - t0
            except (urllib.error.URLError, ConnectionError, OSError):
                pass
            time.sleep(0.25)
        raise TimeoutError(f"{self.kind} server not healthy after 900 s")

    def pid(self):
        return self.proc.pid if self.proc else None

    def reset_cache(self):
        """Drop any cached prefix so a task never reuses another task's KV."""
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{self.RESET_PATH}", data=b"{}",
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status == 200

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if getattr(self, "log", None):
            self.log.close()
        self.proc = None

    # ------------------------------------------------------------------ client
    def chat(self, messages: List[dict], tools: List[dict], template_kwargs: dict, timeout: float = 3600) -> dict:
        body = {"messages": messages, "tools": tools or None, "stream": True, "temperature": 0.0, "seed": 0,
                "top_k": 1, "cache_prompt": True, "timings_per_token": True,
                "stream_options": {"include_usage": True}}
        if not tools:
            body.pop("tools")
        if template_kwargs:
            body["chat_template_kwargs"] = template_kwargs
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t_send = time.time()
        content, reasoning, calls = [], [], {}
        tok_times, tok_counts, tok_kinds = [], [], []  # per chunk carrying generated tokens; kind r/a
        first_any = first_answer = None
        finish = usage = timings = None
        last_pred = 0
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:2000]
            if "exceed" in detail.lower() and "context" in detail.lower():
                raise ContextOverflow(detail) from None
            raise RuntimeError(f"HTTP {e.code}: {detail}") from None
        with resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                now = time.time()
                d = json.loads(payload)
                if d.get("error"):
                    msg = json.dumps(d["error"])
                    if "context" in msg.lower():
                        raise ContextOverflow(msg)
                    raise RuntimeError(msg)
                if d.get("usage"):
                    usage = d["usage"]
                if d.get("timings"):
                    timings = d["timings"]
                for ch in d.get("choices") or []:
                    delta = ch.get("delta") or {}
                    got = False
                    kind = "a"
                    if delta.get("reasoning_content"):
                        reasoning.append(delta["reasoning_content"])
                        got = True
                        kind = "r"
                    if delta.get("content"):
                        content.append(delta["content"])
                        got = True
                        first_answer = first_answer or now
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                        slot["id"] = tc.get("id") or slot["id"]
                        fn = tc.get("function") or {}
                        slot["name"] += fn.get("name") or ""
                        slot["arguments"] += fn.get("arguments") or ""
                        got = True
                        first_answer = first_answer or now
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                    if got:
                        first_any = first_any or now
                        pred = (d.get("timings") or {}).get("predicted_n")
                        n = (pred - last_pred) if pred is not None else 1
                        last_pred = pred if pred is not None else last_pred + 1
                        if n > 0:
                            tok_times.append(now)
                            tok_counts.append(n)
                            tok_kinds.append(kind)
        t_end = time.time()
        return {"content": "".join(content), "reasoning": "".join(reasoning),
                "server_calls": [calls[k] for k in sorted(calls)], "finish_reason": finish,
                "usage": usage or {}, "timings": timings or {}, "t_send": t_send, "t_end": t_end,
                "t_first_token": first_any, "t_first_answer": first_answer,
                "tok_times": tok_times, "tok_counts": tok_counts, "tok_kinds": tok_kinds}


class LlamaServer(Server):
    kind = "llama-server"
    RESET_PATH = "/slots/0?action=erase"

    def __init__(self, log_path: str, build: Optional[str] = None):
        super().__init__(log_path)
        self.dir = llama_dir(build)

    def start(self, gguf: str, template: str, tied_embeddings: bool) -> float:
        self.port = free_port()
        cmd = [os.path.join(self.dir, "llama-server"), "-m", gguf, "-c", str(CTX), "--host", "127.0.0.1",
               "--port", str(self.port), "-ngl", "99", "-np", "1", "--seed", "0", "--jinja",
               "--chat-template-file", template, "--reasoning-format", "auto", "--no-context-shift",
               "--slot-save-path", SLOT_DIR] + D034  # slot path only enables the erase action (no files written)
        if tied_embeddings:
            cmd += D065_TIED
        return self._launch(cmd)

    def version(self) -> str:
        out = subprocess.run([os.path.join(self.dir, "llama-server"), "--version"], capture_output=True, text=True)
        lines = [l.strip() for l in (out.stdout + out.stderr).splitlines() if l.strip().startswith(("version:", "built with"))]
        return " | ".join(lines)[:200]


class MlxServer(Server):
    kind = "mlx_serve"
    RESET_PATH = "/reset"

    def start(self, model_dir: str, template: str) -> float:
        self.port = free_port()
        cmd = [os.path.join(ROOT, ".venv-mlx", "bin", "python"), os.path.join(ROOT, "harness", "phase1", "mlx_serve.py"),
               "--model", model_dir, "--template", template, "--port", str(self.port), "--ctx", str(CTX)]
        return self._launch(cmd)

    def version(self) -> str:
        out = subprocess.run([os.path.join(ROOT, ".venv-mlx", "bin", "python"), "-c",
                              "import mlx.core as mx, importlib.metadata as m; print('mlx', mx.__version__, 'mlx-lm', m.version('mlx-lm'))"],
                             capture_output=True, text=True)
        return out.stdout.strip()
