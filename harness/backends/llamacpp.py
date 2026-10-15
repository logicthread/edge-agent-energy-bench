"""llama.cpp backend: runs the pinned prebuilt llama-server (Metal on macOS) and talks to its
OpenAI-compatible /v1/chat/completions endpoint. Standard library only."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from typing import List, Optional

from harness.backends.base import Backend

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def find_server() -> str:
    env = os.environ.get("LLAMA_SERVER")
    if env:
        return env
    marker = os.path.join(REPO, "third_party", "llama-server.path")
    if os.path.exists(marker):
        with open(marker) as f:
            return f.read().strip()
    raise FileNotFoundError("llama-server not found: run scripts/setup_mac.sh or set LLAMA_SERVER")


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class LlamaCppBackend(Backend):
    name = "llama.cpp"

    def __init__(self, log_dir: str, ctx: int = 8192):
        self.log_dir = log_dir
        self.ctx = ctx
        self.proc: Optional[subprocess.Popen] = None
        self.port = None
        self.bin = find_server()
        self.version = self._version()
        self.model = None

    def _version(self) -> str:
        try:
            out = subprocess.run([self.bin, "--version"], capture_output=True, text=True, timeout=30)
            lines = [l.strip() for l in (out.stdout + out.stderr).splitlines() if l.strip()]
            ver = [l for l in lines if l.startswith("version")]
            return (ver[0].split(":", 1)[1].strip() if ver else (lines[-1] if lines else "?"))
        except Exception as e:  # noqa: BLE001
            return f"unknown ({e})"

    def start(self, model: dict) -> None:
        self.model = model
        self.port = free_port()
        cmd = [self.bin, "-m", model["path"], "-c", str(model.get("ctx", self.ctx)),
               "--host", "127.0.0.1", "--port", str(self.port),
               "-ngl", "99", "-np", "1", "--seed", "0"] + list(model.get("server_args", []))
        os.makedirs(self.log_dir, exist_ok=True)
        self.log_path = os.path.join(self.log_dir, f"server-{model['id']}.log")
        self.log = open(self.log_path, "w")
        self.log.write("CMD: " + " ".join(cmd) + "\n")
        self.log.flush()
        self.cmd = cmd
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 600:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode}; see {self.log_path}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as r:
                    if r.status == 200:
                        self.load_seconds = time.time() - t0
                        return
            except (urllib.error.URLError, ConnectionError, OSError):
                pass
            time.sleep(0.5)
        raise TimeoutError("llama-server did not become healthy in 600 s")

    def chat(self, messages: List[dict], tools: List[dict], gen: dict) -> dict:
        body = {"messages": messages, "tools": tools, "tool_choice": "auto",
                "temperature": gen.get("temperature", 0.0), "seed": gen.get("seed", 0),
                "max_tokens": gen.get("max_tokens", 2048), "stream": False}
        for k in ("top_k", "top_p", "min_p", "chat_template_kwargs", "reasoning_format"):
            if k in gen:
                body[k] = gen[k]
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=gen.get("timeout", 900)) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:2000]
            raise RuntimeError(f"HTTP {e.code} from llama-server: {detail}") from None
        wall = time.time() - t0
        choice = data["choices"][0]
        msg = choice.get("message", {})
        calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function", {})
            calls.append({"id": tc.get("id") or f"call_{i}", "name": fn.get("name"),
                          "arguments": fn.get("arguments", "{}")})
        usage = data.get("usage", {})
        return {"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
                "tool_calls": calls, "finish_reason": choice.get("finish_reason"),
                "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                "timings": data.get("timings", {}), "wall_s": round(wall, 3)}

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if getattr(self, "log", None):
            self.log.close()
        self.proc = None

    def pid(self):
        return self.proc.pid if self.proc else None

    def info(self):
        return {"backend": self.name, "runtime_version": self.version, "server_bin": self.bin,
                "server_cmd": " ".join(getattr(self, "cmd", []))}
