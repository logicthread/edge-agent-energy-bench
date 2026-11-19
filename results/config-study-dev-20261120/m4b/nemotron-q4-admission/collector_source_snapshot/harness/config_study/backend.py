"""Explicit llama.cpp settings with runtime evidence, streaming and no mmap."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from harness.phase1.backends import ContextOverflow, Server, free_port


class ConfigServer(Server):
    kind = "config-study llama-server"
    RESET_PATH = "/slots/0?action=erase"

    def __init__(self, config, lock, directory):
        self.config, self.lock, self.directory = config, lock, Path(directory)
        self.runtime = config["runtime"]
        super().__init__(str(self.directory / "server.log"))

    def start(self):
        r = self.runtime
        self.port = free_port()
        slots = self.directory / "slots"
        slots.mkdir(exist_ok=True)
        cmd = [
            self.lock["files"]["runtime"]["path"],
            "-m",
            self.lock["files"]["weights"]["path"],
            "-c",
            str(r["context"]),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-ngl",
            "all",
            "-np",
            "1",
            "-b",
            "512",
            "-ub",
            "128",
            "--seed",
            "0",
            "--jinja",
            "--chat-template-file",
            self.lock["files"]["template"]["path"],
            "--chat-template-kwargs",
            json.dumps({"enable_thinking": r["thinking"]}),
            "--reasoning-format",
            "auto",
            "--no-reasoning-preserve",
            "--no-context-shift",
            "--slot-save-path",
            str(slots),
            "--load-mode",
            "none",
            "--cache-ram",
            "0",
            "--fit",
            "off",
            "-fa",
            r["flash_attention"],
            "-ctk",
            r["kv_k"],
            "-ctv",
            r["kv_v"],
            "--spec-type",
            "none",
            "--cache-reuse",
            "0",
            "--metrics",
            "--offline",
            "-lv",
            "4",
        ]
        return self._launch(cmd)

    def properties(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/props", timeout=10) as response:
            return json.load(response)

    def rendered_thinking(self):
        prompts = {}
        for enabled in (False, True):
            body = {
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "chat_template_kwargs": {"enable_thinking": enabled},
            }
            request = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/apply-template",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=10) as response:
                prompts[str(enabled)] = json.load(response)["prompt"]
        # This initial model-specific adapter admits the pinned Nemotron template.
        on = prompts["True"].rstrip().endswith("<think>")
        off = prompts["False"].rstrip().endswith("<think></think>")
        return {"verified": on and off, "rendered_control_prompts": prompts}

    def evidence(self):
        text = Path(self.log_path).read_text(errors="replace")
        thinking = self.rendered_thinking()
        checks = {
            "context": re.search(
                r"n_ctx(?:_slot)?\s*=\s*" + str(self.runtime["context"]) + r"\b", text
            )
            is not None,
            "load_mode_none": re.search(r"load_mode\s*=\s*none", text) is not None,
            "flash_attention": re.search(
                r"flash_attn\s*=\s*(?:"
                + ("enabled|on" if self.runtime["flash_attention"] == "on" else "disabled|off")
                + r")\b",
                text,
            )
            is not None,
            "kv_k": re.search(r"K\s*\(" + self.runtime["kv_k"] + r"\)", text) is not None,
            "kv_v": re.search(r"V\s*\(" + self.runtime["kv_v"] + r"\)", text) is not None,
            "metal_offload": re.search(r"offloaded\s+(\d+)/(\1)\s+layers to GPU", text) is not None,
            "native_thinking_control": thinking["verified"],
        }
        # Startup logs are evidence, not accepted flags alone. Fail closed if a
        # runtime changes its reporting format; retain /props for investigation.
        return {
            "checks": checks,
            "all_verified": all(checks.values()),
            "props": self.properties(),
            "thinking_verification": thinking,
            "speculation": "none; no draft artifact or speculative options admitted",
        }

    def chat(self, messages, tools, template_kwargs, timeout=3600, max_tokens=None):
        cap = max_tokens if max_tokens is not None else self.runtime["max_output_tokens"]
        body = {
            "messages": messages,
            "stream": True,
            "temperature": 0,
            "top_k": 1,
            "seed": 0,
            "repeat_penalty": 1.0,
            "max_tokens": cap,
            "cache_prompt": True,
            "timings_per_token": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": template_kwargs,
        }
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        begin = time.time()
        content, reasoning, calls, times, counts, kinds = [], [], {}, [], [], []
        first = first_answer = finish = None
        usage, timings = {}, {}
        predicted = 0
        try:
            response = urllib.request.urlopen(req, timeout=max(0.01, timeout))
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")
            if "context" in detail.lower() and any(
                x in detail.lower() for x in ("exceed", "large", "fit")
            ):
                raise ContextOverflow(detail) from None
            raise RuntimeError(f"HTTP {error.code}: {detail}") from None
        with response:
            for raw in response:
                now = time.time()
                if now - begin > timeout:
                    raise TimeoutError("Absolute call deadline reached")
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                data = json.loads(payload)
                if data.get("error"):
                    raise RuntimeError(json.dumps(data["error"]))
                usage = data.get("usage") or usage
                timings = data.get("timings") or timings
                for choice in data.get("choices") or []:
                    delta = choice.get("delta") or {}
                    got, kind = False, "a"
                    if delta.get("reasoning_content"):
                        reasoning.append(delta["reasoning_content"])
                        got, kind = True, "r"
                    if delta.get("content"):
                        content.append(delta["content"])
                        got, first_answer = True, first_answer or now
                    for item in delta.get("tool_calls") or []:
                        slot = calls.setdefault(
                            item.get("index", 0), {"id": None, "name": "", "arguments": ""}
                        )
                        slot["id"] = item.get("id") or slot["id"]
                        fn = item.get("function") or {}
                        slot["name"] += fn.get("name") or ""
                        slot["arguments"] += fn.get("arguments") or ""
                        got, first_answer = True, first_answer or now
                    finish = choice.get("finish_reason") or finish
                    if got:
                        first = first or now
                        count = (data.get("timings") or {}).get("predicted_n")
                        n = count - predicted if count is not None else 1
                        predicted = count if count is not None else predicted + 1
                        if n > 0:
                            times.append(now)
                            counts.append(n)
                            kinds.append(kind)
        if not finish:
            raise RuntimeError("Stream ended without a finish reason")
        return {
            "content": "".join(content),
            "reasoning": "".join(reasoning),
            "server_calls": [calls[k] for k in sorted(calls)],
            "finish_reason": finish,
            "usage": usage,
            "timings": timings,
            "t_send": begin,
            "t_end": time.time(),
            "t_first_token": first,
            "t_first_answer": first_answer,
            "tok_times": times,
            "tok_counts": counts,
            "tok_kinds": kinds,
        }
