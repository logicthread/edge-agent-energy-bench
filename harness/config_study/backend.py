"""Explicit llama.cpp settings with runtime evidence, streaming and no mmap."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from harness.config_study.records import template_kwargs
from harness.phase1.backends import ContextOverflow, Server, free_port


def thinking_evidence(prompts, model_name, control="switch"):
    if control == "always_on":
        return {
            "verified": prompts["True"] == prompts["False"]
            and prompts["True"].rstrip().endswith("<think>"),
            "capability": "always_on; native S3 unsupported",
            "rendered_control_prompts": prompts,
        }
    if model_name == "qwen3-8b":
        on = prompts["True"].rstrip().endswith("<|im_start|>assistant")
        off = re.search(r"<think>\s*</think>\s*$", prompts["False"]) is not None
    elif model_name == "nemotron3-nano-4b":
        on = prompts["True"].rstrip().endswith("<think>")
        off = prompts["False"].rstrip().endswith("<think></think>")
    else:
        on = off = False
    return {
        "verified": on and off and prompts["True"] != prompts["False"],
        "rendered_control_prompts": prompts,
    }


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
            json.dumps(template_kwargs(r)),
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
            r["speculation"],
            "--cache-reuse",
            "0",
            "--metrics",
            "--offline",
            "-lv",
            str(r.get("log_verbosity", 4)),
        ]
        if self.config["model"].get("tied_embeddings"):
            cmd += ["-ot", r"^token_embd\.weight=MTL0"]
        if r["speculation"] == "ngram-simple":
            p = r["speculation_parameters"]
            cmd += [
                "--spec-ngram-simple-size-n",
                str(p["size_n"]),
                "--spec-ngram-simple-size-m",
                str(p["size_m"]),
                "--spec-ngram-simple-min-hits",
                str(p["min_hits"]),
            ]
        return self._launch(cmd)

    def speculation_counters(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/metrics", timeout=5) as response:
            lines = response.read().decode().splitlines()
        names = {
            "proposed_tokens": "spec_decode_num_draft_tokens_total",
            "accepted_tokens": "spec_decode_num_accepted_tokens_total",
            "verification_steps": "spec_decode_num_drafts_total",
        }
        counters = {
            line.split()[0]: float(line.split()[1])
            for line in lines
            if line.startswith("llamacpp:") and "{" not in line
        }
        return {key: counters["llamacpp:" + name] for key, name in names.items()}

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
        return thinking_evidence(
            prompts, self.config["model"]["name"], self.runtime.get("thinking_control", "switch")
        )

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
        if self.config["model"].get("tied_embeddings"):
            checks["tied_embedding_metal"] = (
                re.search(
                    r"tensor token_embd\.weight \([^\n]*\) buffer type overridden to (?:MTL0|Metal)\b",
                    text,
                )
                is not None
            )
        spec = {
            "method": self.runtime["speculation"],
            "parameters": self.runtime.get("speculation_parameters"),
            "draft_artifact": None,
        }
        if self.runtime["speculation"] == "ngram-simple":
            with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/slots", timeout=10
            ) as response:
                slots = json.load(response)
            checks["speculation_active"] = bool(slots) and all(
                slot.get("speculative") is True for slot in slots
            )
            spec.update(
                slot_evidence=slots,
                counters=self.speculation_counters(),
                draft_source="prompt/history lookup; target-model verification, no synthetic acceptance",
            )
        # Startup logs are evidence, not accepted flags alone. Fail closed if a
        # runtime changes its reporting format; retain /props for investigation.
        return {
            "checks": checks,
            "all_verified": all(checks.values()),
            "props": self.properties(),
            "thinking_verification": thinking,
            "speculation": spec,
        }

    def chat(self, messages, tools, template_kwargs, timeout=3600, max_tokens=None):
        spec_before = (
            self.speculation_counters() if self.runtime["speculation"] == "ngram-simple" else None
        )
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
        spec = None
        if spec_before is not None:
            after = self.speculation_counters()
            delta = {key: after[key] - spec_before[key] for key in after}
            valid = (
                all(value >= 0 for value in delta.values())
                and delta["accepted_tokens"] <= delta["proposed_tokens"]
            )
            spec = {
                "method": "ngram-simple",
                "valid": valid,
                "counter_before": spec_before,
                "counter_after": after,
                "counter_delta": delta,
                "server_timing_draft_n": timings.get("draft_n"),
                "server_timing_draft_n_accepted": timings.get("draft_n_accepted"),
            }
        return {
            "speculation": spec,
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
