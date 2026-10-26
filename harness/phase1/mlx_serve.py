"""Minimal OpenAI-style streaming server over mlx-lm, for Phase 1 MLX configs (run with .venv-mlx/bin/python).

Same request/response shape as llama-server's /v1/chat/completions stream: one SSE chunk per generated token;
<think>…</think> text goes out as `reasoning_content` deltas and the rest as `content` (split on the fly, as
llama-server --reasoning-format does). Tool calls stay in the text (the client parses them). Greedy decoding;
max_tokens = ctx − prompt tokens. Prefix cache (D-085): the KV of the previous request (prompt + generated tokens)
is reused when it is an exact prefix of the new prompt, or trimmed to the common prefix when the cache type
allows (LFM2.5's conv-state cache does not); otherwise a fresh cache. POST /reset clears it (every task start).
The final chunk carries usage (with cached tokens) and llama-style timings.

usage: mlx_serve.py --model DIR --template FILE --port N [--ctx 16384]
"""
import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache
from mlx_lm.sample_utils import make_sampler

A = argparse.ArgumentParser()
A.add_argument("--model", required=True)
A.add_argument("--template", required=True)
A.add_argument("--port", type=int, required=True)
A.add_argument("--ctx", type=int, default=16384)
ARGS = A.parse_args()
MODEL, TOK = load(ARGS.model)
TEMPLATE = open(ARGS.template).read()
OPEN, CLOSE = "<think>", "</think>"
CACHE = {"ids": [], "kv": None}


def take_cache(ids):
    """-> (kv cache, number of prompt tokens already in it). Only the uncached suffix gets prefilled."""
    old, kv = CACHE["ids"], CACHE["kv"]
    n = 0
    for a, b in zip(old, ids):
        if a != b:
            break
        n += 1
    n = min(n, len(ids) - 1)  # always prefill at least one token
    if kv is not None and n > 0:
        if n == len(old):
            return kv, n
        if can_trim_prompt_cache(kv):
            trim_prompt_cache(kv, len(old) - n)
            return kv, n
    return make_prompt_cache(MODEL), 0


def normalise(messages):
    """OpenAI messages carry tool-call arguments as JSON strings; chat templates expect dicts."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc = json.loads(json.dumps(tc))
                fn = tc.get("function", tc)
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"] or "{}")
                    except json.JSONDecodeError:
                        pass
                tcs.append(tc)
            m["tool_calls"] = tcs
        out.append(m)
    return out


class Splitter:
    """Streams text into (kind, text) pieces: 'reasoning' inside <think>…</think>, else 'content'.
    The start state comes from the rendered prompt: templates that open the thought themselves (LFM2.5 ends its
    generation prompt with <think>) start in 'think'; templates that pre-close it (thinking off) start in 'answer'."""

    def __init__(self, prompt=""):
        tail = prompt.rstrip()
        self.state = "think" if tail.endswith(OPEN) else "answer" if tail.endswith(CLOSE) else "undecided"
        self.buf = ""

    def feed(self, text):
        self.buf += text
        out = []
        while True:
            if self.state == "undecided":
                s = self.buf.lstrip()
                if s.startswith(OPEN):
                    self.state, self.buf = "think", s[len(OPEN):]
                elif s and not OPEN.startswith(s):
                    self.state = "answer"
                else:
                    return out
            if self.state == "think":
                i = self.buf.find(CLOSE)
                if i >= 0:
                    if self.buf[:i]:
                        out.append(("reasoning", self.buf[:i]))
                    self.state, self.buf = "answer", self.buf[i + len(CLOSE):]
                    continue
                keep = len(CLOSE) - 1  # a partial </think> may straddle chunks
                if len(self.buf) > keep:
                    out.append(("reasoning", self.buf[:-keep]))
                    self.buf = self.buf[-keep:]
                return out
            if self.state == "answer":
                if self.buf:
                    out.append(("content", self.buf))
                    self.buf = ""
                return out

    def flush(self):
        kind = "reasoning" if self.state == "think" else "content"
        out = [(kind, self.buf)] if self.buf else []
        self.buf = ""
        return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok"})
        else:
            self._json(404, {"error": "not found"})

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _sse(self, obj):
        self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
        self.wfile.flush()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/reset":
            CACHE.update(ids=[], kv=None)
            mx.clear_cache()
            self._json(200, {"reset": True})
            return
        kw = body.get("chat_template_kwargs") or {}
        prompt = TOK.apply_chat_template(normalise(body["messages"]), tools=body.get("tools"), chat_template=TEMPLATE,
                                         add_generation_prompt=True, tokenize=False, **kw)
        ids = TOK.encode(prompt, add_special_tokens=False)
        if len(ids) >= ARGS.ctx:
            self._json(400, {"error": {"message": f"the request exceeds the available context size ({len(ids)} >= {ARGS.ctx})",
                                       "type": "exceed_context_size_error", "n_prompt_tokens": len(ids)}})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        sp, n_reason, pending, n_gen, last = Splitter(prompt), 0, 0, 0, None
        kv, n_cached = take_cache(ids)
        gen_ids = []
        t0 = time.time()
        for r in stream_generate(MODEL, TOK, ids[n_cached:], max_tokens=ARGS.ctx - len(ids), sampler=make_sampler(temp=0.0),
                                 prompt_cache=kv):
            last = r
            gen_ids.append(int(r.token))
            n_gen = r.generation_tokens
            was = sp.state
            pieces = sp.feed(r.text)
            # a token is a reasoning token if it was produced while the thought was open (or opened it)
            if sp.state == "undecided":
                pending += 1
            elif was == "undecided":
                n_reason += (pending + 1) if sp.state == "think" or any(k == "reasoning" for k, _ in pieces) else 0
                pending = 0
            elif was == "think":
                n_reason += 1
            delta = {}
            for kind, txt in pieces:
                key = "reasoning_content" if kind == "reasoning" else "content"
                delta[key] = delta.get(key, "") + txt
            self._sse({"choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                       "timings": {"predicted_n": n_gen}})
        tail = {}
        for kind, txt in sp.flush():
            key = "reasoning_content" if kind == "reasoning" else "content"
            tail[key] = tail.get(key, "") + txt
        finish = "length" if last is not None and last.finish_reason == "length" else "stop"
        CACHE.update(ids=ids + gen_ids, kv=kv)
        n_proc = len(ids) - n_cached
        p_ms = 1e3 * n_proc / last.prompt_tps if last and last.prompt_tps else None
        g_ms = 1e3 * n_gen / last.generation_tps if last and last.generation_tps else None
        self._sse({"choices": [{"index": 0, "delta": tail, "finish_reason": finish}],
                   "usage": {"prompt_tokens": len(ids), "completion_tokens": n_gen, "total_tokens": len(ids) + n_gen,
                             "prompt_tokens_details": {"cached_tokens": n_cached},
                             "completion_tokens_details": {"reasoning_tokens": n_reason}},
                   "timings": {"cache_n": n_cached, "prompt_n": n_proc, "prompt_ms": p_ms, "predicted_n": n_gen, "predicted_ms": g_ms,
                               "peak_memory_gib": round((last.peak_memory if last else 0), 3),
                               "wall_ms": 1e3 * (time.time() - t0)}})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        mx.clear_cache()


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", ARGS.port), H).serve_forever()
