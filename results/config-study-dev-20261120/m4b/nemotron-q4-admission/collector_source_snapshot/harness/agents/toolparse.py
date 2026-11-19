"""Harness-side tool-call parsing and validation (D-025): never trust the runtime alone.
If the server returns structured tool_calls we validate them; if it returns plain text we try
the known native formats of the roster models."""
from __future__ import annotations

import ast
import json
import re
from typing import List, Optional, Tuple

from harness.envs.sandbox_fs import TOOL_NAMES

Call = dict  # {"name": str, "args": dict, "raw": str}


def parse_args(arguments) -> Tuple[Optional[dict], Optional[str]]:
    if isinstance(arguments, dict):
        return arguments, None
    if arguments in (None, ""):
        return {}, None
    try:
        v = json.loads(arguments)
    except (json.JSONDecodeError, TypeError) as e:
        return None, f"arguments are not valid JSON: {e}"
    if not isinstance(v, dict):
        return None, "arguments must be a JSON object"
    return v, None


def _pythonic(src: str) -> List[Call]:
    """`[f(a="x"), g(b=1)]` or `f(a="x")` -> calls. Raises on anything else."""
    tree = ast.parse(src.strip(), mode="eval").body
    nodes = tree.elts if isinstance(tree, (ast.List, ast.Tuple)) else [tree]
    calls = []
    for n in nodes:
        if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Name):
            raise ValueError("not a call")
        args = {kw.arg: ast.literal_eval(kw.value) for kw in n.keywords}
        calls.append({"name": n.func.id, "args": args, "raw": ast.get_source_segment(src.strip(), n) or ""})
    return calls


def _json_calls(src: str) -> List[Call]:
    v = json.loads(src)
    items = v if isinstance(v, list) else [v]
    out = []
    for it in items:
        if isinstance(it, dict) and "name" in it:
            args = it.get("arguments", it.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args)
            out.append({"name": it["name"], "args": args, "raw": json.dumps(it)})
    return out


def _xml_function(src: str) -> List[Call]:
    out = []
    for m in re.finditer(r"<function=([\w.-]+)>(.*?)</function>", src, re.S):
        args = {k: v.strip("\n") for k, v in re.findall(r"<parameter=([\w.-]+)>(.*?)</parameter>", m.group(2), re.S)}
        out.append({"name": m.group(1), "args": args, "raw": m.group(0)})
    return out


def _gemma(src: str) -> List[Call]:
    out = []
    s = src.replace('<|"|>', '"')
    for m in re.finditer(r"call:([\w.-]+)\{(.*?)\}", s, re.S):
        body = m.group(2)
        args = {}
        for k, v in re.findall(r'([\w.-]+)\s*:\s*("(?:[^"\\]|\\.)*"|[^,}]+)', body):
            v = v.strip()
            args[k] = v[1:-1] if v.startswith('"') else v
        out.append({"name": m.group(1), "args": args, "raw": m.group(0)})
    return out


def parse_text_calls(content: str) -> List[Call]:
    """Best-effort extraction of tool calls written as text."""
    if not content:
        return []
    c = content
    for pat in (r"<\|tool_call_start\|>(.*?)<\|tool_call_end\|>",):
        blocks = re.findall(pat, c, re.S)
        if blocks:
            calls = []
            for b in blocks:
                try:
                    calls += _pythonic(b)
                except Exception:  # noqa: BLE001
                    try:
                        calls += _json_calls(b)
                    except Exception:  # noqa: BLE001
                        pass
            if calls:
                return calls
    blocks = re.findall(r"<tool_call>(.*?)</tool_call>", c, re.S)
    if blocks:
        calls = []
        for b in blocks:
            if "<function=" in b:
                calls += _xml_function(b)
            else:
                try:
                    calls += _json_calls(b.strip())
                except Exception:  # noqa: BLE001
                    pass
        if calls:
            return calls
    if "<function=" in c:
        calls = _xml_function(c)
        if calls:
            return calls
    if "call:" in c and "{" in c:
        calls = [x for x in _gemma(c) if x["name"] in TOOL_NAMES]
        if calls:
            return calls
    # fenced or bare JSON / pythonic
    fenced = re.findall(r"```(?:json|tool_code|python)?\s*(.*?)```", c, re.S)
    for cand in fenced + [c.strip()]:
        cand = cand.strip()
        if not cand:
            continue
        try:
            calls = _json_calls(cand)
            if calls:
                return calls
        except Exception:  # noqa: BLE001
            pass
        try:
            calls = [x for x in _pythonic(cand) if x["name"] in TOOL_NAMES]
            if calls:
                return calls
        except Exception:  # noqa: BLE001
            pass
    return []


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
