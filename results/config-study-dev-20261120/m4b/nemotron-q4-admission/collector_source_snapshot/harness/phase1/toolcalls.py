"""Tool-call extraction and schema validation for Phase 1 (D-025: never trust the runtime alone).

extract(): server-parsed tool_calls when the runtime returned them, else the model's native text format:
  LFM2.5   <|tool_call_start|>[f(a=1), g(b="x")]<|tool_call_end|>
  Granite  <tool_call><function=f><parameter=a>1</parameter></function></tool_call>
  MiniCPM5 <function name="f"><param name="a">1</param></function>   (CDATA for complex values)
  Hermes   <tool_call>{"name": "f", "arguments": {...}}</tool_call>
XML formats carry every value as text; values are coerced to the type the offered schema declares.
validate() records schema problems; calls are NOT filtered: the official executors/checkers see what the
model produced, as upstream does.
"""
from __future__ import annotations

import ast
import json
import re
from typing import List, Optional, Tuple

from harness.agents.toolparse import _json_calls, _pythonic, _xml_function

THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def split_reasoning(text: str) -> Tuple[str, str]:
    """(reasoning, answer) from raw text with <think> blocks (MLX path; llama-server splits server-side)."""
    if not text:
        return "", ""
    if "</think>" in text:
        head, _, tail = text.rpartition("</think>")
        return head.replace("<think>", "").strip(), tail.strip()
    if text.lstrip().startswith("<think>"):  # unterminated thought: everything is reasoning
        return text.replace("<think>", "").strip(), ""
    return "", text.strip()


def _minicpm_xml(src: str) -> List[dict]:
    out = []
    for m in re.finditer(r'<function name="([^"]+)">(.*?)</function>', src, re.S):
        args = {}
        for k, v in re.findall(r'<param name="([^"]+)">(.*?)</param>', m.group(2), re.S):
            cd = re.fullmatch(r"\s*<!\[CDATA\[(.*)\]\]>\s*", v, re.S)
            args[k] = cd.group(1) if cd else v
        out.append({"name": m.group(1), "args": args, "raw": m.group(0)})
    return out


def text_calls(content: str) -> Tuple[List[dict], Optional[str]]:
    """Parse native text tool calls; returns (calls, format) or ([], None)."""
    if not content:
        return [], None
    blocks = re.findall(r"<\|tool_call_start\|>(.*?)<\|tool_call_end\|>", content, re.S)
    if blocks:
        calls = []
        for b in blocks:
            try:
                calls += _pythonic(b)
            except Exception:  # noqa: BLE001
                try:
                    calls += _json_calls(b.strip())
                except Exception:  # noqa: BLE001
                    pass
        if calls:
            return calls, "lfm_pythonic"
    if '<function name="' in content:
        calls = _minicpm_xml(content)
        if calls:
            return calls, "minicpm_xml"
    blocks = re.findall(r"<tool_call>(.*?)</tool_call>", content, re.S)
    if blocks:
        calls, fmt = [], None
        for b in blocks:
            if "<function=" in b:
                calls += _xml_function(b)
                fmt = "granite_xml"
            else:
                try:
                    calls += _json_calls(b.strip())
                    fmt = fmt or "hermes_json"
                except Exception:  # noqa: BLE001
                    pass
        if calls:
            return calls, fmt
    if "<function=" in content:
        calls = _xml_function(content)
        if calls:
            return calls, "granite_xml"
    return [], None


def _schema_index(tools: List[dict]) -> dict:
    out = {}
    for t in tools:
        f = t.get("function", t)
        out[f["name"]] = f.get("parameters") or {}
    return out


def coerce(value, schema: dict):
    """Text value -> the schema's declared type (XML formats). Leaves the value as is when it can't."""
    if not isinstance(value, str):
        return value
    typ = (schema or {}).get("type", "string")
    if typ == "string":
        return value
    s = value.strip()
    for parse in (json.loads, ast.literal_eval):
        try:
            v = parse(s)
            break
        except Exception:  # noqa: BLE001
            continue
    else:
        if typ == "boolean" and s.lower() in ("true", "false"):
            return s.lower() == "true"
        return value
    if typ in ("integer", "number") and isinstance(v, (int, float)) and not isinstance(v, bool):
        return int(v) if typ == "integer" and float(v).is_integer() else v
    if typ == "boolean" and isinstance(v, bool):
        return v
    if typ == "array" and isinstance(v, (list, tuple)):
        return list(v)
    if typ == "object" and isinstance(v, dict):
        return v
    return value


def extract(server_calls: List[dict], content: str, tools: List[dict]) -> dict:
    """-> {"calls": [{"id", "name", "arguments"}], "source", "malformed"} using server calls first."""
    schemas = _schema_index(tools)
    calls, malformed, source = [], [], None
    if server_calls:
        source = "server"
        for i, c in enumerate(server_calls):
            args = c.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError as e:
                    malformed.append(f"{c.get('name')}: arguments not JSON ({e})")
                    continue
            calls.append({"id": c.get("id") or f"call_{i}", "name": c.get("name"), "arguments": args})
    else:
        parsed, fmt = text_calls(content)
        source = f"text:{fmt}" if fmt else None
        for i, c in enumerate(parsed):
            props = (schemas.get(c["name"]) or {}).get("properties", {})
            args = {k: coerce(v, props.get(k, {})) for k, v in (c["args"] or {}).items()}
            calls.append({"id": f"call_{i}", "name": c["name"], "arguments": args})
        if not parsed and content and re.search(r"<tool_call>|<function[ =]|<\|tool_call_start\|>", content):
            malformed.append("tool-call markup present but unparseable")
    return {"calls": calls, "source": source, "malformed": malformed}


TYPE_OK = {"string": lambda v: isinstance(v, str), "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
           "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
           "boolean": lambda v: isinstance(v, bool), "array": lambda v: isinstance(v, list),
           "object": lambda v: isinstance(v, dict)}


def validate(call: dict, tools: List[dict]) -> List[str]:
    """Schema problems of one call (empty list = valid)."""
    schemas = _schema_index(tools)
    if call["name"] not in schemas:
        return [f"unknown function {call['name']}"]
    if not isinstance(call["arguments"], dict):
        return ["arguments not an object"]
    sch = schemas[call["name"]]
    props = sch.get("properties", {}) or {}
    errs = [f"missing required {r}" for r in sch.get("required", []) or [] if r not in call["arguments"]]
    for k, v in call["arguments"].items():
        if k not in props:
            errs.append(f"unknown parameter {k}")
            continue
        t = props[k].get("type")
        if isinstance(t, str) and t in TYPE_OK and v is not None and not TYPE_OK[t](v):
            errs.append(f"{k}: expected {t}")
        if "enum" in props[k] and v not in props[k]["enum"]:
            errs.append(f"{k}: not in enum")
    return errs
