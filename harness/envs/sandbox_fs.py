"""Sandboxed filesystem environment for the personal-files agent tasks.

The agent sees absolute paths like "/Downloads/a.pdf"; they are resolved inside a
private temp directory, and any path that escapes it is rejected.
Files are plain text. A ".pdf" file holds the text a PDF extractor would return.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from typing import Dict, Tuple

READ_LIMIT = 4000  # characters returned by read_file

TOOLS = [
    {"type": "function", "function": {
        "name": "list_dir",
        "description": "List the entries of a directory. Directories end with '/'.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Absolute directory path, e.g. /Downloads"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a file and return its text content.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Absolute file path"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "make_dir",
        "description": "Create a directory (and any missing parent directories).",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Absolute directory path"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "move_file",
        "description": "Move or rename a file. If dst is an existing directory the file is moved into it, "
                       "otherwise dst is the new full path. The parent directory of dst must exist.",
        "parameters": {"type": "object", "properties": {
            "src": {"type": "string", "description": "Absolute path of the file to move"},
            "dst": {"type": "string", "description": "Absolute destination path or directory"}},
            "required": ["src", "dst"]}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Create or overwrite a text file with the given content.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Absolute file path"},
            "content": {"type": "string", "description": "Full text content"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "finish",
        "description": "Call this once when the task is complete. Put the answer here if the task asked a question.",
        "parameters": {"type": "object", "properties": {
            "answer": {"type": "string", "description": "Final answer or a one-line summary"}},
            "required": ["answer"]}}},
]

TOOL_NAMES = {t["function"]["name"] for t in TOOLS}
REQUIRED_ARGS = {t["function"]["name"]: t["function"]["parameters"]["required"] for t in TOOLS}


class ToolError(Exception):
    pass


class SandboxFS:
    def __init__(self, files: Dict[str, str], dirs=(), base_dir: str | None = None):
        if base_dir:
            os.makedirs(base_dir, exist_ok=True)
        self.root = tempfile.mkdtemp(prefix="sbx_", dir=base_dir)
        for d in dirs:
            os.makedirs(self._real(d), exist_ok=True)
        for path, content in files.items():
            real = self._real(path)
            os.makedirs(os.path.dirname(real), exist_ok=True)
            with open(real, "w", encoding="utf-8") as f:
                f.write(content)

    # ---- path handling -------------------------------------------------
    def _real(self, path: str) -> str:
        if not isinstance(path, str) or not path.strip():
            raise ToolError("path must be a non-empty string")
        p = path.strip().replace("\\", "/")
        if p.startswith("~"):
            p = p[1:]
        p = "/" + p.lstrip("/")
        real = os.path.realpath(os.path.join(self.root, p.lstrip("/")))
        root = os.path.realpath(self.root)
        if real != root and not real.startswith(root + os.sep):
            raise ToolError(f"path escapes the sandbox: {path}")
        return real

    def _virt(self, real: str) -> str:
        rel = os.path.relpath(real, os.path.realpath(self.root))
        return "/" if rel == "." else "/" + rel.replace(os.sep, "/")

    # ---- tools ---------------------------------------------------------
    def list_dir(self, path: str) -> str:
        real = self._real(path)
        if not os.path.isdir(real):
            raise ToolError(f"not a directory: {path}")
        names = sorted(os.listdir(real))
        out = [n + "/" if os.path.isdir(os.path.join(real, n)) else n for n in names]
        return "\n".join(out) if out else "(empty directory)"

    def read_file(self, path: str) -> str:
        real = self._real(path)
        if not os.path.isfile(real):
            raise ToolError(f"no such file: {path}")
        with open(real, encoding="utf-8", errors="replace") as f:
            text = f.read()
        return text[:READ_LIMIT] + ("\n...[truncated]" if len(text) > READ_LIMIT else "")

    def make_dir(self, path: str) -> str:
        real = self._real(path)
        if os.path.isfile(real):
            raise ToolError(f"a file already exists at {path}")
        os.makedirs(real, exist_ok=True)
        return f"created {self._virt(real)}"

    def move_file(self, src: str, dst: str) -> str:
        rs, rd = self._real(src), self._real(dst)
        if not os.path.isfile(rs):
            raise ToolError(f"no such file: {src}")
        if os.path.isdir(rd):
            rd = os.path.join(rd, os.path.basename(rs))
        if os.path.exists(rd):
            raise ToolError(f"destination already exists: {self._virt(rd)}")
        if not os.path.isdir(os.path.dirname(rd)):
            raise ToolError(f"parent directory does not exist: {self._virt(os.path.dirname(rd))} (use make_dir first)")
        shutil.move(rs, rd)
        return f"moved {self._virt(rs)} -> {self._virt(rd)}"

    def write_file(self, path: str, content: str) -> str:
        real = self._real(path)
        if os.path.isdir(real):
            raise ToolError(f"{path} is a directory")
        if not os.path.isdir(os.path.dirname(real)):
            raise ToolError(f"parent directory does not exist: {self._virt(os.path.dirname(real))} (use make_dir first)")
        if not isinstance(content, str):
            raise ToolError("content must be a string")
        with open(real, "w", encoding="utf-8") as f:
            f.write(content)
        return f"wrote {len(content)} characters to {self._virt(real)}"

    def call(self, name: str, args: dict) -> Tuple[bool, str]:
        """Run one tool. Returns (ok, result_text). 'finish' is handled by the agent loop."""
        if name not in TOOL_NAMES or name == "finish":
            return False, f"error: unknown tool {name}"
        missing = [a for a in REQUIRED_ARGS[name] if a not in args]
        if missing:
            return False, f"error: missing argument(s) {missing} for {name}"
        try:
            fn = getattr(self, name)
            return True, fn(**{k: args[k] for k in REQUIRED_ARGS[name]})
        except ToolError as e:
            return False, f"error: {e}"
        except OSError as e:
            return False, f"error: {e.strerror or e}"

    # ---- state for checkers -------------------------------------------
    def snapshot(self) -> Tuple[Dict[str, str], set]:
        """Return ({virtual_file_path: sha256}, {virtual_dir_paths})."""
        files, dirs = {}, set()
        root = os.path.realpath(self.root)
        for dp, dns, fns in os.walk(root):
            for d in dns:
                dirs.add(self._virt(os.path.join(dp, d)))
            for fn in fns:
                real = os.path.join(dp, fn)
                with open(real, "rb") as f:
                    files[self._virt(real)] = hashlib.sha256(f.read()).hexdigest()
        return files, dirs

    def read_text(self, path: str) -> str | None:
        real = self._real(path)
        if not os.path.isfile(real):
            return None
        with open(real, encoding="utf-8", errors="replace") as f:
            return f.read()

    def cleanup(self):
        shutil.rmtree(self.root, ignore_errors=True)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
