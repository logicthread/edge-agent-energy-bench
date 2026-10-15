"""Checker sanity: every task's oracle passes, doing nothing fails, and the agent loop
works end to end with a scripted fake backend. Run: python3 -m unittest discover tests"""
import json
import unittest

from harness.agents.loop import run_attempt
from harness.agents.toolparse import parse_text_calls
from harness.envs.sandbox_fs import SandboxFS
from harness.tasks.llm.personal_files import TASKS


class ScriptedBackend:
    """Replays a task's oracle as server-style tool_calls, then calls finish."""
    def __init__(self, task, text_mode=False):
        self.calls = list(task.oracle) + [("finish", {"answer": task.oracle_answer})]
        self.text_mode = text_mode

    def chat(self, messages, tools, gen):
        name, args = self.calls.pop(0)
        base = {"reasoning": "", "finish_reason": "tool_calls", "prompt_tokens": 10, "completion_tokens": 5,
                "timings": {}, "wall_s": 0.0}
        if self.text_mode:
            return {**base, "content": f"<tool_call>{json.dumps({'name': name, 'arguments': args})}</tool_call>", "tool_calls": []}
        return {**base, "content": "", "tool_calls": [{"id": "x", "name": name, "arguments": json.dumps(args)}]}


class NoopBackend:
    def chat(self, messages, tools, gen):
        return {"content": "I am done.", "reasoning": "", "tool_calls": [], "finish_reason": "stop",
                "prompt_tokens": 1, "completion_tokens": 1, "timings": {}, "wall_s": 0.0}


class TestTasks(unittest.TestCase):
    def test_oracle_passes_direct(self):
        for t in TASKS:
            env = SandboxFS(t.files, t.dirs)
            for name, args in t.oracle:
                ok, out = env.call(name, args)
                self.assertTrue(ok, f"{t.id}: {name} {args} -> {out}")
            ok, why = t.check(env, t.oracle_answer)
            env.cleanup()
            self.assertTrue(ok, f"{t.id}: {why}")

    def test_noop_fails(self):
        for t in TASKS:
            env = SandboxFS(t.files, t.dirs)
            ok, _ = t.check(env, "I don't know")
            env.cleanup()
            self.assertFalse(ok, t.id)

    def test_loop_with_scripted_backend(self):
        for text_mode in (False, True):
            for t in TASKS:
                r = run_attempt(ScriptedBackend(t, text_mode), t, {}, max_steps=20)
                self.assertTrue(r["success"], f"{t.id} text={text_mode}: {r['check_detail']} {r['error']}")
                self.assertEqual(r["end_reason"], "finish")

    def test_loop_noop(self):
        r = run_attempt(NoopBackend(), TASKS[0], {}, max_steps=20)
        self.assertFalse(r["success"])
        self.assertEqual(r["failure"], "no_tool_use")

    def test_sandbox_escape_blocked(self):
        env = SandboxFS({"/a.txt": "x"})
        ok, out = env.call("read_file", {"path": "/../../etc/passwd"})
        env.cleanup()
        self.assertFalse(ok)
        self.assertIn("escapes", out)

    def test_text_formats(self):
        cases = {
            '<|tool_call_start|>[move_file(src="/a", dst="/b")]<|tool_call_end|>': ("move_file", {"src": "/a", "dst": "/b"}),
            '<tool_call>{"name": "list_dir", "arguments": {"path": "/"}}</tool_call>': ("list_dir", {"path": "/"}),
            '<tool_call>\n<function=read_file>\n<parameter=path>\n/x.txt\n</parameter>\n</function>\n</tool_call>': ("read_file", {"path": "/x.txt"}),
            '<|tool_call>call:make_dir{path:<|"|>/T<|"|>}<tool_call|>': ("make_dir", {"path": "/T"}),
            '```json\n{"name": "finish", "arguments": {"answer": "3"}}\n```': ("finish", {"answer": "3"}),
            'list_dir(path="/Downloads")': ("list_dir", {"path": "/Downloads"}),
        }
        for text, (name, args) in cases.items():
            calls = parse_text_calls(text)
            self.assertTrue(calls, text)
            self.assertEqual((calls[0]["name"], calls[0]["args"]), (name, args), text)


if __name__ == "__main__":
    unittest.main()
