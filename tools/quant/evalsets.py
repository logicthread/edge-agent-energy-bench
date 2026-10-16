#!/usr/bin/env python3
"""Text sets for the quantization study (KL proxies and imatrix calibration), per model.

usage: .venv/bin/python tools/quant/evalsets.py <model.gguf> <out_dir>

Writes into <out_dir>:
  wiki_eval.txt    wikitext-2 test (held out; general-text KL)
  wiki_calib.txt   wikitext-2 train (imatrix calibration; never used for evaluation)
  agent_eval.txt   the 40 agent transcripts of 2026-10-16 cool repeat 1 (4 models x 10 tasks), rebuilt from the
                   logged traces (system prompt, task, tool schemas, assistant tool calls, tool results truncated to
                   500 chars as logged) and rendered with THIS model's chat template via llama-server /apply-template.
                   Agent-text KL is an evaluation proxy only; it is never used for calibration (the task suite is the
                   success metric, so calibrating on it would leak).
Transcripts are interleaved by task so the first KL chunks cover every task.
"""
import json, os, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from harness.agents.loop import SYSTEM_PROMPT  # noqa: E402
from harness.envs.sandbox_fs import TOOLS  # noqa: E402
from harness.tasks.llm.personal_files import TASKS  # noqa: E402

SERVER = os.path.join(ROOT, "third_party/llama-b11146/llama-b11146/llama-server")
WIKI = os.path.join(ROOT, "models/data/wikitext-2-raw")
TRACES = os.path.join(ROOT, "results/2026-10-16_ac_campaign_bright0/A2_cool_tasks/attempts.jsonl")
PORT = 8979


def messages(a):
    task = next(t for t in TASKS if t.id == a["task_id"])
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task.prompt}]
    for s in a["trace"]:
        if not s["calls"]:
            if s.get("content"):
                msgs.append({"role": "assistant", "content": s["content"]})
            continue
        tcs, res = [], []
        for i, c in enumerate(s["calls"]):
            cid = f"call_{s['step']}_{i}"
            args = c["args"] if isinstance(c["args"], dict) else {}
            tcs.append({"id": cid, "type": "function", "function": {"name": c["name"] or "", "arguments": json.dumps(args)}})
            res.append({"role": "tool", "tool_call_id": cid, "name": c["name"] or "", "content": c.get("result", "")})
        msgs.append({"role": "assistant", "content": "", "tool_calls": tcs})
        msgs.extend(res)
    return msgs


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))


def render(model, convs):
    p = subprocess.Popen([SERVER, "-m", model, "-c", "2048", "--port", str(PORT), "-ngl", "0", "--jinja"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(240):
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)).get("status") == "ok":
                    break
            except Exception:
                pass
            time.sleep(0.5)
        return [post("/apply-template", {"messages": m, "tools": TOOLS})["prompt"] for m in convs]
    finally:
        p.terminate(); p.wait(30)


def main(model, out):
    os.makedirs(out, exist_ok=True)
    rows = [json.loads(line) for line in open(TRACES)]
    rows = [a for a in rows if a["repeat"] == 1]
    order = sorted(rows, key=lambda a: ([t.id for t in TASKS].index(a["task_id"]), a["model_id"]))
    # interleave models within each task: (task 1: m1 m2 m3 m4), (task 2: ...)
    by_model = {}
    for a in order:
        by_model.setdefault(a["model_id"], []).append(a)
    inter = [a for grp in zip(*by_model.values()) for a in grp]
    texts = render(model, [messages(a) for a in inter])
    open(os.path.join(out, "agent_eval.txt"), "w").write("\n\n".join(texts))
    open(os.path.join(out, "wiki_eval.txt"), "w").write(open(os.path.join(WIKI, "wiki.test.raw")).read())
    open(os.path.join(out, "wiki_calib.txt"), "w").write(open(os.path.join(WIKI, "wiki.train.raw")).read())
    print(f"{len(texts)} transcripts, agent_eval {sum(map(len, texts))} chars")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
