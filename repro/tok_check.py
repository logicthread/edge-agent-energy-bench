"""Token-id fingerprint of the eval inputs, to check that two environments tokenize identically.

usage: <venv>/bin/python repro/tok_check.py <model>    -> prints sha256 of WikiText (first 32,768 ids) and ARC ids
"""
import hashlib, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from transformers import AutoTokenizer, __version__  # noqa: E402

m = sys.argv[1]
tok = AutoTokenizer.from_pretrained(C.model_dir(m)[0])
h = hashlib.sha256(json.dumps(tok(open(os.path.join(C.DATA, "wikitext2_test.txt")).read()).input_ids[:32768]).encode())
a = hashlib.sha256()
for line in open(os.path.join(C.DATA, "arc_easy_test.jsonl")):
    r = json.loads(line)
    p = f"Question: {r['question']}\nAnswer:"
    a.update(json.dumps([tok(p).input_ids] + [tok(p + " " + c).input_ids for c in r["choices"]["text"]]).encode())
print(m, __version__, h.hexdigest()[:16], a.hexdigest()[:16])
