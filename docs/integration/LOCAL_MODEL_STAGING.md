# Local snapshots for the next GPU allocation

Models are pinned by repository and commit in `configs/agentic-models.json`.
Staging is local only: it does not open SSH, run inference, install dependencies,
or change the benchmark dataset. Weights, caches and transfer directories remain
under ignored `artifacts/` and must not be committed.

## Use the clean transfer directory

Use `artifacts/agentic-transfer/models/<model-id>/` for SCP, rather than the download
cache under `artifacts/agentic-models/`. The clean directories contain only the
verified checkpoint payload and `checkpoint-manifest.json`. They omit `.parts/`
and Hugging Face cache data, which would otherwise duplicate bytes during transfer.
Files are hard-linked on the same filesystem, so preparation does not make a second
full copy of every weight file. Treat pinned snapshots and these links as immutable.

`artifacts/agentic-transfer/READY.json` lists verified snapshots and their payload
sizes. Each per-model receipt is under `artifacts/agentic-transfer/receipts/`.
A snapshot is ready only after its payload sizes and SHA-256 hashes have been checked.
This is file readiness, not a claim of tested runtime compatibility.

## Prepared roster (26 October 2026)

| Model | Transfer directory name | Checkpoint payload (decimal GB) |
| --- | --- | ---: |
| MiniCPM5-2B | `minicpm5-2b` | 5.044 |
| LFM2.5-2.6B | `lfm25-26b` | 5.412 |
| Granite 4.2 3B | `granite42-3b` | 7.329 |
| Nemotron 3 Nano 4B BF16 | `nemotron3-nano-4b` | 7.965 |
| Qwen3-8B | `qwen3-8b` | 16.397 |

The five payloads total 42,147,428,326 bytes (42.15 GB); the four newly downloaded
models account for 37.10 GB. Transfer manifests add only a few kilobytes. These are
checkpoint disk sizes, not measured runtime memory footprints. Exact per-file
sizes and hashes are recorded in each directory's `checkpoint-manifest.json`.

## Reproduce a download

Use the exact repository/revision from the registry. Example:

```bash
python scripts/download_agentic_snapshot.py \
  --repo LiquidAI/LFM2.5-2.6B \
  --revision b212e75975bbda9676a94d3cb7b2ca25b65fed48 \
  --output artifacts/agentic-models/lfm25-26b --workers 8
python scripts/prepare_agentic_transfer.py --model lfm25-26b
```

The download includes all safetensors shards, indices, tokenizer assets (including
merges/vocabulary), configuration, templates, and publisher Python files needed by
custom architectures. Provider SHA-256 is verified for LFS files; ordinary files
are checked against their pinned Git blob IDs. Python files are downloaded as data,
without importing or executing their code. Completed range chunks are reusable.

## Transfer during an authorized allocation

Create a fresh remote study directory, then copy the smallest missing model first:

```bash
ssh team05@10.4.25.63 \
  'mkdir -p /data/cs3406/team05/agentic-uniform-next/models'
scp -r artifacts/agentic-transfer/models/lfm25-26b \
  team05@10.4.25.63:/data/cs3406/team05/agentic-uniform-next/models/
```

Next copy `granite42-3b`, `nemotron3-nano-4b`, then `qwen3-8b` as needed. MiniCPM5-2B
was already staged during the previous allocation; verify that remote cache's
manifest before reusing it or deciding to skip its transfer. Do not wait for all
models before starting the first ready model. Preserve the run's transfer-overlap
label, or pause transfers for quiet measurements.

The uniform benchmark runner checks checkpoint file hashes before loading. Keep
the model repository/revision arguments equal to `checkpoint-manifest.json`.
Dependencies and hardware support must be checked separately. Nemotron's custom
model code/dependencies require runtime admission; staging does not enable remote
code automatically. Qwen3-8B's BF16 weights alone exceed the prior 12 GiB GPU cap;
the current NF4 path quantizes these BF16 files while loading.
