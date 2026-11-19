# Upstream attribution

The BFCL tasks, function documentation, initialization data and possible answers
in this directory are selected from **Berkeley Function Calling Leaderboard**,
maintained by Huanzhi Mao, Shishir Patil and the Sky Computing Lab, UC Berkeley.

- Upstream: <https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard>
- Pinned distribution: <https://pypi.org/project/bfcl-eval/2026.3.23/>
- Upstream package license declaration: Apache 2.0 (`pyproject.toml`).
- Archive SHA-256: `4a3869673721fa59be93d8f55ca92d69ab5797058aed792149c6adafda064bc1`.

The selected upstream task items and official gold values are preserved. This
repository adds deterministic sampling, wrapper IDs, local function-document
assembly, split policies, validation, token profiles and provenance metadata.
Irrelevance gold (`[]`) follows the upstream category definition, which has no
separate possible-answer file. This work is not endorsed by BFCL's authors.

The Apache 2.0 license text accompanies the subset in `LICENSE-BFCL.txt`.
