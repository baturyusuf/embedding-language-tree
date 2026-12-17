#!/bin/bash
# Colab: prefetch the large models, then wait for the run entry script and start it.
set -u
REPO=/content/elt
OUT=${1:-/content/drive/MyDrive/embedding-language-tree-runs}
mkdir -p "$OUT"
python - <<'PY'
from huggingface_hub import snapshot_download
for repo, rev in [("Qwen/Qwen3-Embedding-4B", "5cf2132abc99cad020ac570b19d031efec650f2b"),
                  ("Qwen/Qwen3-Embedding-8B", "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af")]:
    snapshot_download(repo, revision=rev)
print("prefetch done", flush=True)
PY
until [ -f "$REPO/scripts/colab_entry.sh" ]; do sleep 60; git -C "$REPO" pull -q; done
echo "found entry"
exec bash "$REPO/scripts/colab_entry.sh" "$OUT"
