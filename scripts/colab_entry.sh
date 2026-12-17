#!/bin/bash
# Colab run: install the pinned libraries on top of Colab's PyTorch, rebuild and check the inventory,
# smoke-test every assigned model on a few texts, then encode everything. Usage: colab_entry.sh OUT_DIR
set -uo pipefail
OUT=${1:?output directory}
REPO=/content/elt
cd "$REPO"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/colab_console.log") 2>&1
echo "== $(date -u '+%F %T')Z entry at $(git rev-parse --short HEAD)"
pip install -q -r requirements.txt
python -c "import torch, transformers, sentence_transformers as st; print(torch.__version__, torch.cuda.get_device_name(0), transformers.__version__, st.__version__)"
export HF_HUB_DISABLE_PROGRESS_BARS=1
python scripts/build_inventory.py /content/work/inventory.parquet || { echo "inventory check failed"; exit 1; }
python scripts/run_embeddings.py /content/work/inventory.parquet "$OUT/smoke" --machine colab --limit 8
python scripts/run_embeddings.py /content/work/inventory.parquet "$OUT/emb" --machine colab
echo "== $(date -u '+%F %T')Z colab run finished"
