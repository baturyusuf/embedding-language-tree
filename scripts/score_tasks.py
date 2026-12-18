"""Score every model on every task from its stored embeddings.

Usage: python scripts/score_tasks.py INVENTORY.parquet OUT_DIR --emb DIR [--emb DIR ...] [--models k1,k2] [--n-jobs 8]
Writes OUT_DIR/<model>.parquet (summary) and OUT_DIR/items/<model>.parquet (per item), then OUT_DIR/scores.parquet
with all models. A model with an existing summary file is skipped.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from embtree.data import CONFIGS, inventory_hash  # noqa: E402
from embtree.scores import score_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("inventory")
ap.add_argument("out")
ap.add_argument("--emb", action="append", required=True)
ap.add_argument("--models", default="")
ap.add_argument("--n-jobs", type=int, default=8)
a = ap.parse_args()

inv = pd.read_parquet(a.inventory)
h = inventory_hash(inv)
langs = pd.read_csv(CONFIGS / "languages.csv")
turkic = langs[langs.family == "Turkic"].flores.tolist()
keys = a.models.split(",") if a.models else pd.read_csv(CONFIGS / "run_plan.csv").key.tolist()
out = Path(a.out)
(out / "items").mkdir(parents=True, exist_ok=True)
for key in keys:
    if (out / f"{key}.parquet").exists():
        continue
    src = next((Path(d) / key for d in a.emb if (Path(d) / key / "meta.json").exists()), None)
    if src is None:
        sys.exit(f"{key}: no embeddings found in {a.emb}")
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    if meta["inventory_sha256"] != h or meta.get("limit"):
        sys.exit(f"{key}: embeddings were made from a different inventory or with --limit")
    t0 = time.time()
    summary, items = score_model(inv, src, turkic, a.n_jobs)
    summary.insert(0, "model", key)
    items.insert(0, "model", key)
    items.to_parquet(out / "items" / f"{key}.parquet", index=False)
    summary.to_parquet(out / f"{key}.parquet", index=False)
    print(f"{key}: {len(summary)} scores in {time.time() - t0:.0f}s", flush=True)
done = [out / f"{k}.parquet" for k in keys if (out / f"{k}.parquet").exists()]
pd.concat([pd.read_parquet(p) for p in done], ignore_index=True).to_parquet(out / "scores.parquet", index=False)
print(f"combined {len(done)} models -> {out / 'scores.parquet'}")
