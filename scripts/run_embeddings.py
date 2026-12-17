"""Encode the inventory with every model assigned to this machine (configs/run_plan.csv).

Writes, per model, OUT/<key>/emb.npy (L2-normalised, float16, one row per distinct input),
rows.npy (int32: inventory uid -> row of emb.npy) and meta.json. A model with meta.json is skipped.

Usage: python scripts/run_embeddings.py INVENTORY.parquet OUT --machine local|colab [--keys k1,k2] [--limit N]
"""
import argparse
import gc
import json
import os
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from embtree.data import CONFIGS, inventory_hash  # noqa: E402
from embtree.models import PTYPES, load, model_table, prompt_table  # noqa: E402


def log(out: Path, msg: str):
    line = f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}Z {msg}"
    print(line, flush=True)
    with open(out / "progress.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def start_batch(params_m: float) -> int:
    for limit, bs in ((150, 256), (400, 128), (700, 64), (1500, 32), (4500, 16)):
        if params_m <= limit:
            return bs
    return 8


def encode_group(model, texts, prompt, task, bs, out, key):
    """Encode texts (longest first) with OOM back-off; returns float32 array in input order."""
    order = np.argsort([-len(t) for t in texts], kind="stable")
    res = np.zeros((len(texts), model.get_sentence_embedding_dimension()), dtype=np.float32)
    kw = {"task": task} if task else {}
    i, chunk = 0, 4096
    while i < len(order):
        idx = order[i:i + chunk]
        try:
            e = model.encode([texts[j] for j in idx], prompt=prompt or None, batch_size=bs,
                             normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False, **kw)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            log(out, f"{key}: out of memory, batch size -> {bs}")
            continue
        res[idx] = e
        i += len(idx)
    return res, bs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inventory")
    ap.add_argument("out")
    ap.add_argument("--machine", required=True)
    ap.add_argument("--keys", default="")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N texts per prompt type")
    ap.add_argument("--free-cache", action="store_true", help="delete each model from the HF cache when done")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    inv = pd.read_parquet(a.inventory)
    inv_hash = inventory_hash(inv)
    ref = (CONFIGS / "inventory.sha256").read_text().strip() if (CONFIGS / "inventory.sha256").exists() else None
    if ref and ref != inv_hash and not a.limit:
        sys.exit(f"inventory hash {inv_hash} != {ref}")
    if a.limit:
        inv = inv.groupby("ptype", group_keys=False).head(a.limit)

    plan = pd.read_csv(CONFIGS / "run_plan.csv")
    keys = a.keys.split(",") if a.keys else plan[plan.machine == a.machine].key.tolist()
    table = model_table().set_index("key")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        # On Windows the driver silently spills GPU memory into system RAM instead of raising out-of-memory,
        # which slows a run down by an order of magnitude. Cap PyTorch below the card's memory so that the
        # batch-size back-off in encode_group is triggered instead.
        total = torch.cuda.get_device_properties(0).total_memory
        if total < 12 * 2**30:
            torch.cuda.set_per_process_memory_fraction((total - 0.75 * 2**30) / total)
    import sentence_transformers
    import transformers
    versions = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
                "sentence_transformers": sentence_transformers.__version__, "gpu": gpu}
    log(out, f"start machine={a.machine} models={len(keys)} texts={len(inv)} {versions}")

    for key in keys:
        mdir = out / key
        if (mdir / "meta.json").exists():
            log(out, f"{key}: done before, skipped")
            continue
        if (mdir / "running").exists():  # an earlier process died on this model (e.g. a CUDA assert)
            (mdir / "running").rename(mdir / "crashed")
        if (mdir / "crashed").exists():
            log(out, f"{key}: crashed in an earlier process, skipped (delete {mdir / 'crashed'} to retry)")
            continue
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "running").write_text(datetime.now(timezone.utc).isoformat())
        try:
            run_model(key, table, inv, inv_hash, out, a, versions)
        except Exception:
            import traceback
            log(out, f"{key}: FAILED\n{traceback.format_exc()}")
        (mdir / "running").unlink(missing_ok=True)
        try:
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            log(out, f"CUDA unusable after {key} ({type(e).__name__}); exiting so that a new process can continue")
            sys.exit(3)
    log(out, "all assigned models finished")


def run_model(key, table, inv, inv_hash, out, a, versions):
    mdir = out / key
    if True:
        row = table.loc[key].to_dict() | {"key": key}
        t0 = time.time()
        model = load(row)
        t_load = time.time() - t0
        prompts = prompt_table([key]).set_index("ptype")
        groups = {}  # (prompt, task) -> {text: position}
        locate = np.full(int(inv.uid.max()) + 1 if len(inv) else 0, -1, dtype=np.int64)
        inv_group = []
        for p in PTYPES:
            sub = inv[inv.ptype == p]
            g = (prompts.loc[p, "prompt"], prompts.loc[p, "jina_task"])
            d = groups.setdefault(g, {})
            for uid, text in zip(sub.uid.to_numpy(), sub.text):
                pos = d.setdefault(text, len(d))
                inv_group.append((uid, g, pos))
        bs = start_batch(float(row["params_m"] or 0) or 600)
        parts, offset, stats = [], {}, []
        n = 0
        for g, d in groups.items():
            texts = list(d.keys())
            t1 = time.time()
            e, bs = encode_group(model, texts, g[0], g[1] or None, bs, out, key)
            stats.append({"prompt": g[0], "task": g[1], "n": len(texts), "seconds": round(time.time() - t1, 1)})
            offset[g] = n
            n += len(texts)
            parts.append(e.astype(np.float16))
            log(out, f"{key}: group {len(stats)}/{len(groups)} n={len(texts)} {stats[-1]['seconds']}s bs={bs}")
        for uid, g, pos in inv_group:
            locate[uid] = offset[g] + pos
        mdir.mkdir(parents=True, exist_ok=True)
        np.save(mdir / "emb.npy", np.concatenate(parts))
        np.save(mdir / "rows.npy", locate.astype(np.int32))
        meta = {"key": key, "repo_id": row["repo_id"], "revision": row["revision"], "dim": int(parts[0].shape[1]),
                "dtype": str(next(model.parameters()).dtype), "max_seq_length": model.max_seq_length,
                "inputs": int(len(inv)), "distinct_inputs": n, "load_seconds": round(t_load, 1),
                "encode_seconds": round(sum(s["seconds"] for s in stats), 1), "final_batch_size": bs,
                "groups": stats, "inventory_sha256": inv_hash, "limit": a.limit, "machine": a.machine,
                "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"), **versions}
        (mdir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        log(out, f"{key}: done dim={meta['dim']} distinct={n} encode={meta['encode_seconds']}s load={meta['load_seconds']}s")
        del model
        if a.free_cache:
            cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
            shutil.rmtree(cache / ("models--" + row["repo_id"].replace("/", "--")), ignore_errors=True)


if __name__ == "__main__":
    main()
