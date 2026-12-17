"""Pin every candidate embedding model to a Hub commit and record what is needed to run it.

    python scripts/freeze_models.py configs/model_candidates.csv configs/models.csv

For each model: commit sha, creation date, parameter count (safetensors metadata), licence, access
(gated or not), whether the repository ships Python code (needs trust_remote_code and a code review),
sentence-transformers pooling and prompt settings, and maximum sequence length.
"""

from __future__ import annotations

import csv
import json
import sys

from huggingface_hub import HfApi, hf_hub_download


def read_json(repo: str, sha: str, name: str) -> dict | None:
    try:
        with open(hf_hub_download(repo, name, revision=sha), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def describe(api: HfApi, repo: str) -> dict:
    info = api.model_info(repo, files_metadata=False, expand=["sha", "safetensors", "gated", "cardData",
                                                               "library_name", "createdAt", "siblings", "pipeline_tag"])
    files = [s.rfilename for s in info.siblings or []]
    params = info.safetensors.total if info.safetensors and getattr(info.safetensors, "total", None) else None
    card = info.card_data or {}
    pooling = None
    pool_cfg = next((f for f in files if f.endswith("Pooling/config.json")), None)
    if pool_cfg:
        p = read_json(repo, info.sha, pool_cfg) or {}
        pooling = ",".join(k.replace("pooling_mode_", "").replace("_tokens", "") for k, v in p.items()
                           if k.startswith("pooling_mode") and v)
    st_cfg = read_json(repo, info.sha, "config_sentence_transformers.json") if "config_sentence_transformers.json" in files else None
    sb_cfg = read_json(repo, info.sha, "sentence_bert_config.json") if "sentence_bert_config.json" in files else None
    prompts = (st_cfg or {}).get("prompts") or {}
    return {
        "revision": info.sha,
        "created": str(info.created_at)[:10],
        "params_m": round(params / 1e6) if params else "",
        "license": card.get("license", "") if hasattr(card, "get") else "",
        "gated": info.gated,
        "library": info.library_name or "",
        "pipeline": info.pipeline_tag or "",
        "sentence_transformers": "modules.json" in files,
        "custom_code": ";".join(f for f in files if f.endswith(".py")),
        "pooling": pooling or "",
        "max_seq_length": (sb_cfg or {}).get("max_seq_length", ""),
        "prompts": json.dumps(prompts, ensure_ascii=False) if prompts else "",
    }


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    api = HfApi()
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    out = []
    for r in rows:
        try:
            out.append({**r, **describe(api, r["repo_id"]), "status": "ok"})
        except Exception as e:
            out.append({**r, "status": f"error: {type(e).__name__}"})
        print(f"{r['key']:20s} {out[-1]['status']}", flush=True)
    fields = list(rows[0].keys()) + ["status", "revision", "created", "params_m", "license", "gated", "library",
                                     "pipeline", "sentence_transformers", "custom_code", "pooling", "max_seq_length", "prompts"]
    with open(dst, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
