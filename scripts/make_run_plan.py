"""Split the primary model set between the local GPU and a Colab L4, and write the prompt table.

Run time per model is estimated from non-embedding parameters (throughput measured on the local GPU);
models are assigned longest first to the machine that would finish earlier. The two large Qwen3 models
need more than 8 GB of GPU memory and always go to Colab.
Writes configs/run_plan.csv and configs/prompts.csv.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from embtree.models import CONFIGS, model_table, prompt_table  # noqa: E402

TOKENS = 16e6            # tokens per model (inventory, multilingual-E5 tokenizer)
LOCAL = 3.4e12           # non-embedding parameters x tokens/s, FP32, local RTX 4060 Laptop (measured)
LLM_FACTOR = 1.45        # decoder-based encoders ran slower than this model predicts (measured on Qwen3-0.6B)
L4_SPEEDUP = 1.8         # FP32, L4 relative to the local GPU (estimate from specifications)
L4_BF16 = 55e12          # effective BF16 FLOP/s on the L4 (estimate)
COLAB_ONLY = {"qwen3-emb-4b", "qwen3-emb-8b"}
LLM = {"qwen3-emb-0.6b", "qwen3-emb-4b", "qwen3-emb-8b", "bilge-emb"}

m = model_table()
m = m[(m.include_primary == "yes") | m.key.isin(["embeddinggemma", "jina-v3", "gte-multilingual", "bilge-emb"])]
est = []
for r in m.itertuples():
    c = json.load(open(hf_hub_download(r.repo_id, "config.json", revision=r.revision), encoding="utf-8"))
    c = c.get("text_config", c)
    h = c.get("hidden_size") or c.get("d_model") or c.get("dim") or 0
    p = float(r.params_m) * 1e6 if r.params_m else 568e6
    ne = max(p - (c.get("vocab_size") or 0) * h, 0.15 * p)
    if r.key in COLAB_ONLY:
        est.append((r.key, "colab", 2 * ne * TOKENS / L4_BF16 / 60))
    else:
        est.append((r.key, None, TOKENS * ne / LOCAL / 60 * (LLM_FACTOR if r.key in LLM else 1.0)))

t = {"local": 0.0, "colab": 0.0}
plan = []
for key, fixed, minutes in sorted(est, key=lambda x: (x[1] != "colab", -x[2])):
    if fixed:
        machine = fixed
    else:
        machine = min(("local", "colab"), key=lambda k: t[k] + (minutes if k == "local" else minutes / L4_SPEEDUP))
    t[machine] += minutes if (machine == "local" or fixed) else minutes / L4_SPEEDUP
    plan.append({"key": key, "machine": machine, "est_minutes": round(minutes if machine == "local" or fixed
                                                                      else minutes / L4_SPEEDUP, 1)})
plan = pd.DataFrame(plan)
plan.to_csv(CONFIGS / "run_plan.csv", index=False)
prompt_table(plan.key.tolist()).to_csv(CONFIGS / "prompts.csv", index=False)
print(plan.groupby("machine").agg(models=("key", "size"), hours=("est_minutes", lambda x: round(x.sum() / 60, 1))))
