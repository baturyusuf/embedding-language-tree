"""Model loading and the prompt policy (protocol, Section 7)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
PTYPES = ["classification", "bitext", "query", "passage"]

# One fixed English instruction per task type, from MTEB 2.28.9 (get_abstask_prompt).
MTEB_INSTRUCTION = {"classification": "Classify user passages.", "bitext": "Retrieve parallel sentences.",
                    "query": "Retrieve text based on user query."}
INSTRUCT_TEMPLATE = {  # the models' own documented templates
    "qwen3-emb-0.6b": "Instruct: {}\nQuery:", "qwen3-emb-4b": "Instruct: {}\nQuery:", "qwen3-emb-8b": "Instruct: {}\nQuery:",
    "me5-large-instruct": "Instruct: {}\nQuery: ", "tr-e5-large": "Instruct: {}\nQuery: ",
}
E5_STYLE = {"me5-small", "me5-base", "me5-large", "kk-e5", "uz-e5", "pl-mmlw-e5"}
JINA_TASK = {"classification": "classification", "bitext": "text-matching", "query": "retrieval.query",
             "passage": "retrieval.passage"}
DECLARED_KEYS = {"classification": ["Classification", "classification"], "bitext": ["BitextMining", "sts", "STS"],
                 "query": ["Retrieval-query", "query"], "passage": ["Retrieval-document", "document", "passage"]}

# Code from other repositories, pinned (read before the runs).
CODE_REVISION = {"jina-v3": "bd55a5ec8e6c0fb1d6c26efb4b6a4a74ce8a88d3",   # jinaai/xlm-roberta-flash-implementation
                 "nomic-v2": "7710840340a098cfb869c4f65e87cf2b1b70caca"}  # nomic-ai/nomic-bert-2048
TRUST_REMOTE_CODE = {"jina-v3", "nomic-v2", "bilge-emb"}
# Models without a sentence-transformers configuration: pooling from the model card.
POOLING_OVERRIDE = {"uz-bge-cyrl": ("cls", True), "cs-simcse": ("cls", False), "fr-camembert": ("mean", False),
                    "de-sts": ("mean", False)}
BF16 = {"qwen3-emb-4b", "qwen3-emb-8b"}


def model_table() -> pd.DataFrame:
    return pd.read_csv(CONFIGS / "models.csv", keep_default_na=False)


def prompt_for(key: str, declared: dict, ptype: str) -> tuple[str, str | None]:
    """Return (prompt, jina_task) for a model and prompt type."""
    if key == "jina-v3":
        task = JINA_TASK[ptype]
        return declared.get(task, ""), task
    if key in INSTRUCT_TEMPLATE:
        return ("" if ptype == "passage" else INSTRUCT_TEMPLATE[key].format(MTEB_INSTRUCTION[ptype])), None
    if any(v for v in declared.values()):  # non-empty declared prompts
        for k in DECLARED_KEYS[ptype]:
            if k in declared:
                return declared[k], None
        return "", None
    if key in E5_STYLE:
        return ("passage: " if ptype == "passage" else "query: "), None
    return "", None


def prompt_table(keys: list[str] | None = None) -> pd.DataFrame:
    m = model_table()
    m = m[m.include_primary != "no"] if keys is None else m[m.key.isin(keys)]
    rows = []
    for r in m.itertuples():
        declared = json.loads(r.prompts) if r.prompts else {}
        for p in PTYPES:
            prompt, task = prompt_for(r.key, declared, p)
            rows.append({"key": r.key, "ptype": p, "prompt": prompt, "jina_task": task or ""})
    return pd.DataFrame(rows)


def load(row, device: str = "cuda"):
    """Load a model as a SentenceTransformer at the pinned revision."""
    import torch
    from sentence_transformers import SentenceTransformer, models

    key = row["key"]
    dtype = torch.bfloat16 if key in BF16 else torch.float32
    model_kwargs = {"dtype": dtype}
    config_kwargs = {}
    if key in CODE_REVISION:
        model_kwargs["code_revision"] = CODE_REVISION[key]
        config_kwargs["code_revision"] = CODE_REVISION[key]
    trust = key in TRUST_REMOTE_CODE
    if key in POOLING_OVERRIDE:
        mode, norm = POOLING_OVERRIDE[key]
        tr = models.Transformer(row["repo_id"], model_args={**model_kwargs, "revision": row["revision"]},
                                tokenizer_args={"revision": row["revision"]}, config_args={"revision": row["revision"]})
        mods = [tr, models.Pooling(tr.get_word_embedding_dimension(), pooling_mode=mode)]
        if norm:
            mods.append(models.Normalize())
        model = SentenceTransformer(modules=mods, device=device)
    else:
        if key in CODE_REVISION:
            # sentence-transformers (5.7, 6.3) takes model_kwargs["code_revision"] for the repository's own modules
            # (e.g. jina's custom_st.py), so pass the model revision there; the code from the other repository
            # is pinned through config_kwargs and checked after loading.
            model_kwargs["code_revision"] = row["revision"]
        model = SentenceTransformer(row["repo_id"], revision=row["revision"], trust_remote_code=trust, device=device,
                                    model_kwargs=model_kwargs, config_kwargs=config_kwargs or None)
    if key in CODE_REVISION:
        mod = type(model[0].auto_model).__module__
        if CODE_REVISION[key] not in mod:
            raise RuntimeError(f"{key}: remote code loaded from {mod}, expected revision {CODE_REVISION[key]}")
    if key == "nomic-v2":
        _add_v4_extended_attention_mask(model[0].auto_model)
    # Never truncate beyond the position embeddings (RoBERTa-type models reserve two positions for padding;
    # sentence-camembert-large declares 514 tokens, which overruns them).
    cfg = model[0].auto_model.config
    cfg = getattr(cfg, "text_config", cfg)
    mpe = getattr(cfg, "max_position_embeddings", None)
    if mpe:
        limit = mpe - 2 if getattr(cfg, "model_type", "") in ("roberta", "xlm-roberta", "camembert") else mpe
        if model.max_seq_length is None or model.max_seq_length > limit:
            model.max_seq_length = limit
    model.eval()
    return model


def _add_v4_extended_attention_mask(auto_model):
    """nomic-bert-2048's code calls PreTrainedModel.get_extended_attention_mask, removed in transformers 5.
    Re-add the transformers 4.x behaviour for encoders: 1 = attend, 0 = masked -> additive mask."""
    import torch

    def get_extended_attention_mask(self, attention_mask, input_shape=None, device=None, dtype=None):
        dtype = dtype or self.dtype
        ext = attention_mask[:, None, :, :] if attention_mask.dim() == 3 else attention_mask[:, None, None, :]
        ext = ext.to(dtype=dtype)
        return (1.0 - ext) * torch.finfo(dtype).min

    for cls in type(auto_model).__mro__:
        if cls.__name__ == "NomicBertModel" and not hasattr(cls, "get_extended_attention_mask"):
            cls.get_extended_attention_mask = get_extended_attention_mask
