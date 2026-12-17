"""Build the text inventory: every text any model must encode, with its prompt type.

Prompt types: ``classification`` (SIB-200), ``bitext`` (FLORES+, Tatoeba), ``query`` and ``passage`` (Belebele).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import yaml
from huggingface_hub import HfApi, hf_hub_download

from . import translit

CONFIGS = Path(__file__).resolve().parents[2] / "configs"

# Tatoeba file codes -> FLORES codes used in configs/languages.csv.
TATOEBA_TO_FLORES = {"aze": "azj_Latn", "uzb": "uzn_Latn", "est": "ekk_Latn", "tgl": "fil_Latn", "mon": "khk_Cyrl",
                     "srp": "srp_Cyrl"}

# Script conversions (protocol, Section 8). variant name -> (function, source languages)
UROMAN_LANGS = ["kaz_Cyrl", "kir_Cyrl", "tat_Cyrl", "bak_Cyrl", "tyv_Cyrl", "kjh_Cyrl", "chv_Cyrl",
                "uig_Arab", "azb_Arab", "uzs_Arab"]
TRORTH_LANGS = ["kaz_Cyrl", "kir_Cyrl", "tat_Cyrl", "bak_Cyrl", "tyv_Cyrl", "kjh_Cyrl", "chv_Cyrl"]


def load_configs():
    langs = pd.read_csv(CONFIGS / "languages.csv")
    ds = yaml.safe_load(open(CONFIGS / "datasets.yaml", encoding="utf-8"))
    return langs, ds


def _dl(ds, name, path):
    d = ds[name]
    return hf_hub_download(d["repo"], path, repo_type="dataset", revision=d["revision"])


def _flores(langs, ds):
    d = ds["flores_plus"]
    files = set(HfApi().list_repo_files(d["repo"], repo_type="dataset", revision=d["revision"]))
    rows = []
    for code in langs.flores:
        for split in ("dev", "devtest"):  # kaa_Latn has only devtest, uzs_Arab only dev
            if f"{split}/{code}.jsonl" not in files:
                continue
            df = pd.read_json(_dl(ds, "flores_plus", f"{split}/{code}.jsonl"), lines=True)
            rows.append(pd.DataFrame({"dataset": "flores", "lang": code, "split": split,
                                      "item": df["id"].astype(str), "side": "src", "text": df["text"]}))
    return pd.concat(rows)


def _sib(langs, ds):
    rows = []
    for _, l in langs[langs.in_sib200].iterrows():
        for split in ("train", "dev", "test"):
            df = pd.read_csv(_dl(ds, "sib200", f"data/{l.other_code}/{split}.tsv"), sep="\t")
            rows.append(pd.DataFrame({"dataset": "sib200", "lang": l.flores, "split": split,
                                      "item": df["index_id"].astype(str), "side": df["category"], "text": df["text"]}))
    return pd.concat(rows)


def _belebele(langs, ds):
    rows = []
    for _, l in langs[langs.in_belebele].iterrows():
        df = pd.read_json(_dl(ds, "belebele", f"data/{l.other_code}.jsonl"), lines=True)
        p = df.drop_duplicates("link")
        rows.append(pd.DataFrame({"dataset": "belebele", "lang": l.flores, "split": "test", "item": p["link"],
                                  "side": "passage", "text": p["flores_passage"]}))
        rows.append(pd.DataFrame({"dataset": "belebele", "lang": l.flores, "split": "test",
                                  "item": df["link"] + "#" + df["question_number"].astype(str),
                                  "side": "question", "text": df["question"]}))
    return pd.concat(rows)


def _tatoeba(langs, ds):
    d = ds["tatoeba"]
    files = HfApi().list_repo_files(d["repo"], repo_type="dataset", revision=d["revision"])
    ours = set(langs.flores)
    by3 = {c[:3]: c for c in langs.flores}
    rows = []
    for f in sorted(files):
        if not f.endswith("-eng.jsonl.gz"):
            continue
        t3 = f.split("/")[-1].split("-")[0]
        code = TATOEBA_TO_FLORES.get(t3, by3.get(t3))
        if code not in ours or code == "eng_Latn":
            continue
        df = pd.read_json(_dl(ds, "tatoeba", f), lines=True, compression="gzip")
        item = [f"{t3}:{i}" for i in range(len(df))]
        rows.append(pd.DataFrame({"dataset": "tatoeba", "lang": code, "split": "test", "item": item, "side": "src",
                                  "text": df["sentence1"].str.strip()}))
        rows.append(pd.DataFrame({"dataset": "tatoeba", "lang": "eng_Latn", "split": "test", "item": item,
                                  "side": "eng", "text": df["sentence2"].str.strip()}))
    return pd.concat(rows)


def _variants(base: pd.DataFrame) -> pd.DataFrame:
    """Script-converted copies of FLORES+ and SIB-200 texts."""
    src = base[base.dataset.isin(["flores", "sib200"])]
    out = []
    for code in UROMAN_LANGS:
        s = src[src.lang == code]
        if len(s):
            out.append(s.assign(variant="uroman", text=translit.uroman_romanize(s.text.tolist(), code[:3])))
    for code in TRORTH_LANGS:
        s = src[src.lang == code]
        if len(s):
            out.append(s.assign(variant="trorth", text=s.text.map(translit.turkish_orthography)))
    s = src[src.lang == "srp_Cyrl"]
    out.append(s.assign(variant="srp_lat", text=s.text.map(translit.serbian_cyr_to_lat)))
    s = src[src.lang == "uzn_Latn"]
    out.append(s.assign(variant="uzn_cyr", text=s.text.map(translit.uzbek_lat_to_cyr)))
    return pd.concat(out)


PTYPE = {("flores", "src"): "bitext", ("tatoeba", "src"): "bitext", ("tatoeba", "eng"): "bitext",
         ("belebele", "passage"): "passage", ("belebele", "question"): "query"}


def build_inventory() -> pd.DataFrame:
    langs, ds = load_configs()
    base = pd.concat([_flores(langs, ds), _sib(langs, ds), _belebele(langs, ds), _tatoeba(langs, ds)])
    base["variant"] = "orig"
    inv = pd.concat([base, _variants(base)], ignore_index=True)
    inv["ptype"] = [("classification" if d == "sib200" else PTYPE[(d, s)]) for d, s in zip(inv.dataset, inv.side)]
    inv["text"] = inv["text"].astype(str)
    inv = inv[["dataset", "lang", "variant", "split", "item", "side", "ptype", "text"]].reset_index(drop=True)
    inv.insert(0, "uid", range(len(inv)))
    return inv


def inventory_hash(inv: pd.DataFrame) -> str:
    h = hashlib.sha256()
    for row in inv[["uid", "dataset", "lang", "variant", "item", "side", "ptype", "text"]].itertuples(index=False):
        h.update("\x1f".join(map(str, row)).encode("utf-8"))
        h.update(b"\x1e")
    return h.hexdigest()
