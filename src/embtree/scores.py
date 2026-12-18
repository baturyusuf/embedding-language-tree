"""Task scores from stored embeddings (protocol, Section 6).

Every function returns (summary rows, per-item rows). Summary rows carry the score, a 95% bootstrap interval
over items (1,000 replicates) and the number of items. Embeddings are re-normalised after the float16 round trip.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

BOOT = 1000
CV_SEEDS = (0, 1, 2)
BOOT_SEED = 20261217


class Embeddings:
    def __init__(self, path: Path):
        self.emb = np.load(path / "emb.npy", mmap_mode="r")
        self.rows = np.load(path / "rows.npy")

    def get(self, uids) -> np.ndarray:
        r = self.rows[np.asarray(uids)]
        if (r < 0).any():
            raise KeyError("inventory items without an embedding")
        x = np.asarray(self.emb[r], dtype=np.float32)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def boot_ci(values: np.ndarray, rng: np.random.Generator):
    v = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(v), size=(BOOT, len(v)))
    means = v[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _row(task, lang, variant, score, item_values, rng, **extra):
    lo, hi = boot_ci(item_values, rng)
    return {"task": task, "lang": lang, "variant": variant, "score": float(score), "ci_lo": lo, "ci_hi": hi,
            "n": int(len(item_values)), **extra}


# --- SIB-200 topic classification -------------------------------------------------------------------------------

def _sib_one(x, y):
    fold_acc, correct = [], np.zeros((len(CV_SEEDS), len(y)))
    for k, seed in enumerate(CV_SEEDS):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf = LogisticRegression(C=1.0, max_iter=1000).fit(x[tr], y[tr])
            hit = clf.predict(x[te]) == y[te]
            correct[k, te] = hit
            fold_acc.append(hit.mean())
    return float(np.mean(fold_acc)), correct.mean(axis=0)


def sib200(inv: pd.DataFrame, E: Embeddings, n_jobs: int = 8):
    sub = inv[inv.dataset == "sib200"]
    groups = [(k, g.sort_values("uid")) for k, g in sub.groupby(["lang", "variant"])]
    res = Parallel(n_jobs=n_jobs)(delayed(_sib_one)(E.get(g.uid), g.side.to_numpy()) for _, g in groups)
    rows, items = [], []
    for ((lang, variant), g), (score, item_acc) in zip(groups, res):
        rng = np.random.default_rng(BOOT_SEED)
        rows.append(_row("sib200", lang, variant, score, item_acc, rng))
        items.append(pd.DataFrame({"task": "sib200", "lang": lang, "variant": variant, "item": g["item"].to_numpy(),
                                   "value": item_acc}))
    return rows, items


# --- Bitext mining ------------------------------------------------------------------------------------------------

def _mine(xa: np.ndarray, xb: np.ndarray):
    """Nearest neighbour by cosine in both directions; returns per-item mean of the two hits."""
    s = xa @ xb.T
    a2b = s.argmax(axis=1) == np.arange(len(xa))
    b2a = s.argmax(axis=0) == np.arange(len(xb))
    return (a2b.astype(float) + b2a.astype(float)) / 2


def flores(inv: pd.DataFrame, E: Embeddings):
    sub = inv[inv.dataset == "flores"]
    eng = sub[(sub.lang == "eng_Latn") & (sub.variant == "orig")].set_index(["split", "item"])
    rows, items = [], []
    for (lang, variant), g in sub[sub.lang != "eng_Latn"].groupby(["lang", "variant"]):
        g = g.set_index(["split", "item"])
        keys = g.index.intersection(eng.index)
        hit = _mine(E.get(g.loc[keys, "uid"]), E.get(eng.loc[keys, "uid"]))
        rows.append(_row("flores", lang, variant, hit.mean(), hit, np.random.default_rng(BOOT_SEED)))
        items.append(pd.DataFrame({"task": "flores", "lang": lang, "variant": variant,
                                   "item": [f"{s}:{i}" for s, i in keys], "value": hit}))
    return rows, items


def tatoeba(inv: pd.DataFrame, E: Embeddings):
    sub = inv[inv.dataset == "tatoeba"]
    eng = sub[sub.side == "eng"].set_index("item")
    rows, items = [], []
    for lang, g in sub[sub.side == "src"].groupby("lang"):
        g = g.set_index("item")
        hit = _mine(E.get(g.uid), E.get(eng.loc[g.index, "uid"]))
        rows.append(_row("tatoeba", lang, "orig", hit.mean(), hit, np.random.default_rng(BOOT_SEED)))
        items.append(pd.DataFrame({"task": "tatoeba", "lang": lang, "variant": "orig", "item": g.index, "value": hit}))
    return rows, items


def flores_turkic_pairs(inv: pd.DataFrame, E: Embeddings, turkic: list[str]):
    sub = inv[(inv.dataset == "flores") & (inv.variant == "orig") & inv.lang.isin(turkic)]
    by = {l: g.set_index(["split", "item"]) for l, g in sub.groupby("lang")}
    rows = []
    langs = sorted(by)
    for i, a in enumerate(langs):
        for b in langs[i + 1:]:
            keys = by[a].index.intersection(by[b].index)
            if len(keys) == 0:   # kaa_Latn has only devtest, uzs_Arab only dev: no shared sentences
                continue
            hit = _mine(E.get(by[a].loc[keys, "uid"]), E.get(by[b].loc[keys, "uid"]))
            rows.append(_row("flores_turkic", f"{a}|{b}", "orig", hit.mean(), hit, np.random.default_rng(BOOT_SEED)))
    return rows, []


# --- Belebele retrieval -------------------------------------------------------------------------------------------

def belebele(inv: pd.DataFrame, E: Embeddings):
    sub = inv[inv.dataset == "belebele"]
    rows, items = [], []
    for lang, g in sub.groupby("lang"):
        p = g[g.side == "passage"].reset_index(drop=True)
        q = g[g.side == "question"].reset_index(drop=True)
        s = E.get(q.uid) @ E.get(p.uid).T
        gold = q["item"].str.split("#").str[0].map({lnk: i for i, lnk in enumerate(p["item"])}).to_numpy()
        gold_score = s[np.arange(len(q)), gold]
        rank = (s > gold_score[:, None]).sum(axis=1) + 1          # ties counted in the gold passage's favour
        p1 = (rank == 1).astype(float)
        rr10 = np.where(rank <= 10, 1.0 / rank, 0.0)
        rows.append(_row("belebele_mrr10", lang, "orig", rr10.mean(), rr10, np.random.default_rng(BOOT_SEED)))
        rows.append(_row("belebele_p1", lang, "orig", p1.mean(), p1, np.random.default_rng(BOOT_SEED)))
        items.append(pd.DataFrame({"task": "belebele_mrr10", "lang": lang, "variant": "orig", "item": q["item"],
                                   "value": rr10}))
        items.append(pd.DataFrame({"task": "belebele_p1", "lang": lang, "variant": "orig", "item": q["item"],
                                   "value": p1}))
    return rows, items


def score_model(inv: pd.DataFrame, emb_dir: Path, turkic: list[str], n_jobs: int = 8):
    E = Embeddings(emb_dir)
    rows, items = [], []
    for fn in (lambda: sib200(inv, E, n_jobs), lambda: flores(inv, E), lambda: tatoeba(inv, E),
               lambda: belebele(inv, E), lambda: flores_turkic_pairs(inv, E, turkic)):
        r, it = fn()
        rows += r
        items += it
    return pd.DataFrame(rows), (pd.concat(items, ignore_index=True) if items else pd.DataFrame())
