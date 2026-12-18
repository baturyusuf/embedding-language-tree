"""Task scoring on a small synthetic inventory with planted structure (no real data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from embtree import scores as sc  # noqa: E402

D = 32


def synthetic(tmp: Path, noise: float):
    rng = np.random.default_rng(0)
    rows, vecs = [], []

    def add(dataset, lang, variant, split, item, side, ptype, v):
        rows.append((dataset, lang, variant, split, item, side, ptype, f"{dataset}-{lang}-{item}-{side}"))
        vecs.append(v + noise * rng.normal(size=D))

    flores_base = {i: rng.normal(size=D) for i in range(60)}
    for lang in ["eng_Latn", "aaa_Latn", "bbb_Cyrl"]:
        for i, v in flores_base.items():
            add("flores", lang, "orig", "dev", str(i), "src", "bitext", v)
    for i in range(5):  # a language with no sentences shared with aaa/bbb (like kaa_Latn vs uzs_Arab)
        add("flores", "ccc_Latn", "orig", "devtest", str(i), "src", "bitext", rng.normal(size=D))
        add("flores", "eng_Latn", "orig", "devtest", str(i), "src", "bitext", rng.normal(size=D))
    centroids = {c: 3 * rng.normal(size=D) for c in ["x", "y", "z"]}
    for lang in ["aaa_Latn", "bbb_Cyrl"]:
        for i in range(90):
            c = "xyz"[i % 3]
            add("sib200", lang, "orig", "train", str(i), c, "classification", centroids[c] + rng.normal(size=D))
    passages = {f"p{k}": rng.normal(size=D) for k in range(20)}
    for lang in ["aaa_Latn"]:
        for k, v in passages.items():
            add("belebele", lang, "orig", "test", k, "passage", "passage", v)
            add("belebele", lang, "orig", "test", f"{k}#1", "question", "query", v + 0.1 * rng.normal(size=D))
    tat = {i: rng.normal(size=D) for i in range(30)}
    for i, v in tat.items():
        add("tatoeba", "aaa_Latn", "orig", "test", f"aaa:{i}", "src", "bitext", v)
        add("tatoeba", "eng_Latn", "orig", "test", f"aaa:{i}", "eng", "bitext", v)
    inv = pd.DataFrame(rows, columns=["dataset", "lang", "variant", "split", "item", "side", "ptype", "text"])
    inv.insert(0, "uid", range(len(inv)))
    x = np.array(vecs, dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    tmp.mkdir(parents=True, exist_ok=True)
    np.save(tmp / "emb.npy", x.astype(np.float16))
    np.save(tmp / "rows.npy", np.arange(len(inv), dtype=np.int32))
    return inv


def test_planted_structure_is_recovered(tmp_path):
    inv = synthetic(tmp_path / "m", noise=0.05)
    summary, items = sc.score_model(inv, tmp_path / "m", ["aaa_Latn", "bbb_Cyrl", "ccc_Latn"], n_jobs=1)
    get = lambda t, l: summary[(summary.task == t) & (summary.lang == l)].iloc[0]
    assert get("flores", "aaa_Latn").score > 0.95
    assert get("sib200", "aaa_Latn").score > 0.9
    assert get("belebele_p1", "aaa_Latn").score > 0.9
    assert get("tatoeba", "aaa_Latn").score > 0.95
    assert get("flores_turkic", "aaa_Latn|bbb_Cyrl").score > 0.95
    r = get("flores", "aaa_Latn")
    assert r.ci_lo <= r.score <= r.ci_hi and r.n == 60


def test_pure_noise_is_at_chance(tmp_path):
    inv = synthetic(tmp_path / "m", noise=50.0)
    summary, _ = sc.score_model(inv, tmp_path / "m", ["aaa_Latn", "bbb_Cyrl", "ccc_Latn"], n_jobs=1)
    get = lambda t, l: summary[(summary.task == t) & (summary.lang == l)].iloc[0].score
    assert get("flores", "aaa_Latn") < 0.2           # chance 1/60
    assert get("belebele_p1", "aaa_Latn") < 0.3      # chance 1/20
