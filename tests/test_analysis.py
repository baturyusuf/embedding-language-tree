"""Hypothesis tests on synthetic score tables (real model and language names, made-up numbers)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from embtree import analysis as A  # noqa: E402

A.N_PERM = 999   # keep the tests fast
A.N_BOOT = 999


def fake_scores(family_effect: float, seed: int = 1, gain_slope: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    L = A.languages()
    models = A.primary_models()
    langs = [l for l in L.index if l != "eng_Latn"]
    fams = sorted(L.family.unique())
    quality = rng.normal(0.6, 0.1, len(models))
    difficulty = rng.normal(0, 0.05, len(langs))
    affinity = rng.normal(0, family_effect, (len(models), len(fams)))
    rows = []
    for task in A.PRIMARY_TASKS + A.SECONDARY_TASKS:
        for i, m in enumerate(models):
            for j, l in enumerate(langs):
                f = fams.index(L.loc[l, "family"])
                s = quality[i] + difficulty[j] + affinity[i, f] + rng.normal(0, 0.02)
                rows.append({"model": m, "task": task, "lang": l, "variant": "orig", "score": s})
                if task in A.PRIMARY_TASKS and l in ("kaz_Cyrl", "kir_Cyrl", "tat_Cyrl", "bak_Cyrl", "uig_Arab",
                                                      "azb_Arab", "srp_Cyrl", "uzn_Latn"):
                    for v in ("uroman", "trorth", "srp_lat", "uzn_cyr"):
                        rows.append({"model": m, "task": task, "lang": l, "variant": v,
                                     "score": s + rng.normal(0, 0.02)})
    df = pd.DataFrame(rows)
    if gain_slope:
        m = pd.read_csv(A.CONFIGS / "models.csv", keep_default_na=False).set_index("key")
        for spec in A.H5_TURKIC + A.H5_REPLICATION:
            if spec not in models:
                continue
            base, (home, _) = m.loc[spec, "base_key"], A.H5_HOME[spec]
            for l in langs:
                d = A.genealogical_distance(home, [l])[0]
                sel = (df.model == spec) & (df.lang == l)
                df.loc[sel, "score"] = df.loc[(df.model == base) & (df.lang == l), "score"].to_numpy()[:sel.sum()] \
                    + 0.1 + gain_slope * d + rng.normal(0, 0.01, sel.sum())
    return df


def test_double_centring_removes_main_effects():
    S = pd.DataFrame(np.add.outer(np.arange(4.0), np.arange(3.0)))
    assert np.allclose(A.residuals(S).to_numpy(), 0)


def test_holm():
    assert A.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_planted_family_effect_is_detected():
    res = A.run(fake_scores(family_effect=0.05))
    assert res["tasks"]["sib200"]["H1"]["p"] < 0.01
    assert res["tasks"]["flores"]["H1"]["stat"] > 0.2
    assert res["verdict"]["H1"]["supported"]
    assert res["tasks"]["flores"]["H3"]["n_significant"] >= 2
    assert res["tasks"]["flores"]["H2"]["p"] < 0.05


def test_no_family_effect_is_not_detected():
    res = A.run(fake_scores(family_effect=0.0, seed=3))
    assert not res["verdict"]["H1"]["supported"]
    assert abs(res["tasks"]["flores"]["H4"]["stat"]) < 0.1


def test_h5_detects_a_negative_distance_slope():
    df = fake_scores(family_effect=0.0, seed=4, gain_slope=-0.003)
    out = A.h5(df, "flores", A.H5_TURKIC)
    assert out["stat"] < 0 and out["p"] < 0.05
