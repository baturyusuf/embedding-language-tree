"""Hypothesis tests H1–H6 (protocol, Section 2). Operational choices are listed in docs/deviations.md (2026-12-18).

Input: the combined score table from scripts/score_tasks.py. All tests use the primary model set.
"""
from __future__ import annotations

from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
SEED = 20261217
N_PERM = 10_000
N_BOOT = 10_000
ALPHA = 0.05
EQ_BOUND = 0.10
PRIMARY_TASKS = ["sib200", "flores"]
SECONDARY_TASKS = ["belebele_mrr10", "tatoeba"]
H3_GROUPS = {"Slavic": ("branch", "Slavic"), "Romance": ("branch", "Romance"), "Germanic": ("branch", "Germanic"),
             "Indo-Aryan": ("branch", "Indo-Aryan"), "Dravidian": ("family", "Dravidian"),
             "Austronesian": ("family", "Austronesian")}
H2_PREDICTORS = ["same_family", "same_script", "syntactic", "lexical_ldnd", "geographic", "resource_diff"]
# H5: base -> specialist pairs (protocol 4.3) and the home language used for distances (code, script).
H5_HOME = {"tr-e5-large": ("tur_Latn", "Latin"), "tr-bge-m3": ("tur_Latn", "Latin"), "kk-e5": ("kaz_Cyrl", "Cyrillic"),
           "uz-e5": ("uzn_Latn", "Latin"), "uz-minilm": ("uzn_Latn", "Latin"), "uz-bge-cyrl": ("uzn_Latn", "Cyrillic"),
           "uz-gemma": ("uzn_Latn", "Latin"), "cv-labse": ("chv_Cyrl", "Cyrillic"), "sah-labse": ("sah_Cyrl", "Cyrillic"),
           "it-bge-m3": ("ita_Latn", "Latin"), "pl-mmlw-e5": ("pol_Latn", "Latin"), "id-bge-m3": ("ind_Latn", "Latin")}
H5_TURKIC = ["tr-e5-large", "tr-bge-m3", "kk-e5", "uz-e5", "uz-minilm", "uz-bge-cyrl", "uz-gemma", "cv-labse", "sah-labse"]
H5_REPLICATION = ["it-bge-m3", "pl-mmlw-e5", "id-bge-m3"]
LATIN_TURKIC = ["tur_Latn", "azj_Latn", "tuk_Latn", "crh_Latn", "kaa_Latn", "uzn_Latn"]


# --- basic pieces -------------------------------------------------------------------------------------------------

def languages() -> pd.DataFrame:
    return pd.read_csv(CONFIGS / "languages.csv").set_index("flores")


def primary_models() -> list[str]:
    return pd.read_csv(CONFIGS / "run_plan.csv").key.tolist()


def score_matrix(scores: pd.DataFrame, task: str, models: list[str], variant: str = "orig") -> pd.DataFrame:
    s = scores[(scores.task == task) & (scores.variant == variant) & (scores.lang != "eng_Latn")]
    S = s.pivot(index="model", columns="lang", values="score").reindex(models)
    if S.isna().any().any():
        missing = S.columns[S.isna().any()].tolist()
        raise ValueError(f"{task}: missing scores for {missing[:5]} ...")
    return S


def residuals(S: pd.DataFrame) -> pd.DataFrame:
    v = S.to_numpy(float)
    r = v - v.mean(1, keepdims=True) - v.mean(0, keepdims=True) + v.mean()
    return pd.DataFrame(r, index=S.index, columns=S.columns)


def similarity(R: pd.DataFrame) -> pd.DataFrame:
    c = np.corrcoef(R.to_numpy(float).T)
    return pd.DataFrame(c, index=R.columns, columns=R.columns)


def upper(n):
    return np.triu_indices(n, 1)


def group_stat(C: np.ndarray, member: np.ndarray) -> float:
    """Mean similarity within the group minus mean similarity between group members and non-members."""
    inside = C[np.ix_(member, member)][upper(member.sum())]
    between = C[np.ix_(member, ~member)].ravel()
    return float(inside.mean() - between.mean())


def perm_group_test(C: np.ndarray, member: np.ndarray, rng) -> dict:
    obs = group_stat(C, member)
    null = np.array([group_stat(C, rng.permutation(member)) for _ in range(N_PERM)])
    return {"stat": obs, "p": float((1 + (null >= obs).sum()) / (1 + N_PERM)), "n_members": int(member.sum()),
            "n_languages": int(len(member))}


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


# --- H1–H4 --------------------------------------------------------------------------------------------------------

def h1(C: pd.DataFrame, L: pd.DataFrame, rng) -> dict:
    member = (L.loc[C.index, "family"] == "Turkic").to_numpy()
    return perm_group_test(C.to_numpy(), member, rng)


def h3(C: pd.DataFrame, L: pd.DataFrame, rng) -> dict:
    out = {}
    for name, (col, val) in H3_GROUPS.items():
        member = L.loc[C.index, col].astype(str).str.startswith(val).to_numpy()
        out[name] = perm_group_test(C.to_numpy(), member, rng) if member.sum() >= 2 else None
    names = [k for k, v in out.items() if v is not None]
    adj = holm([out[k]["p"] for k in names])
    for k, pa in zip(names, adj):
        out[k]["p_holm"] = pa
    srt = sorted(adj)
    # H3 holds at level a iff at least two families are significant after Holm, i.e. the 2nd smallest <= a.
    return {"families": out, "p": srt[1] if len(srt) >= 2 else 1.0,
            "n_significant": int(sum(x <= ALPHA for x in adj))}


def pair_table(langs: list[str]) -> pd.DataFrame:
    p = pd.read_csv(CONFIGS / "distances" / "pairs.csv")
    q = pd.concat([p, p.rename(columns={"a": "b", "b": "a"})]).set_index(["a", "b"])
    return q.loc[[(a, b) for a, b in combinations(langs, 2)]]


def h2(C: pd.DataFrame, rng) -> dict:
    langs = list(C.index)
    X = pair_table(langs)[H2_PREDICTORS].to_numpy(float)
    keep = ~np.isnan(X).any(axis=1)
    Xz = (X - X[keep].mean(0)) / X[keep].std(0)
    A = np.column_stack([np.ones(len(X)), Xz])
    iu = upper(len(langs))
    Cv = C.to_numpy()

    def fit(Cm):
        y = Cm[iu]
        beta, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        return beta

    beta = fit(Cv)
    null = np.empty(N_PERM)
    for k in range(N_PERM):
        perm = rng.permutation(len(langs))
        null[k] = fit(Cv[np.ix_(perm, perm)])[1]
    y = Cv[iu][keep]
    r2 = 1 - ((y - A[keep] @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"coef_std": dict(zip(["intercept"] + H2_PREDICTORS, map(float, beta))), "r2": float(r2),
            "stat": float(beta[1]), "p": float((1 + (null >= beta[1]).sum()) / (1 + N_PERM)),
            "n_pairs": int(keep.sum())}


def h4(S: pd.DataFrame, L: pd.DataFrame, rng) -> dict:
    fam = L.loc[S.columns, "family"].to_numpy()
    cross = fam[:, None] != fam[None, :]
    iu = upper(len(fam))
    mask = cross[iu]

    def stat(Sm):
        with np.errstate(invalid="ignore", divide="ignore"):
            c = np.corrcoef(residuals(Sm).to_numpy().T)
        return float(np.nanmean(c[iu][mask]))

    obs = stat(S)
    boots = np.array([stat(S.iloc[rng.integers(0, len(S), len(S))]) for _ in range(N_BOOT)])
    lo, hi = np.percentile(boots, [5, 95])
    p_tost = max(float((boots >= EQ_BOUND).mean()), float((boots <= -EQ_BOUND).mean()))
    return {"stat": obs, "ci90": [float(lo), float(hi)], "equivalent": bool(-EQ_BOUND < lo and hi < EQ_BOUND),
            "p": p_tost, "n_pairs": int(mask.sum())}


# --- H5 -----------------------------------------------------------------------------------------------------------

def genealogical_distance(home: str, langs: list[str]) -> np.ndarray:
    p = pd.read_csv(CONFIGS / "distances" / "pairs.csv")
    cross = int(p.genealogical_path.max()) + 1          # languages of different families: beyond any path
    q = pd.concat([p, p.rename(columns={"a": "b", "b": "a"})]).set_index(["a", "b"]).genealogical_path
    return np.array([0 if l == home else (q.loc[(home, l)] if not pd.isna(q.loc[(home, l)]) else cross)
                     for l in langs], dtype=float)


def h5_data(scores: pd.DataFrame, task: str, pairs: list[str]) -> pd.DataFrame:
    import json
    m = pd.read_csv(CONFIGS / "models.csv", keep_default_na=False).set_index("key")
    L = languages()
    rows = []
    for spec in pairs:
        if spec not in set(scores.model):
            continue
        base = m.loc[spec, "base_key"]
        home, home_script = H5_HOME[spec]
        s = scores[(scores.task == task) & (scores.lang != "eng_Latn")]
        cols = [("orig", l) for l in sorted(s[s.variant == "orig"].lang.unique())]
        if spec == "uz-bge-cyrl":
            cols.append(("uzn_cyr", "uzn_Latn"))          # home: Uzbek converted to Cyrillic
        for variant, lang in cols:
            a = s[(s.model == spec) & (s.lang == lang) & (s.variant == variant)].score
            b = s[(s.model == base) & (s.lang == lang) & (s.variant == variant)].score
            if len(a) != 1 or len(b) != 1:
                continue
            script = "Cyrillic" if variant == "uzn_cyr" else L.loc[lang, "script"]
            rows.append({"pair": spec, "lang": lang, "variant": variant, "gain": float(a.iloc[0] - b.iloc[0]),
                         "dist": float(genealogical_distance(home, [lang])[0]),
                         "same_script": int(script == home_script)})
    return pd.DataFrame(rows)


def h5(scores: pd.DataFrame, task: str, pairs: list[str]) -> dict:
    import statsmodels.formula.api as smf
    from scipy.stats import norm
    d = h5_data(scores, task, pairs)
    if d.pair.nunique() < 2:
        return {"p": None, "n_pairs": int(d.pair.nunique())}
    import warnings
    method = "mixedlm_reml"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = smf.mixedlm("gain ~ dist + same_script", d, groups=d["pair"]).fit(reml=True)
            ok = np.isfinite(fit.bse["dist"]) and fit.bse["dist"] > 0
        except Exception:
            ok = False
        if not ok:   # pre-specified fallback: OLS with standard errors clustered by pair
            method = "ols_cluster_pair"
            fit = smf.ols("gain ~ dist + same_script", d).fit(cov_type="cluster", cov_kwds={"groups": d["pair"]})
    z = fit.params["dist"] / fit.bse["dist"]
    return {"stat": float(fit.params["dist"]), "se": float(fit.bse["dist"]), "p": float(norm.cdf(z)),
            "method": method, "coef": {k: float(v) for k, v in fit.params.items()}, "n_obs": int(len(d)),
            "n_pairs": int(d.pair.nunique())}


# --- H6 -----------------------------------------------------------------------------------------------------------

def variant_profile(scores, task, models, lang, variant, S) -> np.ndarray:
    v = score_matrix(scores[scores.lang == lang], task, models, variant)[lang].to_numpy(float)
    return v - S.to_numpy(float).mean(axis=1)       # remove the model effects of the original-script matrix


def _corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def h6b(scores, task, models, S, R, variant="uroman") -> dict:
    conv = sorted(set(scores[(scores.task == task) & (scores.variant == variant)].lang))
    targets = [t for t in LATIN_TURKIC if t in R.columns]
    deltas = {}
    for c in conv:
        rv = variant_profile(scores, task, models, c, variant, S)
        deltas[c] = np.mean([_corr(rv, R[t]) for t in targets]) - np.mean([_corr(R[c], R[t]) for t in targets])
    d = np.array(list(deltas.values()))
    signs = np.array(list(product([1, -1], repeat=len(d))))
    null = (signs * d).mean(axis=1)
    return {"stat": float(d.mean()), "p": float((null >= d.mean()).mean()), "deltas": deltas, "targets": targets}


def h6a(scores, task, models, S, rng) -> dict:
    targets = [t for t in ("hrv_Latn", "bos_Latn") if t in S.columns]
    lat = score_matrix(scores[scores.lang == "srp_Cyrl"], task, models, "srp_lat")["srp_Cyrl"]

    def stat(Sm, lat_m):
        R = residuals(Sm)
        rv = lat_m.to_numpy(float) - Sm.to_numpy(float).mean(axis=1)
        return np.mean([_corr(rv, R[t]) for t in targets]) - np.mean([_corr(R["srp_Cyrl"], R[t]) for t in targets])

    obs = stat(S, lat)
    boots = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(S), len(S))
        boots.append(stat(S.iloc[idx], lat.iloc[idx]))
    boots = np.array(boots)
    return {"stat": float(obs), "p": float((boots <= 0).mean()), "ci90": np.percentile(boots, [5, 95]).tolist(),
            "targets": targets}


# --- driver -------------------------------------------------------------------------------------------------------

def run(scores: pd.DataFrame, models: list[str] | None = None) -> dict:
    models = models or primary_models()
    L = languages()
    res = {"tasks": {}, "models": len(models)}
    for task in PRIMARY_TASKS + SECONDARY_TASKS:
        rng = np.random.default_rng(SEED)
        S = score_matrix(scores, task, models)
        R = residuals(S)
        C = similarity(R)
        t = {"role": "co-primary" if task in PRIMARY_TASKS else "secondary", "n_languages": S.shape[1],
             "H1": h1(C, L, rng), "H3": h3(C, L, rng), "H2": h2(C, rng), "H4": h4(S, L, rng)}
        if task in PRIMARY_TASKS:
            t["H5_turkic"] = h5(scores, task, H5_TURKIC)
            t["H5_replication"] = h5(scores, task, H5_REPLICATION)
            t["H6a"] = h6a(scores, task, models, S, rng)
            t["H6b"] = h6b(scores, task, models, S, R)
            t["H6b_trorth_exploratory"] = h6b(scores, task, models, S, R, variant="trorth")
        res["tasks"][task] = t
    verdict = {}
    for h in ["H1", "H2", "H3", "H4", "H5_turkic", "H6a", "H6b"]:
        ps = [res["tasks"][t][h]["p"] for t in PRIMARY_TASKS]
        if any(p is None for p in ps):
            verdict[h] = {"p_holm": None, "supported": None}
            continue
        adj = holm(ps)
        verdict[h] = {"p": dict(zip(PRIMARY_TASKS, ps)), "p_holm": dict(zip(PRIMARY_TASKS, adj)),
                      "supported": bool(min(adj) <= ALPHA)}
    res["verdict"] = verdict
    return res
