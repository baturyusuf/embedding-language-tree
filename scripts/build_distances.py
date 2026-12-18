"""Language metadata and pairwise distances for H2 and H5 (protocol, Section 9).

Writes configs/distances/languages_meta.csv and configs/distances/pairs.csv.

- Genealogy: Glottolog (API, version recorded): classification path of each glottocode. Path length between two
  languoids = edges from each to their lowest common ancestor. Languages of different families have no path;
  they get `same_family = 0` and, for H5, the distance rule in src/embtree/analysis.py.
- Geography: great-circle distance between Glottolog coordinates divided by half the earth's circumference
  (URIEL's definition of geographic distance).
- Syntax, phonology: cosine distance between URIEL `syntax_knn` / `phonology_knn` vectors (lang2vec).
- Lexicon: ASJP LDND on the 40-item list (CLDF dataset lexibank/asjp, commit recorded), averaged over all pairs of
  ASJP doculects with the language's glottocode (or, failing that, its ISO 639-3 code).
- Resource size: number of Wikipedia articles (Wikimedia API); difference of log10(1 + articles).
Usage: python scripts/build_distances.py
"""
import io
import json
import math
import sys
import time
import urllib.request
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs" / "distances"
UA = {"User-Agent": "embedding-language-tree research script (https://github.com/baturyusuf/embedding-language-tree)"}
EXTRA = {"sah_Cyrl": {"glottocode": "yaku1245", "iso": "sah"}}  # home language of labse-sakha (H5 only)
URIEL_FALLBACK = {"uzs": "uzn", "npi": "nep", "ory": "ori", "fil": "tgl"}
WIKI = {"tur": "tr", "azj": "az", "azb": "azb", "tuk": "tk", "crh": "crh", "kaz": "kk", "kir": "ky", "tat": "tt",
        "bak": "ba", "kaa": "kaa", "uzn": "uz", "uzs": None, "uig": "ug", "tyv": "tyv", "kjh": None, "chv": "cv",
        "rus": "ru", "ukr": "uk", "bel": "be", "bul": "bg", "mkd": "mk", "srp": "sr", "hrv": "hr", "bos": "bs",
        "slv": "sl", "pol": "pl", "ces": "cs", "slk": "sk", "fra": "fr", "ita": "it", "spa": "es", "por": "pt",
        "ron": "ro", "cat": "ca", "glg": "gl", "deu": "de", "nld": "nl", "afr": "af", "swe": "sv", "dan": "da",
        "nob": "no", "isl": "is", "hin": "hi", "urd": "ur", "mar": "mr", "npi": "ne", "ben": "bn", "asm": "as",
        "guj": "gu", "pan": "pa", "ory": "or", "tam": "ta", "mal": "ml", "kan": "kn", "tel": "te", "fin": "fi",
        "ekk": "et", "hun": "hu", "ind": "id", "zsm": "ms", "jav": "jv", "sun": "su", "fil": "tl", "khk": "mn",
        "pes": "fa", "tgk": "tg", "eng": "en"}
ASJP_40 = ["I", "YOU", "WE", "ONE", "TWO", "PERSON", "FISH", "DOG", "LOUSE", "TREE", "LEAF", "SKIN", "BLOOD", "BONE",
           "HORN", "EAR", "EYE", "NOSE", "TOOTH", "TONGUE", "KNEE", "HAND", "BREASTS", "LIVER", "DRINK", "SEE", "HEAR",
           "DIE", "COME", "SUN", "STAR", "WATER", "STONE", "FIRE", "PATH", "MOUNTAIN", "NIGHT", "FULL", "NEW", "NAME"]
MIN_SHARED = 20  # LDND needs at least this many shared meanings
# ASJP has no list under these glottocodes; use the closest standard-language lists.
ASJP_FALLBACK = {"srp_Cyrl": ["SERBOCROATIAN"], "nob_Latn": ["NORWEGIAN_BOKMAAL", "NORWEGIAN_BOKMAAL_2"],
                 "fil_Latn": ["TAGALOG"]}


def get(url, raw=False):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                data = r.read()
            return data if raw else json.loads(data)
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def glottocodes(langs):
    sys.path.insert(0, str(ROOT / "src"))
    from embtree.data import _dl, load_configs
    _, ds = load_configs()
    out = {}
    for code in langs.flores:
        for split in ("dev", "devtest"):
            try:
                df = pd.read_json(_dl(ds, "flores_plus", f"{split}/{code}.jsonl"), lines=True, nrows=1)
                out[code] = df.glottocode.iloc[0]
                break
            except Exception:
                continue
    return out


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ldn(a, b):
    return levenshtein(a, b) / max(len(a), len(b), 1)


def clean(form):
    return "".join(ch for ch in str(form) if ch not in '*"~$% ')


def ldnd(wa: dict, wb: dict):
    shared = [m for m in ASJP_40 if m in wa and m in wb]
    if len(shared) < MIN_SHARED:
        return None
    same = np.mean([min(ldn(x, y) for x in wa[m] for y in wb[m]) for m in shared])
    diff = np.mean([ldn(wa[m][0], wb[n][0]) for m in shared for n in shared if m != n])
    return same / diff


def main():
    langs = pd.read_csv(ROOT / "configs" / "languages.csv")
    langs = langs[langs.flores != "eng_Latn"]
    meta = pd.DataFrame({"code": langs.flores, "iso": langs.flores.str[:3], "family": langs.family,
                         "branch": langs.branch, "script": langs.script})
    gc = glottocodes(langs)
    meta["glottocode"] = meta.code.map(gc)
    for code, d in EXTRA.items():
        meta = pd.concat([meta, pd.DataFrame([{"code": code, "iso": d["iso"], "family": "Turkic", "branch": "Siberian",
                                               "script": "Cyrillic", "glottocode": d["glottocode"]}])])
    meta = meta.reset_index(drop=True)
    assert meta.glottocode.notna().all(), meta[meta.glottocode.isna()]

    # Glottolog
    version = get("https://glottolog.org/", raw=True).decode("utf-8", "ignore")
    version = next((w for w in version.split("Glottolog ")[1:] if w[:1].isdigit()), "?").split()[0].strip(".<")
    lineage, lat, lon = {}, {}, {}
    for g in meta.glottocode:
        d = get(f"https://glottolog.org/resource/languoid/id/{g}.json")
        lineage[g] = [c["id"] for c in d["classification"]] + [g]
        lat[g], lon[g] = d.get("latitude"), d.get("longitude")
    meta["glottolog_family"] = meta.glottocode.map(lambda g: lineage[g][0])
    meta["latitude"] = meta.glottocode.map(lat)
    meta["longitude"] = meta.glottocode.map(lon)

    # URIEL
    import lang2vec.lang2vec as l2v
    iso_u = {c: URIEL_FALLBACK.get(c, c) for c in meta.iso}
    feats = {}
    for fs in ("syntax_knn", "phonology_knn"):
        v = l2v.get_features(sorted(set(iso_u.values())), fs)
        feats[fs] = {c: np.asarray(v[iso_u[c]], dtype=float) for c in meta.iso}
    meta["uriel_code"] = meta.iso.map(iso_u)

    # ASJP (CLDF)
    sha = get("https://api.github.com/repos/lexibank/asjp/commits/master")["sha"]
    base = f"https://raw.githubusercontent.com/lexibank/asjp/{sha}/cldf/"
    al = pd.read_csv(io.BytesIO(get(base + "languages.csv", raw=True)), dtype=str)
    params = pd.read_csv(io.BytesIO(get(base + "parameters.csv", raw=True)), dtype=str)
    forms = pd.read_csv(io.BytesIO(get(base + "forms.csv", raw=True)), dtype=str,
                        usecols=["Language_ID", "Parameter_ID", "Form"])
    core = params[params.Name.str.startswith("*")]  # ASJP marks its 40-item list with an asterisk
    assert len(core) == 40, len(core)
    pname = dict(zip(core.ID, core.Name.str.lstrip("*").str.upper()))
    assert set(pname.values()) == set(ASJP_40), set(pname.values()) ^ set(ASJP_40)
    forms["meaning"] = forms.Parameter_ID.map(pname)
    forms = forms[forms.meaning.notna()]
    forms["form"] = forms.Form.map(clean)
    forms = forms[forms.form.str.len() > 0]
    words = {lid: {m: g.form.tolist() for m, g in grp.groupby("meaning")} for lid, grp in forms.groupby("Language_ID")}
    doculects = {}
    for r in meta.itertuples():
        ids = (al.ID[al.Glottocode == r.glottocode].tolist() or al.ID[al.ISO639P3code == r.iso].tolist()
               or ASJP_FALLBACK.get(r.code, []))
        doculects[r.code] = [i for i in ids if i in words]
    meta["asjp_doculects"] = meta.code.map(lambda c: ";".join(doculects[c]))

    # Wikipedia
    arts = {}
    for iso in meta.iso.unique():
        w = WIKI.get(iso)
        if w is None:
            arts[iso] = 0
            continue
        d = get(f"https://{w}.wikipedia.org/w/api.php?action=query&meta=siteinfo&siprop=statistics&format=json")
        arts[iso] = int(d["query"]["statistics"]["articles"])
    meta["wikipedia"] = meta.iso.map(WIKI)
    meta["wikipedia_articles"] = meta.iso.map(arts)

    # Pairs
    rows = []
    for a, b in combinations(meta.itertuples(), 2):
        la, lb = lineage[a.glottocode], lineage[b.glottocode]
        k = 0
        while k < min(len(la), len(lb)) and la[k] == lb[k]:
            k += 1
        path = (len(la) - k) + (len(lb) - k) if k > 0 else None
        if None in (a.latitude, b.latitude):
            geo = None
        else:
            p1, p2 = math.radians(a.latitude), math.radians(b.latitude)
            dl = math.radians(b.longitude - a.longitude)
            c = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)
            geo = math.acos(max(-1.0, min(1.0, c))) / math.pi
        cos = lambda u, v: 1 - float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
        lex = [ldnd(words[x], words[y]) for x in doculects[a.code] for y in doculects[b.code]]
        lex = [v for v in lex if v is not None]
        rows.append({"a": a.code, "b": b.code, "same_family": int(a.family == b.family),
                     "same_branch": int(a.family == b.family and a.branch == b.branch),
                     "same_script": int(a.script == b.script), "genealogical_path": path,
                     "geographic": geo,
                     "syntactic": cos(feats["syntax_knn"][a.iso], feats["syntax_knn"][b.iso]),
                     "phonological": cos(feats["phonology_knn"][a.iso], feats["phonology_knn"][b.iso]),
                     "lexical_ldnd": float(np.mean(lex)) if lex else None,
                     "resource_diff": abs(math.log10(1 + arts[a.iso]) - math.log10(1 + arts[b.iso]))})
    OUT.mkdir(parents=True, exist_ok=True)
    meta.to_csv(OUT / "languages_meta.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "pairs.csv", index=False)
    (OUT / "SOURCES.md").write_text(
        f"Built {time.strftime('%Y-%m-%d')} by scripts/build_distances.py.\n\n"
        f"- Glottolog {version} (glottolog.org API): classification and coordinates.\n"
        f"- URIEL via lang2vec: syntax_knn, phonology_knn (fallback codes: {URIEL_FALLBACK}).\n"
        f"- ASJP: lexibank/asjp CLDF at commit {sha}; LDND on the 40-item list, at least {MIN_SHARED} shared meanings.\n"
        f"- Wikipedia article counts (Wikimedia API statistics); languages without a Wikipedia count as 0.\n",
        encoding="utf-8")
    print(f"Glottolog {version}; ASJP {sha[:7]}; {len(meta)} languages, {len(rows)} pairs")
    print("languages without ASJP doculects:", [c for c, d in doculects.items() if not d])
    print("pairs without LDND:", sum(r["lexical_ldnd"] is None for r in rows))


if __name__ == "__main__":
    main()
