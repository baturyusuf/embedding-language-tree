# Protocol: does the best sentence embedding model follow the language tree?

Pre-registration. Written 2026-12-17, before any model in `configs/models.csv` was run on any evaluation item.
The commit that adds this file registers the study. Changes after that commit are listed in
`docs/deviations.md` with date and reason.

## 1. Questions

**Main question.** For a given language, is the sentence embedding model that works best also among the best for
the other languages of the same family, beyond what general model quality explains, and is this structure absent
between families? Which relation between languages explains the structure best: genealogy, script, syntax, lexicon,
geography or contact?

Secondary questions:

1. Which models work best for each of 16 Turkic languages and varieties?
2. When a multilingual embedding model is fine-tuned for one language, does the change in quality spread to the
   other languages in proportion to their genealogical closeness to that language?
3. Does changing only the script of a text (same language, different writing system) change which models work
   well for it?

## 2. Hypotheses

Notation: `S[m, l]` is the score of model `m` on language `l` for a task (Section 6). `R` is `S` after removing model
and language main effects (double centring: `R = S − row mean − column mean + grand mean`), so that `R[m, l]` says how
much better or worse model `m` does on language `l` than its general quality and the language's general difficulty
predict. The **profile similarity** of languages `l` and `l'` is the Pearson correlation of `R[·, l]` and `R[·, l']`
across the models of the primary set.

| | Hypothesis | Test |
|---|---|---|
| **H1** | Turkic languages have more similar profiles to each other than to languages of other families. | Statistic: mean similarity of Turkic–Turkic pairs minus mean similarity of Turkic–other pairs. One-sided permutation test (10,000 permutations of language labels), α = 0.05. |
| **H2** | The family effect remains when script, syntax, lexicon, geography and resource size are controlled. | Multiple regression on distance matrices (MRM): similarity ~ same family + same script + syntactic distance + lexical distance + geographic distance + resource-size difference. Permutation test of the same-family coefficient, one-sided, α = 0.05. |
| **H3** | The family effect replicates in other families. | H1 statistic computed for each of Slavic, Romance, Germanic, Indo-Aryan, Dravidian and Austronesian against all non-members. Supported if at least two families are significant after Holm correction over the six. |
| **H4** | Between families, profile similarity is practically zero. | Mean similarity of all pairs of languages from different families; equivalence if its 90% bootstrap interval (resampling models, 10,000 replicates) lies inside ±0.10. |
| **H5** | Fine-tuning a multilingual model for a language changes its quality on other languages less the further they are from that language. | For each base → specialist pair (Section 4.3) and language `l`: gain = `S[specialist, l] − S[base, l]`. Linear mixed model: gain ~ genealogical distance(home, l) + same script(home, l) + (1 \| pair). One-sided test of a negative distance slope, α = 0.05. Turkic pairs primary; other pairs reported as replication. |
| **H6** | Changing the script changes the profile. | (a) Serbian Cyrillic → Latin (exact, one-to-one mapping): the similarity of the Serbian profile to Croatian and Bosnian (Latin) increases. (b) Turkic languages in Cyrillic or Arabic script, converted to Latin: their similarity to Latin-script Turkic languages increases. Paired permutation test across languages, one-sided, α = 0.05. |

H1–H4 are tested on each of the two co-primary tasks (Section 6). A hypothesis is supported if it holds on at least
one task after Holm correction over the two tasks. We report every hypothesis on every task whatever the outcome.

## 3. Languages

`configs/languages.csv` lists 67 languages with FLORES+ code, family, branch, script and dataset coverage.

| Group | Languages | Role |
|---|---|---|
| Turkic (16) | Oghuz: Turkish, North Azerbaijani (Latin), South Azerbaijani (Arabic), Turkmen; Kipchak: Kazakh, Kyrgyz, Tatar, Bashkir, Karakalpak, Crimean Tatar; Karluk: Uzbek (Latin), Southern Uzbek (Arabic), Uyghur; Siberian: Tuvan, Khakas; Oghur: Chuvash | Primary |
| Slavic (12), Romance (7), Germanic (7 + English), Indo-Aryan (9), Dravidian (4), Austronesian (5) | See the table | Replication |
| Uralic (3): Finnish, Estonian, Hungarian | Agglutinative like Turkic, not related | Typology control |
| Mongolian, Persian, Tajik, Russian | Long contact with Turkic; Persian and Tajik are one language in two scripts | Contact control |

Family and branch assignments follow Glottolog 5. Languages are assigned before any result is seen and are not
changed afterwards. English is the pivot for bitext mining only and is not part of the similarity analyses.

## 4. Models

### 4.1 The frozen list

`configs/models.csv` pins 70 candidate models to Hub commits, with parameter count, vocabulary size, licence,
access, custom code, pooling and declared prompts (generated by `scripts/freeze_models.py`; annotations in
`configs/model_annotations.csv`).

- **Primary set:** 55 models marked `yes` plus the `conditional` ones whose condition is met before the first run:
  17 multilingual models, 15 Turkic specialists, 28 specialists for languages of the control families.
- **Conditional:** EmbeddingGemma and its Uzbek fine-tune (gated, manual approval); jina-embeddings-v3,
  gte-multilingual-base and Bilge-embedding-1B (custom code; included after the code has been read and pinned).
  The final primary set is recorded in `docs/deviations.md` before the first run.
- **Excluded from the primary analyses:** two sequence classifiers (KazBERT-Duplicates, KyrgyzBert2-stsb), which are
  not embedding models, and eight specialists whose vocabulary is smaller than their base model's
  (vocabulary-trimmed). A trimmed model cannot represent text outside its kept vocabulary, so its behaviour on other
  languages is fixed by construction. Trimmed models are run and reported separately.

### 4.2 Model kinds (covariate)

`multilingual`; `monolingual-base` (specialist built on a monolingual encoder); `finetuned-multilingual`
(specialist fine-tuned from a multilingual embedding model); `regional-base` (Indian specialists built on MuRIL);
`llm-derived` (Bilge-embedding-1B); `english-base` (specialists built on English encoders).

### 4.3 Base → specialist pairs (H5)

Turkic: turkish-e5-large ← multilingual-e5-large-instruct; turkce-embedding-bge-m3 ← BGE-M3; kazakh-e5 ←
multilingual-e5-base; uzbek-e5-small ← multilingual-e5-small; uzbek-minilm ← paraphrase-multilingual-MiniLM;
bge-m3-uzbek-cyrillic ← BGE-M3; Uzbek-EmbeddingGemma ← EmbeddingGemma (conditional); labse-chuvash ← LaBSE;
labse-sakha ← LaBSE. Replication: bge-m3-italian ← BGE-M3; mmlw-e5-base (Polish) ← multilingual-e5-base;
Indonesian-bge-m3 ← BGE-M3. The home language of bge-m3-uzbek-cyrillic is Uzbek in Cyrillic, evaluated on the
Uzbek data converted to Cyrillic (official one-to-one alphabet correspondence). The home language of labse-sakha
(Yakut) is in no dataset; its gains are measured on the other languages only.

## 5. Data

Pinned in `configs/datasets.yaml`.

| Dataset | Content | Turkic coverage |
|---|---|---|
| FLORES+ (dev + devtest) | ~2,000 sentences, identical content in every language | 16 |
| SIB-200 (train + validation + test) | 1,004 FLORES sentences with 7 topic labels | 11 |
| Belebele | 900 questions on 488 passages, identical in every language | 5 |
| Tatoeba (MTEB) | sentence pairs with English | 7 |

## 6. Tasks and scores

**Co-primary 1, topic classification (SIB-200).** Embed all 1,004 sentences of a language; L2-normalise; logistic
regression (scikit-learn, L2 penalty, C = 1, up to 1,000 iterations); stratified 5-fold cross-validation repeated 3
times (seeds 0, 1, 2); score = mean accuracy. Measures how well a model represents the content of that language.

**Co-primary 2, bitext mining (FLORES+).** For each language, embed its sentences and the English ones; for every
sentence find the nearest neighbour by cosine similarity in the other language; score = mean of the two directions'
accuracy. Measures how well the language is aligned with English in the model's space.

**Secondary.** Belebele retrieval (question → passage within a language; precision at 1 and MRR at 10); Tatoeba
bitext mining; FLORES+ bitext mining between all pairs of Turkic languages (alignment inside the family).

Each language's score is computed on all available items; per-language bootstrap intervals (items resampled,
1,000 replicates) are reported with every score.

## 7. Embedding procedure

- Library: sentence-transformers and transformers at versions recorded in the run metadata; models at the pinned
  revisions.
- Prompts: the prompts declared by each model (`prompts` column) for the matching task type (classification,
  bitext mining, query, document). Models without declared prompts but with documented prefixes use the documented
  prefixes (multilingual-e5: `query: ` for classification and bitext mining, `query: ` / `passage: ` for
  retrieval). Instruction-following models (multilingual-e5-large-instruct, Qwen3-Embedding) use one fixed English
  instruction per task, taken from MTEB. Bilge-embedding-1B uses its own declared (Turkish) prompts for every
  language. Prompts are never adapted to the evaluation language.
- Pooling: the model's sentence-transformers configuration; for the four models without one, the pooling stated in
  the model card (CLS: bge-m3-uzbek-cyrillic, simcse-small-e-czech; mean: sentence-camembert-large,
  German_Semantic_STS_V2).
- Truncation: each model's own maximum sequence length. Precision: float32 for models up to 1.3B parameters,
  bfloat16 weights with float32 pooling and normalisation for the 4B and 8B models.

## 8. Script conversion (H6)

- Serbian: the official Cyrillic → Latin correspondence (lossless).
- Uzbek: the official Latin ↔ Cyrillic correspondence (for bge-m3-uzbek-cyrillic).
- Turkic languages in Cyrillic (Kazakh, Kyrgyz, Tatar, Bashkir, Tuvan, Khakas, Chuvash) and Arabic script (Uyghur,
  South Azerbaijani, Southern Uzbek): `uroman` (version recorded) as the primary, language-independent romaniser.
  Exploratory: a Turkish-orthography mapping (`ş`, `ç`, `ğ`, `ı`, `ö`, `ü`) for Cyrillic Turkic languages, defined in
  code before the runs.

## 9. Distances (H2, H5)

- Genealogy: path length in the Glottolog 5 tree; same-family and same-branch indicators.
- Syntax, phonology, geography: URIEL via lang2vec (`syntax_knn`, `phonology_knn`, geographic distance).
- Lexicon: ASJP normalised Levenshtein distance (LDND) on the 40-item list.
- Script: same-script indicator from `configs/languages.csv`.
- Resource size: log number of Wikipedia articles on 2026-12-17.

## 10. Exploratory analyses (labelled as such)

Branch structure inside Turkic (Oghuz, Kipchak, Karluk, Siberian, Oghur); contact effects (Kazakh and Kyrgyz with
Russian, Uzbek and Tajik with Persian); model-selection regret (score lost when the best model of language A is
used for language B); cross-lingual alignment inside each model (embedding similarity of parallel sentences,
linear CKA); tokenizer fertility and vocabulary overlap as mediators; per-language model recommendations; trimmed
models; the Turkish-orthography conversion; sensitivity of H1–H4 to logit-transformed scores and to the exclusion of
each model kind.

## 11. Commitments

All models of the primary set are run on all languages before any hypothesis is tested. The analysis code is written
and committed before the scores are first read. Every result is reported whatever its direction. Code and per-item
scores are released with the preprint.
