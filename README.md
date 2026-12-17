# embedding-language-tree

Does the sentence embedding model that works best for one language also work best for its relatives? This
repository evaluates about 60 multilingual and language-specific embedding models on 67 languages, with all 16
Turkic languages and varieties in FLORES+ as the primary family and six other families as replications.

- [Protocol](docs/protocol.md) (pre-registered) and [deviations](docs/deviations.md)
- `configs/models.csv`: models pinned to Hub commits; `configs/languages.csv`: languages, families, scripts;
  `configs/datasets.yaml`: evaluation data pinned to Hub commits
- `scripts/freeze_models.py`: regenerates the model table from `configs/model_candidates.csv`

Model and dataset licences apply as stated on their Hub pages.
