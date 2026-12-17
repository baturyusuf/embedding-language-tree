# embedding-language-tree

Does the sentence embedding model that works best for one language also work best for its relatives? This
repository evaluates about 60 multilingual and language-specific embedding models on 67 languages, with all 16
Turkic languages and varieties in FLORES+ as the primary family and six other families as replications.

- [Protocol](docs/protocol.md) (pre-registered, tag `prereg-v1`) and [deviations](docs/deviations.md)
- `configs/`: models, languages and datasets pinned to Hub commits; prompts; the split of models between machines
- `src/embtree/`: text inventory and script conversions (`data.py`, `translit.py`), model loading and prompts (`models.py`)
- `scripts/`: `freeze_models.py`, `build_inventory.py`, `make_run_plan.py`, `run_embeddings.py`, Colab wrappers

```
pip install -r requirements.txt   # plus a CUDA build of PyTorch
python scripts/build_inventory.py work/inventory.parquet
python scripts/run_embeddings.py work/inventory.parquet work/emb --machine local
```

Model and dataset licences apply as stated on their Hub pages.
