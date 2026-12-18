"""Run H1–H6 on the combined scores and write the results.

Usage: python scripts/run_analysis.py SCORES.parquet OUT_DIR
Writes OUT_DIR/hypotheses.json and, per task, the score, residual and similarity matrices and the H5 data.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from embtree import analysis as A  # noqa: E402

scores = pd.read_parquet(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
models = A.primary_models()
res = A.run(scores, models)
(out / "hypotheses.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
for task in A.PRIMARY_TASKS + A.SECONDARY_TASKS:
    S = A.score_matrix(scores, task, models)
    R = A.residuals(S)
    S.to_csv(out / f"{task}_scores.csv")
    R.to_csv(out / f"{task}_residuals.csv")
    A.similarity(R).to_csv(out / f"{task}_similarity.csv")
for task in A.PRIMARY_TASKS:
    A.h5_data(scores, task, A.H5_TURKIC + A.H5_REPLICATION).to_csv(out / f"{task}_h5_gains.csv", index=False)
print(json.dumps(res["verdict"], indent=1))
