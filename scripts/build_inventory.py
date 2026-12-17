"""Build the text inventory from the pinned datasets and check it against configs/inventory.sha256.

Usage: python scripts/build_inventory.py OUT.parquet [--write-hash]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from embtree.data import CONFIGS, build_inventory, inventory_hash  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--write-hash", action="store_true", help="record the hash in configs/inventory.sha256")
a = ap.parse_args()

inv = build_inventory()
h = inventory_hash(inv)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
inv.to_parquet(a.out, index=False)
print(f"{len(inv)} texts, {inv.groupby('ptype').size().to_dict()}, sha256 {h}")
ref = CONFIGS / "inventory.sha256"
if a.write_hash:
    ref.write_text(h + "\n")
elif ref.exists() and ref.read_text().strip() != h:
    sys.exit(f"inventory hash {h} differs from {ref.read_text().strip()}")
