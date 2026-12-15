"""
Exact Target Extractor for VeriTree's 14 Pre-Binned Tabular Datasets.
Aligns 1:1 with data/preprocessed/*_binned_uint8.bin (no synthetic labels).
Caches extracted targets in /tmp/veritree_targets/ for fast multi-seed loading.
"""

import csv
import glob
import gzip
import io
import json
import os
import zipfile
from typing import Tuple, Dict, Any
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(REPO_ROOT, "data", "datasets")
PREPROCESSED_DIR = os.path.join(REPO_ROOT, "data", "preprocessed")
TARGET_CACHE_DIR = "/tmp/veritree_targets"

DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "higgs": {"task": "binary"},
    "covertype": {"task": "multiclass"},
    "adult": {"task": "binary"},
    "creditcard": {"task": "binary"},
    "unsw_nb15": {"task": "binary"},
    "california_housing": {"task": "regression"},
    "yearpredictionmsd": {"task": "regression"},
    "susy": {"task": "binary"},
    "bank_marketing": {"task": "binary"},
    "diabetes": {"task": "binary"},
    "epsilon": {"task": "binary"},
    "cicids2017": {"task": "binary"},
    "nsl_kdd": {"task": "binary"},
    "rta": {"task": "multiclass"},
}


def _extract_targets(name: str) -> Tuple[np.ndarray, int]:
    """Return (y_array matching binned rows, skip_rows_or_col_mask_info) and save clean aligned pair."""
    if name == "higgs":
        ys = []
        with gzip.open(os.path.join(RAW_DIR, "HIGGS.csv.gz"), "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    ys.append(int(float(line.split(",", 1)[0])))
        return np.array(ys, dtype=np.float32), 0

    if name == "susy":
        ys = []
        with gzip.open(os.path.join(RAW_DIR, "SUSY.csv.gz"), "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    ys.append(int(float(line.split(",", 1)[0])))
        return np.array(ys, dtype=np.float32), 0

    if name == "covertype":
        ys = []
        with gzip.open(os.path.join(RAW_DIR, "covtype.data.gz"), "rt", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    ys.append(int(s.rsplit(",", 1)[1]) - 1)
        return np.array(ys, dtype=np.float32), 0

    if name == "adult":
        ys = []
        with open(os.path.join(RAW_DIR, "adult.data"), "r", encoding="utf-8") as f:
            reader = csv.reader(f, skipinitialspace=True)
            for row in reader:
                if row and any(c.strip() for c in row):
                    lbl = row[-1].strip().rstrip(".")
                    ys.append(1.0 if ">50K" in lbl else 0.0)
        return np.array(ys, dtype=np.float32), 0

    if name == "creditcard":
        ys = []
        with open(os.path.join(RAW_DIR, "creditcard.csv"), "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            assert header[-1].strip('"') == "Class"
            for row in reader:
                if row and any(c.strip() for c in row):
                    ys.append(float(row[-1].strip().strip('"')))
        return np.array(ys, dtype=np.float32), 1  # row 0 in .bin was header

    if name == "unsw_nb15":
        ys = []
        with open(os.path.join(RAW_DIR, "UNSW_NB15_training-set.csv"), "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            assert header[-1].strip().lower() == "label"
            for row in reader:
                if row and any(c.strip() for c in row):
                    ys.append(float(row[-1].strip()))
        return np.array(ys, dtype=np.float32), 1  # row 0 in .bin was header

    if name == "california_housing":
        from sklearn.datasets import fetch_california_housing
        return fetch_california_housing().target.astype(np.float32), 0

    if name == "yearpredictionmsd":
        ys = []
        with zipfile.ZipFile(os.path.join(RAW_DIR, "YearPredictionMSD.txt.zip")) as z:
            txt_name = [n for n in z.namelist() if n.endswith(".txt")][0]
            with z.open(txt_name) as f:
                for raw_line in io.TextIOWrapper(f, encoding="utf-8"):
                    if raw_line.strip():
                        ys.append(float(raw_line.split(",", 1)[0]))
        return np.array(ys, dtype=np.float32), 0

    if name == "bank_marketing":
        ys = []
        with zipfile.ZipFile(os.path.join(RAW_DIR, "bank-additional.zip")) as z:
            csv_name = [n for n in z.namelist() if n.endswith("bank-additional-full.csv")][0]
            with z.open(csv_name) as f:
                reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"), delimiter=";")
                next(reader)
                for row in reader:
                    if row and any(c.strip() for c in row):
                        lbl = row[-1].strip().strip('"').lower()
                        ys.append(1.0 if lbl == "yes" else 0.0)
        return np.array(ys, dtype=np.float32), 0

    if name == "diabetes":
        ys = []
        with zipfile.ZipFile(os.path.join(RAW_DIR, "dataset_diabetes.zip")) as z:
            csv_name = [n for n in z.namelist() if n.endswith("diabetic_data.csv")][0]
            with z.open(csv_name) as f:
                reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
                next(reader)
                for row in reader:
                    if row and any(c.strip() for c in row):
                        lbl = row[-1].strip().upper()
                        ys.append(0.0 if lbl == "NO" else 1.0)
        return np.array(ys, dtype=np.float32), 0

    if name == "epsilon":
        ys = []
        data_section = False
        with open("/tmp/kilo/epsilon_check.arff", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if s.upper() == "@DATA":
                    data_section = True
                    continue
                if not data_section or not s or s.startswith("%") or s.startswith("@"):
                    continue
                lbl = float(s.rsplit(",", 1)[1].strip())
                ys.append(1.0 if lbl > 0 else 0.0)
        return np.array(ys, dtype=np.float32), 0

    if name == "cicids2017":
        ys = []
        files = sorted(glob.glob("/root/workspace/workspace/03-Code/Projects/Legacy/centralized_datasets/raw/cicids2017/*.csv"))
        for fp in files:
            with open(fp, "r", encoding="utf-8", errors="replace") as f:
                reader = csv.reader(f)
                next(reader, None)
                for row in reader:
                    if not row or not any(c.strip() for c in row):
                        continue
                    lbl = row[-1].strip().upper()
                    ys.append(0.0 if lbl == "BENIGN" else 1.0)
        return np.array(ys, dtype=np.float32), 0

    if name == "nsl_kdd":
        ys = []
        with open("/root/workspace/workspace/03-Code/Projects/Legacy/centralized_datasets/raw/nsl-kdd/nsl-kdd-train.csv", "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if row and any(c.strip() for c in row):
                    ys.append(float(row[-1].strip()))
        return np.array(ys, dtype=np.float32), 0

    if name == "rta":
        ys = []
        label_map = {}
        with open("/root/workspace/workspace/03-Code/Projects/Legacy/centralized_datasets/raw/rta/RTA Dataset.csv", "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                if row and any(c.strip() for c in row):
                    lbl = row[-1].strip()
                    if lbl not in label_map:
                        label_map[lbl] = len(label_map)
                    ys.append(float(label_map[lbl]))
        return np.array(ys, dtype=np.float32), 0

    raise ValueError(f"Unknown dataset: {name}")


def load_real_dataset(name: str, max_samples: int = 50000) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Load real aligned (X_uint8, y) for dataset `name`, subsampling deterministically if > max_samples."""
    os.makedirs(TARGET_CACHE_DIR, exist_ok=True)
    bin_path = os.path.join(PREPROCESSED_DIR, f"{name}_binned_uint8.bin")
    shape_path = os.path.join(PREPROCESSED_DIR, f"{name}_shape.json")
    with open(shape_path) as f:
        shape = json.load(f)
    n_disk, d_disk = shape["num_samples"], shape["num_features"]

    cache_y = os.path.join(TARGET_CACHE_DIR, f"{name}_y.npy")
    cache_meta = os.path.join(TARGET_CACHE_DIR, f"{name}_meta.json")

    if os.path.exists(cache_y) and os.path.exists(cache_meta):
        y_all = np.load(cache_y)
        with open(cache_meta) as f:
            skip_rows = json.load(f)["skip_rows"]
    else:
        y_all, skip_rows = _extract_targets(name)
        assert len(y_all) == n_disk - skip_rows, (
            f"{name}: len(y)={len(y_all)} != n_disk-skip_rows={n_disk - skip_rows}"
        )
        np.save(cache_y, y_all)
        with open(cache_meta, "w") as f:
            json.dump({"skip_rows": skip_rows}, f)

    X_mmap = np.memmap(bin_path, dtype=np.uint8, mode="r", shape=(n_disk, d_disk))
    n_valid = n_disk - skip_rows
    if name == "unsw_nb15":
        # Col 43 was string 'attack_cat' (label leak); drop it
        col_slice = slice(0, d_disk - 1)
        d_eff = d_disk - 1
    else:
        col_slice = slice(0, d_disk)
        d_eff = d_disk

    if n_valid > max_samples:
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(n_valid, size=max_samples, replace=False))
        X = np.asarray(X_mmap[skip_rows:][idx, col_slice], dtype=np.uint8)
        y = y_all[idx]
        subsampled = True
    else:
        X = np.asarray(X_mmap[skip_rows:, col_slice], dtype=np.uint8)
        y = y_all
        subsampled = False

    meta = {
        "original_n": n_valid,
        "num_samples": len(y),
        "num_features": d_eff,
        "subsampled": subsampled,
        "task": DATASET_SPECS[name]["task"],
        "skip_rows": skip_rows,
    }
    return X, y, meta


if __name__ == "__main__":
    for ds in DATASET_SPECS:
        X, y, m = load_real_dataset(ds, max_samples=50000)
        print(f"{ds:18s} X={X.shape} task={m['task']:10s} uniq={len(np.unique(y))} y_mean={y.mean():.4f} orig_N={m['original_n']}")
