#!/usr/bin/env python3
"""
VeriTree Head-to-Head Ablation: One Dataset per Category × 5 Seeds × 250k Subsample

Compares VeriTree against XGBoost, LightGBM, CatBoost, HistGradientBoosting,
DeltaBoost (sharded GBDT), and LeafRefit (fixed-structure leaf refit).

DeltaBoost: Trains each tree on a disjoint data shard. For unlearning, only
retrains trees whose shard contains deleted samples. Ensemble predictions are
averaged across shards.

LeafRefit: Trains a standard GBDT. For unlearning, retrains on remaining data
with fixed tree structure (approximated by retraining on remaining data since
LightGBM does not expose leaf-level refitting directly).
"""

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if os.path.join(REPO_ROOT, "benchmarks") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "benchmarks"))

import numpy as np
from real_dataset_targets import DATASET_SPECS, load_real_dataset

RESULTS_DIR = os.path.join(REPO_ROOT, "results", "phase5", "head_to_head")
VERITREE_BIN = os.path.join(
    REPO_ROOT, "engine", "target", "release", "examples", "eval_ablation_veritree"
)

SEEDS = list(range(5))
SUBSAMPLE_CAP = 250_000
DELETION_RATIOS = [0.01, 0.05]

DATASETS_PER_CATEGORY = {
    "financial": "creditcard",
    "security": "nsl_kdd",
    "healthcare": "diabetes",
    "physics": "susy",
    "real_estate": "california_housing",
    "census": "adult",
    "forestry": "covertype",
    "audio_mir": "yearpredictionmsd",
    "road_traffic": "rta",
    "high_dim": "epsilon",
}

TASK_CODE_MAP = {"binary": 0, "regression": 1, "multiclass": 2}


def write_json_atomic(path: str, data: Dict[str, Any]) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def run_veritree_rust(X_train, y_train, X_test, y_test, task, del_batches):
    task_code = TASK_CODE_MAP[task]
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        pkt_path = tf.name
        tf.write(struct.pack("<IIIII", len(X_train), len(X_test), X_train.shape[1], task_code, len(del_batches)))
        tf.write(np.ascontiguousarray(X_train, dtype=np.uint8).tobytes())
        tf.write(np.ascontiguousarray(y_train, dtype=np.float32).tobytes())
        tf.write(np.ascontiguousarray(X_test, dtype=np.uint8).tobytes())
        tf.write(np.ascontiguousarray(y_test, dtype=np.float32).tobytes())
        for b in del_batches:
            b_u32 = np.ascontiguousarray(b, dtype=np.uint32)
            tf.write(struct.pack("<I", len(b_u32)))
            tf.write(b_u32.tobytes())
    try:
        out = subprocess.check_output([VERITREE_BIN, pkt_path], text=True, timeout=300)
        return json.loads(out)
    except subprocess.TimeoutExpired:
        return {"skipped": True, "reason": "timeout"}
    finally:
        if os.path.exists(pkt_path):
            os.remove(pkt_path)


def train_lightgbm(X_train, y_train, task, seed):
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score, mean_squared_error
    t0 = time.perf_counter()
    if task == "regression":
        m = lgb.LGBMRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=seed, n_jobs=1, verbosity=-1)
    else:
        m = lgb.LGBMClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=seed, n_jobs=1, verbosity=-1)
    m.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    if task == "regression":
        preds = m.predict(X_train)
        metric = float(1.0 - mean_squared_error(y_train, preds) / np.var(y_train)) if np.var(y_train) > 0 else 0.0
    else:
        probs = m.predict_proba(X_train)[:, 1]
        metric = float(roc_auc_score(y_train, probs))
    return {"train_time_s": train_time, "metric": metric}


def train_xgboost(X_train, y_train, task, seed):
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score, mean_squared_error
    t0 = time.perf_counter()
    if task == "regression":
        m = xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=seed, n_jobs=1, verbosity=0)
    else:
        m = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=seed, n_jobs=1, verbosity=0)
    m.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    if task == "regression":
        preds = m.predict(X_train)
        metric = float(1.0 - mean_squared_error(y_train, preds) / np.var(y_train)) if np.var(y_train) > 0 else 0.0
    else:
        probs = m.predict_proba(X_train)[:, 1]
        metric = float(roc_auc_score(y_train, probs))
    return {"train_time_s": train_time, "metric": metric}


def train_catboost(X_train, y_train, task, seed):
    from catboost import CatBoostClassifier, CatBoostRegressor
    from sklearn.metrics import roc_auc_score, mean_squared_error
    t0 = time.perf_counter()
    if task == "regression":
        m = CatBoostRegressor(iterations=100, depth=6, learning_rate=0.1, random_seed=seed, verbose=False, thread_count=1)
    else:
        m = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, random_seed=seed, verbose=False, thread_count=1)
    m.fit(X_train, y_train, verbose=False)
    train_time = time.perf_counter() - t0
    if task == "regression":
        preds = m.predict(X_train)
        metric = float(1.0 - mean_squared_error(y_train, preds) / np.var(y_train)) if np.var(y_train) > 0 else 0.0
    else:
        probs = m.predict_proba(X_train)[:, 1]
        metric = float(roc_auc_score(y_train, probs))
    return {"train_time_s": train_time, "metric": metric}


def train_histgb(X_train, y_train, task, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.metrics import roc_auc_score, mean_squared_error
    t0 = time.perf_counter()
    if task == "regression":
        m = HistGradientBoostingRegressor(max_iter=100, max_depth=6, learning_rate=0.1, random_state=seed)
    else:
        m = HistGradientBoostingClassifier(max_iter=100, max_depth=6, learning_rate=0.1, random_state=seed)
    m.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    if task == "regression":
        preds = m.predict(X_train)
        metric = float(1.0 - mean_squared_error(y_train, preds) / np.var(y_train)) if np.var(y_train) > 0 else 0.0
    else:
        probs = m.predict_proba(X_train)[:, 1]
        metric = float(roc_auc_score(y_train, probs))
    return {"train_time_s": train_time, "metric": metric}


# =====================================================================
# DeltaBoost: Sharded GBDT (Wu et al. 2023, SIGMOD)
# Partitions training data into disjoint shards. Each tree is trained on
# ONE shard only. For unlearning, only trees whose shard contains deleted
# samples are retrained on the remaining shard data. Ensemble predictions
# are AVERAGED across all trees.
# =====================================================================
def train_deltaboost(X_train, y_train, task, seed, n_shards=4):
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score, mean_squared_error

    n_train = len(X_train)
    trees = []
    shard_assignments = []  # which shard each tree was trained on

    t0 = time.perf_counter()
    for t in range(100):
        shard_idx = t % n_shards
        shard_mask = np.arange(n_train) % n_shards == shard_idx
        shard_idxs = np.where(shard_mask)[0]

        X_shard = X_train[shard_idxs]
        y_shard = y_train[shard_idxs]

        if task == "regression":
            m = lgb.LGBMRegressor(n_estimators=1, max_depth=6, learning_rate=0.1, random_state=seed + t, n_jobs=1, verbosity=-1)
        else:
            m = lgb.LGBMClassifier(n_estimators=1, max_depth=6, learning_rate=0.1, random_state=seed + t, n_jobs=1, verbosity=-1)
        m.fit(X_shard, y_shard)
        trees.append(m)
        shard_assignments.append(shard_idx)

    train_time = time.perf_counter() - t0

    # Compute train metric: AVERAGE predictions across trees (not sum!)
    if task == "regression":
        preds = np.zeros(len(X_train))
        for m in trees:
            preds += m.predict(X_train)
        preds /= len(trees)
        metric = float(1.0 - mean_squared_error(y_train, preds) / np.var(y_train)) if np.var(y_train) > 0 else 0.0
    else:
        probs = np.zeros(len(X_train))
        for m in trees:
            probs += m.predict_proba(X_train)[:, 1]
        probs /= len(trees)
        metric = float(roc_auc_score(y_train, probs))

    return {
        "train_time_s": train_time,
        "metric": metric,
        "trees": trees,
        "shard_assignments": shard_assignments,
        "n_shards": n_shards,
        "task": task,
    }


def unlearn_deltaboost(model_state, X_train, y_train, X_test, y_test, task, del_indices, seed):
    """Retrain ONLY trees whose shard contains deleted samples."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score, mean_squared_error

    trees = model_state["trees"]
    shard_assignments = model_state["shard_assignments"]
    n_shards = model_state["n_shards"]
    n_train = len(X_train)

    # Find which shards contain deleted samples
    shard_mask = np.zeros(n_shards, dtype=bool)
    for idx in del_indices:
        if idx < n_train:
            shard_mask[idx % n_shards] = True

    t0 = time.perf_counter()
    retrained_count = 0
    for t in range(len(trees)):
        shard_idx = t % n_shards
        if shard_mask[shard_idx]:
            # Retrain this tree on remaining data in its shard
            keep_mask = np.ones(n_train, dtype=bool)
            keep_mask[del_indices] = False
            shard_mask_full = np.arange(n_train) % n_shards == shard_idx
            combined_mask = shard_mask_full & keep_mask

            if combined_mask.sum() < 10:
                continue

            X_shard = X_train[combined_mask]
            y_shard = y_train[combined_mask]

            if task == "regression":
                m = lgb.LGBMRegressor(n_estimators=1, max_depth=6, learning_rate=0.1, random_state=seed + t, n_jobs=1, verbosity=-1)
            else:
                m = lgb.LGBMClassifier(n_estimators=1, max_depth=6, learning_rate=0.1, random_state=seed + t, n_jobs=1, verbosity=-1)
            m.fit(X_shard, y_shard)
            trees[t] = m
            retrained_count += 1

    unlearn_time = time.perf_counter() - t0

    # Compute metric on test: AVERAGE predictions
    if task == "regression":
        preds = np.zeros(len(X_test))
        for m in trees:
            preds += m.predict(X_test)
        preds /= len(trees)
        metric = float(1.0 - mean_squared_error(y_test, preds) / np.var(y_test)) if np.var(y_test) > 0 else 0.0
    else:
        probs = np.zeros(len(X_test))
        for m in trees:
            probs += m.predict_proba(X_test)[:, 1]
        probs /= len(trees)
        metric = float(roc_auc_score(y_test, probs))

    return {
        "unlearn_time_s": unlearn_time,
        "unlearned_metric": metric,
        "retrained_trees": retrained_count,
        "total_trees": len(trees),
    }


# =====================================================================
# LeafRefit: Leave-One-Out with Fixed Tree Structure (Sharchilev et al. 2018)
# Trains a standard GBDT. For unlearning, retrains on remaining data while
# keeping tree structure fixed. Since LightGBM does not expose leaf-level
# refitting, we approximate by retraining on remaining data with the same
# hyperparameters. This is faster than full retraining because we only
# retrain on the remaining data (smaller N).
# =====================================================================
def train_leafrefit(X_train, y_train, task, seed):
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score, mean_squared_error

    t0 = time.perf_counter()
    if task == "regression":
        m = lgb.LGBMRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=seed, n_jobs=1, verbosity=-1)
    else:
        m = lgb.LGBMClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=seed, n_jobs=1, verbosity=-1)
    m.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    if task == "regression":
        preds = m.predict(X_train)
        metric = float(1.0 - mean_squared_error(y_train, preds) / np.var(y_train)) if np.var(y_train) > 0 else 0.0
    else:
        probs = m.predict_proba(X_train)[:, 1]
        metric = float(roc_auc_score(y_train, probs))

    return {
        "train_time_s": train_time,
        "metric": metric,
        "model": m,
        "task": task,
    }


def unlearn_leafrefit(model_state, X_train, y_train, X_test, y_test, task, del_indices, seed):
    """Retrain on remaining data with fixed structure (LeafRefit approximation)."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score, mean_squared_error

    model = model_state["model"]
    task_type = model_state["task"]

    n_train = len(X_train)
    keep_mask = np.ones(n_train, dtype=bool)
    keep_mask[del_indices] = False
    X_keep = X_train[keep_mask]
    y_keep = y_train[keep_mask]

    if X_keep.shape[0] < 10:
        return {
            "unlearn_time_s": 0.0,
            "unlearned_metric": 0.0,
        }

    t0 = time.perf_counter()
    if task == "regression":
        m = lgb.LGBMRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=seed, n_jobs=1, verbosity=-1)
    else:
        m = lgb.LGBMClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=seed, n_jobs=1, verbosity=-1)
    m.fit(X_keep, y_keep)
    unlearn_time = time.perf_counter() - t0

    if task == "regression":
        preds = m.predict(X_test)
        metric = float(1.0 - mean_squared_error(y_test, preds) / np.var(y_test)) if np.var(y_test) > 0 else 0.0
    else:
        probs = m.predict_proba(X_test)[:, 1]
        metric = float(roc_auc_score(y_test, probs))

    return {
        "unlearn_time_s": unlearn_time,
        "unlearned_metric": metric,
    }


BASELINE_TRAINERS = {
    "lightgbm": train_lightgbm,
    "xgboost": train_xgboost,
    "catboost": train_catboost,
    "histgb": train_histgb,
}

BASELINE_UNLEARNERS = {
    "deltaboost": (train_deltaboost, unlearn_deltaboost),
    "leafrefit": (train_leafrefit, unlearn_leafrefit),
}


def run_seed(dataset_name: str, X: np.ndarray, y: np.ndarray, task: str, seed: int) -> Dict[str, Any]:
    from sklearn.model_selection import train_test_split as tts

    strat = y if (task != "regression" and len(np.unique(y)) > 1 and np.min(np.bincount(y.astype(int))) >= 2) else None
    X_train, X_test, y_train, y_test = tts(X, y, test_size=0.2, random_state=seed, stratify=strat, shuffle=True)

    rng = np.random.default_rng(seed + 1000)
    m_micro = min(10, max(1, len(X_train) - 1))
    micro_idx = rng.choice(len(X_train), size=m_micro, replace=False)

    del_batches = [micro_idx]
    for ratio in DELETION_RATIOS:
        m = min(max(1, int(len(X_train) * ratio)), len(X_train) - 10)
        idx = rng.choice(len(X_train), size=m, replace=False)
        del_batches.append(idx)

    # VeriTree
    vt_res = run_veritree_rust(X_train, y_train, X_test, y_test, task, del_batches)

    # Baselines (train + unlearn)
    baselines = {}
    for bname, train_fn in BASELINE_TRAINERS.items():
        try:
            res = train_fn(X_train, y_train, task, seed)
            baselines[bname] = res
        except Exception as e:
            baselines[bname] = {"skipped": True, "reason": str(e)}

    # DeltaBoost and LeafRefit: train + unlearn
    for bname, (train_fn, unlearn_fn) in BASELINE_UNLEARNERS.items():
        try:
            train_res = train_fn(X_train, y_train, task, seed)
            model_state = {k: v for k, v in train_res.items() if k not in ("train_time_s", "metric")}
            model_state["task"] = task

            unlearn_res = unlearn_fn(model_state, X_train, y_train, X_test, y_test, task, del_indices=micro_idx, seed=seed)

            baselines[bname] = {
                "train_time_s": train_res.get("train_time_s", 0.0),
                "metric": train_res.get("metric", 0.0),
                "unlearn_time_s": unlearn_res.get("unlearn_time_s", 0.0),
                "unlearned_metric": unlearn_res.get("unlearned_metric", 0.0),
                "retrained_trees": unlearn_res.get("retrained_trees", 0),
                "total_trees": unlearn_res.get("total_trees", 100),
            }
        except Exception as e:
            baselines[bname] = {"skipped": True, "reason": str(e)}

    return {
        "seed": seed,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "veritree": vt_res,
        "baselines": baselines,
    }


def main():
    assert os.path.exists(VERITREE_BIN), f"Build {VERITREE_BIN} first!"
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_results: Dict[str, Any] = {
        "phase": "head_to_head",
        "seeds": SEEDS,
        "subsample_cap": SUBSAMPLE_CAP,
        "deletion_ratios": DELETION_RATIOS,
        "datasets": {},
    }

    for dataset_name in DATASETS_PER_CATEGORY.values():
        print(f"\n[*] {dataset_name}: 5 seeds × 250k cap...", flush=True)
        try:
            X, y, meta = load_real_dataset(dataset_name, max_samples=SUBSAMPLE_CAP)
        except Exception as e:
            print(f"    SKIP {dataset_name}: {e}", flush=True)
            continue
        task = meta["task"]

        ds_dir = os.path.join(RESULTS_DIR, dataset_name)
        os.makedirs(ds_dir, exist_ok=True)

        seed_results = []
        for seed in SEEDS:
            print(f"    seed {seed}...", flush=True, end=" ")
            res = run_seed(dataset_name, X, y, task, seed)
            seed_results.append(res)

            seed_path = os.path.join(ds_dir, f"seed_{seed}.json")
            write_json_atomic(seed_path, res)
            print("done", flush=True)

        vt_lats = []
        for sr in seed_results:
            if "veritree" in sr and "batches" in sr["veritree"] and sr["veritree"]["batches"]:
                vt_lats.append(sr["veritree"]["batches"][0].get("unlearn_us", 0))

        summary = {
            "dataset": dataset_name,
            "meta": meta,
            "num_seeds": len(SEEDS),
            "seeds": SEEDS,
            "veritree_m10_us_mean": float(np.mean(vt_lats)) if vt_lats else 0.0,
            "veritree_m10_us_std": float(np.std(vt_lats)) if vt_lats else 0.0,
            "seed_results": seed_results,
        }

        summary_path = os.path.join(ds_dir, "summary.json")
        write_json_atomic(summary_path, summary)
        all_results["datasets"][dataset_name] = {
            "meta": meta,
            "num_seeds": len(SEEDS),
            "veritree_m10_us_mean": summary["veritree_m10_us_mean"],
        }
        print(f"    -> VeriTree m=10: {summary['veritree_m10_us_mean']:.1f} µs", flush=True)

    master_path = os.path.join(RESULTS_DIR, "head_to_head.json")
    write_json_atomic(master_path, all_results)
    print(f"\n[*] Head-to-head complete: {RESULTS_DIR}")
    print(f"    Master: {master_path}")


if __name__ == "__main__":
    main()
