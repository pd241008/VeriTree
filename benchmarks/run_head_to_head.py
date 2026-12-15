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
os.environ.setdefault("RAYON_NUM_THREADS", "1")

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
def _eval_metric(model, X, y, task):
    from sklearn.metrics import roc_auc_score, mean_squared_error, accuracy_score
    if task == "regression":
        preds = model.predict(X)
        return float(1.0 - mean_squared_error(y, preds) / np.var(y)) if np.var(y) > 0 else 0.0
    elif task == "multiclass":
        probs = model.predict_proba(X)
        return float(accuracy_score(y.astype(int), np.argmax(probs, axis=1)))
    else:
        probs = model.predict_proba(X)[:, 1]
        return float(roc_auc_score(y, probs))


def train_lightgbm(X_train, y_train, task, seed):
    import lightgbm as lgb
    t0 = time.perf_counter()
    if task == "regression":
        m = lgb.LGBMRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=seed, n_jobs=1, verbosity=-1)
    else:
        m = lgb.LGBMClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=seed, n_jobs=1, verbosity=-1)
    m.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    return {"train_time_s": train_time, "metric": _eval_metric(m, X_train, y_train, task)}


def train_xgboost(X_train, y_train, task, seed):
    import xgboost as xgb
    t0 = time.perf_counter()
    if task == "regression":
        m = xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=seed, n_jobs=1, verbosity=0)
    else:
        m = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=seed, n_jobs=1, verbosity=0)
    m.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    return {"train_time_s": train_time, "metric": _eval_metric(m, X_train, y_train, task)}


def train_catboost(X_train, y_train, task, seed):
    from catboost import CatBoostClassifier, CatBoostRegressor
    t0 = time.perf_counter()
    if task == "regression":
        m = CatBoostRegressor(iterations=100, depth=6, learning_rate=0.1, random_seed=seed, verbose=False, thread_count=1)
    else:
        m = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, random_seed=seed, verbose=False, thread_count=1)
    m.fit(X_train, y_train, verbose=False)
    train_time = time.perf_counter() - t0
    return {"train_time_s": train_time, "metric": _eval_metric(m, X_train, y_train, task)}


def train_histgb(X_train, y_train, task, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    t0 = time.perf_counter()
    if task == "regression":
        m = HistGradientBoostingRegressor(max_iter=100, max_depth=6, learning_rate=0.1, random_state=seed)
    else:
        m = HistGradientBoostingClassifier(max_iter=100, max_depth=6, learning_rate=0.1, random_state=seed)
    m.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    return {"train_time_s": train_time, "metric": _eval_metric(m, X_train, y_train, task)}


# =====================================================================
# DeltaBoost: Sharded GBDT (Wu et al. 2023, SIGMOD)
# Partitions training data into K=20 disjoint shards. Each shard trains
# its own boosted sub-ensemble (n_est_per_shard=10 trees). For unlearning,
# ONLY the touched shard(s) containing deleted samples are retrained.
# =====================================================================
def _deltaboost_predict(shards, X, task, n_classes=2):
    if task == "regression":
        return np.mean([m.predict(X) for m in shards], axis=0)
    elif task == "multiclass":
        probs_list = []
        for m in shards:
            p = m.predict_proba(X)
            if p.shape[1] == n_classes:
                probs_list.append(p)
            else:
                full_p = np.zeros((len(X), n_classes), dtype=float)
                for col_i, cls in enumerate(m.classes_):
                    full_p[:, int(cls)] = p[:, col_i]
                probs_list.append(full_p)
        return np.mean(probs_list, axis=0)
    else:
        return np.mean([m.predict_proba(X)[:, 1] for m in shards], axis=0)


def train_deltaboost(X_train, y_train, task, seed, n_shards=20, n_est_per_shard=10):
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score, mean_squared_error, accuracy_score

    n_train = len(X_train)
    shard_of = np.arange(n_train) % n_shards
    n_classes = int(np.max(y_train)) + 1 if task == "multiclass" else 2
    shards = []

    t0 = time.perf_counter()
    for k in range(n_shards):
        idx = np.where(shard_of == k)[0]
        if task == "regression":
            m = lgb.LGBMRegressor(n_estimators=n_est_per_shard, max_depth=6, learning_rate=0.15, random_state=seed + k, n_jobs=1, verbosity=-1)
        else:
            m = lgb.LGBMClassifier(n_estimators=n_est_per_shard, max_depth=6, learning_rate=0.15, random_state=seed + k, n_jobs=1, verbosity=-1)
        m.fit(X_train[idx], y_train[idx])
        shards.append(m)
    train_time = time.perf_counter() - t0

    pred = _deltaboost_predict(shards, X_train, task, n_classes)
    if task == "regression":
        metric = float(1.0 - mean_squared_error(y_train, pred) / np.var(y_train)) if np.var(y_train) > 0 else 0.0
    elif task == "multiclass":
        metric = float(accuracy_score(y_train.astype(int), np.argmax(pred, axis=1)))
    else:
        metric = float(roc_auc_score(y_train, pred))

    return {
        "train_time_s": train_time,
        "metric": metric,
        "shards": shards,
        "shard_of": shard_of,
        "n_shards": n_shards,
        "n_est_per_shard": n_est_per_shard,
        "n_classes": n_classes,
        "task": task,
    }


def unlearn_deltaboost(model_state, X_train, y_train, X_test, y_test, task, del_indices, seed):
    """Retrain ONLY the shard(s) containing deleted samples."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score, mean_squared_error, accuracy_score

    shards = model_state["shards"]
    shard_of = model_state["shard_of"]
    n_shards = model_state["n_shards"]
    n_est_per_shard = model_state["n_est_per_shard"]
    n_classes = model_state["n_classes"]
    n_train = len(X_train)

    base_pred = _deltaboost_predict(shards, X_test, task, n_classes)
    if task == "regression":
        base_test_metric = float(1.0 - mean_squared_error(y_test, base_pred) / np.var(y_test)) if np.var(y_test) > 0 else 0.0
    elif task == "multiclass":
        base_test_metric = float(accuracy_score(y_test.astype(int), np.argmax(base_pred, axis=1)))
    else:
        base_test_metric = float(roc_auc_score(y_test, base_pred))

    touched_shards = sorted(set(int(shard_of[idx]) for idx in del_indices if idx < n_train))
    keep_mask = np.ones(n_train, dtype=bool)
    keep_mask[del_indices] = False

    t0 = time.perf_counter()
    retrained_shards = 0
    for k in touched_shards:
        idx = np.where((shard_of == k) & keep_mask)[0]
        if len(idx) < 10:
            continue
        if task == "regression":
            m = lgb.LGBMRegressor(n_estimators=n_est_per_shard, max_depth=6, learning_rate=0.15, random_state=seed + k, n_jobs=1, verbosity=-1)
        else:
            m = lgb.LGBMClassifier(n_estimators=n_est_per_shard, max_depth=6, learning_rate=0.15, random_state=seed + k, n_jobs=1, verbosity=-1)
        m.fit(X_train[idx], y_train[idx])
        shards[k] = m
        retrained_shards += 1
    unlearn_time = time.perf_counter() - t0

    pred = _deltaboost_predict(shards, X_test, task, n_classes)
    if task == "regression":
        metric = float(1.0 - mean_squared_error(y_test, pred) / np.var(y_test)) if np.var(y_test) > 0 else 0.0
    elif task == "multiclass":
        metric = float(accuracy_score(y_test.astype(int), np.argmax(pred, axis=1)))
    else:
        metric = float(roc_auc_score(y_test, pred))

    return {
        "unlearn_time_s": unlearn_time,
        "base_test_metric": base_test_metric,
        "unlearned_metric": metric,
        "retrained_trees": retrained_shards * n_est_per_shard,
        "total_trees": n_shards * n_est_per_shard,
        "touched_shards": retrained_shards,
        "n_shards": n_shards,
    }


# =====================================================================
# LeafRefit: Fixed-Structure Leaf Weight Refitting (Sharchilev et al. 2018)
# Keeps tree split structures fixed and recomputes leaf weights on X_keep, y_keep
# via vectorized second-order bincount (binary/regression) or booster.refit (multiclass).
# =====================================================================
def train_leafrefit(X_train, y_train, task, seed):
    import lightgbm as lgb

    t0 = time.perf_counter()
    if task == "regression":
        m = lgb.LGBMRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, reg_lambda=1.0, random_state=seed, n_jobs=1, verbosity=-1)
    else:
        m = lgb.LGBMClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, reg_lambda=1.0, random_state=seed, n_jobs=1, verbosity=-1)
    m.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    return {
        "train_time_s": train_time,
        "metric": _eval_metric(m, X_train, y_train, task),
        "model": m,
        "task": task,
    }


def unlearn_leafrefit(model_state, X_train, y_train, X_test, y_test, task, del_indices, seed):
    """Fixed-structure leaf weight refit without rebuilding tree splits."""
    from sklearn.metrics import roc_auc_score, mean_squared_error, accuracy_score

    model = model_state["model"]
    base_test_metric = _eval_metric(model, X_test, y_test, task)

    n_train = len(X_train)
    keep_mask = np.ones(n_train, dtype=bool)
    keep_mask[del_indices] = False
    X_keep = X_train[keep_mask]
    y_keep = y_train[keep_mask]

    if X_keep.shape[0] < 10:
        return {"unlearn_time_s": 0.0, "base_test_metric": base_test_metric, "unlearned_metric": 0.0}

    t0 = time.perf_counter()
    if task == "multiclass":
        b_ref = model.booster_.refit(X_keep, y_keep, decay_rate=0.0)
        unlearn_time = time.perf_counter() - t0
        probs = b_ref.predict(X_test)
        metric = float(accuracy_score(y_test.astype(int), np.argmax(probs, axis=1)))
    else:
        leaves_keep = model.predict(X_keep, pred_leaf=True)
        is_reg = (task == "regression")
        if is_reg:
            f_pred = np.full(len(y_keep), float(np.mean(y_keep)))
            f_init_test = float(np.mean(y_keep))
        else:
            p_init = float(np.clip(np.mean(y_keep), 1e-6, 1.0 - 1e-6))
            f_init = float(np.log(p_init / (1.0 - p_init)))
            f_pred = np.full(len(y_keep), f_init)
            f_init_test = f_init

        w_trees = []
        n_trees = leaves_keep.shape[1]
        for t in range(n_trees):
            lt = leaves_keep[:, t]
            if is_reg:
                g = f_pred - y_keep
                h = np.ones_like(y_keep)
            else:
                p = 1.0 / (1.0 + np.exp(-np.clip(f_pred, -30.0, 30.0)))
                g = p - y_keep
                h = np.maximum(p * (1.0 - p), 1e-16)
            G_l = np.bincount(lt, weights=g)
            H_l = np.bincount(lt, weights=h)
            w_l = -G_l / (H_l + 1.0)
            w_trees.append(w_l)
            f_pred += 0.1 * w_l[lt]
        unlearn_time = time.perf_counter() - t0

        leaves_test = model.predict(X_test, pred_leaf=True)
        f_test = np.full(len(X_test), f_init_test)
        for t in range(n_trees):
            lt_test = leaves_test[:, t]
            w_l = w_trees[t]
            valid = lt_test < len(w_l)
            f_test[valid] += 0.1 * w_l[lt_test[valid]]
        if is_reg:
            metric = float(1.0 - mean_squared_error(y_test, f_test) / np.var(y_test)) if np.var(y_test) > 0 else 0.0
        else:
            probs = 1.0 / (1.0 + np.exp(-np.clip(f_test, -30.0, 30.0)))
            metric = float(roc_auc_score(y_test, probs))

    return {
        "unlearn_time_s": unlearn_time,
        "base_test_metric": base_test_metric,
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
                "base_test_metric": unlearn_res.get("base_test_metric", 0.0),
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
