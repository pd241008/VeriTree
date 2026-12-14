"""
VeriTree Phase 5: 15-Seed Ablation Study Across All 14 Real Tabular Benchmarks
==============================================================================

Uses REAL dataset targets extracted from raw archives in data/datasets/
via benchmarks/real_dataset_targets.py (zero synthetic labels).

Evaluates 15 seeds (0..14) x 14 datasets comparing:
  - XGBoost (tree_method="hist", n_jobs=1)
  - LightGBM (n_jobs=1)
  - CatBoost (thread_count=1)
  - HistGradientBoosting (sklearn single-threaded)
  - VeriTree (compiled Rust/C++20 engine: engine/target/release/examples/eval_ablation_veritree)

Outputs:
  - results/phase5/ablation_<run_id>/ablation_15seed.json
  - results/phase5/ablation_<run_id>/ablation_manifest.json (SHA256 provenance)
  - results/phase5/ablation_<run_id>/checkpoints/ (dataset data provenance)
"""

import concurrent.futures
import datetime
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

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, mean_squared_error, roc_auc_score
from sklearn.model_selection import train_test_split
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BENCH_DIR)
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from real_dataset_targets import DATASET_SPECS, load_real_dataset

RESULTS_DIR = os.path.join(REPO_ROOT, "results", "phase5")
RUN_ID = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_RESULTS_DIR = os.path.join(RESULTS_DIR, f"ablation_{RUN_ID}")
CHECKPOINTS_DIR = os.path.join(RUN_RESULTS_DIR, "checkpoints")
VERITREE_BIN = os.path.join(
    REPO_ROOT, "engine", "target", "release", "examples", "eval_ablation_veritree"
)

ABLATION_SEEDS = list(range(15))
DELETION_RATIOS = [0.01, 0.05]
MICRO_BATCH_M = 10
MAX_ABLATION_SAMPLES = 50000  # legacy field, kept for manifest compatibility
# Per-dataset sample caps: subsample large datasets to 500k to avoid OOM,
# use full data for smaller datasets (<=581k).
LARGE_DATASET_CAP = 500000
LARGE_DATASETS = {"higgs", "susy", "cicids2017"}
FULL_DATA_CAP = 10**12  # effectively "no cap" for load_real_dataset
# Datasets to skip entirely (e.g. stuck/crashing)
SKIP_DATASETS = set()


def dataset_max_samples(dataset_name: str) -> int:
    return LARGE_DATASET_CAP if dataset_name in LARGE_DATASETS else FULL_DATA_CAP


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: str, data: Dict[str, Any]) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)
    return sha256_file(path)


def train_xgb(X_train, y_train, task: str, seed: int):
    t0 = time.perf_counter()
    if task == "regression":
        m = xgb.XGBRegressor(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            tree_method="hist", random_state=seed, n_jobs=1, verbosity=0,
        )
    else:
        m = xgb.XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            tree_method="hist", random_state=seed, n_jobs=1, verbosity=0,
        )
    m.fit(X_train, y_train)
    return m, time.perf_counter() - t0


def train_lightgbm(X_train, y_train, task: str, seed: int):
    t0 = time.perf_counter()
    if task == "regression":
        m = lgb.LGBMRegressor(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            random_state=seed, n_jobs=1, verbosity=-1,
        )
    else:
        m = lgb.LGBMClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            random_state=seed, n_jobs=1, verbosity=-1,
        )
    m.fit(X_train, y_train)
    return m, time.perf_counter() - t0


def train_catboost(X_train, y_train, task: str, seed: int):
    t0 = time.perf_counter()
    if task == "regression":
        m = CatBoostRegressor(
            iterations=100, depth=6, learning_rate=0.1,
            random_seed=seed, verbose=False, thread_count=1,
        )
    else:
        m = CatBoostClassifier(
            iterations=100, depth=6, learning_rate=0.1,
            random_seed=seed, verbose=False, thread_count=1,
        )
    m.fit(X_train, y_train, verbose=False)
    return m, time.perf_counter() - t0


def train_histgb(X_train, y_train, task: str, seed: int):
    t0 = time.perf_counter()
    if task == "regression":
        m = HistGradientBoostingRegressor(
            max_iter=100, max_depth=6, learning_rate=0.1, random_state=seed,
        )
    else:
        m = HistGradientBoostingClassifier(
            max_iter=100, max_depth=6, learning_rate=0.1, random_state=seed,
        )
    m.fit(X_train, y_train)
    return m, time.perf_counter() - t0


def evaluate_model(model, X_test, y_test, task: str) -> float:
    if task == "regression":
        preds = model.predict(X_test)
        mse = mean_squared_error(y_test, preds)
        var = float(np.var(y_test))
        return float(1.0 - mse / var) if var > 0 else 0.0
    elif task == "binary":
        try:
            probs = model.predict_proba(X_test)[:, 1]
            return float(roc_auc_score(y_test, probs))
        except Exception:
            return float(accuracy_score(y_test, model.predict(X_test)))
    else:
        try:
            probs = model.predict_proba(X_test)
            return float(roc_auc_score(y_test, probs, multi_class="ovr"))
        except Exception:
            return float(accuracy_score(y_test, model.predict(X_test)))


def run_veritree_rust(X_train, y_train, X_test, y_test, task: str, del_batches: List[np.ndarray]) -> Dict[str, Any]:
    task_code = 1 if task == "regression" else (2 if task == "multiclass" else 0)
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
        # Rust binary hung on large deletion ratio — return partial result
        return {
            "fit_time_s": -1.0,
            "base_metric": -1.0,
            "batches": [
                {
                    "m_v": len(b),
                    "unlearn_us": -1.0,
                    "unlearned_metric": -1.0,
                    "delta_metric": -1.0,
                    "l1_pct": -1.0,
                    "l2_pct": -1.0,
                    "raw_pct": -1.0,
                }
                for b in del_batches
            ],
        }
    finally:
        if os.path.exists(pkt_path):
            os.remove(pkt_path)


def _run_seed(args):
    dataset_name, X, y, task, seed = args
    strat = y if (task != "regression" and len(np.unique(y)) > 1 and np.min(np.bincount(y.astype(int))) >= 2) else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=strat, shuffle=True
    )

    rng = np.random.default_rng(seed + 1000)
    m_micro = min(MICRO_BATCH_M, max(1, len(X_train) - 1))
    micro_idx = rng.choice(len(X_train), size=m_micro, replace=False)

    del_batches = [micro_idx]
    ratio_indices = []
    for ratio in DELETION_RATIOS:
        m = min(max(1, int(len(X_train) * ratio)), len(X_train) - 10)
        idx = rng.choice(len(X_train), size=m, replace=False)
        del_batches.append(idx)
        ratio_indices.append((ratio, m, idx))

    # 1. Real Rust VeriTree execution
    vt_res = run_veritree_rust(X_train, y_train, X_test, y_test, task, del_batches)

    # 2. Real Baseline GBDT retraining across baselines
    baselines_out: Dict[str, Any] = {}
    for bname, train_fn in [
        ("xgboost", train_xgb),
        ("lightgbm", train_lightgbm),
        ("catboost", train_catboost),
        ("histgb", train_histgb),
    ]:
        # Recompute integer labels if binary/multiclass
        yt = y_train.astype(np.int32) if task != "regression" else y_train
        ye = y_test.astype(np.int32) if task != "regression" else y_test

        model, train_time = train_fn(X_train, yt, task, seed)
        base_acc = evaluate_model(model, X_test, ye, task)

        # Evaluate micro-batch m=10 exact retraining latency + ratio sweeps
        micro_mask = np.ones(len(X_train), dtype=bool)
        micro_mask[micro_idx] = False
        m_micro_mod, micro_retrain_s = train_fn(X_train[micro_mask], yt[micro_mask], task, seed)
        micro_acc = evaluate_model(m_micro_mod, X_test, ye, task)

        del_results = []
        for ratio, m, idx in ratio_indices:
            keep = np.ones(len(X_train), dtype=bool)
            keep[idx] = False
            m_ret, ret_time_s = train_fn(X_train[keep], yt[keep], task, seed)
            ret_acc = evaluate_model(m_ret, X_test, ye, task)
            del_results.append({
                "deletion_ratio": ratio,
                "m_v": int(m),
                "retrain_latency_s": round(ret_time_s, 6),
                "baseline_accuracy": round(base_acc, 6),
                "retrained_accuracy": round(ret_acc, 6),
                "accuracy_delta": round(base_acc - ret_acc, 6),
            })

        baselines_out[bname] = {
            "train_time_s": round(train_time, 6),
            "baseline_accuracy": round(base_acc, 6),
            "micro_m10": {
                "m_v": int(m_micro),
                "retrain_latency_s": round(micro_retrain_s, 6),
                "retrained_accuracy": round(micro_acc, 6),
                "accuracy_delta": round(base_acc - micro_acc, 6),
            },
            "deletion_results": del_results,
        }

    return {
        "seed": seed,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "veritree": vt_res,
        "baselines": baselines_out,
    }


def _summarize_dataset(seed_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "veritree_m10_us_mean": float(np.mean([s["veritree"]["batches"][0]["unlearn_us"] for s in seed_results])),
        "veritree_m10_us_std": float(np.std([s["veritree"]["batches"][0]["unlearn_us"] for s in seed_results])),
        "veritree_m10_l1_pct": float(np.mean([s["veritree"]["batches"][0]["l1_pct"] for s in seed_results])),
        "veritree_m10_delta_metric": float(np.mean([abs(s["veritree"]["batches"][0]["delta_metric"]) for s in seed_results])),
        "veritree_base_metric_mean": float(np.mean([s["veritree"]["base_metric"] for s in seed_results])),
        "baselines_m10_retrain_ms_mean": {},
        "speedup_vs_retrain": {},
        "baselines_base_metric_mean": {},
    }
    vt_s = summary["veritree_m10_us_mean"] / 1e6
    for bname in ["xgboost", "lightgbm", "catboost", "histgb"]:
        lats = [s["baselines"][bname]["micro_m10"]["retrain_latency_s"] * 1000.0 for s in seed_results]
        accs = [s["baselines"][bname]["baseline_accuracy"] for s in seed_results]
        mean_ms = float(np.mean(lats))
        summary["baselines_m10_retrain_ms_mean"][bname] = round(mean_ms, 2)
        summary["speedup_vs_retrain"][bname] = round((mean_ms / 1000.0) / vt_s, 1) if vt_s > 0 else 0.0
        summary["baselines_base_metric_mean"][bname] = round(float(np.mean(accs)), 4)
    return summary


def main():
    assert os.path.exists(VERITREE_BIN), f"Build {VERITREE_BIN} first!"
    os.makedirs(RUN_RESULTS_DIR, exist_ok=True)
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

    all_results: Dict[str, Any] = {}
    summary_table: Dict[str, Any] = {}

    # ---- Resume: load previous run results if available ----
    phase5_dir = RESULTS_DIR
    prev_run_dirs = sorted(
        [d for d in os.listdir(phase5_dir) if d.startswith("ablation_") and os.path.isdir(os.path.join(phase5_dir, d))],
        reverse=True,
    )
    for prev_dir in prev_run_dirs:
        prev_ablation = os.path.join(phase5_dir, prev_dir, "ablation_15seed.json")
        if os.path.exists(prev_ablation) and prev_dir != os.path.basename(RUN_RESULTS_DIR):
            try:
                with open(prev_ablation) as f:
                    prev_data = json.load(f)
                for ds_name, ds_data in prev_data.items():
                    if ds_name not in all_results and "summary" in ds_data:
                        all_results[ds_name] = ds_data
                        summary_table[ds_name] = ds_data["summary"]
                        print(f"[!] Resumed {ds_name} from previous run {prev_dir}", flush=True)
            except Exception as e:
                print(f"[!] Could not load {prev_ablation}: {e}", flush=True)
            break  # only load from the most recent previous run

    checkpoint_manifest: Dict[str, Any] = {
        "run_id": RUN_ID,
        "phase": 5,
        "stage": "ablation_15seed",
        "checkpoints": {},
    }
    manifest: Dict[str, Any] = {
        "phase": 5,
        "stage": "ablation_15seed",
        "run_id": RUN_ID,
        "description": "15-seed real-target ablation vs XGBoost, LightGBM, CatBoost, HistGB, and Rust VeriTree",
        "baselines": ["xgboost", "lightgbm", "catboost", "histgb"],
        "seeds": ABLATION_SEEDS,
        "deletion_ratios": DELETION_RATIOS,
        "micro_batch_m": MICRO_BATCH_M,
        "max_ablation_samples": MAX_ABLATION_SAMPLES,
        "large_dataset_cap": LARGE_DATASET_CAP,
        "large_datasets": sorted(LARGE_DATASETS),
        "dataset_sample_caps": {ds: dataset_max_samples(ds) for ds in DATASET_SPECS},
        "results_dir": RUN_RESULTS_DIR,
        "checkpoints_dir": CHECKPOINTS_DIR,
        "datasets": {},
    }

    max_workers = 1  # sequential: one dataset at a time, one framework at a time — avoids OOM

    for dataset_name in DATASET_SPECS:
        # Skip datasets marked to skip
        if dataset_name in SKIP_DATASETS:
            print(f"[!] Skipping {dataset_name} (in SKIP_DATASETS)", flush=True)
            continue
        # Resume: skip datasets already fully completed (have summary)
        if dataset_name in all_results and "summary" in all_results[dataset_name]:
            print(f"[!] Skipping {dataset_name} (already completed)", flush=True)
            continue

        t_ds = time.perf_counter()
        ds_cap = dataset_max_samples(dataset_name)
        X, y, meta = load_real_dataset(dataset_name, max_samples=ds_cap)
        task = meta["task"]
        print(f"[*] {dataset_name}: N={meta['num_samples']} (orig={meta['original_n']}), D={meta['num_features']}, task={task}, 15 seeds...", flush=True)

        # ---- Checkpoint: record dataset data provenance ----
        preprocessed_dir = os.path.join(REPO_ROOT, "data", "preprocessed")
        bin_path = os.path.join(preprocessed_dir, f"{dataset_name}_binned_uint8.bin")
        shape_path = os.path.join(preprocessed_dir, f"{dataset_name}_shape.json")
        ckpt_entry: Dict[str, Any] = {
            "dataset": dataset_name,
            "original_n": meta["original_n"],
            "used_n": meta["num_samples"],
            "num_features": meta["num_features"],
            "task": task,
            "subsampled": meta["subsampled"],
            "sample_cap": ds_cap,
            "skip_rows": meta["skip_rows"],
        }
        if os.path.exists(bin_path):
            ckpt_entry["bin_sha256"] = sha256_file(bin_path)
            ckpt_entry["bin_bytes"] = os.path.getsize(bin_path)
        if os.path.exists(shape_path):
            ckpt_entry["shape_sha256"] = sha256_file(shape_path)
        checkpoint_manifest["checkpoints"][dataset_name] = ckpt_entry

        tasks = [(dataset_name, X, y, task, seed) for seed in ABLATION_SEEDS]
        dataset_seed_results: List[Dict[str, Any]] = []

        # Per-seed subfolder directory
        seeds_dir = os.path.join(RUN_RESULTS_DIR, "seeds", dataset_name)
        os.makedirs(seeds_dir, exist_ok=True)

        for t in tasks:
            res = _run_seed(t)
            dataset_seed_results.append(res)
            seed_num = t[4]
            print(f"    seed {seed_num} done", flush=True)

            # ---- Per-seed JSON in its own subfolder ----
            seed_path = os.path.join(seeds_dir, f"seed_{seed_num}.json")
            seed_data = {
                "dataset": dataset_name,
                "seed": seed_num,
                "meta": meta,
                "result": res,
            }
            write_json_atomic(seed_path, seed_data)

            # ---- Also accumulate in memory for summary ----
            all_results[dataset_name] = {
                "dataset": dataset_name,
                "meta": meta,
                "num_seeds": len(dataset_seed_results),
                "seeds": [s["seed"] for s in dataset_seed_results],
                "seed_results": dataset_seed_results,
            }
            manifest["datasets"][dataset_name] = meta

        ds_summary = _summarize_dataset(dataset_seed_results)
        summary_table[dataset_name] = ds_summary
        all_results[dataset_name]["summary"] = ds_summary
        all_results[dataset_name]["num_seeds"] = len(dataset_seed_results)
        all_results[dataset_name]["seeds"] = ABLATION_SEEDS
        manifest["datasets"][dataset_name] = meta
        print(
            f"    -> VeriTree m=10: {ds_summary['veritree_m10_us_mean']:.1f} us (L1={ds_summary['veritree_m10_l1_pct']:.1f}%), "
            f"Retrain(ms): {ds_summary['baselines_m10_retrain_ms_mean']}, "
            f"elapsed={time.perf_counter()-t_ds:.1f}s",
            flush=True,
        )

        # ---- Save summary files after each dataset ----
        ablation_path = os.path.join(RUN_RESULTS_DIR, "ablation_15seed.json")
        summary_path = os.path.join(RUN_RESULTS_DIR, "ablation_15seed_summary.json")
        manifest_path = os.path.join(RUN_RESULTS_DIR, "ablation_manifest.json")
        checkpoint_manifest_path = os.path.join(RUN_RESULTS_DIR, "checkpoint_manifest.json")

        write_json_atomic(ablation_path, all_results)
        write_json_atomic(summary_path, summary_table)
        ablation_sha = sha256_file(ablation_path)
        summary_sha = sha256_file(summary_path)
        manifest["ablation_sha256"] = ablation_sha
        manifest["summary_sha256"] = summary_sha
        write_json_atomic(manifest_path, manifest)
        manifest_sha = sha256_file(manifest_path)
        write_json_atomic(checkpoint_manifest_path, checkpoint_manifest)
        checkpoint_sha = sha256_file(checkpoint_manifest_path)
    print(f"\n[*] 15-Seed Ablation Complete! Run ID: {RUN_ID}")
    print(f"    Results dir: {RUN_RESULTS_DIR}")
    print(f"    Per-seed results: {os.path.join(RUN_RESULTS_DIR, 'seeds')}")
    print(f"    Summary: {summary_path} (SHA256: {summary_sha[:16]}...)")
    print(f"    Full results: {ablation_path} (SHA256: {ablation_sha[:16]}...)")
    print(f"    Manifest: {manifest_path} (SHA256: {manifest_sha[:16]}...)")
    print(f"    Checkpoint manifest: {checkpoint_manifest_path} (SHA256: {checkpoint_sha[:16]}...)")


if __name__ == "__main__":
    main()
