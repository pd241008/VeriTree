"""
VeriTree Dry-Run Profiler: wall-clock fit time + peak RSS across frameworks
on full CICIDS2017 (2.83M x 84) and HIGGS (11M x 28), seed=0, 1 thread.

Constraints (to avoid OOM on 7.6Gi RAM / ~5.9Gi available):
  - OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1
  - sklearn HistGB, XGBoost, LightGBM, CatBoost: n_jobs/thread_count=1
  - Sequential execution: one dataset at a time, one framework at a time
  - del model + gc.collect() between runs
  - HIGGS hard cap: skip framework if pre-fit RSS > 4.0Gi
  - Stop after dry run completes (no multiseed ablation)

Outputs: results/phase5/dry_run_profile.json
"""

import gc
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
import psutil

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if os.path.join(REPO_ROOT, "benchmarks") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "benchmarks"))

from real_dataset_targets import DATASET_SPECS, load_real_dataset

RESULTS_DIR = os.path.join(REPO_ROOT, "results", "phase5")
VERITREE_BIN = os.path.join(
    REPO_ROOT, "engine", "target", "release", "examples", "eval_ablation_veritree"
)

SEED = 0
HIGGS_RSS_CAP_GIB = 4.0   # skip HIGGS framework if RSS already above this
POLL_INTERVAL_S = 0.5     # RSS sampling interval


class PeakRSSSampler:
    """Background thread sampling RSS of a given PID (or current process)."""

    def __init__(self, pid: Optional[int] = None, interval: float = 0.5):
        self.pid = pid if pid is not None else os.getpid()
        self.interval = interval
        self._peak_rss = 0
        self._stop = False
        self._thread: Optional[threading.Thread] = None

    def start(self):
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        try:
            proc = psutil.Process(self.pid)
        except Exception:
            return
        while not self._stop:
            try:
                rss = proc.memory_info().rss
                if rss > self._peak_rss:
                    self._peak_rss = rss
            except Exception:
                pass
            time.sleep(self.interval)

    def stop(self) -> int:
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return self._peak_rss


def fit_veritree(X: np.ndarray, y: np.ndarray, task: str) -> Dict[str, Any]:
    """Run VeriTree Rust binary on full data; measure fit time + peak RSS."""
    task_code = 1 if task == "regression" else (2 if task == "multiclass" else 0)
    n_train = len(X)
    n_test = min(5000, n_train)  # small held-out test for metric
    n_feats = X.shape[1]

    # Packet: all data as train, small subset as test, one micro deletion batch
    del_idx = np.array([0], dtype=np.uint32)
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        pkt_path = tf.name
        tf.write(struct.pack("<IIIII", n_train, n_test, n_feats, task_code, 1))
        tf.write(np.ascontiguousarray(X, dtype=np.uint8).tobytes())
        tf.write(np.ascontiguousarray(y, dtype=np.float32).tobytes())
        tf.write(np.ascontiguousarray(X[:n_test], dtype=np.uint8).tobytes())
        tf.write(np.ascontiguousarray(y[:n_test], dtype=np.float32).tobytes())
        tf.write(struct.pack("<I", len(del_idx)))
        tf.write(del_idx.tobytes())

    sampler = PeakRSSSampler(interval=POLL_INTERVAL_S)
    t0 = time.perf_counter()
    proc = None
    out = b""
    err = b""
    try:
        proc = subprocess.Popen([VERITREE_BIN, pkt_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        sampler.pid = proc.pid
        sampler.start()
        out, err = proc.communicate()
    finally:
        peak_rss = sampler.stop()
        if os.path.exists(pkt_path):
            os.remove(pkt_path)

    fit_s = time.perf_counter() - t0
    if proc is None or proc.returncode != 0:
        err_msg = err.decode(errors='replace') if err else "proc failed to start"
        raise RuntimeError(f"VeriTree binary failed: {err_msg}")

    res = json.loads(out.decode())
    base_metric = res.get("base_metric", 0.0)
    return {
        "fit_time_s": round(fit_s, 6),
        "peak_rss_mb": round(peak_rss / (1024 * 1024), 2),
        "base_metric": round(base_metric, 6),
        "unlearn_us_m10": round(res.get("batches", [{}])[0].get("unlearn_us", 0.0), 2),
        "l1_pct": round(res.get("batches", [{}])[0].get("l1_pct", 0.0), 2),
        "l2_pct": round(res.get("batches", [{}])[0].get("l2_pct", 0.0), 2),
        "raw_pct": round(res.get("batches", [{}])[0].get("raw_pct", 0.0), 2),
    }


def fit_lightgbm(X, y, task) -> Dict[str, Any]:
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score, mean_squared_error
    sampler = PeakRSSSampler(interval=POLL_INTERVAL_S)
    sampler.start()
    t0 = time.perf_counter()
    if task == "regression":
        m = lgb.LGBMRegressor(n_estimators=100, max_depth=6, learning_rate=0.1,
                              random_state=SEED, n_jobs=1, verbosity=-1)
    else:
        m = lgb.LGBMClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                               random_state=SEED, n_jobs=1, verbosity=-1)
    m.fit(X, y)
    fit_s = time.perf_counter() - t0
    peak_rss = sampler.stop()
    # metric on train
    if task == "regression":
        preds = m.predict(X)
        metric = float(1.0 - mean_squared_error(y, preds) / np.var(y)) if np.var(y) > 0 else 0.0
    else:
        try:
            probs = m.predict_proba(X)[:, 1]
            metric = float(roc_auc_score(y, probs))
        except Exception:
            metric = float(np.mean(m.predict(X) == y))
    del m
    gc.collect()
    return {
        "fit_time_s": round(fit_s, 6),
        "peak_rss_mb": round(peak_rss / (1024 * 1024), 2),
        "base_metric": round(metric, 6),
    }


def fit_xgboost(X, y, task) -> Dict[str, Any]:
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score, mean_squared_error
    sampler = PeakRSSSampler(interval=POLL_INTERVAL_S)
    sampler.start()
    t0 = time.perf_counter()
    if task == "regression":
        m = xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1,
                             tree_method="hist", random_state=SEED, n_jobs=1, verbosity=0)
    else:
        m = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                              tree_method="hist", random_state=SEED, n_jobs=1, verbosity=0)
    m.fit(X, y)
    fit_s = time.perf_counter() - t0
    peak_rss = sampler.stop()
    if task == "regression":
        preds = m.predict(X)
        metric = float(1.0 - mean_squared_error(y, preds) / np.var(y)) if np.var(y) > 0 else 0.0
    else:
        try:
            probs = m.predict_proba(X)[:, 1]
            metric = float(roc_auc_score(y, probs))
        except Exception:
            metric = float(np.mean(m.predict(X) == y))
    del m
    gc.collect()
    return {
        "fit_time_s": round(fit_s, 6),
        "peak_rss_mb": round(peak_rss / (1024 * 1024), 2),
        "base_metric": round(metric, 6),
    }


def fit_histgb(X, y, task) -> Dict[str, Any]:
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.metrics import roc_auc_score, mean_squared_error
    sampler = PeakRSSSampler(interval=POLL_INTERVAL_S)
    sampler.start()
    t0 = time.perf_counter()
    if task == "regression":
        m = HistGradientBoostingRegressor(max_iter=100, max_depth=6, learning_rate=0.1, random_state=SEED)
    else:
        m = HistGradientBoostingClassifier(max_iter=100, max_depth=6, learning_rate=0.1, random_state=SEED)
    m.fit(X, y)
    fit_s = time.perf_counter() - t0
    peak_rss = sampler.stop()
    if task == "regression":
        preds = m.predict(X)
        metric = float(1.0 - mean_squared_error(y, preds) / np.var(y)) if np.var(y) > 0 else 0.0
    else:
        try:
            probs = m.predict_proba(X)[:, 1]
            metric = float(roc_auc_score(y, probs))
        except Exception:
            metric = float(np.mean(m.predict(X) == y))
    del m
    gc.collect()
    return {
        "fit_time_s": round(fit_s, 6),
        "peak_rss_mb": round(peak_rss / (1024 * 1024), 2),
        "base_metric": round(metric, 6),
    }


def fit_catboost(X, y, task) -> Dict[str, Any]:
    from catboost import CatBoostClassifier, CatBoostRegressor
    from sklearn.metrics import roc_auc_score, mean_squared_error
    sampler = PeakRSSSampler(interval=POLL_INTERVAL_S)
    sampler.start()
    t0 = time.perf_counter()
    if task == "regression":
        m = CatBoostRegressor(iterations=100, depth=6, learning_rate=0.1,
                              random_seed=SEED, verbose=False, thread_count=1)
    else:
        m = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1,
                               random_seed=SEED, verbose=False, thread_count=1)
    m.fit(X, y, verbose=False)
    fit_s = time.perf_counter() - t0
    peak_rss = sampler.stop()
    if task == "regression":
        preds = m.predict(X)
        metric = float(1.0 - mean_squared_error(y, preds) / np.var(y)) if np.var(y) > 0 else 0.0
    else:
        try:
            probs = m.predict_proba(X)[:, 1]
            metric = float(roc_auc_score(y, probs))
        except Exception:
            metric = float(np.mean(m.predict(X) == y))
    del m
    gc.collect()
    return {
        "fit_time_s": round(fit_s, 6),
        "peak_rss_mb": round(peak_rss / (1024 * 1024), 2),
        "base_metric": round(metric, 6),
    }


FRAMEWORKS = {
    "veritree": fit_veritree,
    "lightgbm": fit_lightgbm,
    "xgboost": fit_xgboost,
    "histgb": fit_histgb,
    "catboost": fit_catboost,
}


def check_oom_safety(current_rss_gib: float, dataset_name: str, fw_name: str) -> bool:
    if current_rss_gib > HIGGS_RSS_CAP_GIB and dataset_name == "higgs":
        print(f"    [!] SKIP {fw_name} on {dataset_name}: pre-fit RSS {current_rss_gib:.1f}Gi > {HIGGS_RSS_CAP_GIB}Gi cap", flush=True)
        return False
    return True


def main():
    assert os.path.exists(VERITREE_BIN), f"Build {VERITREE_BIN} first!"
    os.makedirs(RESULTS_DIR, exist_ok=True)

    datasets = ["cicids2017", "higgs"]
    all_results: Dict[str, Any] = {
        "phase": "dry_run_profile",
        "seed": SEED,
        "threads": 1,
        "ram_gib": 7.6,
        "available_gib": round(psutil.virtual_memory().available / (1024**3), 2),
        "constraints": {
            "single_threaded": True,
            "sequential_datasets": True,
            "sequential_frameworks": True,
            "higgs_rss_cap_gib": HIGGS_RSS_CAP_GIB,
        },
        "datasets": {},
    }

    for dataset_name in datasets:
        print(f"\n[*] Loading {dataset_name} (full data)...", flush=True)
        X, y, meta = load_real_dataset(dataset_name, max_samples=10**12)
        task = meta["task"]
        print(f"    X={X.shape} y={y.shape} task={task} orig_N={meta['original_n']}", flush=True)

        proc = psutil.Process(os.getpid())
        base_rss_gib = proc.memory_info().rss / (1024**3)
        print(f"    base RSS after load: {base_rss_gib:.2f} Gi", flush=True)

        ds_results: Dict[str, Any] = {
            "meta": meta,
            "X_shape": list(X.shape),
            "y_shape": list(y.shape),
            "task": task,
            "base_rss_gib": round(base_rss_gib, 2),
            "frameworks": {},
        }

        for fw_name, fit_fn in FRAMEWORKS.items():
            print(f"    [*] {fw_name} fit on {dataset_name}...", flush=True, end=" ")
            try:
                if not check_oom_safety(base_rss_gib, dataset_name, fw_name):
                    ds_results["frameworks"][fw_name] = {"skipped": True, "reason": "rss_cap"}
                    print("SKIPPED", flush=True)
                    continue
                res = fit_fn(X, y, task)
                ds_results["frameworks"][fw_name] = res
                print(f"fit={res['fit_time_s']}s peak_rss={res['peak_rss_mb']}MB metric={res['base_metric']}", flush=True)
            except Exception as e:
                print(f"ERROR: {e}", flush=True)
                ds_results["frameworks"][fw_name] = {"skipped": True, "reason": f"error: {e}"}
            finally:
                gc.collect()
                time.sleep(0.5)

        all_results["datasets"][dataset_name] = ds_results

        # Write intermediate results after each dataset
        out_path = os.path.join(RESULTS_DIR, "dry_run_profile.json")
        tmp = out_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(all_results, f, indent=2)
        os.replace(tmp, out_path)

    print(f"\n[*] Dry-run profile complete: {out_path}", flush=True)


if __name__ == "__main__":
    main()
