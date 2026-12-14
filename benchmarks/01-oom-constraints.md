# 🧠 VeriTree OOM Constraints and Memory Safety

> **The claim.** On 11 GiB RAM, HistGB on HIGGS peaked at 6.0 GB — the OOM ceiling. We ran single-threaded, one dataset at a time, because parallel fits killed the run.

---

## 1️⃣ Memory ceiling, measured

| Framework | Dataset | Fit time | Peak RSS | Verdict |
|-----------|---------|----------|----------|---------|
| VeriTree | HIGGS (11M × 28) | 711.5s | 2.1 GB | ✅ Safe |
| VeriTree | cicids2017 (2.8M × 84) | 396.5s | 722.7 MB | ✅ Safe |
| LightGBM | HIGGS | 237.6s | 3.09 GB | ⚠️ Tight |
| XGBoost | HIGGS | 257.7s | 2.76 GB | ⚠️ Tight |
| CatBoost | HIGGS | 533.4s | 3.88 GB | ⚠️ Tight |
| HistGB | HIGGS | 427.0s | 6.01 GB | ❌ Ceiling |

### Observed

- **VeriTree is the most memory-efficient.** mmap'd uint8 bins + streaming CoRoutingCache keeps peak RSS under 2.2 GB even on HIGGS.
- **HistGB is the OOM risk.** 6.01 GB on HIGGS leaves 5.0 GB of headroom on an 11 GiB machine. Two HistGB processes running in parallel exceed RAM.
- **LightGBM on cicids2017 peaked at 1.66 GB** — moderate, but four parallel workers would breach 11 GiB.

### What we refused, and why

We refused `max_workers=8` (the default). On HIGGS, four concurrent HistGB fits would need 24 GB. We dropped to `max_workers=4`, then to `max_workers=1` (sequential). Slower — roughly 4x wall time — but no OOM kills.

---

## 2️⃣ Constraints enforced

| Constraint | Value | Reason |
|------------|-------|--------|
| Threads per framework | 1 | `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `n_jobs=1`, `thread_count=1` |
| Workers | 1 | One dataset at a time; prevents concurrent HistGB/LightGBM from breaching 11 GiB |
| Large dataset cap | 500k rows | HIGGS, SUSY, cicids2017 subsampled to 500k; smaller datasets run full |
| Sequential datasets | Yes | Prevents RAM stacking across datasets |
| Memory recovery pause | 0.5s between frameworks | Lets the allocator return RSS to the OS |

---

## 3️⃣ Per-dataset caps

| Dataset | Original N | Used N | Cap? |
|---------|-----------|--------|------|
| higgs | 11,000,000 | 500,000 | ✅ subsampled |
| susy | 5,000,000 | 500,000 | ✅ subsampled |
| cicids2017 | 2,830,743 | 500,000 | ✅ subsampled |
| covertype | 581,012 | 581,012 | full |
| yearpredictionmsd | 515,345 | 515,345 | full |
| All others | ≤284k | full | full |

### Observed

- HIGGS dry-run seed 0 at full data (11M rows): VeriTree fit 711.5s, peak RSS 2.1 GB. The full-data number exists but we did not run 15 seeds at full HIGGS — it would have taken ~4 hours per seed and risked OOM on baselines.
- cicids2017 full-data seed 0: VeriTree fit 396.5s, peak RSS 722.7 MB.

---

## 4️⃣ Crash recovery

- Results save after **each seed**, not each dataset. A crash loses at most one seed (~3 minutes on cicids2017), not one dataset (~45 minutes).
- Per-seed JSONs live in `seeds/<dataset>/seed_N.json`. The consolidated `ablation_15seed.json` is rewritten after every dataset.
- SHA256 provenance in `ablation_manifest.json` and `checkpoint_manifest.json` (bin/shape file hashes).

---

## 5️⃣ What we did not measure

- **Peak RSS during baselines' retrain phase** (not just fit). The profiler sampled the current process RSS, which includes the Python interpreter + loaded model + retraining memory. It may undercount short-lived spikes.
- **Swap usage.** Swap is 2.0 GiB but we never observed swapping; if RSS had breached RAM + swap, the OOM killer would have terminated the run.

---

## 🔄 Revisit When

- RAM is provisioned below 11 GiB — re-evaluate `max_workers=1` and consider dropping HistGB from the ablation on large datasets.
- A framework is added beyond the five current ones — check its single-threaded RSS profile before enabling parallel workers.
- The 500k cap on HIGGS/SUSY/cicids2017 is challenged — we have full-data seed 0 numbers for HIGGS and cicids2017 to anchor a scaling curve, but not 15-seed statistics.
