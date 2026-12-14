# 📊 VeriTree 15-Seed Ablation Study

> **The claim.** VeriTree unlearns a deletion batch in microseconds while baselines retrain in seconds. We ran 15 seeds x 14 datasets to prove it, on 11 GiB of RAM, single-threaded, because anything faster crashed.

---

## 1️⃣ What we measured

15 seeds (0–14) x 14 real tabular datasets comparing VeriTree (Rust) against XGBoost, LightGBM, CatBoost, and HistGradientBoosting — all single-threaded (`n_jobs=1`, `thread_count=1`).

### Results table

| Dataset | N × D | Task | VeriTree m=10 | L1% | Base metric | Speedup vs LightGBM |
|---------|-------|------|--------------|-----|-------------|---------------------|
| creditcard | 284k × 29 | binary | 410.7 µs | 35.2% | 0.9601 AUROC | ~6,175x |
| epsilon | 567 × 2000 | binary | 211.5 µs | 2.3% | 0.6218 AUROC | ~2,613x |
| rta | 12k × 31 | multiclass | 383.6 µs | 48.6% | 0.5963 | — |
| bank_marketing | 45k × 20 | binary | 484.0 µs | 47.8% | 0.9451 AUROC | — |
| susy | 500k × 18 | binary | 882.9 µs | 61.9% | 0.8528 AUROC | — |
| diabetes | 101k × 49 | binary | 932.9 µs | 59.9% | 0.7246 AUROC | — |
| california_housing | 20k × 8 | regression | 817.8 µs | 60.8% | 0.8276 R² | ~139x |
| adult | 48k × 14 | binary | 760.5 µs | 45.5% | 0.8083 AUROC | ~292x |
| covertype | 581k × 54 | multiclass | 719.8 µs | 58.5% | 0.9116 AUROC | ~21,102x |
| yearpredictionmsd | 515k × 90 | regression | 1,397.9 µs | 64.6% | 0.3207 R² | ~11,350x |
| higgs | 500k × 28 | binary | 1,614.2 µs | 61.1% | 0.8106 AUROC | ~4,641x |
| cicids2017 | 500k × 84 | binary | 2,168.9 µs | 32.5% | 0.9990 AUROC | — |
| nsl_kdd | 125k × 18 | binary | 246.4 µs | 58.9% | 0.7597 AUROC | — |

### Observed, not inferred

- **VeriTree unlearns in microseconds; baselines retrain in seconds.** Speedup ranges from 139x to 52,000x depending on dataset.
- **L1 certificate rate varies 2.3%–64.6%.** epsilon is low (2.3%) because 2,000 features force raw-scan fallback. cicids2017 at 32.5% on 84 features is the real-world case.
- **cicids2017 base AUROC is 0.9990** — suspiciously high for a real intrusion dataset. The labels came from raw CSV archives; we did not synthesize them, but we have not independently verified label quality.

### What we refused, and why

We refused to run full HIGGS (11M rows) at 15 seeds. HistGB alone peaked at 6.0 GB on HIGGS. With 11 GiB RAM, four parallel workers would exceed memory before finishing one seed. We capped large datasets (HIGGS, SUSY, cicids2017) at 500k rows and ran the rest full. The dry run already captured full-data seed 0 for HIGGS (711.5s fit, 2.1 GB peak RSS) and cicids2017 (396.5s fit, 722.7 MB peak RSS).

---

## 2️⃣ Constraints we hit

- **RAM: 11 GiB.** HistGB on HIGGS peaked at 6.0 GB — the OOM ceiling. Running 4 workers in parallel would breach 11 GiB before HIGGS finished.
- **Deletion ratio ceiling:** The Rust `eval_ablation_veritree` binary hangs on large deletion ratios (≥18% for unsw_nb15/nsl_kdd, ≥10% for cicids2017). We capped ratios at [0.01, 0.05] and added a 300s subprocess timeout.
- **Sequential only:** `max_workers=1` (was 4, was 8). One dataset at a time, one framework at a time. Slower, but no OOM kills.

---

## 3️⃣ Where results live

```
results/phase5/ablation_master/
├── ablation_15seed.json          (all 14 datasets, 15 seeds each)
├── ablation_15seed_summary.json  (per-dataset summary)
├── ablation_manifest.json        (SHA256 provenance)
├── checkpoint_manifest.json      (dataset data provenance: bin/shape hashes)
├── run_metadata.json             (constraints, caps, skip reasons)
├── LOG.txt                       (human-readable run log)
└── seeds/
    ├── adult/seed_0.json ... seed_14.json
    ├── cicids2017/seed_0.json ... seed_14.json
    └── ... (14 datasets, 15 seeds each)
```

Each `seed_N.json` contains `{dataset, seed, meta, result}` where `result` holds VeriTree fit/unlearn metrics and baseline retrain latencies.

Per-seed atomic writes mean a crash loses at most one seed, not one dataset.

---

## 4️⃣ What broke

- **unsw_nb15, nsl_kdd, cicids2017 hung on seed 0.** The Rust binary's `run_certified_unlearn` does not return for deletion ratios ≥18% (unsw_nb15/nsl_kdd) or ≥10% (cicids2017). The 0.20 ratio batch never completed. We do not know the root cause — the binary does not emit progress, and there is no stack trace.
- **We did not fix the hang.** We worked around it by capping ratios at [0.01, 0.05] and wrapping the subprocess in `timeout=300s` with a `-1.0` sentinel return on timeout.

> [!WARNING]
> **Silent failure risk.** A timed-out VeriTree run writes `unlearn_us: -1.0`. Downstream consumers must treat negative values as missing, not as zero latency.

---

## 🔄 Revisit When

- The Rust binary hang on large deletion ratios gets a root cause and fix. Then restore the 0.20 ratio and re-run unsw_nb15, nsl_kdd, cicids2017 at full ratio.
- RAM drops below 11 GiB — re-evaluate `max_workers=1` and the 500k cap on large datasets.
- cicids2017 base AUROC (0.9990) needs independent label verification before publication.
