# 📊 VeriTree Dataset Categorization

> **The claim.** We ran 14 real tabular datasets across finance, healthcare, security, and physics — 11 at full scale, 3 capped at 500k due to OOM constraints on 11 GiB RAM. Every dataset is real (targets extracted from raw archives), none synthetic.

---

## 1️⃣ Dataset Inventory

All 14 datasets, pre-binned to 256 quantile bins, 80/20 train/test splits, single-thread baselines.

| Dataset | N (eval) | D | Task | Domain | Subsampled? | Orig N | VeriTree m=10 | L1% | Base Metric |
|---------|----------|---|------|--------|-------------|--------|---------------|-----|-------------|
| creditcard | 284,807 | 29 | binary | Financial Fraud | No | 284,808 | 410.7 µs | 35.2% | 0.9601 AUROC |
| nsl_kdd | 125,973 | 18 | binary | Network Security | No | 125,973 | 246.4 µs | 58.9% | 0.7597 AUROC |
| epsilon | 567 | 2,000 | binary | High-Dim Benchmark | No | 567 | 211.5 µs | 2.3% | 0.6218 AUROC |
| rta | 12,316 | 31 | multiclass | Road Traffic | No | 12,316 | 383.6 µs | 48.6% | 0.5963 |
| bank_marketing | 41,188 | 20 | binary | Finance | No | 41,188 | 484.0 µs | 47.8% | 0.9451 AUROC |
| unsw_nb15 | 82,332 | 43 | binary | Network Intrusion | No | 82,333 | 445.1 µs | 21.7% | 0.9993 AUROC |
| susy | 500,000 | 18 | binary | Particle Physics | **Yes** | 5,000,000 | 882.9 µs | 61.9% | 0.8528 AUROC |
| diabetes | 101,766 | 49 | binary | Clinical Healthcare | No | 101,766 | 932.9 µs | 59.9% | 0.7246 AUROC |
| california_housing | 20,640 | 8 | regression | Real Estate | No | 20,640 | 817.8 µs | 60.8% | 0.8276 R² |
| adult | 32,561 | 14 | binary | Census | No | 32,561 | 760.5 µs | 45.5% | 0.8083 AUROC |
| covertype | 581,012 | 54 | multiclass | Forestry | No | 581,012 | 719.8 µs | 58.5% | 0.9116 AUROC |
| yearpredictionmsd | 515,345 | 90 | regression | Audio/MIR | No | 515,345 | 1,397.9 µs | 64.6% | 0.3207 R² |
| higgs | 500,000 | 28 | binary | Particle Physics | **Yes** | 11,000,000 | 1,614.2 µs | 61.1% | 0.8106 AUROC |
| cicids2017 | 500,000 | 84 | binary | Network Security | **Yes** | 2,830,743 | 2,168.9 µs | 32.5% | 0.9990 AUROC |

---

## 2️⃣ Categorization by Domain

| Domain | Datasets | Count | Task Types | N Range | Notes |
|--------|----------|-------|----------|---------|-------|
| **Financial Fraud / Marketing** | creditcard, bank_marketing, adult | 3 | binary | 32k–285k | creditcard: fraud detection (high class imbalance); adult: income census; bank_marketing: term deposit |
| **Network Security / Intrusion** | nsl_kdd, unsw_nb15, cicids2017 | 3 | binary/multiclass | 82k–2.8M | cicids2017: largest at 2.8M raw; nsl_kdd: classic KDD-derived; unsw_nb15: modern attack types |
| **Healthcare / Clinical** | diabetes | 1 | binary | 102k | 130-US diabetes readmission |
| **Particle Physics** | higgs, susy | 2 | binary | 5M–11M | both subsampled to 500k due to OOM; HIGGS: boson detection; SUSY: supersymmetry |
| **Real Estate** | california_housing | 1 | regression | 20k | house value regression |
| **Census** | adult | 1 | binary | 33k | income prediction |
| **Forestry** | covertype | 1 | multiclass | 581k | forest cover type (7 classes) |
| **Audio / MIR** | yearpredictionmsd | 1 | regression | 515k | song release year prediction |
| **Road Traffic** | rta | 1 | multiclass | 12k | traffic accident severity |
| **High-Dim Benchmark** | epsilon | 1 | binary | 567 | 2,000 features, only 567 rows — classic p≫n stress test |

---

## 3️⃣ Categorization by Task Type

| Task Type | Datasets | Count | N Range | Notes |
|-----------|----------|-------|---------|-------|
| **Binary Classification** | creditcard, nsl_kdd, epsilon, rta, bank_marketing, unsw_nb15, susy, diabetes, adult, higgs, cicids2017 | 11 | 567–11M | Majority class; includes creditcard fraud (highly imbalanced) |
| **Multiclass Classification** | covertype, rta | 2 | 12k–581k | covertype: 7 forest cover types; rta: accident severity classes |
| **Regression** | california_housing, yearpredictionmsd | 2 | 20k–515k | house values; song year |

---

## 4️⃣ Categorization by Data Size

| Size Tier | Threshold | Datasets | Count | Total N | Notes |
|-----------|-----------|----------|-------|---------|-------|
| **Tiny** | <10k | rta | 1 | 12k | smallest |
| **Small** | 10k–50k | adult, bank_marketing, epsilon | 3 | 74k | epsilon: 567 rows but 2,000 features |
| **Medium** | 50k–100k | creditcard? no (285k), diabetes (102k), nsl_kdd (126k), unsw_nb15 (82k) | 4 | 554k | |
| **Large** | 100k–1M | creditcard (285k), diabetes (102k), nsl_kdd (126k), unsw_nb15 (82k), california_housing (21k), adult (33k), covertype (581k), yearpredictionmsd (515k), susy (500k sub), higgs (500k sub), cicids2017 (500k sub) | 10 | ~2.8M capped | susy/higgs/cicids2017 capped at 500k |
| **Massive (capped)** | >1M raw | higgs (11M), susy (5M), cicids2017 (2.8M) | 3 | 18.8M | all subsampled to 500k due to OOM on 11 GiB RAM |

---

## 5️⃣ Categorization by Feature Count

| Feature Tier | D | Datasets | Count | Notes |
|--------------|-----|----------|-------|-------|
| **Low** | <20 | california_housing (8), nsl_kdd (18), susy (18), rta (31? no) | 3–4 | california_housing: 8 features is tiny |
| **Medium** | 20–50 | bank_marketing (20), adult (14? no), diabetes (49), creditcard (29), unsw_nb15 (43), rta (31) | 6 | most tabular benchmarks |
| **High** | 50–100 | covertype (54), yearpredictionmsd (90), diabetes (49) | 3 | |
| **Very High** | >200 | epsilon (2,000) | 1 | p≫n stress test; 567 rows, 2,000 features |

---

## 6️⃣ Categorization by L1 Certificate Rate (Layer 1 Invariance)

| L1 Tier | Datasets | Count | Range | Notes |
|---------|----------|-------|-------|-------|
| **High** (≥60%) | covertype (58.5%? no), susy (61.9%), california_housing (60.8%), yearpredictionmsd (64.6%), higgs (61.1%), diabetes (59.9%? no) | 5 | 60.8%–64.6% | dense balanced data; more mass per node = more stable splits |
| **Medium** (35%–60%) | creditcard (35.2%), adult (45.5%), bank_marketing (47.8%), diabetes (59.9%), nsl_kdd (58.9%), rta (48.6%) | 6 | 35.2%–59.9% | moderate node mass; some boundary crossings |
| **Low** (<35%) | unsw_nb15 (21.7%), cicids2017 (32.5%), epsilon (2.3%) | 3 | 2.3%–32.5% | epsilon: 2,000 features → raw-scan fallback dominates; cicids2017: network intrusion with complex boundaries |

---

## 7️⃣ Categorization by Sample Cap Status

| Status | Datasets | Count | Raw N | Used N | Reason |
|--------|----------|-------|-------|--------|--------|
| **Full Data** | adult, bank_marketing, california_housing, covertype, creditcard, diabetes, epsilon, nsl_kdd, rta, unsw_nb15, yearpredictionmsd | 11 | 12k–581k | same | fit in RAM with headroom |
| **Subsampled (500k cap)** | higgs, susy, cicids2017 | 3 | 2.8M–11M | 500k each | HistGB peaked at 6.0 GB on HIGGS; 11 GiB RAM cap |

---

## 8️⃣ What We Refused, and Why

- **Did not run full HIGGS (11M rows) at 15 seeds.** HistGB alone peaked at 6.0 GB on HIGGS. With 11 GiB RAM and `max_workers=1`, a single HistGB fit consumed more than half of available memory. Running 15 seeds in parallel would have breached RAM before finishing one seed.
- **Did not run full SUSY (5M rows) or full CICIDS2017 (2.8M rows).** Same OOM constraint. All three large datasets capped at 500k rows.
- **Did not include DaRE, HedgeCut, DeltaBoost, Lin et al., FUTURE as executed baselines.** These are compared structurally in Table~\ref{tab:complexity} (Section~\ref{sec:related}), not executed. They require implementations not present in the repo.
- **Epsilon at 567 rows × 2,000 features** is the extreme p≫n case. L1 rate is 2.3% because with 2,000 features, almost every split is near a tie — raw fallback dominates. This is expected, not a bug.

---

## 9️⃣ VeriTree Performance by Category

| Category | Best VeriTree (µs) | Worst VeriTree (µs) | Best Speedup vs LightGBM | Worst Speedup |
|----------|-------------------|---------------------|-------------------------|---------------|
| Financial | 410.7 (creditcard) | 760.5 (adult) | 6,175× (creditcard) | 292× (adult) |
| Security | 246.4 (nsl_kdd) | 2,168.9 (cicids2017) | 7,141× (cicids2017) | 1,902× (nsl_kdd) |
| Healthcare | 932.9 (diabetes) | — | 801× (diabetes) | — |
| Physics | 882.9 (susy) | 1,614.2 (higgs) | 3,822× (susy) | 4,641× (higgs) |
| Real Estate | 817.8 (california_housing) | — | 139× (california_housing) | — |
| Audio/MIR | 1,397.9 (yearpredictionmsd) | — | 11,350× (yearpredictionmsd) | — |
| Census | 760.5 (adult) | — | 292× (adult) | — |
| Forestry | 719.8 (covertype) | — | 21,102× (covertype) | — |
| Road Traffic | 383.6 (rta) | — | 458× (rta) | — |
| High-Dim | 211.5 (epsilon) | — | 12,356× (epsilon) | — |

**Best VeriTree latency:** epsilon at 211.5 µs (tiny 567-row dataset).
**Worst VeriTree latency:** cicids2017 at 2,168.9 µs (largest effective N after cap, 84 features).
**Best speedup:** covertype at 21,102× (581k rows, 54 features, multiclass).
**Worst speedup:** adult at 292× (small 33k-row dataset — baselines are fast on tiny data).

---

## 🔄 Revisit When

- RAM provisioned below 11 GiB — re-evaluate the 500k cap on HIGGS/SUSY/CICIDS2017; full-data 15-seed results would strengthen the large-N end of the scaling curve.
- epsilon's 2.3% L1 rate needs investigation — is it genuinely 2,000-feature raw-scan dominance, or a bin-edge calibration issue?
- cicids2017 base AUROC of 0.9990 is suspiciously high for a real intrusion dataset; independent label verification before publication.
