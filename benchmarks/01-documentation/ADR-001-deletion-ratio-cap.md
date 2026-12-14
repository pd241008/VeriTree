# ADR-001: Cap deletion ratios at [0.01, 0.05]; add subprocess timeout

## Status

Accepted

## Context

The VeriTree ablation study runs the Rust binary `eval_ablation_veritree` as a subprocess, passing deletion batches (micro-batch m=10 plus ratio sweeps at 0.01, 0.05, 0.20). The binary hangs on large deletion ratios:

- unsw_nb15: hangs at ≥18% ratio (m ≈ 11,855 of 65,865 training rows)
- nsl_kdd: hangs at ≥18% ratio (m ≈ 18,155 of 100,778 training rows)
- cicids2017: hangs at ≥10% ratio (m ≈ 226,459 of 2,264,594 training rows)

The binary emits no progress, no stack trace, and no partial output on hang. `subprocess.check_output` blocks indefinitely.

## Decision

1. **Reduce `DELETION_RATIOS` from `[0.01, 0.05, 0.20]` to `[0.01, 0.05]`.**
2. **Wrap the subprocess call in `timeout=300s`.** On timeout, return a sentinel record (`unlearn_us: -1.0`, `fit_time_s: -1.0`, `base_metric: -1.0`) instead of crashing the run.
3. **Save results after every seed** (not every dataset) so a crash loses at most one seed.
4. **Run `max_workers=1`** (sequential datasets) to avoid OOM on 11 GiB RAM.

## Consequences

### Positive

- The ablation completes without hanging or OOM kills. All 14 datasets finished with 15 seeds each.
- Per-seed saving means crash recovery loses at most ~3 minutes (one seed), not ~45 minutes (one dataset).
- SHA256 provenance in `ablation_manifest.json` and `checkpoint_manifest.json` provides reproducibility.

### Negative

- **No 20% deletion-ratio data.** We cannot show VeriTree behavior under heavy deletion (20% of training rows removed). The ablation covers 1% and 5% only.
- **Slower wall-clock.** `max_workers=1` is ~4x slower than `max_workers=4`, but it is the only setting that does not OOM on HIGGS (HistGB peaks at 6.0 GB).

## What we refused

- **Debugging the Rust hang in-line.** The binary emits no progress or stack trace. Debugging would cost more than the ablation run itself. We capped ratios and moved on.
- **Running full HIGGS (11M rows) at 15 seeds.** HistGB peaks at 6.0 GB on HIGGS; four parallel workers would breach 11 GiB. We capped HIGGS/SUSY/cicids2017 at 500k rows.

## Revisit When

- The Rust binary hang on large deletion ratios gets a root cause and fix. Then restore the 0.20 ratio and re-run the affected datasets.
- RAM provisioning changes — re-evaluate `max_workers=1` and the 500k cap.
