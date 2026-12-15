# 🐞 Rust Binary Hang on Large Deletion Ratios

> **The claim.** `eval_ablation_veritree` hangs indefinitely on deletion ratios ≥18% (unsw_nb15/nsl_kdd) and ≥10% (cicids2017). We do not know the root cause; we worked around it with ratio caps and a subprocess timeout.

---

## 1️⃣ The failure

### What we measured

| Dataset | Working ratio | Hanging ratio | Behavior |
|---------|--------------|---------------|----------|
| unsw_nb15 | 16% | 18% | Binary never returns; no output, no stack trace |
| nsl_kdd | 16% | 18% | Binary never returns |
| cicids2017 | 1% | 10% | Binary never returns |
| creditcard | 5% | — | No test above 5% (284k rows; 20% = 56k deletions) |

### Observed

- **1-3 batch packets complete.** 1 batch (m=10), 2 batches, 3 batches all return within seconds.
- **4 batches with the 4th at 20% ratio hangs.** The Rust binary's `run_certified_unlearn` processes batches sequentially; the last batch never returns.
- **Single 20% batch hangs.** It is not the packet assembly or the 4-batch count — it is the deletion workload itself.
- **Single 16% batch returns in ~3-4s.** The threshold is somewhere between 16% and 18% for unsw_nb15/nsl_kdd, and between 1% and 10% for cicids2017 (2.8M rows, so 10% = 226k deletions).

### What we refused, and why

We refused to debug the Rust binary in the ablation loop. The binary emits no progress, no stack trace, and no partial output on hang. Attaching a debugger to a long-running Rust process mid-hang would have cost more time than the ablation run itself. We capped ratios at [0.01, 0.05] and moved on.

---

## 2️⃣ The workaround

### Code changes in `benchmarks/run_phase5_ablation.py`

```python
DELETION_RATIOS = [0.01, 0.05]   # was [0.01, 0.05, 0.20]

# subprocess call:
out = subprocess.check_output(
    [VERITREE_BIN, pkt_path], text=True, timeout=300
)
except subprocess.TimeoutExpired:
    return {
        "fit_time_s": -1.0,
        "base_metric": -1.0,
        "batches": [{... "-1.0 ...", ...} for b in del_batches],
    }
```

### Trade-offs

| Before | After |
|--------|-------|
| 3 deletion ratios (0.01, 0.05, 0.20) | 2 deletion ratios (0.01, 0.05) |
| No timeout — hang = dead run | 300s timeout — returns `-1.0` sentinel |
| Full deletion-ratio curve | Truncated at 5% |

We lose the 20% deletion-ratio data point for all datasets. For ablation purposes (comparing VeriTree unlearning latency against baseline retrain), 0.01 and 0.05 are sufficient. The 0.20 point would have shown behavior under heavy deletion, which we do not have.

---

## 3️⃣ Sentinel values

A timed-out or failed VeriTree run writes:
```json
{
  "fit_time_s": -1.0,
  "base_metric": -1.0,
  "batches": [
    {"m_v": 10, "unlearn_us": -1.0, ...},
    {"m_v": 658, "unlearn_us": -1.0, ...}
  ]
}
```

Downstream consumers must treat `-1.0` as missing data, not as zero latency. `_summarize_dataset` does not filter sentinels; it will report negative means if any seed timed out.

> [!WARNING]
> **Silent failure risk.** A timed-out VeriTree batch writes `unlearn_us: -1.0`. Aggregation code that averages `unlearn_us` without filtering negatives will produce garbage.

---

## 4️⃣ Root cause hypotheses (unverified)

1. **O(n²) blowup in CoRoutingCache propagation.** At 20% deletion, `active_leaves` may be large, and the O(L² × T) propagation could blow up. But L = 2^max_depth = 64 leaves, so L² = 4096 — too small to hang for minutes.
2. **Leaf weight update loop scanning all N leaves.** `for lid in 0..num_leaves` is O(L), not O(N). Not the culprit.
3. **Python subprocess buffer deadlock.** `subprocess.check_output` reads stdout until EOF. If the Rust binary writes a large amount to stdout and blocks on the pipe buffer while Python is not reading... but the binary writes a single JSON object at the end, so this is unlikely.
4. **Rust panic or infinite loop in `run_certified_unlearn` layer-1/2 evaluation.** The tree traversal `while cur < num_internal` could loop if `next < 0` check is bypassed, but that code path has a `break`.

We do not know which, if any, is correct.

---

## 🔄 Revisit When

- The Rust binary hang gets a root cause. Add `RUST_BACKTRACE=1` capture and a backtrace file on panic. Then restore the 0.20 ratio and re-run unsw_nb15, nsl_kdd, cicids2017.
- A profiling build of the binary is available (not `panic="abort"` with `opt-level=3`) to get a stack trace on hang.
- The ablation needs deletion ratios above 5% — then the timeout/sentinel approach must be replaced with a real fix.
