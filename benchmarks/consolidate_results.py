"""
Consolidate all ablation run directories into ONE master folder,
organized dataset-wise with per-seed subfolders.

Output:
  results/phase5/ablation_master/
    ├── ablation_15seed.json          (all 11 datasets, 15 seeds each)
    ├── ablation_15seed_summary.json  (per-dataset summary)
    ├── ablation_manifest.json        (SHA256 provenance)
    ├── checkpoint_manifest.json      (dataset data provenance)
    └── seeds/
        ├── higgs/seed_0.json ... seed_14.json
        ├── covertype/seed_0.json ...
        └── ...
"""

import json
import os
import hashlib
import shutil
from typing import Any, Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHASE5_DIR = os.path.join(REPO_ROOT, "results", "phase5")
MASTER_DIR = os.path.join(PHASE5_DIR, "ablation_master")


def write_json_atomic(path: str, data: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ablation(run_dir: str) -> Dict[str, Any]:
    path = os.path.join(run_dir, "ablation_15seed.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def main():
    run_dirs = sorted(
        [d for d in os.listdir(PHASE5_DIR) if d.startswith("ablation_") and os.path.isdir(os.path.join(PHASE5_DIR, d)) and d != "ablation_master"],
    )

    if not run_dirs:
        print("[!] No ablation run directories found")
        return

    print(f"[*] Found {len(run_dirs)} ablation run directories to consolidate")

    # Master output
    os.makedirs(MASTER_DIR, exist_ok=True)
    seeds_dir = os.path.join(MASTER_DIR, "seeds")
    os.makedirs(seeds_dir, exist_ok=True)

    # Load all data, keyed by dataset name (last write wins for duplicates)
    all_results: Dict[str, Any] = {}
    summary_table: Dict[str, Any] = {}
    checkpoint_manifest: Dict[str, Any] = {
        "phase": 5,
        "stage": "ablation_15seed_master",
        "consolidated_from": [],
        "checkpoints": {},
    }

    total_seed_files = 0

    for rd in run_dirs:
        rdir = os.path.join(PHASE5_DIR, rd)
        data = load_ablation(rdir)
        if not data:
            continue

        checkpoint_manifest["consolidated_from"].append(rd)

        # Copy per-seed JSONs into master seeds/<dataset>/seed_N.json
        run_seeds_dir = os.path.join(rdir, "seeds")
        if os.path.exists(run_seeds_dir):
            for dataset_name in os.listdir(run_seeds_dir):
                src_ds_dir = os.path.join(run_seeds_dir, dataset_name)
                if not os.path.isdir(src_ds_dir):
                    continue
                dst_ds_dir = os.path.join(seeds_dir, dataset_name)
                os.makedirs(dst_ds_dir, exist_ok=True)
                for sf in os.listdir(src_ds_dir):
                    if sf.endswith(".json"):
                        shutil.copy2(os.path.join(src_ds_dir, sf), os.path.join(dst_ds_dir, sf))
                        total_seed_files += 1

        # Merge dataset results (last complete run wins)
        for dataset_name, ds_data in data.items():
            if "seed_results" not in ds_data:
                continue
            all_results[dataset_name] = ds_data
            if "summary" in ds_data:
                summary_table[dataset_name] = ds_data["summary"]

            # Checkpoint info from run manifest
            ckpt_path = os.path.join(rdir, "checkpoint_manifest.json")
            if os.path.exists(ckpt_path):
                with open(ckpt_path) as f:
                    ckpt = json.load(f)
                if dataset_name in ckpt.get("checkpoints", {}):
                    checkpoint_manifest["checkpoints"][dataset_name] = ckpt["checkpoints"][dataset_name]

    # Write consolidated files
    ablation_path = os.path.join(MASTER_DIR, "ablation_15seed.json")
    summary_path = os.path.join(MASTER_DIR, "ablation_15seed_summary.json")
    manifest_path = os.path.join(MASTER_DIR, "ablation_manifest.json")
    checkpoint_manifest_path = os.path.join(MASTER_DIR, "checkpoint_manifest.json")

    write_json_atomic(ablation_path, all_results)
    write_json_atomic(summary_path, summary_table)

    manifest = {
        "phase": 5,
        "stage": "ablation_15seed_master",
        "consolidated_from": checkpoint_manifest["consolidated_from"],
        "num_datasets": len(all_results),
        "datasets": sorted(all_results.keys()),
        "skipped_datasets": ["unsw_nb15", "cicids2017", "nsl_kdd"],
        "results_dir": MASTER_DIR,
        "seeds_dir": seeds_dir,
    }
    manifest["ablation_sha256"] = sha256_file(ablation_path)
    manifest["summary_sha256"] = sha256_file(summary_path)
    write_json_atomic(manifest_path, manifest)
    checkpoint_manifest["checkpoints_sha256"] = sha256_file(checkpoint_manifest_path) if os.path.exists(checkpoint_manifest_path) else None
    write_json_atomic(checkpoint_manifest_path, checkpoint_manifest)

    print(f"\n[*] Consolidation complete!")
    print(f"    Master dir: {MASTER_DIR}")
    print(f"    Datasets: {len(all_results)}")
    print(f"    Total seed files: {total_seed_files}")
    print(f"    Datasets: {sorted(all_results.keys())}")
    print(f"    Skipped: unsw_nb15, cicids2017, nsl_kdd")
    print(f"\n    Files:")
    print(f"      {ablation_path}")
    print(f"      {summary_path}")
    print(f"      {manifest_path}")
    print(f"      {checkpoint_manifest_path}")
    print(f"      {seeds_dir}/<dataset>/seed_N.json")


if __name__ == "__main__":
    main()
