"""
Reorganize existing ablation_15seed.json consolidated results
into per-seed subfolders: seeds/<dataset>/seed_N.json
"""

import json
import os
import hashlib

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHASE5_DIR = os.path.join(REPO_ROOT, "results", "phase5")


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


def reorganize(run_dir: str):
    ablation_path = os.path.join(run_dir, "ablation_15seed.json")
    if not os.path.exists(ablation_path):
        print(f"[!] No ablation_15seed.json in {run_dir}, skipping")
        return

    with open(ablation_path) as f:
        data = json.load(f)

    seeds_dir = os.path.join(run_dir, "seeds")
    os.makedirs(seeds_dir, exist_ok=True)

    count = 0
    for dataset_name, ds_data in data.items():
        if "seed_results" not in ds_data:
            continue
        ds_seeds_dir = os.path.join(seeds_dir, dataset_name)
        os.makedirs(ds_seeds_dir, exist_ok=True)

        for sr in ds_data["seed_results"]:
            seed_num = sr["seed"]
            seed_path = os.path.join(ds_seeds_dir, f"seed_{seed_num}.json")
            seed_data = {
                "dataset": dataset_name,
                "seed": seed_num,
                "meta": ds_data.get("meta", {}),
                "result": sr,
            }
            write_json_atomic(seed_path, seed_data)
            count += 1

    print(f"[+] {os.path.basename(run_dir)}: wrote {count} per-seed JSONs to seeds/")


def main():
    run_dirs = sorted(
        [d for d in os.listdir(PHASE5_DIR) if d.startswith("ablation_") and os.path.isdir(os.path.join(PHASE5_DIR, d))],
    )

    total = 0
    for rd in run_dirs:
        rdir = os.path.join(PHASE5_DIR, rd)
        try:
            reorganize(rdir)
        except Exception as e:
            print(f"[!] Error processing {rdir}: {e}")
        total += 1

    print(f"\n[*] Processed {total} ablation run directories")


if __name__ == "__main__":
    main()
