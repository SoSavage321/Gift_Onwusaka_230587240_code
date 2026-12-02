"""Stage 1 (CRISP-DM data understanding).

* Records or verifies a SHA-256 checksum for every source file (Section 3.5.4).
* Streams every N-BaIoT file once to count rows per class and device, count missing
  and non-finite values per feature, and find exact duplicate rows (feature vector +
  label) across the WHOLE dataset (Section 3.6.1).
* Saves a mask that keeps the first occurrence of each row, used by stage 2.

Run:  python 01_data_understanding.py            (first run records checksums)
      python 01_data_understanding.py --verify   (later runs must match them)
"""
from __future__ import annotations

import argparse
import hashlib
import sys

import numpy as np
import pandas as pd

import config as C
from common import discover_files, ensure_dirs, load_json, save_json


def sha256(path, block=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def main(verify: bool) -> None:
    ensure_dirs()
    files = discover_files()
    print(f"Found {len(files)} traffic files.")

    # ------------------------------------------------ integrity (Section 3.5.4)
    checksum_path = C.RESULTS_DIR / "checksums.json"
    current = {str(p.relative_to(C.RAW_DIR)): sha256(p) for p, _, _ in files}
    if checksum_path.exists():
        recorded = load_json(checksum_path)
        bad = [f for f, h in current.items() if recorded.get(f) != h]
        missing = [f for f in recorded if f not in current]
        if bad or missing:
            print("INTEGRITY FAILURE. Mismatched:", bad, "Missing:", missing)
            sys.exit(1)
        print("All checksums match the recorded values.")
    elif verify:
        print("No recorded checksums to verify against. Run once without --verify.")
        sys.exit(1)
    else:
        save_json(current, checksum_path)
        print(f"Recorded {len(current)} checksums in {checksum_path}.")

    # ------------------------------------------------ one streaming pass
    feature_names = None
    hashes, labels, devices = [], [], []
    missing = None
    nonfinite = None
    rows_per_file = []
    class_to_id = {c: i for i, c in enumerate(C.CLASSES)}

    for path, label, device in files:
        n_file = 0
        for chunk in pd.read_csv(path, chunksize=C.CHUNK_SIZE):
            if feature_names is None:
                feature_names = list(chunk.columns)
                missing = pd.Series(0, index=feature_names, dtype="int64")
                nonfinite = pd.Series(0, index=feature_names, dtype="int64")
            elif list(chunk.columns) != feature_names:
                raise ValueError(f"Column mismatch in {path}")
            missing += chunk.isna().sum()
            vals = chunk.to_numpy(dtype="float64")
            nonfinite += pd.Series((~np.isfinite(vals) & ~np.isnan(vals)).sum(0), index=feature_names)
            row_h = pd.util.hash_pandas_object(chunk, index=False).to_numpy()
            keyed = pd.DataFrame({"h": row_h, "label": class_to_id[label]})
            hashes.append(pd.util.hash_pandas_object(keyed, index=False).to_numpy())
            labels.append(np.full(len(chunk), class_to_id[label], dtype=np.int8))
            devices.append(np.full(len(chunk), device, dtype=object))
            n_file += len(chunk)
        rows_per_file.append({"file": str(path.relative_to(C.RAW_DIR)), "label": label,
                              "device": device, "rows": n_file})
        print(f"  {path.name:<35} {label:<16} {n_file:>9,} rows")

    hashes = np.concatenate(hashes)
    labels = np.concatenate(labels)
    devices = np.concatenate(devices)
    n_total = len(hashes)

    # ------------------------------------------------ exact duplicates (Section 3.6.1)
    _, first_idx = np.unique(hashes, return_index=True)
    keep = np.zeros(n_total, dtype=bool)
    keep[first_idx] = True
    n_dup = int(n_total - keep.sum())

    np.save(C.ARTIFACT_DIR / "keep_mask.npy", keep)
    np.save(C.ARTIFACT_DIR / "row_labels.npy", labels)
    pd.DataFrame(rows_per_file).to_csv(C.RESULTS_DIR / "files.csv", index=False)

    # ------------------------------------------------ class distribution
    names = np.array(C.CLASSES)
    before = pd.Series(names[labels]).value_counts().reindex(C.CLASSES, fill_value=0)
    after = pd.Series(names[labels[keep]]).value_counts().reindex(C.CLASSES, fill_value=0)
    dist = pd.DataFrame({"rows_raw": before, "rows_after_dedup": after})
    dist["duplicates_removed"] = dist.rows_raw - dist.rows_after_dedup
    dist["share_after_dedup_pct"] = 100 * dist.rows_after_dedup / dist.rows_after_dedup.sum()
    dist.index.name = "class"
    dist.to_csv(C.RESULTS_DIR / "class_distribution.csv")

    dev = pd.crosstab(pd.Series(devices[keep], name="device"),
                      pd.Series(names[labels[keep]], name="class"))
    dev.to_csv(C.RESULTS_DIR / "device_class_counts.csv")

    miss = pd.DataFrame({"missing": missing, "non_finite": nonfinite})
    miss.index.name = "feature"
    miss.to_csv(C.RESULTS_DIR / "missing_values.csv")

    summary = {
        "n_files": len(files),
        "n_devices": int(len(set(devices))),
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "rows_raw": n_total,
        "duplicates_removed": n_dup,
        "duplicates_removed_pct": 100 * n_dup / n_total,
        "rows_after_dedup": int(keep.sum()),
        "features_with_missing": int((missing > 0).sum()),
        "total_missing_values": int(missing.sum()),
        "total_non_finite_values": int(nonfinite.sum()),
        "imbalance_ratio_max_min": float(after.max() / max(after.min(), 1)),
    }
    save_json(summary, C.RESULTS_DIR / "data_understanding.json")
    print(dist.to_string())
    print({k: v for k, v in summary.items() if k != "feature_names"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    main(ap.parse_args().verify)
