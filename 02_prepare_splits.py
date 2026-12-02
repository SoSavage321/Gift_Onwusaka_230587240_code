"""Stage 2 (data preparation, part 1).

* Draws an exact, class-proportional random sample from the deduplicated rows.
* Splits it 70/15/15 into training, holdout validation and test partitions with
  stratification by class and a fixed seed (Section 3.5.5).

Learned preprocessing (imputation, scaling, RFE, SMOTE) is NOT done here: it happens
inside the model pipeline so it is only ever fitted on training data (Section 3.6.6).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config as C
from common import discover_files, ensure_dirs, load_json, save_json, set_seed


def main() -> None:
    ensure_dirs()
    set_seed()
    keep = np.load(C.ARTIFACT_DIR / "keep_mask.npy")
    labels = np.load(C.ARTIFACT_DIR / "row_labels.npy")
    rng = np.random.default_rng(C.SEED)

    # exact proportional sample per class among first-occurrence rows
    selected = np.zeros(len(keep), dtype=bool)
    for cid, _ in enumerate(C.CLASSES):
        pool = np.flatnonzero(keep & (labels == cid))
        n = int(round(C.SAMPLE_FRACTION * len(pool)))
        if n:
            selected[rng.choice(pool, size=n, replace=False)] = True

    parts, labs, devs, offset = [], [], [], 0
    for path, label, device in discover_files():
        for chunk in pd.read_csv(path, chunksize=C.CHUNK_SIZE):
            m = selected[offset: offset + len(chunk)]
            if m.any():
                parts.append(chunk.loc[m])
                labs += [label] * int(m.sum())
                devs += [device] * int(m.sum())
            offset += len(chunk)
    if offset != len(keep):
        raise RuntimeError("Row count changed since stage 1. Re-run stage 1 with --verify.")

    df = pd.concat(parts, ignore_index=True)
    df = pd.concat([df, pd.DataFrame({"label": labs, "device": devs})], axis=1)
    print(f"Sample: {len(df):,} rows ({C.SAMPLE_FRACTION:.1%} of deduplicated data)")

    test_size = C.VAL_FRAC + C.TEST_FRAC
    train, temp = train_test_split(df, test_size=test_size, stratify=df.label,
                                   random_state=C.SEED)
    val, test = train_test_split(temp, test_size=C.TEST_FRAC / test_size,
                                 stratify=temp.label, random_state=C.SEED)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.reset_index(drop=True).to_parquet(C.PROCESSED_DIR / f"{name}.parquet")

    counts = pd.DataFrame({
        "train": train.label.value_counts(),
        "val": val.label.value_counts(),
        "test": test.label.value_counts(),
    }).reindex(C.CLASSES).fillna(0).astype(int)
    counts.loc["total"] = counts.sum()
    counts.index.name = "class"
    counts.to_csv(C.RESULTS_DIR / "partition_counts.csv")
    print(counts.to_string())

    du = load_json(C.RESULTS_DIR / "data_understanding.json")
    du.update({"sample_fraction": C.SAMPLE_FRACTION, "sample_rows": len(df),
               "train_rows": len(train), "val_rows": len(val), "test_rows": len(test)})
    save_json(du, C.RESULTS_DIR / "data_understanding.json")


if __name__ == "__main__":
    main()
