"""Stage 9: device hold-out evaluation (supplementary generalization check).

The main evaluation splits observations at random, so traffic from every device appears in the
training, validation and test partitions. This stage asks a harder question: how well does a
classifier trained WITHOUT any traffic from one device detect the attacks on that device?

For each of the nine devices in turn:
  * training data = every sampled observation from the other eight devices,
  * test data     = every sampled observation from the held-out device,
  * pipeline      = the same leak-free pipeline (impute, scale, RFE with the selected number of
                    features, SMOTE, classifier) with each classifier's selected hyperparameters.
Hyperparameters are NOT re-tuned, so the test is a check on the main results rather than a new
model-selection exercise.

Outputs
  results/device_holdout.csv          one row per device and classifier
  results/device_holdout_summary.csv  mean, minimum and maximum over devices per classifier
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from joblib import Memory
from sklearn.metrics import accuracy_score, f1_score

import config as C
from common import ensure_dirs, load_json, make_pipeline, set_seed


def main() -> None:
    ensure_dirs()
    set_seed()
    parts = [pd.read_parquet(C.PROCESSED_DIR / f"{n}.parquet") for n in ("train", "val", "test")]
    df = pd.concat(parts, ignore_index=True)
    k = load_json(C.RESULTS_DIR / "feature_selection.json")["k_selected"]
    best = load_json(C.RESULTS_DIR / "best_params.json")
    memory = Memory(location=str(C.CACHE_DIR / "device_holdout"), verbose=0)
    devices = sorted(df.device.unique())
    print(f"{len(df):,} observations from {len(devices)} devices", flush=True)

    rows = []
    for dev in devices:
        train = df[df.device != dev]
        test = df[df.device == dev]
        Xtr, ytr = train.drop(columns=["label", "device"]), train.label.to_numpy()
        Xte, yte = test.drop(columns=["label", "device"]), test.label.to_numpy()
        present = sorted(set(yte))
        for code in C.PARAM_GRIDS:
            pipe = make_pipeline(code, k, memory=memory, n_jobs=-1)
            pipe.set_params(**{f"clf__{p}": v for p, v in best[code]["params"].items()})
            t0 = time.perf_counter()
            pipe.fit(Xtr, ytr)
            pred = pipe.predict(Xte)
            attack = yte != "benign"
            rows.append({
                "device": dev, "model": code, "test_observations": len(yte),
                "classes_present": len(present),
                "macro_f1": f1_score(yte, pred, labels=present, average="macro", zero_division=0),
                "accuracy": accuracy_score(yte, pred),
                # binary view: was attack traffic flagged as an attack of any type?
                "attack_detection_rate": float((pred[attack] != "benign").mean()) if attack.any() else np.nan,
                "false_alarm_rate": float((pred[~attack] != "benign").mean()) if (~attack).any() else np.nan,
                "seconds": time.perf_counter() - t0,
            })
            r = rows[-1]
            print(f"{dev:<40} {code}: macro F1 {r['macro_f1']:.3f}  attack detection "
                  f"{r['attack_detection_rate']:.3f}  false alarms {r['false_alarm_rate']:.3f}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS_DIR / "device_holdout.csv", index=False)
    summ = out.groupby("model").agg(
        macro_f1_mean=("macro_f1", "mean"), macro_f1_min=("macro_f1", "min"), macro_f1_max=("macro_f1", "max"),
        attack_detection_mean=("attack_detection_rate", "mean"),
        attack_detection_min=("attack_detection_rate", "min"),
        false_alarm_mean=("false_alarm_rate", "mean"), false_alarm_max=("false_alarm_rate", "max"),
    ).reindex(list(C.PARAM_GRIDS))
    summ.to_csv(C.RESULTS_DIR / "device_holdout_summary.csv")
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
