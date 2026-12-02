"""Measures ONE configuration in ONE fresh process (Section 3.9).

Launched by 06_run_constrained.py inside the 1-core / 512 MB limit. Each run prints a
single JSON line. Modes:
  size     serialized size of the deployable pipeline and of the classifier alone
  train    wall-clock time to fit the classifier on the SMOTE-balanced training matrix
  predict  single-observation prediction latency and peak resident memory
  shap     SHAP explainer set-up, per-explanation time, end-to-end time, peak memory
  lime     the same for LIME
"""
from __future__ import annotations

import os

# Single-threaded numerical libraries: must be set before numpy is imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import io
import json
import resource
import sys
import time

import numpy as np


def rss_mb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 2**20


def peak_rss_mb() -> float:
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return kb / 1024 if sys.platform != "darwin" else kb / 2**20   # macOS reports bytes


def ms(seconds):
    return 1000.0 * seconds


def summarize(times_s):
    t = np.asarray(times_s) * 1000.0
    return {"mean_ms": float(t.mean()), "median_ms": float(np.median(t)),
            "p95_ms": float(np.percentile(t, 95)), "n": int(len(t))}


def main(code: str, mode: str) -> dict:
    if hasattr(os, "sched_setaffinity"):          # process-affinity control (Linux)
        os.sched_setaffinity(0, {sorted(os.sched_getaffinity(0))[0]})
    import joblib

    import config as C
    from common import load_json, load_material, split_deployable

    out = {"model": code, "mode": mode,
           "cpus_visible": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}
    model_path = C.ARTIFACT_DIR / f"model_{code}.joblib"

    if mode == "size":
        pipe = joblib.load(model_path)
        buf = io.BytesIO()
        joblib.dump(pipe.named_steps["clf"], buf)
        out.update({"pipeline_bytes": os.path.getsize(model_path), "classifier_bytes": buf.tell()})
        return out

    if mode == "train":
        X = np.load(C.ARTIFACT_DIR / "train_resampled_X.npy")
        y = np.load(C.ARTIFACT_DIR / "train_resampled_y.npy")
        from common import make_classifier
        params = load_json(C.RESULTS_DIR / "best_params.json")[code]["params"]
        clf = make_classifier(code, n_jobs=1).set_params(**params)
        base = rss_mb()
        t0 = time.perf_counter()
        clf.fit(X, y)
        out.update({"train_seconds": time.perf_counter() - t0, "rows": int(len(y)),
                    "baseline_rss_mb": base, "peak_rss_mb": peak_rss_mb()})
        return out

    material = load_material()
    pipe = joblib.load(model_path)
    preprocess, clf = split_deployable(pipe)
    if hasattr(clf, "n_jobs"):
        clf.set_params(n_jobs=1)
    classes = list(clf.classes_)

    if mode == "predict":
        raw = material["X_test_raw"]
        Xt = preprocess(raw)
        W, N = C.LATENCY_WARMUP, min(C.LATENCY_OBSERVATIONS, len(Xt) - C.LATENCY_WARMUP)
        base = rss_mb()
        for i in range(W):
            clf.predict(Xt[i:i + 1])
        t_clf, t_pipe = [], []
        for i in range(W, W + N):
            t0 = time.perf_counter(); clf.predict(Xt[i:i + 1]); t_clf.append(time.perf_counter() - t0)
        for i in range(W, W + N):
            t0 = time.perf_counter(); pipe.predict(raw[i:i + 1]); t_pipe.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); clf.predict(Xt[W:W + N]); batch = time.perf_counter() - t0
        out.update({"latency_classifier": summarize(t_clf), "latency_pipeline": summarize(t_pipe),
                    "batch_throughput_per_s": N / batch,
                    "baseline_rss_mb": base, "peak_rss_mb": peak_rss_mb()})
        return out

    X = material["X_explain"][:C.EXPLAIN_TIMING_INSTANCES]
    if mode == "shap":
        from common import make_shap_explainer, shap_vector
        base = rss_mb()
        t0 = time.perf_counter(); explainer = make_shap_explainer(code, clf, material)
        setup = time.perf_counter() - t0

        def explain(x, k):
            return shap_vector(code, explainer, x, k)
    elif mode == "lime":
        from common import lime_vector, make_lime_explainer
        base = rss_mb()
        t0 = time.perf_counter(); explainer = make_lime_explainer(material)
        setup = time.perf_counter() - t0

        def explain(x, k):
            return lime_vector(explainer, clf, x, k)
    else:
        raise ValueError(mode)

    # Warm-up: the first explanations pay one-off costs (lazy imports, memory allocation),
    # so three untimed explanations run before measurement starts.
    for x in X[:3]:
        explain(x, classes.index(clf.predict(x.reshape(1, -1))[0]))
    # Prediction, explanation and end-to-end time are taken from the SAME calls, so the
    # end-to-end time of an observation is always its prediction time plus its explanation time.
    t_pred, t_exp, t_e2e = [], [], []
    for x in X:
        t0 = time.perf_counter()
        k = classes.index(clf.predict(x.reshape(1, -1))[0])
        t1 = time.perf_counter()
        explain(x, k)
        t2 = time.perf_counter()
        t_pred.append(t1 - t0); t_exp.append(t2 - t1); t_e2e.append(t2 - t0)
    out.update({"setup_seconds": setup, "prediction": summarize(t_pred), "explanation": summarize(t_exp),
                "end_to_end": summarize(t_e2e),
                "per_observation_ms": {"prediction": [1000 * v for v in t_pred],
                                       "explanation": [1000 * v for v in t_exp],
                                       "end_to_end": [1000 * v for v in t_e2e]},
                "baseline_rss_mb": base, "peak_rss_mb": peak_rss_mb()})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", required=True, choices=["size", "train", "predict", "shap", "lime"])
    a = ap.parse_args()
    try:
        result = main(a.model, a.mode)
        result["status"] = "ok"
    except MemoryError:
        result = {"model": a.model, "mode": a.mode, "status": "memory_limit_exceeded"}
    print("RESULT " + json.dumps(result))
