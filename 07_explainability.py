"""Stage 7: explanation outputs, stability and SHAP-LIME agreement (Section 3.8).

These are properties of the explanations, not of the hardware, so this stage can run
without the resource limit. Explanation COST is measured separately under the limit by
06_run_constrained.py.

Outputs
  explain_global_importance.csv   mean |attribution| per feature, model and method
  explain_agreement.csv           per-observation Spearman rho and top-k Jaccard (SHAP vs LIME)
  explain_stability.csv           per-observation mean pairwise rho / Jaccard over repeated seeds
  explain_summary.csv             one row per model and method
"""
from __future__ import annotations

from itertools import combinations

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config as C
from common import (ensure_dirs, lime_vector, load_material, make_lime_explainer,
                    make_shap_explainer, set_seed, shap_vector, split_deployable)


def rho(a, b):
    r = spearmanr(np.abs(a), np.abs(b)).correlation
    return float(r) if np.isfinite(r) else np.nan


def jaccard_topk(a, b, k=C.TOP_K_STABILITY):
    sa = set(np.argsort(-np.abs(a))[:k])
    sb = set(np.argsort(-np.abs(b))[:k])
    return len(sa & sb) / len(sa | sb)


def main() -> None:
    ensure_dirs()
    set_seed()
    m = load_material()
    feats = [str(f) for f in m["feature_names"]]
    glob_rows, agree_rows, stab_rows = [], [], []

    for code in C.PARAM_GRIDS:
        print(f"Explaining {C.MODEL_NAMES[code]} ...")
        _, clf = split_deployable(joblib.load(C.ARTIFACT_DIR / f"model_{code}.joblib"))
        if hasattr(clf, "n_jobs"):
            clf.set_params(n_jobs=1)
        classes = list(clf.classes_)
        shap_exp = make_shap_explainer(code, clf, m)
        lime_exp = make_lime_explainer(m)

        # ---- explanation sample: one explanation per method per observation
        S, L = [], []
        for i, x in enumerate(m["X_explain"]):
            k = classes.index(clf.predict(x.reshape(1, -1))[0])
            s, l = shap_vector(code, shap_exp, x, k), lime_vector(lime_exp, clf, x, k)
            S.append(s); L.append(l)
            agree_rows.append({"model": code, "obs": i, "true_class": m["y_explain"][i],
                               "pred_class": classes[k], "spearman_rho": rho(s, l),
                               "jaccard_top_k": jaccard_topk(s, l)})
        S, L = np.array(S), np.array(L)
        for method, A in (("SHAP", S), ("LIME", L)):
            imp = np.abs(A).mean(0)
            order = np.argsort(-imp)
            for rank, j in enumerate(order, 1):
                glob_rows.append({"model": code, "method": method, "feature": feats[j],
                                  "mean_abs_attribution": imp[j], "rank": rank})

        # ---- stability: repeat each explanation with a fixed seed sequence
        for i, x in enumerate(m["X_stability"]):
            k = classes.index(clf.predict(x.reshape(1, -1))[0])
            for method in ("SHAP", "LIME"):
                reps = [shap_vector(code, shap_exp, x, k, seed=s) if method == "SHAP"
                        else lime_vector(lime_exp, clf, x, k, seed=s)
                        for s in C.STABILITY_SEEDS]
                pr = [rho(a, b) for a, b in combinations(reps, 2)]
                pj = [jaccard_topk(a, b) for a, b in combinations(reps, 2)]
                stab_rows.append({"model": code, "method": method, "obs": i,
                                  "true_class": m["y_stability"][i],
                                  "stability_rho": np.nanmean(pr),
                                  "stability_jaccard_top_k": float(np.mean(pj))})

    glob = pd.DataFrame(glob_rows)
    agree = pd.DataFrame(agree_rows)
    stab = pd.DataFrame(stab_rows)
    glob.to_csv(C.RESULTS_DIR / "explain_global_importance.csv", index=False)
    agree.to_csv(C.RESULTS_DIR / "explain_agreement.csv", index=False)
    stab.to_csv(C.RESULTS_DIR / "explain_stability.csv", index=False)

    summ = stab.groupby(["model", "method"]).agg(
        stability_rho_mean=("stability_rho", "mean"),
        stability_jaccard_mean=("stability_jaccard_top_k", "mean")).reset_index()
    a = agree.groupby("model").agg(agreement_rho_mean=("spearman_rho", "mean"),
                                   agreement_rho_median=("spearman_rho", "median"),
                                   agreement_jaccard_mean=("jaccard_top_k", "mean")).reset_index()
    summ = summ.merge(a, on="model")
    summ.to_csv(C.RESULTS_DIR / "explain_summary.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
