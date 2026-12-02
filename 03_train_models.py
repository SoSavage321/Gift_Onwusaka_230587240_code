"""Stage 3 (CRISP-DM modeling and evaluation of detection performance).

A. Feature-count selection (Section 3.6.4). Inside each of five stratified folds of the
   training partition: fit imputer and scaler on the training folds, fit one RFE path,
   then for every candidate feature count apply SMOTE to the training folds, fit the five
   classifiers with default settings and score the untouched validation fold.
B. Grid Search per classifier (Section 3.7.2) with the full leak-free pipeline
   impute -> scale -> RFE(k*) -> SMOTE -> classifier, scored by mean Macro F1.
C. Holdout validation check, then a single final evaluation on the test partition.
D. Serialization of a deployable pipeline per classifier, plus the shared explanation
   samples and backgrounds used in stage 5.
"""
from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from joblib import Memory
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler

import config as C
from common import (deployable_pipeline, ensure_dirs, load_json, load_split,
                    make_classifier, make_pipeline, make_rfe, save_json, set_seed)


def select_feature_count(X, y, cv):
    n_total = X.shape[1]
    lattice = {C.RFE_MIN_FEATURES + j * C.RFE_STEP for j in range(n_total)}
    cands = [k for k in C.RFE_CANDIDATES if k <= n_total and (k in lattice or k == n_total)]
    rows = []
    for fold, (tr, va) in enumerate(cv.split(X, y)):
        imp = SimpleImputer(strategy="median").fit(X.iloc[tr])
        sc = MinMaxScaler().fit(imp.transform(X.iloc[tr]))
        Xtr = sc.transform(imp.transform(X.iloc[tr]))
        Xva = sc.transform(imp.transform(X.iloc[va]))
        rfe = make_rfe(C.RFE_MIN_FEATURES).fit(Xtr, y[tr])
        for k in cands:
            j = (k - C.RFE_MIN_FEATURES) // C.RFE_STEP
            cols = rfe.ranking_ <= j + 1 if k < n_total else np.ones(n_total, bool)
            Xs, ys = SMOTE(k_neighbors=C.SMOTE_K_NEIGHBORS, random_state=C.SEED) \
                .fit_resample(Xtr[:, cols], y[tr])
            for code in C.PARAM_GRIDS:
                clf = make_classifier(code, n_jobs=-1).fit(Xs, ys)
                f1 = f1_score(y[va], clf.predict(Xva[:, cols]), average="macro")
                rows.append({"fold": fold, "k": k, "model": code, "f1_macro": f1})
                print(f"  fold {fold} k={k:<3} {code}: {f1:.4f}")
    res = pd.DataFrame(rows)
    per_k = res.groupby(["k", "fold"]).f1_macro.mean().groupby("k").agg(["mean", "std", "count"])
    per_k["se"] = per_k["std"] / np.sqrt(per_k["count"])
    best = per_k["mean"].idxmax()
    if C.RFE_SELECTION_RULE == "one_se":
        threshold = per_k.loc[best, "mean"] - per_k.loc[best, "se"]
        k_star = int(per_k.index[per_k["mean"] >= threshold].min())
    else:
        k_star = int(best)
    res.to_csv(C.RESULTS_DIR / "rfe_candidate_scores.csv", index=False)
    per_k.to_csv(C.RESULTS_DIR / "rfe_candidate_summary.csv")
    return k_star, per_k


def detection_metrics(y_true, y_pred, proba, classes):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "auc_roc_macro_ovr": roc_auc_score(y_true, proba, multi_class="ovr",
                                           average="macro", labels=classes),
    }


def stratified_indices(y, per_class, rng):
    idx = []
    for c in C.CLASSES:
        pool = np.flatnonzero(y == c)
        idx.extend(rng.choice(pool, size=min(per_class, len(pool)), replace=False))
    return np.array(idx)


def main() -> None:
    ensure_dirs()
    set_seed()
    Xtr, ytr = load_split("train")
    Xva, yva = load_split("val")
    Xte, yte = load_split("test")
    feature_names = list(Xtr.columns)
    cv = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.SEED)

    # ---------------- A. feature count
    print("A. Selecting the number of retained features ...")
    t0 = time.perf_counter()
    k_star, per_k = select_feature_count(Xtr, ytr, cv)
    print(per_k.to_string(), f"\nSelected k = {k_star} ({time.perf_counter() - t0:.0f}s)")

    # ---------------- B-D. grid search, validation, test, serialization
    memory = Memory(location=str(C.CACHE_DIR), verbose=0)
    best_params, detection_val, detection_test, train_times = {}, {}, {}, {}
    per_class_rows, support = [], None

    for code, grid in C.PARAM_GRIDS.items():
        print(f"B. Grid Search: {C.MODEL_NAMES[code]} ({np.prod([len(v) for v in grid.values()])} configurations)")
        pipe = make_pipeline(code, k_star, memory=memory, n_jobs=-1)
        gs = GridSearchCV(pipe, grid, scoring=C.PRIMARY_METRIC, cv=cv, refit=True,
                          n_jobs=C.GRID_N_JOBS, return_train_score=False)
        t0 = time.perf_counter()
        gs.fit(Xtr, ytr)
        search_s = time.perf_counter() - t0
        pd.DataFrame(gs.cv_results_).to_csv(C.RESULTS_DIR / f"grid_{code}.csv", index=False)
        best_params[code] = {"params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
                             "cv_f1_macro_mean": gs.best_score_,
                             "cv_f1_macro_std": float(gs.cv_results_["std_test_score"][gs.best_index_]),
                             "search_seconds": search_s,
                             "refit_seconds_unconstrained": gs.refit_time_}
        model = gs.best_estimator_
        sup = model.named_steps["rfe"].support_
        if support is None:
            support = sup
        elif not np.array_equal(support, sup):
            print("WARNING: RFE selected a different subset for", code)

        classes = list(model.classes_)
        # holdout validation (Section 3.5.5)
        detection_val[code] = detection_metrics(yva, model.predict(Xva), model.predict_proba(Xva), classes)
        # final test evaluation (run once, after every decision above is fixed)
        pred = model.predict(Xte)
        proba = model.predict_proba(Xte)
        detection_test[code] = detection_metrics(yte, pred, proba, classes)
        cm = confusion_matrix(yte, pred, labels=C.CLASSES)
        pd.DataFrame(cm, index=C.CLASSES, columns=C.CLASSES).to_csv(C.RESULTS_DIR / f"confusion_{code}.csv")
        rep = classification_report(yte, pred, labels=C.CLASSES, output_dict=True, zero_division=0)
        for c in C.CLASSES:
            per_class_rows.append({"model": code, "class": c, **rep[c]})

        deploy = deployable_pipeline(model)
        joblib.dump(deploy, C.ARTIFACT_DIR / f"model_{code}.joblib")
        print(f"   best {best_params[code]['params']}  val F1={detection_val[code]['f1_macro']:.4f}"
              f"  test F1={detection_test[code]['f1_macro']:.4f}")

    selected = [f for f, s in zip(feature_names, support) if s]
    save_json({"k_selected": k_star, "selected_features": selected,
               "rule": C.RFE_SELECTION_RULE, "candidates": C.RFE_CANDIDATES},
              C.RESULTS_DIR / "feature_selection.json")
    save_json(best_params, C.RESULTS_DIR / "best_params.json")
    pd.DataFrame(detection_val).T.to_csv(C.RESULTS_DIR / "detection_validation.csv")
    pd.DataFrame(detection_test).T.to_csv(C.RESULTS_DIR / "detection_test.csv")
    pd.DataFrame(per_class_rows).to_csv(C.RESULTS_DIR / "detection_per_class.csv", index=False)

    # ---------------- shared explanation material (Section 3.8)
    rng = np.random.default_rng(C.SEED)
    deploy = joblib.load(C.ARTIFACT_DIR / "model_DT.joblib")   # preprocessing is shared
    prep = lambda X: deploy.named_steps["select"].transform(
        deploy.named_steps["scale"].transform(deploy.named_steps["impute"].transform(X)))
    Xtr_t = prep(Xtr)
    exp_idx = stratified_indices(yte, C.EXPLAIN_PER_CLASS, rng)
    stab_idx = np.concatenate([exp_idx[np.flatnonzero(yte[exp_idx] == c)[:C.STABILITY_PER_CLASS]]
                               for c in C.CLASSES])
    lime_idx = stratified_indices(ytr, C.LIME_TRAINING_PER_CLASS, rng)
    shap_idx = stratified_indices(ytr, C.SHAP_BACKGROUND_PER_CLASS, rng)
    Xte_t = prep(Xte)
    # balanced training matrix, used to time classifier fitting under the constraint
    Xs, ys = SMOTE(k_neighbors=C.SMOTE_K_NEIGHBORS, random_state=C.SEED).fit_resample(Xtr_t, ytr)
    np.save(C.ARTIFACT_DIR / "train_resampled_X.npy", Xs)
    np.save(C.ARTIFACT_DIR / "train_resampled_y.npy", ys.astype(str))
    du = load_json(C.RESULTS_DIR / "data_understanding.json")
    du["train_rows_after_smote"] = int(len(ys))
    save_json(du, C.RESULTS_DIR / "data_understanding.json")
    np.savez(C.ARTIFACT_DIR / "explain_material.npz",
             X_explain=Xte_t[exp_idx], y_explain=yte[exp_idx], explain_idx=exp_idx,
             X_stability=Xte_t[stab_idx], y_stability=yte[stab_idx], stability_idx=stab_idx,
             X_lime_train=Xtr_t[lime_idx], X_shap_background=Xtr_t[shap_idx],
             X_test_t=Xte_t[:C.LATENCY_OBSERVATIONS + C.LATENCY_WARMUP],
             X_test_raw=Xte.iloc[:C.LATENCY_OBSERVATIONS + C.LATENCY_WARMUP].to_numpy(),
             feature_names=np.array(selected), class_names=np.array(C.CLASSES))
    print("Saved models, metrics and explanation material.")


if __name__ == "__main__":
    main()
