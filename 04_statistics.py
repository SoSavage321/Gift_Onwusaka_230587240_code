"""Stage 4: statistical comparison of Macro F1 (Section 3.11).

Friedman test across the five classifiers on paired cross-validation scores, then
Wilcoxon signed-rank post hoc tests with Holm correction, plus effect sizes
(Kendall's W for Friedman, matched-pairs rank-biserial r for Wilcoxon).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Memory
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

import config as C
from common import ensure_dirs, load_json, load_split, make_pipeline, save_json, set_seed


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def rank_biserial(a, b):
    d = np.asarray(a) - np.asarray(b)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def main() -> None:
    ensure_dirs()
    set_seed()
    X, y = load_split("train")
    k = load_json(C.RESULTS_DIR / "feature_selection.json")["k_selected"]
    best = load_json(C.RESULTS_DIR / "best_params.json")
    cv = RepeatedStratifiedKFold(n_splits=C.CV_FOLDS, n_repeats=C.STAT_CV_REPEATS,
                                 random_state=C.SEED)
    memory = Memory(location=str(C.CACHE_DIR), verbose=0)

    scores = {}
    for code in C.PARAM_GRIDS:
        pipe = make_pipeline(code, k, memory=memory, n_jobs=-1)
        pipe.set_params(**{f"clf__{p}": v for p, v in best[code]["params"].items()})
        scores[code] = cross_val_score(pipe, X, y, cv=cv, scoring=C.PRIMARY_METRIC)
        print(f"{code}: mean {scores[code].mean():.4f}  sd {scores[code].std(ddof=1):.4f}")
    df = pd.DataFrame(scores)
    df.index.name = "fold"
    df.to_csv(C.RESULTS_DIR / "stat_fold_scores.csv")

    n, kk = df.shape
    chi2, p = friedmanchisquare(*[df[c] for c in df.columns])
    kendall_w = chi2 / (n * (kk - 1))
    mean_ranks = df.rank(axis=1, ascending=False).mean().to_dict()

    pairs, raw_p = [], []
    for a, b in combinations(df.columns, 2):
        try:
            stat, pw = wilcoxon(df[a], df[b], zero_method="wilcox", alternative="two-sided")
        except ValueError:          # every paired difference is zero
            stat, pw = np.nan, 1.0
        pairs.append({"model_a": a, "model_b": b, "W": stat,
                      "mean_diff": float((df[a] - df[b]).mean()),
                      "rank_biserial_r": rank_biserial(df[a], df[b])})
        raw_p.append(pw)
    adj = holm(raw_p)
    for row, pr, pa in zip(pairs, raw_p, adj):
        row.update({"p_raw": pr, "p_holm": pa, "significant": bool(pa < C.ALPHA)})
    post = pd.DataFrame(pairs)
    post.to_csv(C.RESULTS_DIR / "stat_wilcoxon_holm.csv", index=False)

    summary = {"n_paired_scores": n, "friedman_chi2": chi2, "friedman_p": p,
               "kendall_w": kendall_w, "mean_ranks": mean_ranks,
               "friedman_significant": bool(p < C.ALPHA),
               "post_hoc_reported": bool(p < C.ALPHA)}
    save_json(summary, C.RESULTS_DIR / "stat_friedman.json")
    print(summary)
    print(post.to_string(index=False))


if __name__ == "__main__":
    main()
