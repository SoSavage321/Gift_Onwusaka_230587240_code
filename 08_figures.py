"""Stage 8: figures and a fill-in sheet for the dissertation.

Writes PNG figures to results/figures/ and results/chapter4_values.md, which lists every
value that is highlighted as a placeholder in Chapter 4.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config as C
from common import ensure_dirs, load_json

plt.rcParams.update({"font.family": "serif", "font.size": 10, "figure.dpi": 150,
                     "axes.spines.top": False, "axes.spines.right": False})
NAMES = C.MODEL_NAMES
R = C.RESULTS_DIR


def save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIGURE_DIR / name, bbox_inches="tight")
    plt.close(fig)


def figures():
    dist = pd.read_csv(R / "class_distribution.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(dist.index, dist.rows_after_dedup, color="#4C72B0")
    ax.set_ylabel("Observations after duplicate removal")
    ax.tick_params(axis="x", rotation=45)
    for lab in ax.get_xticklabels():
        lab.set_ha("right")
    save(fig, "class_distribution.png")

    for code in C.PARAM_GRIDS:
        cm = pd.read_csv(R / f"confusion_{code}.csv", index_col=0)
        norm = cm.div(cm.sum(1).replace(0, 1), axis=0)
        fig, ax = plt.subplots(figsize=(6.4, 5.4))
        sns.heatmap(norm, annot=cm.values, fmt="d", cmap="Greys", cbar=False, ax=ax,
                    annot_kws={"size": 7})
        ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
        ax.set_title(f"{NAMES[code]} (test partition)")
        save(fig, f"confusion_{code}.png")

    eff = pd.read_csv(R / "efficiency_models.csv").set_index("model")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, col, lab in zip(axes, ["pipeline_kb", "latency_median_ms", "inference_peak_rss_mb"],
                            ["Model size (KB)", "Median latency (ms)", "Peak memory (MB)"]):
        ax.bar(eff.index, eff[col], color="#4C72B0")
        ax.set_title(lab)
    axes[2].axhline(C.MEMORY_LIMIT_MB, ls="--", c="k", lw=0.8)
    save(fig, "efficiency_models.png")

    ex = pd.read_csv(R / "efficiency_explanations.csv")
    piv = ex.pivot(index="model", columns="method", values="explanation_median_ms")
    fig, ax = plt.subplots(figsize=(6, 3.4))
    piv.plot.bar(ax=ax, color=["#4C72B0", "#C44E52"], rot=0, logy=True)
    ax.set_ylabel("Median explanation time (ms, log scale)")
    save(fig, "explanation_time.png")

    glob = pd.read_csv(R / "explain_global_importance.csv")
    for code in C.PARAM_GRIDS:
        d = glob[(glob.model == code) & (glob.method == "SHAP") & (glob["rank"] <= 10)]
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.barh(d.feature[::-1], d.mean_abs_attribution[::-1], color="#4C72B0")
        ax.set_xlabel("Mean |SHAP value| (predicted class)")
        ax.set_title(f"{NAMES[code]}: ten most influential features")
        save(fig, f"shap_global_{code}.png")


def values_sheet():
    du = load_json(R / "data_understanding.json")
    fs = load_json(R / "feature_selection.json")
    bp = load_json(R / "best_params.json")
    env = {}
    for f in ("environment_host.json", "environment_measurement.json"):
        if (R / f).exists():
            env[f] = load_json(R / f)
    lines = ["# Values for the highlighted placeholders in Chapter 4", ""]
    lines += ["## Section 4.2: environment", "```", json.dumps(env, indent=2), "```", ""]
    lines += ["## Section 4.3: data", f"- Traffic files: {du['n_files']} from {du['n_devices']} devices",
              f"- Raw observations: {du['rows_raw']:,}",
              f"- Exact duplicates removed: {du['duplicates_removed']:,} ({du['duplicates_removed_pct']:.2f}%)",
              f"- Observations after duplicate removal: {du['rows_after_dedup']:,}",
              f"- Features with missing values: {du['features_with_missing']} "
              f"(total missing cells {du['total_missing_values']:,}; non-finite {du['total_non_finite_values']:,})",
              f"- Largest-to-smallest class ratio: {du['imbalance_ratio_max_min']:.2f}",
              f"- Sample fraction: {du.get('sample_fraction')}  -> sample rows {du.get('sample_rows', 0):,}",
              f"- Train / validation / test rows: {du.get('train_rows', 0):,} / {du.get('val_rows', 0):,} / {du.get('test_rows', 0):,}",
              f"- Training rows after SMOTE: {du.get('train_rows_after_smote', 0):,}", ""]
    lines += ["## Section 4.4: feature selection", f"- Retained features: {fs['k_selected']}",
              "- " + ", ".join(fs["selected_features"]), ""]
    lines += ["## Section 4.5: selected hyperparameters"]
    for code, v in bp.items():
        lines.append(f"- {NAMES[code]}: {v['params']}  (CV Macro F1 {v['cv_f1_macro_mean']:.4f} "
                     f"+/- {v['cv_f1_macro_std']:.4f})")
    (R / "chapter4_values.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    ensure_dirs()
    figures()
    values_sheet()
    print("Figures in", C.FIGURE_DIR, "and fill-in sheet in", R / "chapter4_values.md")
