"""Shared helpers: labels, file discovery, model factories, pipelines, I/O."""
from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path

import numpy as np

import config as C

# ---------------------------------------------------------------- reproducibility

def set_seed(seed: int = C.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def ensure_dirs() -> None:
    for d in (C.PROCESSED_DIR, C.ARTIFACT_DIR, C.RESULTS_DIR, C.FIGURE_DIR, C.CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)

# ---------------------------------------------------------------- N-BaIoT file layout
# The dataset is distributed in two layouts:
#   (a) flat files such as "1.benign.csv", "1.gafgyt.combo.csv", "1.mirai.udpplain.csv"
#   (b) device folders such as "Danmini_Doorbell/benign_traffic.csv",
#       "Danmini_Doorbell/gafgyt_attacks/combo.csv", ".../mirai_attacks/udpplain.csv"
# The label is inferred from the file path, so both layouts work.

_ATTACKS = {
    "gafgyt": ["combo", "junk", "scan", "tcp", "udp"],
    "mirai": ["ack", "scan", "syn", "udpplain", "udp"],   # udpplain before udp
}


def label_from_path(path: Path) -> str | None:
    p = str(path).lower().replace("\\", "/")
    name = path.name.lower()
    if "benign" in p:
        return "benign"
    family = "gafgyt" if ("gafgyt" in p or "bashlite" in p) else "mirai" if "mirai" in p else None
    if family is None:
        return None
    stem = re.sub(r"\.csv$", "", name)
    tokens = re.split(r"[._/\-\s]+", stem)
    for attack in _ATTACKS[family]:
        if attack in tokens:
            return f"{family}_{attack}"
    return None


def device_from_path(path: Path, root: Path) -> str:
    m = re.match(r"^(\d+)\.", path.name)
    if m:
        return f"device_{m.group(1)}"
    rel = path.relative_to(root)
    return rel.parts[0] if len(rel.parts) > 1 else "unknown"


def discover_files(root: Path = C.RAW_DIR) -> list[tuple[Path, str, str]]:
    files, unknown = [], []
    for path in sorted(root.rglob("*.csv")):
        if path.name.lower() in C.NON_TRAFFIC_FILES:
            continue
        label = label_from_path(path.relative_to(root))
        if label is None:
            unknown.append(str(path))
            continue
        files.append((path, label, device_from_path(path, root)))
    if unknown:
        # "scan" and "udp" exist in both botnets, so the family must be in the path.
        raise ValueError(
            "Cannot tell the class of these files. Extract gafgyt_attacks.rar into a folder "
            "called gafgyt_attacks and mirai_attacks.rar into mirai_attacks:\n  "
            + "\n  ".join(unknown[:10]))
    if not files:
        raise FileNotFoundError(
            f"No N-BaIoT CSV files found under {root}. Download the dataset from the UCI "
            "Machine Learning Repository and unzip it into data/raw/."
        )
    return files

# ---------------------------------------------------------------- models and pipelines

def make_classifier(code: str, n_jobs: int = 1):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.tree import DecisionTreeClassifier

    if code == "DT":
        return DecisionTreeClassifier(random_state=C.SEED)
    if code == "RF":
        return RandomForestClassifier(random_state=C.SEED, n_jobs=n_jobs)
    if code == "LR":
        return LogisticRegression(max_iter=1000, random_state=C.SEED)
    if code == "NB":
        return GaussianNB()
    if code == "GB":
        # Histogram-based gradient boosting: scikit-learn's gradient boosting
        # implementation that TreeSHAP supports for multiclass problems.
        # early_stopping=False keeps max_iter equal to the real ensemble size.
        return HistGradientBoostingClassifier(random_state=C.SEED, early_stopping=False)
    raise ValueError(code)


def make_rfe(n_features: int, n_jobs: int = -1):
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.feature_selection import RFE

    est = ExtraTreesClassifier(
        n_estimators=C.RFE_ESTIMATOR_TREES, random_state=C.SEED, n_jobs=n_jobs
    )
    return RFE(est, n_features_to_select=n_features, step=C.RFE_STEP)


def make_pipeline(code: str, n_features: int, memory=None, n_jobs: int = 1):
    """impute -> scale -> RFE -> SMOTE -> classifier (Table 3 order).

    imblearn's Pipeline applies SMOTE only during fit, so validation and test
    observations are never resampled.
    """
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import MinMaxScaler

    return Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", MinMaxScaler()),
            ("rfe", make_rfe(n_features, n_jobs=n_jobs)),
            ("smote", SMOTE(k_neighbors=C.SMOTE_K_NEIGHBORS, random_state=C.SEED)),
            ("clf", make_classifier(code, n_jobs=n_jobs)),
        ],
        memory=memory,
    )


class SelectColumns:
    """Applies a fixed boolean feature mask learned by RFE.

    The deployable model keeps only this mask instead of RFE's fitted ranking
    estimator, which inference never needs and which would inflate model size.
    """

    def __init__(self, support):
        self.support = np.asarray(support, dtype=bool)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
        return X[:, self.support]


def deployable_pipeline(fitted_pipe):
    """impute -> scale -> fixed column mask -> classifier (no RFE estimator, no SMOTE)."""
    from sklearn.pipeline import Pipeline

    return Pipeline([
        ("impute", fitted_pipe.named_steps["impute"]),
        ("scale", fitted_pipe.named_steps["scale"]),
        ("select", SelectColumns(fitted_pipe.named_steps["rfe"].support_)),
        ("clf", fitted_pipe.named_steps["clf"]),
    ])


def split_deployable(pipe):
    """(preprocess callable, classifier) from a deployable pipeline."""
    imp, sc, sel, clf = (pipe.named_steps[k] for k in ("impute", "scale", "select", "clf"))

    def preprocess(X):
        return sel.transform(sc.transform(imp.transform(X)))

    return preprocess, clf


def load_split(name: str):
    import pandas as pd

    df = pd.read_parquet(C.PROCESSED_DIR / f"{name}.parquet")
    y = df.pop("label").to_numpy()
    df = df.drop(columns=["device"], errors="ignore")
    return df, y


# ---------------------------------------------------------------- explainers (Section 3.8)

def load_material():
    m = np.load(C.ARTIFACT_DIR / "explain_material.npz", allow_pickle=True)
    return {k: m[k] for k in m.files}


def make_shap_explainer(code, clf, material):
    """TreeSHAP for DT/RF/GB, linear SHAP for LR, KernelSHAP for Gaussian NB."""
    import shap

    if code in ("DT", "RF", "GB"):
        return shap.TreeExplainer(clf)
    if code == "LR":
        bg = material["X_shap_background"]
        return shap.LinearExplainer(clf, shap.maskers.Independent(bg, max_samples=len(bg)))
    if code == "NB":
        bg = shap.kmeans(material["X_shap_background"], C.SHAP_KERNEL_BACKGROUND_CLUSTERS)
        return shap.KernelExplainer(clf.predict_proba, bg)
    raise ValueError(code)


def shap_vector(code, explainer, x, class_idx, seed=C.SEED):
    """SHAP attribution vector (n_features,) for one observation and one class."""
    x = np.asarray(x, dtype=float).reshape(1, -1)
    if code == "NB":
        np.random.seed(seed)
        vals = explainer.shap_values(x, nsamples=C.SHAP_KERNEL_NSAMPLES, silent=True)
    else:
        vals = explainer.shap_values(x)
    vals = np.asarray(vals)
    if vals.ndim == 3 and vals.shape[0] == 1:          # (1, features, classes)
        return vals[0, :, class_idx]
    if vals.ndim == 3:                                   # (classes, 1, features)
        return vals[class_idx, 0, :]
    return vals.reshape(-1)


def make_lime_explainer(material, seed=C.SEED):
    from lime.lime_tabular import LimeTabularExplainer

    return LimeTabularExplainer(
        training_data=material["X_lime_train"],
        feature_names=[str(f) for f in material["feature_names"]],
        class_names=[str(c) for c in material["class_names"]],
        mode="classification",
        discretize_continuous=C.LIME_DISCRETIZE,
        kernel_width=C.LIME_KERNEL_WIDTH,
        random_state=seed,
    )


def lime_vector(explainer, clf, x, class_idx, seed=C.SEED):
    """LIME weight vector (n_features,) for one observation and one class."""
    explainer.random_state = np.random.RandomState(seed)
    n = len(x)
    exp = explainer.explain_instance(
        np.asarray(x, dtype=float), clf.predict_proba, labels=(class_idx,),
        num_features=n, num_samples=C.LIME_NUM_SAMPLES)
    vec = np.zeros(n)
    for i, w in exp.as_map()[class_idx]:
        vec[i] = w
    return vec
