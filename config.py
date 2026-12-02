"""Central configuration for the N-BaIoT lightweight explainable ML experiment.

Every value that Chapter 3 says is "fixed before comparative evaluation" lives here,
so the whole experiment can be reproduced from this one file plus the code.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
RAW_DIR = Path(os.environ.get("NBAIOT_RAW_DIR", ROOT / "data" / "raw"))            # put the unzipped N-BaIoT CSV files here
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "artifacts"          # serialized models, backgrounds, samples
RESULTS_DIR = ROOT / "results"             # CSV / JSON outputs used in Chapters 4 and 5
FIGURE_DIR = RESULTS_DIR / "figures"
CACHE_DIR = ROOT / ".cache"                # joblib cache for cross-validation transformers

# ---------------------------------------------------------------- reproducibility
SEED = 42

# ---------------------------------------------------------------- data
# Files that ship with N-BaIoT but are not traffic data.
NON_TRAFFIC_FILES = {"features.csv", "device_info.csv", "data_summary.csv", "demonstrate_structure.csv"}

# Eleven target classes (benign + 5 BASHLITE/Gafgyt + 5 Mirai).
CLASSES = [
    "benign",
    "gafgyt_combo", "gafgyt_junk", "gafgyt_scan", "gafgyt_tcp", "gafgyt_udp",
    "mirai_ack", "mirai_scan", "mirai_syn", "mirai_udp", "mirai_udpplain",
]

# The full deduplicated N-BaIoT dataset has roughly seven million rows. Running Grid
# Search with RFE and SMOTE inside every fold on all of it is not feasible on a personal
# computer, so a stratified random sample is drawn AFTER global duplicate removal.
# Sampling is proportional within every class, so the original class imbalance is kept
# and SMOTE still has a real job to do. Set to 1.0 to use the full dataset.
SAMPLE_FRACTION = float(os.environ.get("NBAIOT_SAMPLE_FRACTION", 0.05))

CHUNK_SIZE = 200_000                       # rows read per chunk when streaming the CSVs
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15

# ---------------------------------------------------------------- model development
CV_FOLDS = 5
PRIMARY_METRIC = "f1_macro"

# Feature selection (RFE). Candidate counts sit on the elimination lattice
# RFE_MIN_FEATURES + k * RFE_STEP so one RFE path per fold can serve every candidate.
RFE_STEP = 5
RFE_MIN_FEATURES = 10
RFE_CANDIDATES = [10, 15, 20, 30, 40, 60, 115]
RFE_ESTIMATOR_TREES = 50                   # ExtraTrees used only to rank features
# Parsimony rule for the feature count: the smallest candidate whose mean CV Macro F1
# (averaged over the five default classifiers) is within one standard error of the best.
RFE_SELECTION_RULE = "one_se"              # or "max" for plain argmax
GRID_N_JOBS = 1                            # Grid Search workers (models parallelize inside)

SMOTE_K_NEIGHBORS = 5

# Hyperparameter search spaces (bounded on purpose: Section 3.7.2).
PARAM_GRIDS = {
    "DT": {
        "clf__max_depth": [10, 20, None],
        "clf__min_samples_leaf": [1, 5],
        "clf__criterion": ["gini", "entropy"],
    },
    "RF": {
        "clf__n_estimators": [50, 100],
        "clf__max_depth": [10, 20],
        "clf__max_features": ["sqrt", "log2"],
    },
    "LR": {
        "clf__C": [0.1, 1.0, 10.0],
        "clf__solver": ["lbfgs", "saga"],
    },
    "NB": {
        "clf__var_smoothing": [1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5],
    },
    "GB": {
        "clf__learning_rate": [0.05, 0.1],
        "clf__max_iter": [100, 200],
        "clf__max_depth": [5, 10],
    },
}
MODEL_NAMES = {
    "DT": "Decision Tree",
    "RF": "Random Forest",
    "LR": "Logistic Regression",
    "NB": "Naive Bayes",
    "GB": "Gradient Boosting",
}

# ---------------------------------------------------------------- statistics
# With only five paired scores the exact two-sided Wilcoxon test cannot go below
# p = 0.0625, so post hoc tests could never reach alpha = 0.05. Repeating the
# stratified five-fold procedure twice gives ten paired scores per classifier.
STAT_CV_REPEATS = 2
ALPHA = 0.05

# ---------------------------------------------------------------- explainability
EXPLAIN_PER_CLASS = 10                     # 11 classes x 10 = 110 test observations
STABILITY_PER_CLASS = 3                    # 33 observations used for repeated explanations
STABILITY_REPEATS = 10                     # explanation repeats per observation
STABILITY_SEEDS = [SEED + i for i in range(STABILITY_REPEATS)]
TOP_K_STABILITY = 5                        # top-k features compared with Jaccard similarity

SHAP_BACKGROUND_PER_CLASS = 20            # 220 training rows as SHAP background data
SHAP_KERNEL_BACKGROUND_CLUSTERS = 20       # k-means summary for KernelExplainer
SHAP_KERNEL_NSAMPLES = 500                 # coalition samples per KernelSHAP explanation

LIME_TRAINING_PER_CLASS = 500             # 5,500 training rows LIME learns feature statistics from
LIME_NUM_SAMPLES = 5_000                   # perturbations per explanation
LIME_KERNEL_WIDTH = None                   # None = library default 0.75 * sqrt(n_features)
LIME_DISCRETIZE = True                     # library default (quartile discretizer)

# ---------------------------------------------------------------- efficiency
CPU_CORES = 1
MEMORY_LIMIT_MB = 512
LATENCY_OBSERVATIONS = 1_000               # single-row predictions timed per model
LATENCY_WARMUP = 50
EXPLAIN_TIMING_INSTANCES = 33              # instances timed per explanation configuration
EFFICIENCY_REPEATS = 3                     # each constrained run is repeated and averaged
