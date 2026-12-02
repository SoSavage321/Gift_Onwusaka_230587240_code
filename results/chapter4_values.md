# Values for the highlighted placeholders in Chapter 4

## Section 4.2: environment
```
{
  "environment_host.json": {
    "processor": "Intel(R) Xeon(R) CPU @ 2.20GHz",
    "physical_cores": 1,
    "logical_processors": 2,
    "cpus_available_to_process": 2,
    "installed_memory_gb": 12.67,
    "cgroup_memory_limit_mb": null,
    "os": "Linux 6.6.159+",
    "os_version": "#1 SMP Thu Oct 22 03:07:54 UTC 2026",
    "python": "3.13.18",
    "packages": {
      "numpy": "2.4.6",
      "pandas": "2.2.3",
      "scikit-learn": "1.6.1",
      "imbalanced-learn": "0.14.2",
      "shap": "0.54.1",
      "lime": "0.2.0.1",
      "scipy": "1.16.3",
      "matplotlib": "3.10.0",
      "seaborn": "0.13.2",
      "joblib": "1.6.0",
      "psutil": "5.9.5",
      "pyarrow": "23.0.1"
    }
  },
  "environment_measurement.json": {
    "processor": "Intel(R) Xeon(R) CPU @ 2.20GHz",
    "physical_cores": 1,
    "logical_processors": 2,
    "cpus_available_to_process": 2,
    "installed_memory_gb": 12.67,
    "cgroup_memory_limit_mb": null,
    "os": "Linux 6.6.159+",
    "os_version": "#1 SMP Thu Oct 22 03:07:54 UTC 2026",
    "python": "3.13.18",
    "packages": {
      "numpy": "2.4.6",
      "pandas": "2.2.3",
      "scikit-learn": "1.6.1",
      "imbalanced-learn": "0.14.2",
      "shap": "0.54.1",
      "lime": "0.2.0.1",
      "scipy": "1.16.3",
      "matplotlib": "3.10.0",
      "seaborn": "0.13.2",
      "joblib": "1.6.0",
      "psutil": "5.9.5",
      "pyarrow": "23.0.1"
    }
  }
}
```

## Section 4.3: data
- Traffic files: 89 from 9 devices
- Raw observations: 7,062,606
- Exact duplicates removed: 4,579,930 (64.85%)
- Observations after duplicate removal: 2,482,676
- Features with missing values: 0 (total missing cells 0; non-finite 0)
- Largest-to-smallest class ratio: 17.88
- Sample fraction: 0.05  -> sample rows 124,135
- Train / validation / test rows: 86,894 / 18,620 / 18,621
- Training rows after SMOTE: 214,049

## Section 4.4: feature selection
- Retained features: 40
- MI_dir_L5_weight, MI_dir_L3_weight, MI_dir_L3_mean, MI_dir_L1_weight, MI_dir_L1_variance, MI_dir_L0.1_weight, MI_dir_L0.1_mean, MI_dir_L0.1_variance, MI_dir_L0.01_weight, MI_dir_L0.01_mean, MI_dir_L0.01_variance, H_L5_weight, H_L3_weight, H_L3_mean, H_L1_weight, H_L1_mean, H_L1_variance, H_L0.1_weight, H_L0.1_mean, H_L0.1_variance, H_L0.01_weight, H_L0.01_mean, H_L0.01_variance, HH_L3_magnitude, HH_L1_mean, HH_L1_magnitude, HH_L0.1_weight, HH_L0.1_magnitude, HH_L0.01_mean, HH_L0.01_magnitude, HH_jit_L5_mean, HH_jit_L3_mean, HH_jit_L1_weight, HH_jit_L1_mean, HH_jit_L0.1_mean, HH_jit_L0.01_mean, HpHp_L3_weight, HpHp_L1_weight, HpHp_L0.1_weight, HpHp_L0.01_weight

## Section 4.5: selected hyperparameters
- Decision Tree: {'criterion': 'entropy', 'max_depth': 20, 'min_samples_leaf': 5}  (CV Macro F1 0.9864 +/- 0.0026)
- Random Forest: {'max_depth': 20, 'max_features': 'log2', 'n_estimators': 50}  (CV Macro F1 0.9880 +/- 0.0024)
- Logistic Regression: {'C': 10.0, 'solver': 'saga'}  (CV Macro F1 0.7776 +/- 0.0039)
- Naive Bayes: {'var_smoothing': 1e-09}  (CV Macro F1 0.7403 +/- 0.0081)
- Gradient Boosting: {'learning_rate': 0.1, 'max_depth': 5, 'max_iter': 200}  (CV Macro F1 0.9976 +/- 0.0007)