# German Credit Risk Scoring: Final Project Report

## 1. Exploratory Data Analysis & Data Pipeline (Shubham Behri)

## 2. Preprocessing & Feature Selection (Amlan Kumar Pradhan)

## 3. Modeling, Evaluation & Cost-Sensitive Optimization (Rajeev)

### 3.1 Leakage-Safe Pipeline Architecture & Asymmetric Financial Cost Framework
All models are constructed via `build_pipeline()` (`src/models.py`), encapsulating `build_preprocessor()` (`src/preprocessing.py`), optional in-fold `SMOTE` oversampling via `imblearn.pipeline.Pipeline`, and one of three classifiers (`LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`). Repeated Stratified K-Fold cross-validation (`RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)`, 25 folds) via `cross_validate_model()` (`src/evaluation.py`) clones and fits independent transformers and resamplers on each training fold so validation folds remain strictly untouched.

Under the German Credit asymmetric cost matrix (`expected_cost()`, where False Negative = 5 and False Positive = 1):
- **Always Approve (All Good = 0)** achieves 70.0% accuracy but incurs **1.5000** expected cost per loan (**1,500** per 1,000 loans).
- **Always Reject (All Bad = 1)** incurs **0.7000** expected cost per loan (**700** per 1,000 loans), establishing a strict non-trivial cost ceiling of **0.7000**.

### 3.2 Baseline Benchmark Results (Default Threshold = 0.50, 5x5 Repeated Stratified CV)

| Model Configuration | ROC-AUC (Mean ± Std) | PR-AUC | Brier Score | Recall (Bad) | Expected Cost @ 0.50 | Cost / 1,000 Loans |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Logistic Regression (C=1.00)` | 0.7408 ± 0.0332 | 0.5387 | 0.1819 | 0.3540 | 1.0518 ± 0.0807 | 1,052 |
| `Logistic Regression (C=0.10)` | 0.7428 ± 0.0336 | 0.5350 | 0.1799 | 0.2887 | 1.1314 ± 0.0802 | 1,131 |
| `Random Forest (Default)` | 0.7885 ± 0.0275 | 0.6260 | 0.1655 | 0.3640 | 1.0042 ± 0.1165 | 1,004 |
| `Random Forest (max_depth=10, min_leaf=3)` | **0.7894 ± 0.0286** | 0.6234 | 0.1684 | 0.2707 | 1.1276 ± 0.1057 | 1,128 |
| `HistGradientBoosting (Default)` | 0.7763 ± 0.0317 | **0.6279** | 0.1774 | **0.4960** | **0.8438 ± 0.0927** | **844** |
| `HistGradientBoosting (lr=0.05, depth=4, l2=1.0)` | 0.7799 ± 0.0336 | 0.6086 | **0.1667** | 0.4133 | 0.9538 ± 0.0963 | 954 |

At the default `0.50` threshold, False Negatives account for **93.2%–97.0%** of total financial cost across regularized models, causing every baseline model to underperform the `0.7000` Always-Reject ceiling despite strong ranking quality (`ROC-AUC` up to `0.7894`).

### 3.3 Class Imbalance Mitigation & Leakage-Free Threshold Tuning
Comparing `class_weight`, in-fold `SMOTE`, and nested probability threshold tuning (`find_best_threshold()` with 5-fold inner OOF selection inside 5x5 outer CV) yields:

| Strategy & Architecture | ROC-AUC | Brier Score | Recall (Bad) | Expected Cost (Mean ± Std) | Cost / 1,000 Loans |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Random Forest (class_weight={0:1, 1:5})` | 0.7910 | 0.2305 | 0.8913 | **0.5144 ± 0.0643** | **514** |
| `Random Forest (Nested Tuned, mean t*=0.2238)` | **0.7894** | **0.1684** | 0.8927 | **0.5446 ± 0.0629** | **545** |
| `Gradient Boosting (class_weight={0:1, 1:5})` | 0.7718 | 0.2427 | 0.8653 | 0.5452 ± 0.0678 | 545 |
| `Gradient Boosting (Nested Tuned, mean t*=0.1652)` | 0.7754 | 0.1693 | **0.9000** | 0.5504 ± 0.0573 | 550 |
| `Logistic Regression (Nested Tuned, mean t*=0.1716)` | 0.7428 | 0.1799 | 0.9093 | 0.5748 ± 0.0475 | 575 |
| `Gradient Boosting (class_weight='balanced')` | 0.7735 | 0.1902 | 0.7293 | 0.6272 ± 0.0770 | 627 |
| `Random Forest (class_weight='balanced')` | 0.7911 | 0.1831 | 0.6820 | 0.6564 ± 0.0623 | 656 |
| `Logistic Regression (class_weight='balanced')` | 0.7444 | 0.2045 | 0.6793 | 0.6954 ± 0.0872 | 695 |
| `Logistic Regression (SMOTE, in-fold)` | 0.7402 | 0.2049 | 0.6687 | 0.7118 ± 0.0721 | 712 |
| `Gradient Boosting (SMOTE, in-fold)` | 0.7773 | 0.1734 | 0.5933 | 0.7556 ± 0.0964 | 756 |
| `Random Forest (SMOTE, in-fold)` | 0.7863 | 0.1704 | 0.5020 | 0.8536 ± 0.0893 | 854 |

- **Key Finding 1 — Threshold Tuning & Cost-Proportionate Weighting Cut Cost by ~50%**: Nested threshold tuning lowers Random Forest expected cost by **51.7%** (`1.1276` -> `0.5446`) and Gradient Boosting by **46.4%** (`1.0264` -> `0.5504`), with Gradient Boosting's empirical threshold (`0.1652`) converging on the theoretical Bayes cutoff $1 / (1 + 5) \approx 0.1667$. On the untouched 20% holdout test set (`n = 200`), threshold-tuned Gradient Boosting (`t* = 0.160`) and Random Forest (`t* = 0.245`) achieve **0.520** and **0.525** expected cost respectively.
- **Key Finding 2 — Class Weighting Outperforms SMOTE**: `class_weight` beats in-fold `SMOTE` on both cost and stability because SMOTE's 48-dimensional mixed continuous/one-hot interpolation blurs categorical boundaries and balances classes to `1:1` instead of `5:1`.
- **Key Finding 3 — Probability Calibration Advantage**: Post-hoc threshold tuning on unweighted Random Forest / Gradient Boosting matches cost-proportionate weighting while preserving calibrated probability scores (`Brier = 0.1684–0.1693` vs `0.2305–0.2427`), whereas `class_weight='balanced'` provides a practical volume-oriented operating point (`0.625` holdout cost with `55.5%` loan approval rate).
- **Supporting Figures**: [03_cv_stability_comparison.png](figures/03_cv_stability_comparison.png), [03_benchmark_roc_pr_cost.png](figures/03_benchmark_roc_pr_cost.png), [04_imbalance_strategy_comparison.png](figures/04_imbalance_strategy_comparison.png), [04_cost_curves_threshold.png](figures/04_cost_curves_threshold.png), and [04_final_operating_points.png](figures/04_final_operating_points.png).

## 4. Model Interpretability & Fairness Audit (Sohan Prusty)

## 5. Conclusions & Business Recommendations (Shared)
