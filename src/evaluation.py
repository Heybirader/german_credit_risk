"""Model evaluation, expected-cost metrics, and threshold tuning.

Owner: Rajeev
Scope: Financial asymmetric cost matrix evaluation (FN=5, FP=1), repeated
       stratified cross-validation, threshold optimization, and comparison tables.
"""

from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    get_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold

COST_FN: float = 5.0
COST_FP: float = 1.0


def _to_1d_int_array(values: Union[np.ndarray, pd.Series], name: str) -> np.ndarray:
    """Convert binary label input to a validated 1D integer NumPy array."""
    arr = np.asarray(values).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    return arr.astype(int)


def _extract_positive_proba(y_proba: Union[np.ndarray, pd.Series]) -> np.ndarray:
    """Extract 1D positive-class probabilities from 1D or 2D probability outputs."""
    arr = np.asarray(y_proba, dtype=float)
    if arr.ndim == 2:
        if arr.shape[1] < 2:
            raise ValueError("2D y_proba must have at least two columns.")
        arr = arr[:, 1]
    elif arr.ndim != 1:
        raise ValueError("y_proba must be a 1D or 2D array.")
    if arr.size == 0:
        raise ValueError("y_proba must not be empty.")
    return arr


def expected_cost(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
) -> float:
    """Calculate the average expected cost under the asymmetric German Credit cost matrix.

    Cost Matrix Specification (where 1 = Bad credit, 0 = Good credit):
    - True Negative (Pred=0, Actual=0): Cost = 0
    - True Positive (Pred=1, Actual=1): Cost = 0
    - False Positive (Pred=1, Actual=0): Cost = 1 (denying credit to good borrower)
    - False Negative (Pred=0, Actual=1): Cost = 5 (granting credit to defaulting borrower)

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth binary labels (1 = Bad, 0 = Good).
    y_pred : array-like of shape (n_samples,)
        Predicted binary labels (1 = Bad, 0 = Good).

    Returns
    -------
    cost : float
        Average expected financial cost per applicant: (5 * FN + 1 * FP) / n_samples.
    """
    y_true_arr = _to_1d_int_array(y_true, "y_true")
    y_pred_arr = _to_1d_int_array(y_pred, "y_pred")
    if y_true_arr.shape[0] != y_pred_arr.shape[0]:
        raise ValueError(
            f"Length mismatch between y_true ({y_true_arr.shape[0]}) and y_pred ({y_pred_arr.shape[0]})."
        )

    _, fp, fn, _ = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()
    total_cost = COST_FN * float(fn) + COST_FP * float(fp)
    return total_cost / float(y_true_arr.shape[0])


def cross_validate_model(
    pipeline: Any,
    X: pd.DataFrame,
    y: pd.Series,
    cv: Optional[Any] = None,
    scoring: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Perform leakage-safe repeated stratified cross-validation on a model pipeline.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted or un-fitted scikit-learn / imblearn Pipeline.
    X : pd.DataFrame
        Input feature matrix (n_samples, n_features).
    y : pd.Series
        Binary target vector (n_samples,).
    cv : cross-validation generator or int, default=None
        Cross-validation splitting strategy (defaults to
        RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)).
    scoring : dict, optional
        Dictionary of additional custom scoring callables or metric names.

    Returns
    -------
    results : dict
        Aggregated cross-validation metrics, including mean and standard deviations
        for ROC-AUC, PR-AUC, Brier score, balanced accuracy, F1, precision, recall,
        and expected cost, alongside per-fold score arrays and out-of-fold predictions.
    """
    if cv is None:
        cv_splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    elif isinstance(cv, int):
        cv_splitter = RepeatedStratifiedKFold(n_splits=cv, n_repeats=5, random_state=42)
    else:
        cv_splitter = cv

    y_series = pd.Series(y).reset_index(drop=True)
    X_reset = X.reset_index(drop=True) if isinstance(X, pd.DataFrame) else X

    metric_names: List[str] = [
        "roc_auc",
        "pr_auc",
        "brier_score",
        "balanced_accuracy",
        "f1",
        "precision",
        "recall",
        "expected_cost",
    ]
    custom_names = list(scoring.keys()) if scoring else []
    fold_scores: Dict[str, List[float]] = {name: [] for name in metric_names + custom_names}

    oof_true_list: List[np.ndarray] = []
    oof_proba_list: List[np.ndarray] = []
    oof_pred_list: List[np.ndarray] = []

    for train_idx, val_idx in cv_splitter.split(X_reset, y_series):
        X_train = X_reset.iloc[train_idx] if isinstance(X_reset, pd.DataFrame) else X_reset[train_idx]
        X_val = X_reset.iloc[val_idx] if isinstance(X_reset, pd.DataFrame) else X_reset[val_idx]
        y_train = y_series.iloc[train_idx]
        y_val = y_series.iloc[val_idx]

        fold_estimator = clone(pipeline)
        fold_estimator.fit(X_train, y_train)

        if hasattr(fold_estimator, "predict_proba"):
            y_proba = fold_estimator.predict_proba(X_val)[:, 1]
        elif hasattr(fold_estimator, "decision_function"):
            scores = fold_estimator.decision_function(X_val)
            y_proba = 1.0 / (1.0 + np.exp(-scores))
        else:
            y_proba = fold_estimator.predict(X_val).astype(float)

        y_pred = fold_estimator.predict(X_val).astype(int)
        y_val_arr = y_val.to_numpy(dtype=int)

        fold_scores["roc_auc"].append(float(roc_auc_score(y_val_arr, y_proba)))
        fold_scores["pr_auc"].append(float(average_precision_score(y_val_arr, y_proba)))
        fold_scores["brier_score"].append(float(brier_score_loss(y_val_arr, y_proba)))
        fold_scores["balanced_accuracy"].append(float(balanced_accuracy_score(y_val_arr, y_pred)))
        fold_scores["f1"].append(float(f1_score(y_val_arr, y_pred, zero_division=0)))
        fold_scores["precision"].append(float(precision_score(y_val_arr, y_pred, zero_division=0)))
        fold_scores["recall"].append(float(recall_score(y_val_arr, y_pred, zero_division=0)))
        fold_scores["expected_cost"].append(expected_cost(y_val_arr, y_pred))

        if scoring:
            for name, scorer in scoring.items():
                if isinstance(scorer, str):
                    val = float(get_scorer(scorer)(fold_estimator, X_val, y_val_arr))
                else:
                    try:
                        val = float(scorer(fold_estimator, X_val, y_val_arr))
                    except TypeError:
                        val = float(scorer(y_val_arr, y_pred))
                fold_scores[name].append(val)

        oof_true_list.append(y_val_arr)
        oof_proba_list.append(np.asarray(y_proba, dtype=float))
        oof_pred_list.append(y_pred)

    results: Dict[str, Any] = {"n_folds": len(oof_true_list)}
    for name, vals in fold_scores.items():
        arr = np.asarray(vals, dtype=float)
        results[f"{name}_mean"] = float(np.mean(arr))
        results[f"{name}_std"] = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        results[f"{name}_scores"] = arr

    results["oof_y_true"] = np.concatenate(oof_true_list)
    results["oof_y_proba"] = np.concatenate(oof_proba_list)
    results["oof_y_pred"] = np.concatenate(oof_pred_list)
    return results


def find_best_threshold(
    y_true: Union[np.ndarray, pd.Series],
    y_proba: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> float:
    """Find the optimal probability decision threshold minimizing the expected financial cost.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth binary labels (1 = Bad, 0 = Good).
    y_proba : array-like of shape (n_samples,)
        Predicted probabilities of positive class (Bad = 1).
    thresholds : array-like, optional
        Candidate probability thresholds to sweep (default: np.linspace(0.01, 0.99, 100)).

    Returns
    -------
    best_threshold : float
        Decision threshold value that minimizes the asymmetric expected cost.
    """
    y_true_arr = _to_1d_int_array(y_true, "y_true")
    y_proba_arr = _extract_positive_proba(y_proba)
    if y_true_arr.shape[0] != y_proba_arr.shape[0]:
        raise ValueError(
            f"Length mismatch between y_true ({y_true_arr.shape[0]}) and y_proba ({y_proba_arr.shape[0]})."
        )

    candidate_thresholds = (
        np.linspace(0.01, 0.99, 100)
        if thresholds is None
        else np.asarray(thresholds, dtype=float).ravel()
    )
    if candidate_thresholds.size == 0:
        raise ValueError("thresholds must not be empty.")

    costs = np.array(
        [expected_cost(y_true_arr, (y_proba_arr >= t).astype(int)) for t in candidate_thresholds],
        dtype=float,
    )
    best_idx = int(np.argmin(costs))
    return float(candidate_thresholds[best_idx])


def compute_threshold_curve(
    y_true: Union[np.ndarray, pd.Series],
    y_proba: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Compute cost and classification metrics across a grid of probability thresholds."""
    y_true_arr = _to_1d_int_array(y_true, "y_true")
    y_proba_arr = _extract_positive_proba(y_proba)
    candidate_thresholds = (
        np.linspace(0.01, 0.99, 100)
        if thresholds is None
        else np.asarray(thresholds, dtype=float).ravel()
    )

    rows = []
    n_samples = len(y_true_arr)
    for thresh in candidate_thresholds:
        y_pred = (y_proba_arr >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
        total_cost = COST_FN * float(fn) + COST_FP * float(fp)
        rows.append(
            {
                "threshold": float(thresh),
                "expected_cost": total_cost / float(n_samples),
                "total_cost": total_cost,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, y_pred)),
                "approval_rate": float(np.mean(y_pred == 0)),
            }
        )
    return pd.DataFrame(rows)


def summarize_cv_results(results_by_model: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Create a unified benchmark comparison table from cross_validate_model outputs."""
    rows = []
    for model_label, res in results_by_model.items():
        rows.append(
            {
                "Model": model_label,
                "ROC_AUC_Mean": round(res["roc_auc_mean"], 4),
                "ROC_AUC_Std": round(res["roc_auc_std"], 4),
                "PR_AUC_Mean": round(res["pr_auc_mean"], 4),
                "PR_AUC_Std": round(res["pr_auc_std"], 4),
                "Brier_Mean": round(res["brier_score_mean"], 4),
                "Balanced_Acc_Mean": round(res["balanced_accuracy_mean"], 4),
                "F1_Mean": round(res["f1_mean"], 4),
                "Recall_Bad_Mean": round(res["recall_mean"], 4),
                "Precision_Bad_Mean": round(res["precision_mean"], 4),
                "Expected_Cost_Mean": round(res["expected_cost_mean"], 4),
                "Expected_Cost_Std": round(res["expected_cost_std"], 4),
            }
        )
    return pd.DataFrame(rows).sort_values(by="Expected_Cost_Mean", ascending=True).reset_index(drop=True)
