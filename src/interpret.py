"""Model interpretability, SHAP values, and feature importance analyses.

Owner: Sohan Prusty
Scope: Global and local explainability via SHAP (TreeSHAP, LinearExplainer),
       Permutation Importance, Logistic Regression coefficient log-odds interpretation,
       and single-borrower decision breakdown.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import sparse
from sklearn.inspection import permutation_importance


def _clean_feature_names(names: List[str]) -> List[str]:
    """Strip ColumnTransformer prefixes when doing so preserves uniqueness."""
    stripped: List[str] = []
    for name in names:
        if "__" in name:
            stripped.append(name.split("__", 1)[1])
        else:
            stripped.append(name)
    if len(set(stripped)) == len(stripped):
        return stripped
    return names


def _split_and_transform(
    pipeline: Any,
    X: pd.DataFrame,
) -> Tuple[pd.DataFrame, Any]:
    """Transform input features through all non-sampler pipeline steps and return (X_df, estimator)."""
    if not hasattr(pipeline, "steps"):
        X_arr = X.to_numpy() if isinstance(X, pd.DataFrame) else np.asarray(X)
        cols = list(X.columns) if isinstance(X, pd.DataFrame) else [f"feature_{i}" for i in range(X_arr.shape[1])]
        return pd.DataFrame(X_arr, columns=cols, index=getattr(X, "index", None)), pipeline

    X_curr: Any = X
    feature_names: List[str] = (
        list(X.columns)
        if isinstance(X, pd.DataFrame)
        else [f"feature_{i}" for i in range(np.asarray(X).shape[1])]
    )

    for _, step in pipeline.steps[:-1]:
        if step is None or step == "passthrough":
            continue
        # Skip resampling steps (e.g., SMOTE) during evaluation/explanation
        if not hasattr(step, "transform"):
            continue
        X_curr = step.transform(X_curr)
        if hasattr(step, "get_feature_names_out"):
            try:
                feature_names = [str(f) for f in step.get_feature_names_out(feature_names)]
            except (TypeError, ValueError):
                feature_names = [str(f) for f in step.get_feature_names_out()]
        elif hasattr(step, "get_support"):
            mask = step.get_support()
            feature_names = [f for f, keep in zip(feature_names, mask) if keep]

    if sparse.issparse(X_curr):
        X_curr = X_curr.toarray()
    X_arr = np.asarray(X_curr, dtype=float)

    clean_names = _clean_feature_names(feature_names)
    index = X.index if isinstance(X, pd.DataFrame) else None
    X_df = pd.DataFrame(X_arr, columns=clean_names, index=index)
    estimator = pipeline.steps[-1][1]
    return X_df, estimator


def _is_tree_estimator(estimator: Any) -> bool:
    """Detect tree-based scikit-learn estimators compatible with TreeExplainer."""
    cls_name = type(estimator).__name__.lower()
    if any(token in cls_name for token in ("forest", "tree", "gradientboosting", "xgb", "lgbm", "catboost")):
        return True
    return hasattr(estimator, "tree_") or (
        hasattr(estimator, "estimators_") and not hasattr(estimator, "coef_")
    )


def _normalize_binary_shap_output(
    shap_obj: Any,
    X_df: pd.DataFrame,
) -> shap.Explanation:
    """Normalize SHAP output across explainer types to a 2D positive-class Explanation."""
    if isinstance(shap_obj, shap.Explanation):
        values = np.asarray(shap_obj.values)
        base_values = np.asarray(shap_obj.base_values)
        if values.ndim == 3:
            values = values[:, :, 1]
            if base_values.ndim == 2:
                base_values = base_values[:, 1]
        elif values.ndim == 2 and base_values.ndim == 2 and base_values.shape[1] == 2:
            base_values = base_values[:, 1]
        if base_values.ndim == 0:
            base_values = np.full(len(X_df), float(base_values))
        elif base_values.ndim == 1 and len(base_values) == 1 and len(X_df) > 1:
            base_values = np.full(len(X_df), float(base_values[0]))
        return shap.Explanation(
            values=values,
            base_values=base_values,
            data=X_df.to_numpy(),
            feature_names=list(X_df.columns),
        )

    if isinstance(shap_obj, list):
        # Older SHAP versions return [class_0_array, class_1_array]
        values = np.asarray(shap_obj[1] if len(shap_obj) > 1 else shap_obj[0])
    else:
        values = np.asarray(shap_obj)
        if values.ndim == 3:
            values = values[:, :, 1]

    return shap.Explanation(
        values=values,
        base_values=np.zeros(len(X_df), dtype=float),
        data=X_df.to_numpy(),
        feature_names=list(X_df.columns),
    )


def _compute_shap_explanation(
    pipeline: Any,
    X: pd.DataFrame,
    background_data: Optional[pd.DataFrame] = None,
) -> shap.Explanation:
    """Compute a normalized SHAP Explanation for the positive class (credit_risk = 1)."""
    X_df, estimator = _split_and_transform(pipeline, X)

    if _is_tree_estimator(estimator):
        explainer = shap.TreeExplainer(estimator)
        raw_exp = explainer(X_df)
        return _normalize_binary_shap_output(raw_exp, X_df)

    if hasattr(estimator, "coef_") and hasattr(estimator, "intercept_"):
        if background_data is not None:
            bg_df, _ = _split_and_transform(pipeline, background_data)
        elif len(X_df) > 1:
            bg_df = X_df
        else:
            # Standardized/zero baseline fallback for single-row linear explanation
            bg_df = pd.DataFrame(
                np.zeros((1, X_df.shape[1]), dtype=float),
                columns=X_df.columns,
            )
        masker = shap.maskers.Independent(bg_df, max_samples=max(1, len(bg_df)))
        explainer = shap.LinearExplainer(estimator, masker)
        raw_exp = explainer(X_df)
        return _normalize_binary_shap_output(raw_exp, X_df)

    bg_for_kernel = X_df if background_data is None else _split_and_transform(pipeline, background_data)[0]
    if len(bg_for_kernel) > 100:
        bg_for_kernel = shap.sample(bg_for_kernel, 100, random_state=42)
    predict_fn = estimator.predict_proba if hasattr(estimator, "predict_proba") else estimator.predict
    explainer = shap.Explainer(predict_fn, bg_for_kernel)
    raw_exp = explainer(X_df)
    return _normalize_binary_shap_output(raw_exp, X_df)


def shap_summary(
    pipeline: Any,
    X: pd.DataFrame,
    plot_type: str = "dot",
    max_display: int = 15,
) -> Any:
    """Generate SHAP summary explanation for a fitted pipeline and feature matrix.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted model pipeline (with preprocessor and final estimator).
    X : pd.DataFrame
        Evaluation feature set.
    plot_type : {"dot", "bar"}, default="dot"
        SHAP summary plot visualization type.
    max_display : int, default=15
        Maximum number of top influential features to display.

    Returns
    -------
    explanation : Any
        Computed SHAP Explanation object for the positive class (Bad credit = 1).
    """
    if plot_type not in {"dot", "bar"}:
        raise ValueError(f"plot_type must be 'dot' or 'bar', got {plot_type!r}.")

    explanation = _compute_shap_explanation(pipeline, X)
    X_df = pd.DataFrame(explanation.data, columns=explanation.feature_names)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shap.summary_plot(
            explanation.values,
            X_df,
            plot_type=plot_type,
            max_display=max_display,
            show=False,
        )

    return explanation


def permutation_importance_report(
    pipeline: Any,
    X: pd.DataFrame,
    y: pd.Series,
    scoring: str = "roc_auc",
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute permutation feature importance on holdout validation data.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted model pipeline.
    X : pd.DataFrame
        Holdout validation features.
    y : pd.Series
        Validation target vector.
    scoring : str, default="roc_auc"
        Evaluation metric to assess score degradation upon column shuffling.
    n_repeats : int, default=10
        Number of times to permute each feature.
    random_state : int, default=42
        Seed for reproducibility.

    Returns
    -------
    report_df : pd.DataFrame
        DataFrame indexed by feature names with columns ['importance_mean', 'importance_std']
        sorted descending by mean importance.
    """
    result = permutation_importance(
        pipeline,
        X,
        y,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )

    feature_names = (
        list(X.columns)
        if isinstance(X, pd.DataFrame)
        else [f"feature_{i}" for i in range(X.shape[1])]
    )

    report_df = pd.DataFrame(
        {
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        },
        index=pd.Index(feature_names, name="feature"),
    ).sort_values("importance_mean", ascending=False)

    return report_df


def explain_prediction(
    pipeline: Any,
    sample: pd.Series,
) -> Any:
    """Explain an individual borrower's credit prediction using local feature contributions.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted model pipeline.
    sample : pd.Series
        Single applicant feature row (pd.Series or 1-row pd.DataFrame).

    Returns
    -------
    explanation : Any
        Single-sample SHAP Explanation object compatible with ``shap.plots.waterfall``.
    """
    if isinstance(sample, pd.Series):
        sample_df = sample.to_frame().T
        for col in sample_df.columns:
            if sample_df[col].dtype == object:
                try:
                    sample_df[col] = pd.to_numeric(sample_df[col])
                except (ValueError, TypeError):
                    pass
    elif isinstance(sample, pd.DataFrame):
        if len(sample) != 1:
            raise ValueError(f"Expected a single-row DataFrame, got {len(sample)} rows.")
        sample_df = sample.copy()
    else:
        raise TypeError("sample must be a pandas Series or single-row DataFrame.")

    explanation = _compute_shap_explanation(pipeline, sample_df)
    return explanation[0]


def extract_linear_coefficients(pipeline: Any) -> pd.DataFrame:
    """Extract log-odds coefficients and odds ratios from a fitted linear model pipeline."""
    X_dummy_cols: Optional[List[str]] = None
    estimator = pipeline
    feature_names: Optional[List[str]] = None

    if hasattr(pipeline, "steps"):
        estimator = pipeline.steps[-1][1]
        for _, step in pipeline.steps[:-1]:
            if step is None or step == "passthrough" or not hasattr(step, "transform"):
                continue
            if hasattr(step, "get_feature_names_out"):
                try:
                    feature_names = [str(f) for f in step.get_feature_names_out(X_dummy_cols)]
                except (TypeError, ValueError):
                    feature_names = [str(f) for f in step.get_feature_names_out()]
                X_dummy_cols = feature_names
            elif hasattr(step, "get_support") and feature_names is not None:
                mask = step.get_support()
                feature_names = [f for f, keep in zip(feature_names, mask) if keep]
                X_dummy_cols = feature_names

    if not hasattr(estimator, "coef_"):
        raise ValueError(f"Estimator {type(estimator).__name__} does not expose linear coefficients.")

    coefs = np.ravel(estimator.coef_)
    if feature_names is None or len(feature_names) != len(coefs):
        feature_names = [f"feature_{i}" for i in range(len(coefs))]
    else:
        feature_names = _clean_feature_names(feature_names)

    coef_df = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefs,
            "abs_coefficient": np.abs(coefs),
            "odds_ratio": np.exp(coefs),
        }
    ).sort_values("abs_coefficient", ascending=False).reset_index(drop=True)

    return coef_df


def get_local_contributions(
    explanation: shap.Explanation,
    top_n: int = 10,
) -> pd.DataFrame:
    """Convert a single-sample SHAP Explanation into a ranked contribution table."""
    values = np.asarray(explanation.values, dtype=float)
    data = np.asarray(explanation.data, dtype=float)
    names = list(explanation.feature_names)

    df = pd.DataFrame(
        {
            "feature": names,
            "feature_value": data,
            "shap_value": values,
            "abs_shap": np.abs(values),
            "direction": np.where(values >= 0, "Increases Risk (Bad)", "Decreases Risk (Good)"),
        }
    ).sort_values("abs_shap", ascending=False).head(top_n).reset_index(drop=True)

    return df
