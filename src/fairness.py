"""Algorithmic fairness audits, demographic parity, and bias mitigation.

Owner: Sohan Prusty
Scope: Auditing disparities across protected attributes (personal_status_sex,
       age, foreign_worker), evaluating approval rates by subgroup, detecting proxy
       variables, and comparing performance before and after sensitive attribute removal.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from src.data import CATEGORICAL_COLUMNS, NUMERICAL_COLUMNS, SENSITIVE_COLUMNS


def build_fallback_pipeline(
    model_name: str = "logistic_regression",
    class_weight: Optional[Any] = None,
    use_smote: bool = False,
    drop_sensitive: bool = False,
    drop_columns: Optional[Sequence[str]] = None,
    **model_params: Any,
) -> Any:
    """Build a leakage-safe pipeline using src.models.build_pipeline or a local fallback.

    Tries ``src.models.build_pipeline`` first when no custom ``drop_columns`` override
    is given. If teammate stubs raise ``NotImplementedError``, constructs a compatible
    leakage-safe ``ColumnTransformer`` + estimator pipeline locally.
    """
    if drop_columns is None:
        try:
            from src.models import build_pipeline

            return build_pipeline(
                model_name=model_name,
                class_weight=class_weight,
                use_smote=use_smote,
                drop_sensitive=drop_sensitive,
                **model_params,
            )
        except NotImplementedError:
            pass

    excluded = set(drop_columns or [])
    if drop_sensitive:
        excluded.update(SENSITIVE_COLUMNS)

    num_cols = [c for c in NUMERICAL_COLUMNS if c not in excluded]
    cat_cols = [c for c in CATEGORICAL_COLUMNS if c not in excluded]

    transformers = []
    if "credit_amount" in num_cols:
        other_num = [c for c in num_cols if c != "credit_amount"]
        log_pipe = Pipeline(
            steps=[
                ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("log_num", log_pipe, ["credit_amount"]))
        if other_num:
            transformers.append(("num", StandardScaler(), other_num))
    elif num_cols:
        transformers.append(("num", StandardScaler(), num_cols))

    if cat_cols:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    if model_name == "logistic_regression":
        params: Dict[str, Any] = {"max_iter": 1000, "random_state": 42}
        if class_weight is not None:
            params["class_weight"] = class_weight
        params.update(model_params)
        estimator = LogisticRegression(**params)
    elif model_name == "random_forest":
        params = {"n_estimators": 300, "random_state": 42, "n_jobs": 1}
        if class_weight is not None:
            params["class_weight"] = class_weight
        params.update(model_params)
        estimator = RandomForestClassifier(**params)
    elif model_name == "gradient_boosting":
        params = {"random_state": 42}
        if class_weight is not None:
            params["class_weight"] = class_weight
        params.update(model_params)
        estimator = HistGradientBoostingClassifier(**params)
    else:
        raise ValueError(
            f"Unsupported model_name {model_name!r}. "
            "Expected 'logistic_regression', 'random_forest', or 'gradient_boosting'."
        )

    if use_smote:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline

        return ImbPipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=42)),
                ("classifier", estimator),
            ]
        )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )


def approval_rate_by_group(
    y_pred: Union[np.ndarray, pd.Series],
    groups: Union[np.ndarray, pd.Series],
) -> pd.DataFrame:
    """Calculate credit approval rate (Predicted Class = 0, Good) across demographic groups.

    Parameters
    ----------
    y_pred : array-like of shape (n_samples,)
        Model predictions (1 = Bad / Rejected, 0 = Good / Approved).
    groups : array-like of shape (n_samples,)
        Categorical group identifier (e.g., sex, age bin, foreign worker status).

    Returns
    -------
    rates_df : pd.DataFrame
        Summary table containing group size, approval count, approval rate,
        demographic parity difference, and disparate impact ratio relative to
        the highest-approval reference group.
    """
    y_arr = np.asarray(y_pred)
    grp_series = pd.Series(groups, name="group")
    if len(y_arr) != len(grp_series):
        raise ValueError("y_pred and groups must have the same length.")
    if len(y_arr) == 0:
        raise ValueError("y_pred and groups must not be empty.")

    eval_df = pd.DataFrame(
        {
            "group": grp_series.values,
            "approved": (y_arr == 0).astype(int),
        }
    )

    summary = (
        eval_df.groupby("group", observed=True)["approved"]
        .agg(
            group_size="count",
            approval_count="sum",
            approval_rate="mean",
        )
    )
    summary["rejection_count"] = summary["group_size"] - summary["approval_count"]
    max_rate = float(summary["approval_rate"].max())
    summary["demographic_parity_diff"] = summary["approval_rate"] - max_rate
    if max_rate > 0:
        summary["disparate_impact_ratio"] = summary["approval_rate"] / max_rate
    else:
        summary["disparate_impact_ratio"] = 1.0
    summary["passes_80_rule"] = summary["disparate_impact_ratio"] >= 0.80

    return summary


def error_rate_disparities(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    groups: Union[np.ndarray, pd.Series],
) -> pd.DataFrame:
    """Compute subgroup approval, false positive, false negative, and equalized odds metrics."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    grp_series = pd.Series(groups, name="group")

    rows: List[Dict[str, Any]] = []
    for grp_val, idx in grp_series.groupby(grp_series, observed=True).groups.items():
        pos_idx = np.asarray(list(idx))
        yt_g = y_t[pos_idx]
        yp_g = y_p[pos_idx]
        tn, fp, fn, tp = confusion_matrix(yt_g, yp_g, labels=[0, 1]).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan
        fnr = fn / (fn + tp) if (fn + tp) > 0 else np.nan
        tpr = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        tnr = tn / (tn + fp) if (tn + fp) > 0 else np.nan
        rows.append(
            {
                "group": grp_val,
                "group_size": len(pos_idx),
                "actual_bad_rate": float(np.mean(yt_g == 1)),
                "approval_rate": float(np.mean(yp_g == 0)),
                "fpr": float(fpr),
                "fnr": float(fnr),
                "tpr": float(tpr),
                "tnr": float(tnr),
            }
        )

    df = pd.DataFrame(rows).set_index("group")
    df["fpr_diff_from_min"] = df["fpr"] - df["fpr"].min()
    df["fnr_diff_from_min"] = df["fnr"] - df["fnr"].min()
    df["equal_opportunity_diff"] = df["tpr"].max() - df["tpr"]
    return df


def _compute_expected_cost_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Return (avg_expected_cost, total_expected_cost) under the 5:1 German Credit cost matrix."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = float(5 * fn + 1 * fp)
    avg_cost = total_cost / len(y_true)
    return avg_cost, total_cost


def _age_bins(age_series: pd.Series) -> pd.Series:
    """Stratify continuous applicant age into standard fairness audit brackets."""
    return pd.cut(
        age_series,
        bins=[0, 25, 40, 60, 120],
        labels=["<=25", "26-40", "41-60", "60+"],
        right=True,
    )


def compare_with_without_sensitive(
    X: pd.DataFrame,
    y: pd.Series,
    sensitive_cols: Optional[List[str]] = None,
    model_name: str = "logistic_regression",
) -> pd.DataFrame:
    """Compare performance and fairness metrics between standard models and 'fairness-through-unawareness' models.

    Parameters
    ----------
    X : pd.DataFrame
        Full feature matrix.
    y : pd.Series
        Binary target vector.
    sensitive_cols : list of str, optional
        Sensitive columns to exclude (defaults to ['personal_status_sex', 'age', 'foreign_worker']).
    model_name : str, default="logistic_regression"
        Classifier architecture to evaluate.

    Returns
    -------
    comparison_df : pd.DataFrame
        Comparative table showing ROC-AUC, Expected Cost, and Group Approval disparities
        for the baseline model (with sensitive features) vs. the unaware model (without).
    """
    if sensitive_cols is None:
        cols_to_drop = list(SENSITIVE_COLUMNS)
    else:
        cols_to_drop = list(sensitive_cols)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_arr = np.asarray(y)

    baseline_pipe = build_fallback_pipeline(model_name=model_name, drop_sensitive=False)
    use_custom_drop = set(cols_to_drop) != set(SENSITIVE_COLUMNS)
    unaware_pipe = build_fallback_pipeline(
        model_name=model_name,
        drop_sensitive=not use_custom_drop,
        drop_columns=cols_to_drop if use_custom_drop else None,
    )

    configs = [
        ("Baseline (With Sensitive)", baseline_pipe),
        ("Unaware (Without Sensitive)", unaware_pipe),
    ]

    rows: List[Dict[str, Any]] = []
    for label, pipe in configs:
        y_proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)
        avg_cost, total_cost = _compute_expected_cost_metrics(y_arr, y_pred)

        row: Dict[str, Any] = {
            "model_variant": label,
            "model_name": model_name,
            "roc_auc": float(roc_auc_score(y_arr, y_proba)),
            "pr_auc": float(average_precision_score(y_arr, y_proba)),
            "balanced_accuracy": float(balanced_accuracy_score(y_arr, y_pred)),
            "expected_cost": avg_cost,
            "total_cost": total_cost,
            "overall_approval_rate": float(np.mean(y_pred == 0)),
        }

        audit_groups: Dict[str, pd.Series] = {}
        if "personal_status_sex" in X.columns:
            audit_groups["sex"] = X["personal_status_sex"]
        if "age" in X.columns:
            audit_groups["age_group"] = _age_bins(X["age"])
        if "foreign_worker" in X.columns:
            audit_groups["foreign_worker"] = X["foreign_worker"]

        for attr_key, grp_series in audit_groups.items():
            grp_df = approval_rate_by_group(y_pred, grp_series)
            row[f"{attr_key}_min_di_ratio"] = float(grp_df["disparate_impact_ratio"].min())
            row[f"{attr_key}_max_dp_gap"] = float(np.abs(grp_df["demographic_parity_diff"]).max())

        rows.append(row)

    return pd.DataFrame(rows).set_index("model_variant")


def _cramers_v_corrected(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    """Compute bias-corrected Cramér's V and chi-square p-value for two categorical series."""
    table = pd.crosstab(x, y)
    chi2, p_val, _, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    if n <= 1:
        return 0.0, float(p_val)
    phi2 = chi2 / n
    r, k = table.shape
    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    rcorr = r - ((r - 1) ** 2) / (n - 1)
    kcorr = k - ((k - 1) ** 2) / (n - 1)
    denom = min(kcorr - 1, rcorr - 1)
    if denom <= 0:
        return 0.0, float(p_val)
    return float(np.sqrt(phi2corr / denom)), float(p_val)


def _correlation_ratio(categories: pd.Series, values: pd.Series) -> tuple[float, float]:
    """Compute correlation ratio (eta) and Kruskal-Wallis p-value between categorical & numerical."""
    df_tmp = pd.DataFrame({"cat": categories, "val": pd.to_numeric(values)})
    grand_mean = df_tmp["val"].mean()
    groups = [grp["val"].to_numpy() for _, grp in df_tmp.groupby("cat", observed=True)]
    ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups if len(g) > 0)
    ss_total = float(np.sum((df_tmp["val"] - grand_mean) ** 2))
    eta = float(np.sqrt(ss_between / ss_total)) if ss_total > 0 else 0.0
    valid_groups = [g for g in groups if len(g) > 0]
    if len(valid_groups) >= 2:
        _, p_val = stats.kruskal(*valid_groups)
    else:
        p_val = 1.0
    return eta, float(p_val)


def audit_proxy_variables(
    X: pd.DataFrame,
    sensitive_col: str = "personal_status_sex",
) -> pd.DataFrame:
    """Identify potential proxy variables that exhibit high mutual information or correlation with protected attributes.

    Parameters
    ----------
    X : pd.DataFrame
        Full feature matrix.
    sensitive_col : str, default="personal_status_sex"
        Target protected feature to check for correlations / proxies.

    Returns
    -------
    proxy_df : pd.DataFrame
        Ranked list of remaining features and their association scores with the protected column.
    """
    if sensitive_col not in X.columns:
        raise ValueError(f"sensitive_col {sensitive_col!r} not found in DataFrame columns.")

    target_series = X[sensitive_col]
    target_is_numeric = pd.api.types.is_numeric_dtype(target_series)

    if target_is_numeric:
        y_mi = pd.to_numeric(target_series).to_numpy()
    else:
        y_mi = OrdinalEncoder().fit_transform(target_series.astype(str).to_frame()).ravel().astype(int)

    records: List[Dict[str, Any]] = []
    for col in X.columns:
        if col == sensitive_col:
            continue
        feat_series = X[col]
        feat_is_numeric = pd.api.types.is_numeric_dtype(feat_series)

        if feat_is_numeric:
            x_mi = pd.to_numeric(feat_series).to_numpy().reshape(-1, 1)
            discrete_flag = [False]
        else:
            x_mi = OrdinalEncoder().fit_transform(feat_series.astype(str).to_frame())
            discrete_flag = [True]

        if target_is_numeric:
            mi_val = float(
                mutual_info_regression(x_mi, y_mi, discrete_features=discrete_flag, random_state=42)[0]
            )
        else:
            mi_val = float(
                mutual_info_classif(x_mi, y_mi, discrete_features=discrete_flag, random_state=42)[0]
            )

        if not feat_is_numeric and not target_is_numeric:
            assoc_score, p_val = _cramers_v_corrected(feat_series, target_series)
            assoc_metric = "Cramers_V"
            feat_type = "categorical"
        elif feat_is_numeric and not target_is_numeric:
            assoc_score, p_val = _correlation_ratio(target_series, feat_series)
            assoc_metric = "Correlation_Ratio_Eta"
            feat_type = "numerical"
        elif not feat_is_numeric and target_is_numeric:
            assoc_score, p_val = _correlation_ratio(feat_series, target_series)
            assoc_metric = "Correlation_Ratio_Eta"
            feat_type = "categorical"
        else:
            rho, p_val = stats.spearmanr(pd.to_numeric(feat_series), pd.to_numeric(target_series))
            assoc_score = float(abs(rho)) if not np.isnan(rho) else 0.0
            p_val = float(p_val) if not np.isnan(p_val) else 1.0
            assoc_metric = "Abs_Spearman_Rho"
            feat_type = "numerical"

        records.append(
            {
                "feature": col,
                "feature_type": feat_type,
                "association_score": assoc_score,
                "association_metric": assoc_metric,
                "mutual_information": mi_val,
                "p_value": p_val,
            }
        )

    proxy_df = (
        pd.DataFrame(records)
        .sort_values(["association_score", "mutual_information"], ascending=[False, False])
        .reset_index(drop=True)
    )
    return proxy_df
