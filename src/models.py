"""Model definition and end-to-end Pipeline factories.

Owner: Rajeev
Scope: Leakage-safe sklearn / imblearn Pipelines integrating preprocessing,
       optional SMOTE resampling, class weighting, and benchmark estimators
       (Logistic Regression, Random Forest, Gradient Boosting).
"""

from typing import Any, Dict, Optional
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor

_DEFAULT_MODEL_PARAMS: Dict[str, Dict[str, Any]] = {
    "logistic_regression": {"C": 1.0, "max_iter": 1000, "random_state": 42},
    "random_forest": {"n_estimators": 200, "random_state": 42, "n_jobs": -1},
    "gradient_boosting": {"max_iter": 100, "learning_rate": 0.1, "random_state": 42},
}

_ESTIMATOR_CLASSES: Dict[str, Any] = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": HistGradientBoostingClassifier,
}


def build_pipeline(
    model_name: str = "logistic_regression",
    class_weight: Optional[Any] = None,
    use_smote: bool = False,
    drop_sensitive: bool = False,
    **model_params: Any,
) -> Pipeline:
    """Build an end-to-end leakage-safe classification pipeline.

    Parameters
    ----------
    model_name : {"logistic_regression", "random_forest", "gradient_boosting"}, default="logistic_regression"
        Classifier architecture to instantiate.
    class_weight : dict, "balanced", or None, default=None
        Class weight configuration passed to estimators that support it.
    use_smote : bool, default=False
        If True, includes SMOTE oversampling within an imblearn Pipeline
        so resampling is executed strictly on training folds.
    drop_sensitive : bool, default=False
        Whether to drop sensitive attributes (sex, age, foreign worker) in the preprocessor.
    **model_params : Any
        Additional keyword arguments forwarded to the estimator constructor.

    Returns
    -------
    pipeline : Pipeline
        Complete end-to-end scikit-learn or imblearn Pipeline comprising:
        1. Preprocessing (`build_preprocessor`)
        2. Optional Resampling (SMOTE if use_smote is True)
        3. Classifier (LogisticRegression, RandomForestClassifier, or HistGradientBoostingClassifier)

    Notes
    -----
    If use_smote is True, an imbalanced-learn Pipeline (`imblearn.pipeline.Pipeline`)
    must be returned to properly handle resamplers during cross-validation.
    """
    if model_name not in _ESTIMATOR_CLASSES:
        valid_names = ", ".join(sorted(_ESTIMATOR_CLASSES.keys()))
        raise ValueError(f"Unsupported model_name '{model_name}'. Choose from: {valid_names}.")

    preprocessor = build_preprocessor(drop_sensitive=drop_sensitive)

    estimator_cls = _ESTIMATOR_CLASSES[model_name]
    params: Dict[str, Any] = {**_DEFAULT_MODEL_PARAMS[model_name], **model_params}
    if class_weight is not None and "class_weight" not in model_params:
        params["class_weight"] = class_weight

    classifier = estimator_cls(**params)

    steps = [("preprocessor", preprocessor)]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=params.get("random_state", 42))))
        steps.append(("classifier", classifier))
        return ImbPipeline(steps=steps)

    steps.append(("classifier", classifier))
    return Pipeline(steps=steps)
