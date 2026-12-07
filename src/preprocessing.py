"""Data preprocessing pipelines and transformations for the German Credit Dataset.

Owner: Amlan Kumar Pradhan
Scope: Encoding categorical variables (One-Hot, Ordinal), scaling numerical features,
       applying log-transformations (e.g., credit_amount), and handling sensitive
       attribute exclusion via ColumnTransformer.
"""

from typing import List
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

from src.data import SENSITIVE_COLUMNS

ORDINAL_COLUMNS: List[str] = [
    "checking_account",
    "savings_account",
    "employment_duration",
]

ORDINAL_CATEGORIES: List[List[str]] = [
    ["A14", "A11", "A12", "A13"],          # checking_account
    ["A65", "A61", "A62", "A63", "A64"],   # savings_account
    ["A71", "A72", "A73", "A74", "A75"],   # employment_duration
]

NOMINAL_COLUMNS: List[str] = [
    "credit_history",
    "purpose",
    "personal_status_sex",
    "other_debtors",
    "property",
    "other_installment_plans",
    "housing",
    "job",
    "telephone",
    "foreign_worker",
]

LOG_NUMERICAL_COLUMNS: List[str] = ["credit_amount"]
ROBUST_NUMERICAL_COLUMNS: List[str] = ["duration_months", "age"]
STANDARD_NUMERICAL_COLUMNS: List[str] = [
    "installment_rate",
    "residence_since",
    "existing_credits",
    "people_liable",
]


def build_preprocessor(
    drop_sensitive: bool = False,
) -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer for preprocessing German Credit features.

    Parameters
    ----------
    drop_sensitive : bool, default=False
        If True, drops sensitive attributes:
        - personal_status_sex (Attribute 9)
        - age (Attribute 13)
        - foreign_worker (Attribute 20)
        from the feature set to evaluate fair/unaware models.

    Returns
    -------
    preprocessor : ColumnTransformer
        Configured transformer pipeline applying:
        - One-hot / ordinal encoding to categorical columns
        - Log transformation and standard/robust scaling to numerical columns
          (specifically log-transform for skewed credit_amount)
        - Column dropping if drop_sensitive is True.

    Notes
    -----
    All transformers must be stateful and fit strictly within cross-validation
    folds to prevent data leakage.
    """
    excluded = set(SENSITIVE_COLUMNS) if drop_sensitive else set()

    ordinal_cols = [c for c in ORDINAL_COLUMNS if c not in excluded]
    nominal_cols = [c for c in NOMINAL_COLUMNS if c not in excluded]
    log_num_cols = [c for c in LOG_NUMERICAL_COLUMNS if c not in excluded]
    robust_num_cols = [c for c in ROBUST_NUMERICAL_COLUMNS if c not in excluded]
    standard_num_cols = [c for c in STANDARD_NUMERICAL_COLUMNS if c not in excluded]

    ordinal_encoder = OrdinalEncoder(
        categories=ORDINAL_CATEGORIES,
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )
    onehot_encoder = OneHotEncoder(
        handle_unknown="ignore",
        drop="if_binary",
        sparse_output=False,
    )
    log_standard_pipe = Pipeline(
        steps=[
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )

    transformers = [
        ("ord", ordinal_encoder, ordinal_cols),
        ("nom", onehot_encoder, nominal_cols),
        ("log_num", log_standard_pipe, log_num_cols),
        ("rob_num", RobustScaler(), robust_num_cols),
        ("std_num", StandardScaler(), standard_num_cols),
    ]

    preprocessor = ColumnTransformer(
        transformers=[(name, trans, cols) for name, trans, cols in transformers if cols],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor
