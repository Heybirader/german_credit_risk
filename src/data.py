"""Data loading and schema definitions for the UCI German Credit Dataset.

Owner: Shubham Behri
Scope: Loading raw space-separated dataset with standardized column names,
       re-coding labels (BAD = 1, GOOD = 0), and returning feature matrix X
       and target series y.
"""

from pathlib import Path
from typing import List, Optional, Tuple, Union
import pandas as pd

# The 20 attribute names defined in german.doc + "credit_risk"
COLUMN_NAMES: list[str] = [
    "checking_account",         # Attribute 1: Status of existing checking account (categorical)
    "duration_months",          # Attribute 2: Duration in month (numerical)
    "credit_history",           # Attribute 3: Credit history (categorical)
    "purpose",                  # Attribute 4: Purpose (categorical)
    "credit_amount",            # Attribute 5: Credit amount (numerical)
    "savings_account",          # Attribute 6: Savings account/bonds (categorical, A65 = unknown)
    "employment_duration",      # Attribute 7: Present employment since (categorical)
    "installment_rate",         # Attribute 8: Installment rate in % of disposable income (numerical)
    "personal_status_sex",      # Attribute 9: Personal status and sex (categorical, sensitive)
    "other_debtors",            # Attribute 10: Other debtors / guarantors (categorical)
    "residence_since",          # Attribute 11: Present residence since (numerical)
    "property",                 # Attribute 12: Property (categorical, A124 = unknown / no property)
    "age",                      # Attribute 13: Age in years (numerical, sensitive)
    "other_installment_plans",  # Attribute 14: Other installment plans (categorical)
    "housing",                  # Attribute 15: Housing (categorical)
    "existing_credits",         # Attribute 16: Number of existing credits at this bank (numerical)
    "job",                      # Attribute 17: Job (categorical)
    "people_liable",            # Attribute 18: Number of people liable to provide maintenance for (numerical)
    "telephone",                # Attribute 19: Telephone (categorical)
    "foreign_worker",           # Attribute 20: Foreign worker (categorical, sensitive)
    "credit_risk",              # Label: 1 = Good, 2 = Bad in raw file
]

# Sensitive feature identifiers
SENSITIVE_COLUMNS: list[str] = [
    "personal_status_sex",  # Attribute 9
    "age",                  # Attribute 13
    "foreign_worker",       # Attribute 20
]

NUMERICAL_COLUMNS: list[str] = [
    "duration_months",
    "credit_amount",
    "installment_rate",
    "residence_since",
    "age",
    "existing_credits",
    "people_liable",
]

CATEGORICAL_COLUMNS: list[str] = [
    "checking_account",
    "credit_history",
    "purpose",
    "savings_account",
    "employment_duration",
    "personal_status_sex",
    "other_debtors",
    "property",
    "other_installment_plans",
    "housing",
    "job",
    "telephone",
    "foreign_worker",
]


def load_data(
    data_path: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Load the UCI German Credit Dataset, assign column names, and recode target.

    Parameters
    ----------
    data_path : str, Path, or None, default=None
        Path to the raw space-separated german.data file (no header).
        If None, automatically resolves to 'data/raw/german.data' relative
        to the project root.

    Returns
    -------
    X : pd.DataFrame
        DataFrame containing the 20 predictor attributes with standardized column names.
    y : pd.Series
        Binary target series recoded such that:
        - BAD = 1 (positive class, originally coded as 2 in raw data)
        - GOOD = 0 (negative class, originally coded as 1 in raw data)

    Notes
    -----
    - The raw file has NO header and is space-separated.
    - Category codes such as A65 (unknown savings) and A124 (no property)
      are valid categories, NOT missing values.
    """
    if data_path is None:
        resolved_path = Path(__file__).resolve().parents[1] / "data" / "raw" / "german.data"
    else:
        resolved_path = Path(data_path)
        if not resolved_path.exists():
            candidate = Path(__file__).resolve().parents[1] / resolved_path
            if candidate.exists():
                resolved_path = candidate

    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {resolved_path}. "
            "Please ensure raw files (german.data) are placed in data/raw/."
        )

    df = pd.read_csv(
        resolved_path,
        sep=r"\s+",
        header=None,
        names=COLUMN_NAMES,
    )

    if set(df["credit_risk"].unique()) != {1, 2}:
        raise ValueError("Unexpected target values in german.data")

    y = df["credit_risk"].map({1: 0, 2: 1}).astype(int)
    y.name = "credit_risk"
    X = df.drop(columns=["credit_risk"])

    return X, y
