"""German Credit Risk Scoring Package.

This package contains modular source code for loading data, preprocessing,
feature selection, modeling, evaluation, interpretability, and algorithmic fairness.
"""

from src.data import (
    CATEGORICAL_COLUMNS,
    COLUMN_NAMES,
    NUMERICAL_COLUMNS,
    SENSITIVE_COLUMNS,
    load_data,
)

__all__ = [
    "COLUMN_NAMES",
    "SENSITIVE_COLUMNS",
    "NUMERICAL_COLUMNS",
    "CATEGORICAL_COLUMNS",
    "load_data",
]
