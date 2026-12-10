"""
Data preprocessing for the Network Intrusion Detection System.

Uses ColumnTransformer to handle numerical and categorical
features separately across supported datasets (NSL-KDD, UNSW-NB15).

Numerical features:
- Median imputation
- Standard scaling

Categorical features:
- Most frequent imputation
- One-hot encoding (ignoring unseen categories at inference)
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# Known categorical features across NSL-KDD and UNSW-NB15
KNOWN_CATEGORICAL_COLUMNS = (
    "protocol_type",
    "service",
    "flag",
    "proto",
    "state",
)


def _detect_categorical_columns(X):
    """
    Identify categorical columns using known schema names combined with
    object/string/categorical dtype inspection, preserving column order.
    """
    categorical = []
    for column in X.columns:
        is_known = column in KNOWN_CATEGORICAL_COLUMNS
        is_non_numeric_dtype = (
            pd.api.types.is_object_dtype(X[column])
            or pd.api.types.is_string_dtype(X[column])
            or isinstance(X[column].dtype, pd.CategoricalDtype)
        )
        if is_known or is_non_numeric_dtype:
            categorical.append(column)

    return categorical


def build_preprocessor(X):
    """
    Construct the preprocessing pipeline.

    Parameters
    ----------
    X : pandas.DataFrame
        Raw feature DataFrame.

    Returns
    -------
    sklearn.compose.ColumnTransformer
        Configured preprocessing pipeline.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas.DataFrame.")

    if X.shape[1] == 0:
        raise ValueError("X must contain at least one feature column.")

    if X.columns.duplicated().any():
        duplicates = sorted(set(X.columns[X.columns.duplicated()]))
        raise ValueError(f"X contains duplicate feature column names: {duplicates}.")

    categorical_columns = _detect_categorical_columns(X)

    numerical_columns = [
        column
        for column in X.columns
        if column not in categorical_columns
    ]

    # Numerical preprocessing
    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    # Categorical preprocessing
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                ),
            ),
        ]
    )

    # Combine both pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_columns,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            ),
        ],
        remainder="drop",
    )

    return preprocessor