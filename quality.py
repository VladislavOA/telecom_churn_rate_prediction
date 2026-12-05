"""Adaptive data-quality checks for the model input dataset."""

from typing import Any

import numpy as np
import pandas as pd
import pandera.pandas as pa

NON_NEGATIVE_COLUMNS = {
    "total_duration",
    "avg_duration",
    "total_bytes",
    "avg_bytes",
    "total_calls",
    "ticket_count",
    "unique_nodes",
    "unique_regions",
}


def check_quality_gates(
    df: pd.DataFrame,
    id_col: str = "subscriber_key",
    target_col: str = "churned",
) -> pd.DataFrame:
    """Validate required keys, binary target values, and known non-negative measures."""
    required = {id_col, target_col}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Отсутствуют обязательные колонки: {sorted(missing)}")

    columns: dict[str, Any] = {
        id_col: pa.Column(nullable=False),
        target_col: pa.Column(nullable=False, checks=pa.Check.isin([0, 1])),
    }
    for column in NON_NEGATIVE_COLUMNS.intersection(df.columns):
        if pd.api.types.is_numeric_dtype(df[column]):
            columns[column] = pa.Column(
                checks=pa.Check.ge(0),
                nullable=True,
            )

    schema = pa.DataFrameSchema(columns, strict=False, coerce=False)
    return schema.validate(df, lazy=True)
