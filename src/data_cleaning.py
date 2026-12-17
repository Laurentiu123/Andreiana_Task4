"""Data-cleaning utilities for the used-car dataset."""

from pathlib import Path
import numpy as np
import pandas as pd

from config import RAW_CATEGORICAL_FEATURES


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw dataset.

    Decisions:
    - normalize column names;
    - standardize categorical text;
    - retain missing values for pipeline-based imputation;
    - remove clearly implausible/extreme rows that would dominate regression.
    """
    data = df.copy()

    data.columns = [
        column.strip()
        for column in data.columns
    ]

    for column in RAW_CATEGORICAL_FEATURES:
        data[column] = (
            data[column]
            .astype("object")
            .where(
                data[column].notna(),
                np.nan,
            )
        )

        data[column] = data[column].apply(
            lambda value:
                value.strip().lower()
                if isinstance(value, str)
                else value
        )

    # Keep a broad but realistic range.
    data = data[
        data["priceUSD"].between(
            100,
            100000,
        )
        & data["year"].between(
            1950,
            2020,
        )
        & data[
            "mileage(kilometers)"
        ].between(
            0,
            1_500_000,
        )
        & (
            data["volume(cm3)"].isna()
            | data["volume(cm3)"].between(
                500,
                8000,
            )
        )
    ].copy()

    return data


def load_and_clean(csv_path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return clean_data(df)


if __name__ == "__main__":
    project_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    input_path = (
        project_root
        / "data"
        / "cars.csv"
    )

    output_path = (
        project_root
        / "data"
        / "cars_clean.csv"
    )

    clean = load_and_clean(
        input_path
    )

    clean.to_csv(
        output_path,
        index=False,
    )

    print(
        f"Rows after cleaning: "
        f"{len(clean)}"
    )
    print(
        f"Saved: {output_path}"
    )
