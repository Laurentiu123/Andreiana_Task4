"""Feature engineering for car-price prediction."""

import pandas as pd

from config import REFERENCE_YEAR


def add_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create interpretable features.

    REFERENCE_YEAR=2020 is used because the newest cars in this dataset
    are from 2019. This keeps age-based features consistent with the
    time represented by the dataset instead of using the computer's
    current calendar year.
    """
    data = df.copy()

    data["car_age"] = (
        REFERENCE_YEAR
        - data["year"]
    ).clip(lower=1)

    data["mileage_per_year"] = (
        data["mileage(kilometers)"]
        / data["car_age"]
    )

    data[
        "engine_volume_liters"
    ] = (
        data["volume(cm3)"]
        / 1000
    )

    data["is_newer_car"] = (
        data["year"] >= 2015
    ).astype(int)

    data["is_high_mileage"] = (
        data["mileage(kilometers)"]
        >= 300000
    ).astype(int)

    return data
