"""Train the final car-price model and save it as joblib."""

from pathlib import Path
import sys

import joblib
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)

if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT / "src"),
    )

from config import FEATURES, TARGET  # noqa: E402
from data_cleaning import load_and_clean  # noqa: E402
from feature_engineering import add_features  # noqa: E402
from data_preprocessing import build_ordinal_preprocessor  # noqa: E402


def build_final_model():
    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                build_ordinal_preprocessor(),
            ),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=60,
                    max_depth=24,
                    min_samples_leaf=2,
                    max_features=0.8,
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )

    # The target is very right-skewed. log1p reduces the influence
    # of very expensive cars while predictions are returned in USD.
    return TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def main():
    data_path = (
        PROJECT_ROOT
        / "data"
        / "cars.csv"
    )

    model_path = (
        PROJECT_ROOT
        / "models"
        / "car_price_model.joblib"
    )

    data = add_features(
        load_and_clean(
            data_path
        )
    )

    X = data[FEATURES]
    y = data[TARGET]

    model = build_final_model()
    model.fit(X, y)

    joblib.dump(
        model,
        model_path,
    )

    print(
        f"Model saved to: "
        f"{model_path}"
    )


if __name__ == "__main__":
    main()
