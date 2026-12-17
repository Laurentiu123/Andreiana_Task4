"""Evaluate a saved car-price model."""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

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
from model_training import build_final_model  # noqa: E402


def regression_metrics(
    y_true,
    y_pred,
):
    mae = mean_absolute_error(
        y_true,
        y_pred,
    )

    mse = mean_squared_error(
        y_true,
        y_pred,
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_true,
        y_pred,
    )

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
    }


def main():
    data = add_features(
        load_and_clean(
            PROJECT_ROOT
            / "data"
            / "cars.csv"
        )
    )

    X_train, X_test, y_train, y_test = (
        train_test_split(
            data[FEATURES],
            data[TARGET],
            test_size=0.20,
            random_state=42,
        )
    )

    model = build_final_model()
    model.fit(
        X_train,
        y_train,
    )

    predictions = np.maximum(
        model.predict(X_test),
        0,
    )

    metrics = regression_metrics(
        y_test,
        predictions,
    )

    for key, value in metrics.items():
        if key == "R2":
            print(
                f"{key}: {value:.4f}"
            )
        else:
            print(
                f"{key}: ${value:,.2f}"
            )

    examples = pd.DataFrame(
        {
            "actual_price": (
                y_test
                .reset_index(drop=True)
                .head(10)
            ),
            "predicted_price": (
                predictions[:10]
            ),
        }
    )

    examples["absolute_error"] = (
        examples["actual_price"]
        - examples["predicted_price"]
    ).abs()

    print("\nExamples:")
    print(
        examples.round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
