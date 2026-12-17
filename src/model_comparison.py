"""Compare several regression algorithms on the same split."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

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
from data_preprocessing import (  # noqa: E402
    build_onehot_preprocessor,
    build_ordinal_preprocessor,
)


def wrap_model(
    preprocessor,
    regressor,
):
    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "regressor",
                regressor,
            ),
        ]
    )

    return TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
    )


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

    configs = {
        "Ridge": (
            build_onehot_preprocessor(),
            Ridge(alpha=10.0),
        ),
        "Decision Tree": (
            build_ordinal_preprocessor(),
            DecisionTreeRegressor(
                max_depth=20,
                min_samples_leaf=3,
                random_state=42,
            ),
        ),
        "Random Forest": (
            build_ordinal_preprocessor(),
            RandomForestRegressor(
                n_estimators=60,
                max_depth=24,
                min_samples_leaf=2,
                max_features=0.8,
                n_jobs=-1,
                random_state=42,
            ),
        ),
        "HistGradientBoosting": (
            build_ordinal_preprocessor(),
            HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.08,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                random_state=42,
            ),
        ),
    }

    rows = []

    for name, (
        preprocessor,
        regressor,
    ) in configs.items():
        model = wrap_model(
            preprocessor,
            regressor,
        )

        model.fit(
            X_train,
            y_train,
        )

        predictions = np.maximum(
            model.predict(X_test),
            0,
        )

        mse = mean_squared_error(
            y_test,
            predictions,
        )

        rows.append(
            {
                "Model": name,
                "MAE": mean_absolute_error(
                    y_test,
                    predictions,
                ),
                "MSE": mse,
                "RMSE": np.sqrt(mse),
                "R2": r2_score(
                    y_test,
                    predictions,
                ),
            }
        )

    results = (
        pd.DataFrame(rows)
        .sort_values("MAE")
        .reset_index(drop=True)
    )

    output_path = (
        PROJECT_ROOT
        / "reports"
        / "model_comparison.csv"
    )

    results.to_csv(
        output_path,
        index=False,
    )

    print(
        results.to_string(
            index=False,
            float_format=lambda x:
                f"{x:.4f}",
        )
    )

    print(
        f"\nSaved: {output_path}"
    )


if __name__ == "__main__":
    main()
