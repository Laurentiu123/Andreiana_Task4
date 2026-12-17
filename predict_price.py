"""Interactive prediction using the saved final model."""

from pathlib import Path
import sys

import joblib
import pandas as pd

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
)

if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT / "src"),
    )

from config import FEATURES, REFERENCE_YEAR  # noqa: E402
from feature_engineering import add_features  # noqa: E402


MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "car_price_model.joblib"
)


def ask_text(label):
    value = input(
        f"{label}: "
    ).strip().lower()

    return value or None


def ask_number(
    label,
    number_type=float,
):
    value = input(
        f"{label}: "
    ).strip()

    if not value:
        return None

    return number_type(value)


def main():
    if not MODEL_PATH.exists():
        print(
            "Modelul nu există. "
            "Rulează mai întâi:"
        )
        print(
            "python src/model_training.py"
        )
        return

    model = joblib.load(
        MODEL_PATH
    )

    print(
        "CAR PRICE PREDICTOR"
    )
    print(
        "Introdu caracteristicile mașinii."
    )

    row = {
        "make": ask_text("make"),
        "model": ask_text("model"),
        "year": ask_number(
            "year",
            int,
        ),
        "condition": ask_text(
            "condition"
        ),
        "mileage(kilometers)": (
            ask_number(
                "mileage(kilometers)"
            )
        ),
        "fuel_type": ask_text(
            "fuel_type"
        ),
        "volume(cm3)": ask_number(
            "volume(cm3)"
        ),
        "color": ask_text("color"),
        "transmission": ask_text(
            "transmission"
        ),
        "drive_unit": ask_text(
            "drive_unit"
        ),
        "segment": ask_text(
            "segment"
        ),
    }

    frame = pd.DataFrame(
        [row]
    )

    frame = add_features(
        frame
    )

    prediction = max(
        float(
            model.predict(
                frame[FEATURES]
            )[0]
        ),
        0.0,
    )

    print(
        f"\nPreț estimat: "
        f"${prediction:,.0f}"
    )


if __name__ == "__main__":
    main()
