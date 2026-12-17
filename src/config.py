"""Shared configuration for the car-price project."""

REFERENCE_YEAR = 2020

TARGET = "priceUSD"

RAW_CATEGORICAL_FEATURES = [
    "make",
    "model",
    "condition",
    "fuel_type",
    "color",
    "transmission",
    "drive_unit",
    "segment",
]

RAW_NUMERIC_FEATURES = [
    "year",
    "mileage(kilometers)",
    "volume(cm3)",
]

ENGINEERED_NUMERIC_FEATURES = [
    "car_age",
    "mileage_per_year",
    "engine_volume_liters",
    "is_newer_car",
    "is_high_mileage",
]

NUMERIC_FEATURES = (
    RAW_NUMERIC_FEATURES
    + ENGINEERED_NUMERIC_FEATURES
)

CATEGORICAL_FEATURES = RAW_CATEGORICAL_FEATURES

FEATURES = [
    "make",
    "model",
    "year",
    "condition",
    "mileage(kilometers)",
    "fuel_type",
    "volume(cm3)",
    "color",
    "transmission",
    "drive_unit",
    "segment",
] + ENGINEERED_NUMERIC_FEATURES
