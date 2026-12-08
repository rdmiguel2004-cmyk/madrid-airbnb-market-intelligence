from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


CLASSIFIER_NUMERIC_FEATURES = [
    "accommodates",
    "bedrooms",
    "bathrooms",
    "price",
    "minimum_nights",
    "instant_bookable",
    "review_scores_rating",
    "review_scores_cleanliness",
    "host_is_superhost",
    "host_response_rate",
    "host_listings_count",
    "tiene_ac",
    "tiene_ascensor",
    "tiene_piscina",
    "tiene_parking",
    "tiene_terraza",
    "tiene_workspace",
    "llegada_autonoma",
    "distancia_centro_km",
]
CLASSIFIER_CATEGORICAL_FEATURES = [
    "property_type",
    "room_type",
    "neighbourhood_cleansed",
]
CLUSTER_FEATURES = [
    "price",
    "accommodates",
    "minimum_nights",
    "host_listings_count",
    "host_response_rate",
    "review_scores_rating",
    "host_is_superhost",
    "instant_bookable",
    "tiene_ac",
    "tiene_terraza",
    "tiene_workspace",
    "llegada_autonoma",
]
LEAKAGE_COLUMNS = {
    "objetivo_tension",
    "estimated_revenue_l365d",
    "availability_365",
    "number_of_reviews",
    "number_of_reviews_ltm",
    "number_of_reviews_l30d",
    "number_of_reviews_ly",
    "reviews_per_month",
    "estimated_occupancy_l365d",
    "latitude",
    "longitude",
    "id",
}
TARGET_COLUMN = "objetivo_tension"


def _require_columns(data: pd.DataFrame, columns: list[str], purpose: str) -> None:
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError(f"Faltan columnas para {purpose}: {', '.join(missing)}")


def _normalise_categories(data: pd.DataFrame, schema: dict[str, Any]) -> pd.DataFrame:
    result = data.copy()
    for column in CLASSIFIER_CATEGORICAL_FEATURES:
        result[column] = result[column].fillna(schema["category_modes"][column]).astype(str)
        result.loc[result[column].isin(schema["rare_values"][column]), column] = (
            schema["rare_labels"][column]
        )
    return result


def fit_tfg_classifier_preprocessor(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Recreate the TFG's rare-category grouping and pandas get_dummies schema."""
    _require_columns(
        data,
        CLASSIFIER_NUMERIC_FEATURES + CLASSIFIER_CATEGORICAL_FEATURES,
        "clasificación TFG",
    )
    if LEAKAGE_COLUMNS.intersection(CLASSIFIER_NUMERIC_FEATURES + CLASSIFIER_CATEGORICAL_FEATURES):
        raise ValueError("El esquema incluye una variable excluida por Data Leakage.")

    numeric_medians: dict[str, float] = {}
    result = data[CLASSIFIER_NUMERIC_FEATURES + CLASSIFIER_CATEGORICAL_FEATURES].copy()
    for column in CLASSIFIER_NUMERIC_FEATURES:
        result[column] = pd.to_numeric(result[column], errors="coerce")
        median = result[column].median()
        numeric_medians[column] = float(median) if pd.notna(median) else 0.0
        result[column] = result[column].fillna(numeric_medians[column])

    category_modes: dict[str, str] = {}
    rare_values: dict[str, list[str]] = {}
    rare_labels = {
        "property_type": "Otros Tipos",
        "room_type": "Otros Tipos",
        "neighbourhood_cleansed": "Otros Barrios",
    }
    thresholds = {
        "property_type": 0.01,
        "room_type": 0.0,
        "neighbourhood_cleansed": 0.005,
    }
    for column in CLASSIFIER_CATEGORICAL_FEATURES:
        values = result[column].dropna().astype(str)
        mode = values.mode().iloc[0] if not values.empty else "Desconocido"
        category_modes[column] = str(mode)
        frequencies = values.value_counts(normalize=True)
        rare_values[column] = [
            value for value, frequency in frequencies.items()
            if frequency < thresholds[column]
        ]
        result[column] = result[column].fillna(mode).astype(str)
        result.loc[result[column].isin(rare_values[column]), column] = rare_labels[column]

    encoded = pd.get_dummies(
        result,
        columns=CLASSIFIER_CATEGORICAL_FEATURES,
        drop_first=True,
        dtype=int,
    )
    encoded.columns = encoded.columns.astype(str)
    schema = {
        "version": 2,
        "numeric_features": CLASSIFIER_NUMERIC_FEATURES.copy(),
        "categorical_features": CLASSIFIER_CATEGORICAL_FEATURES.copy(),
        "numeric_medians": numeric_medians,
        "category_modes": category_modes,
        "rare_values": rare_values,
        "rare_labels": rare_labels,
        "thresholds": thresholds,
        "feature_columns": encoded.columns.tolist(),
    }
    return encoded, schema


def transform_tfg_classifier_features(
    data: pd.DataFrame, schema: dict[str, Any]
) -> pd.DataFrame:
    _require_columns(
        data,
        schema["numeric_features"] + schema["categorical_features"],
        "predicción TFG",
    )
    result = data[schema["numeric_features"] + schema["categorical_features"]].copy()
    for column in schema["numeric_features"]:
        result[column] = pd.to_numeric(result[column], errors="coerce")
        result[column] = result[column].fillna(schema["numeric_medians"][column])
    result = _normalise_categories(result, schema)
    encoded = pd.get_dummies(
        result,
        columns=schema["categorical_features"],
        drop_first=True,
        dtype=int,
    )
    return encoded.reindex(columns=schema["feature_columns"], fill_value=0)


def fit_tfg_cluster_preprocessor(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit the exact ordered feature subset used by the notebook K-Means cell."""
    _require_columns(data, CLUSTER_FEATURES, "K-Means TFG")
    values = data[CLUSTER_FEATURES].copy()
    medians: dict[str, float] = {}
    for column in CLUSTER_FEATURES:
        values[column] = pd.to_numeric(values[column], errors="coerce")
        if column in {"host_is_superhost", "instant_bookable"}:
            fill_value = 0.0
        else:
            median = values[column].median()
            fill_value = float(median) if pd.notna(median) else 0.0
        medians[column] = fill_value
        values[column] = values[column].fillna(fill_value)
    schema = {"version": 1, "features": CLUSTER_FEATURES.copy(), "medians": medians}
    return values, schema


def transform_tfg_cluster_features(data: pd.DataFrame, schema: dict[str, Any]) -> pd.DataFrame:
    _require_columns(data, schema["features"], "asignación K-Means")
    values = data[schema["features"]].copy()
    for column in schema["features"]:
        values[column] = pd.to_numeric(values[column], errors="coerce")
        values[column] = values[column].fillna(schema["medians"][column])
    return values
