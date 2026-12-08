from __future__ import annotations

import re
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd


MADRID_BOUNDS = {
    "latitude": (40.0, 40.8),
    "longitude": (-4.3, -3.1),
}
REQUIRED_COLUMNS = {
    "neighbourhood_cleansed",
    "room_type",
    "accommodates",
    "bedrooms",
    "bathrooms",
    "price",
    "minimum_nights",
    "host_listings_count",
    "host_is_superhost",
    "host_response_rate",
    "availability_365",
    "estimated_revenue_l365d",
    "latitude",
    "longitude",
}
NUMERIC_COLUMNS = (
    "accommodates",
    "bedrooms",
    "bathrooms",
    "price",
    "minimum_nights",
    "host_listings_count",
    "host_response_rate",
    "availability_365",
    "estimated_revenue_l365d",
    "latitude",
    "longitude",
)
AMENITIES = {
    "tiene_ac": ("air conditioning", "\"ac\""),
    "tiene_ascensor": ("elevator",),
    "tiene_piscina": ("pool",),
    "tiene_parking": ("parking", "garage"),
    "tiene_terraza": ("patio", "balcony", "terrace"),
    "tiene_workspace": ("workspace", "desk"),
    "llegada_autonoma": ("self check-in", "lockbox", "smart lock", "keypad"),
}


class DatasetValidationError(ValueError):
    """Raised when a source file is incomplete or does not represent Madrid."""


def local_madrid_csv_path() -> Path:
    """Resolve the local Madrid CSV, preferring data/madrid.csv."""
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "madrid.csv"
    root_path = project_root / "madrid.csv"
    return data_path if data_path.is_file() else root_path


def parse_numeric(values: pd.Series) -> pd.Series:
    """Parse numeric values that may contain currency symbols or locale separators."""
    if pd.api.types.is_numeric_dtype(values):
        return pd.to_numeric(values, errors="coerce")

    def parse_one(value: object) -> float:
        if pd.isna(value):
            return np.nan
        text = re.sub(r"[^0-9,.-]", "", str(value)).strip()
        if not text or text in {"-", ".", ","}:
            return np.nan
        if "," in text and "." in text:
            if text.rfind(",") > text.rfind("."):
                text = text.replace(".", "").replace(",", ".")
            else:
                text = text.replace(",", "")
        elif "," in text:
            tail = text.rsplit(",", 1)[1]
            text = text.replace(",", ".") if len(tail) in (1, 2) else text.replace(",", "")
        try:
            return float(text)
        except ValueError:
            return np.nan

    return values.map(parse_one).astype(float)


def read_csv(source: str | BinaryIO) -> pd.DataFrame:
    try:
        return pd.read_csv(source, low_memory=False)
    except (UnicodeDecodeError, pd.errors.ParserError, OSError) as exc:
        raise DatasetValidationError(f"No se pudo leer el CSV: {exc}") from exc


def validate_madrid_dataset(data: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing:
        raise DatasetValidationError(
            "Faltan columnas necesarias del CSV: " + ", ".join(missing)
        )

    coordinates = data[["latitude", "longitude"]].copy()
    coordinates["latitude"] = parse_numeric(coordinates["latitude"])
    coordinates["longitude"] = parse_numeric(coordinates["longitude"])
    valid = coordinates.notna().all(axis=1)
    inside = (
        coordinates["latitude"].between(*MADRID_BOUNDS["latitude"])
        & coordinates["longitude"].between(*MADRID_BOUNDS["longitude"])
    )
    valid_count = int(valid.sum())
    madrid_count = int((valid & inside).sum())
    share = madrid_count / valid_count if valid_count else 0.0

    if share < 0.5:
        if valid_count:
            lat_min, lat_max = coordinates.loc[valid, "latitude"].agg(["min", "max"])
            lon_min, lon_max = coordinates.loc[valid, "longitude"].agg(["min", "max"])
            extent = (
                f"Coordenadas detectadas: latitud {lat_min:.2f} a {lat_max:.2f}, "
                f"longitud {lon_min:.2f} a {lon_max:.2f}."
            )
        else:
            extent = "El archivo no contiene coordenadas validas."
        raise DatasetValidationError(
            "El CSV no parece corresponder a Madrid: menos de la mitad de las "
            f"filas con coordenadas caen en el area esperada. {extent} "
            "Carga el CSV de Madrid de Inside Airbnb."
        )

    result = data.loc[valid & inside].copy()
    result["latitude"] = coordinates.loc[result.index, "latitude"]
    result["longitude"] = coordinates.loc[result.index, "longitude"]
    latitude = np.radians(result["latitude"].to_numpy())
    longitude = np.radians(result["longitude"].to_numpy())
    center_latitude, center_longitude = np.radians([40.4168, -3.7038])
    delta_latitude = latitude - center_latitude
    delta_longitude = longitude - center_longitude
    haversine = (
        np.sin(delta_latitude / 2) ** 2
        + np.cos(center_latitude)
        * np.cos(latitude)
        * np.sin(delta_longitude / 2) ** 2
    )
    result["distancia_centro_km"] = 6371.0088 * 2 * np.arcsin(np.sqrt(haversine))
    return result


def prepare_market_data(
    data: pd.DataFrame,
    min_availability: int = 90,
    remove_outliers: bool = True,
) -> pd.DataFrame:
    """Apply the TFG market filters and derive the high-exploitation target."""
    result = validate_madrid_dataset(data)
    for column in NUMERIC_COLUMNS:
        result[column] = parse_numeric(result[column])

    result["host_response_rate"] = parse_numeric(
        result["host_response_rate"].astype(str).str.replace("%", "", regex=False)
    )
    for column in ("host_is_superhost", "instant_bookable"):
        if column in result:
            result[column] = (
                result[column]
                .astype(str)
                .str.lower()
                .map({"t": 1, "true": 1, "1": 1, "f": 0, "false": 0, "0": 0})
            )

    result = result.dropna(subset=["price", "estimated_revenue_l365d"])
    result = result.loc[result["availability_365"] > min_availability].copy()
    result = result.loc[result["minimum_nights"] <= 31].copy()

    if remove_outliers and not result.empty:
        price_limit = result["price"].quantile(0.99)
        host_limit = result["host_listings_count"].quantile(0.99)
        result = result.loc[
            (result["price"] <= price_limit)
            & (result["host_listings_count"] <= host_limit)
            & (result["bedrooms"].isna() | (result["bedrooms"] <= 10))
            & (result["bathrooms"].isna() | (result["bathrooms"] <= 10))
        ].copy()

    if "amenities" in result:
        amenities = result["amenities"].fillna("").astype(str).str.lower()
        for column, tokens in AMENITIES.items():
            pattern = "|".join(re.escape(token) for token in tokens)
            result[column] = amenities.str.contains(pattern, regex=True).astype(int)

    if result.empty:
        raise DatasetValidationError(
            "No quedan anuncios tras aplicar disponibilidad, noches minimas y "
            "limpieza de valores. Revisa el archivo o reduce el filtro de disponibilidad."
        )

    threshold = result["estimated_revenue_l365d"].quantile(0.75)
    result["objetivo_tension"] = (
        result["estimated_revenue_l365d"] > threshold
    ).astype(int)
    result.attrs["revenue_p75"] = float(threshold)
    result.attrs["rows_after_city_check"] = len(validate_madrid_dataset(data))
    return result


def filter_market_data(
    data: pd.DataFrame,
    neighbourhoods: list[str] | None = None,
    room_types: list[str] | None = None,
    min_availability: int = 90,
    max_price: float | None = None,
) -> pd.DataFrame:
    filtered = data.loc[data["availability_365"] >= min_availability].copy()
    if neighbourhoods:
        filtered = filtered.loc[filtered["neighbourhood_cleansed"].isin(neighbourhoods)]
    if room_types:
        filtered = filtered.loc[filtered["room_type"].isin(room_types)]
    if max_price is not None:
        filtered = filtered.loc[filtered["price"] <= max_price]
    return filtered
