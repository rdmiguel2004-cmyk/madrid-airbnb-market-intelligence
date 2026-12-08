from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.artifacts import (
    ARTIFACT_VERSION,
    DEFAULT_MODEL_DIR,
    ArtifactCompatibilityError,
    dataframe_fingerprint,
    load_latest_artifacts,
)
from src.market import local_madrid_csv_path, prepare_market_data, read_csv
from src.training import train_and_persist


@st.cache_data(show_spinner=False)
def load_project_data(
    csv_path: str,
    modified_ns: int,
    file_size: int,
    min_availability: int = 90,
    remove_outliers: bool = True,
    currency_factor: float = 0.85,
) -> pd.DataFrame:
    """Load and prepare the local CSV; file stat is part of the cache key."""
    raw = read_csv(csv_path)
    data = prepare_market_data(
        raw,
        min_availability=min_availability,
        remove_outliers=remove_outliers,
    )
    data["price"] = data["price"] * currency_factor
    data["estimated_revenue_l365d"] = data["estimated_revenue_l365d"] * currency_factor
    data.attrs["revenue_p75"] = float(data["estimated_revenue_l365d"].quantile(0.75))
    data.attrs["source_rows"] = len(raw)
    data.attrs["source_signature"] = (modified_ns, file_size)
    return data


@st.cache_resource(show_spinner=False)
def cached_artifacts(
    fingerprint: str, model_dir: str, artifact_version: int
) -> dict[str, Any] | None:
    return load_latest_artifacts(fingerprint, model_dir)


def current_project_data(
    min_availability: int = 90,
    remove_outliers: bool = True,
    currency_factor: float = 0.85,
) -> pd.DataFrame:
    path = local_madrid_csv_path()
    if not path.is_file():
        raise FileNotFoundError(
            "No se encuentra data/madrid.csv ni madrid.csv en la raíz del proyecto."
        )
    stat = path.stat()
    return load_project_data(
        str(path),
        stat.st_mtime_ns,
        stat.st_size,
        min_availability,
        remove_outliers,
        currency_factor,
    )


def artifacts_for_data(
    data: pd.DataFrame,
    page_key: str,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> dict[str, Any] | None:
    fingerprint = dataframe_fingerprint(data)
    model_dir_string = str(model_dir)
    try:
        artifacts = cached_artifacts(fingerprint, model_dir_string, ARTIFACT_VERSION)
    except ArtifactCompatibilityError as exc:
        st.warning(f"Los artefactos encontrados no son compatibles: {exc}")
        artifacts = None

    if artifacts:
        return artifacts

    st.info(
        "No existe un conjunto de modelos compatible con estos datos y filtros. "
        "Entrena una nueva versión para habilitar las funciones de ML. "
        "Las versiones anteriores no se sobrescriben."
    )
    if st.button("Entrenar y guardar nueva versión", type="primary", key=f"train-{page_key}"):
        with st.spinner("Entrenando los tres clasificadores, K-Means y PCA..."):
            path, trained_fingerprint, _ = train_and_persist(data, model_dir_string)
        st.success(f"Artefactos guardados en `{path.relative_to(Path.cwd())}`")
        cached_artifacts.clear()
        st.rerun()
    return None
