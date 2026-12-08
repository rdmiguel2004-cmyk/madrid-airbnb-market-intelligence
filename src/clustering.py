from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.preprocessing import fit_tfg_cluster_preprocessor, transform_tfg_cluster_features


TFG_CLUSTER_CONFIG = {"n_clusters": 4, "random_state": 42, "n_init": 10}
TFG_SEGMENT_NAMES = {
    0: "Centro premium",
    1: "Urbano equilibrado",
    2: "Periferia residencial",
    3: "Perfil mixto",
}


def fit_tfg_clustering(data: pd.DataFrame) -> dict[str, Any]:
    """Rebuild the original four-cluster K-Means and 2D PCA workflow."""
    features, schema = fit_tfg_cluster_preprocessor(data)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    model = KMeans(**TFG_CLUSTER_CONFIG)
    labels = model.fit_predict(scaled)
    pca = PCA(n_components=2, random_state=42)
    coordinates = pca.fit_transform(scaled)

    profiles = data.loc[features.index].copy()
    profiles["cluster"] = labels
    aggregation: dict[str, tuple[str, str]] = {
        "n_listings": ("cluster", "size"),
        "price_mean": ("price", "mean"),
        "price_median": ("price", "median"),
        "capacity_mean": ("accommodates", "mean"),
        "host_listings_mean": ("host_listings_count", "mean"),
        "rating_mean": ("review_scores_rating", "mean"),
        "tension_rate": ("objetivo_tension", "mean"),
    }
    profiles_table = profiles.groupby("cluster").agg(**aggregation).reset_index()
    profiles_table["market_share"] = profiles_table["n_listings"] / len(profiles)
    for column in ("host_is_superhost", "instant_bookable", "tiene_ac", "tiene_terraza", "tiene_workspace", "llegada_autonoma"):
        if column in profiles:
            rate = profiles.groupby("cluster")[column].mean().rename(f"{column}_rate")
            profiles_table = profiles_table.merge(rate, on="cluster", how="left")

    return {
        "model": model,
        "scaler": scaler,
        "pca": pca,
        "preprocessor": schema,
        "feature_columns": schema["features"],
        "labels": np.asarray(labels, dtype=int),
        "pca_coordinates": np.asarray(coordinates, dtype=float),
        "training_index": features.index.tolist(),
        "profiles": profiles_table,
        "config": TFG_CLUSTER_CONFIG,
        "training_rows": len(features),
    }


def assign_cluster(bundle: dict[str, Any], listing: pd.DataFrame) -> int:
    features = transform_tfg_cluster_features(listing, bundle["preprocessor"])
    scaled = bundle["scaler"].transform(features[bundle["feature_columns"]])
    return int(bundle["model"].predict(scaled)[0])


def recluster_tfg_data(
    data: pd.DataFrame,
    cluster_bundle: dict[str, Any],
    n_clusters: int,
) -> dict[str, Any]:
    """Fit a temporary K-Means solution while reusing the saved TFG preprocessing."""
    features = transform_tfg_cluster_features(data, cluster_bundle["preprocessor"])
    scaled = cluster_bundle["scaler"].transform(features[cluster_bundle["feature_columns"]])
    if n_clusters < 2 or n_clusters >= len(scaled):
        raise ValueError("El número de clústeres debe estar entre 2 y el número de anuncios menos 1.")

    config = {
        **cluster_bundle["config"],
        "n_clusters": int(n_clusters),
    }
    model = KMeans(**config)
    labels = model.fit_predict(scaled)

    profile_data = data.loc[features.index].copy()
    profile_data["cluster"] = labels
    aggregation: dict[str, tuple[str, str]] = {
        "n_listings": ("cluster", "size"),
        "price_mean": ("price", "mean"),
        "price_median": ("price", "median"),
        "capacity_mean": ("accommodates", "mean"),
        "host_listings_mean": ("host_listings_count", "mean"),
        "rating_mean": ("review_scores_rating", "mean"),
        "tension_rate": ("objetivo_tension", "mean"),
    }
    profiles = profile_data.groupby("cluster").agg(**aggregation).reset_index()
    profiles["market_share"] = profiles["n_listings"] / len(profile_data)
    for column in (
        "host_is_superhost",
        "instant_bookable",
        "tiene_ac",
        "tiene_terraza",
        "tiene_workspace",
        "llegada_autonoma",
    ):
        if column in profile_data:
            rate = profile_data.groupby("cluster")[column].mean().rename(f"{column}_rate")
            profiles = profiles.merge(rate, on="cluster", how="left")

    return {
        **cluster_bundle,
        "model": model,
        "labels": np.asarray(labels, dtype=int),
        "pca_coordinates": np.asarray(cluster_bundle["pca"].transform(scaled), dtype=float),
        "training_index": features.index.tolist(),
        "profiles": profiles,
        "config": config,
        "training_rows": len(features),
    }


def cluster_explorer_frame(data: pd.DataFrame, bundle: dict[str, Any]) -> pd.DataFrame:
    if len(data) != len(bundle["labels"]):
        raise ValueError("El dataset no coincide con el ajuste de clustering guardado.")
    result = data.copy()
    result["cluster"] = bundle["labels"]
    result["pca_1"] = bundle["pca_coordinates"][:, 0]
    result["pca_2"] = bundle["pca_coordinates"][:, 1]
    return result


def experiment_cluster_counts(
    data: pd.DataFrame,
    cluster_bundle: dict[str, Any],
    values: Iterable[int] = range(2, 9),
    silhouette_sample_size: int = 2500,
) -> pd.DataFrame:
    """Fit isolated experimental K values; never mutates the saved TFG estimator."""
    features = transform_tfg_cluster_features(data, cluster_bundle["preprocessor"])
    scaled = cluster_bundle["scaler"].transform(features[cluster_bundle["feature_columns"]])
    rng = np.random.default_rng(42)
    sample_indices = (
        rng.choice(len(scaled), size=silhouette_sample_size, replace=False)
        if len(scaled) > silhouette_sample_size
        else np.arange(len(scaled))
    )
    rows = []
    for k in values:
        if k < 2 or k >= len(scaled):
            continue
        candidate = KMeans(n_clusters=int(k), random_state=42, n_init=10)
        labels = candidate.fit_predict(scaled)
        sample_labels = labels[sample_indices]
        score = (
            float(silhouette_score(scaled[sample_indices], sample_labels))
            if np.unique(sample_labels).size > 1
            else float("nan")
        )
        rows.append({"k": int(k), "inertia": float(candidate.inertia_), "silhouette": score})
    return pd.DataFrame(rows)
