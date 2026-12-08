from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.artifacts import DEFAULT_MODEL_DIR, dataframe_fingerprint, save_artifacts
from src.clustering import fit_tfg_clustering
from src.modeling import fit_tfg_classifiers


def train_and_persist(
    data: pd.DataFrame,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> tuple[Path, str, dict[str, Any]]:
    """Train a fresh, versioned set of TFG estimators without replacing prior runs."""
    fingerprint = dataframe_fingerprint(data)
    classifier = fit_tfg_classifiers(data)
    clustering = fit_tfg_clustering(data)
    artifact_path = save_artifacts(classifier, clustering, fingerprint, model_dir)
    return artifact_path, fingerprint, {"classifier": classifier, "clustering": clustering}
