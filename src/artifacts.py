from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.modeling import ORIGINAL_MODEL_NAMES


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
ARTIFACT_VERSION = 3


class ArtifactCompatibilityError(RuntimeError):
    """Raised when saved estimators do not match the data or runtime."""


def dataframe_fingerprint(data: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    digest.update("\x1f".join(map(str, data.columns)).encode("utf-8"))
    digest.update("\x1f".join(map(str, data.dtypes)).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(data, index=True).values.tobytes())
    return digest.hexdigest()


def package_versions() -> dict[str, str]:
    packages = ("numpy", "pandas", "scikit-learn", "xgboost", "shap", "joblib")
    versions: dict[str, str] = {"python": platform.python_version()}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def _major(version: str) -> str:
    return version.split(".", maxsplit=1)[0]


def _validate_versions(saved: dict[str, str], current: dict[str, str]) -> None:
    for package in ("scikit-learn", "xgboost"):
        old, new = saved.get(package), current.get(package)
        if old in (None, "not-installed") or new in (None, "not-installed"):
            raise ArtifactCompatibilityError(f"No se puede comprobar la versión de {package}.")
        if _major(old) != _major(new):
            raise ArtifactCompatibilityError(
                f"Artefacto entrenado con {package} {old}; entorno actual {new}. "
                "Crea un entorno compatible o vuelve a entrenar en una nueva carpeta de modelos."
            )


def _validate_bundles(classifier: dict[str, Any], clustering: dict[str, Any]) -> None:
    classifier_columns = classifier.get("feature_columns", [])
    if not classifier_columns or len(classifier_columns) != len(set(classifier_columns)):
        raise ArtifactCompatibilityError("Orden de features del clasificador vacío o duplicado.")
    expected_classifiers = {"logistic_regression", "random_forest", "xgboost"}
    if set(classifier.get("models", {})) != expected_classifiers:
        raise ArtifactCompatibilityError("El bundle no contiene los tres clasificadores esperados.")
    for key, model in classifier["models"].items():
        if int(model.n_features_in_) != len(classifier_columns):
            raise ArtifactCompatibilityError(f"Número de features incompatible en {key}.")
    cluster_features = clustering.get("feature_columns", [])
    for key in ("model", "scaler", "pca"):
        if key not in clustering:
            raise ArtifactCompatibilityError(f"Falta el artefacto de clustering: {key}.")
    if len(cluster_features) != int(clustering["model"].n_features_in_):
        raise ArtifactCompatibilityError("Features de K-Means no coinciden con el estimador.")
    if int(clustering["pca"].n_features_in_) != len(cluster_features):
        raise ArtifactCompatibilityError("PCA se entrenó con un esquema distinto al de K-Means.")
    if int(clustering["scaler"].n_features_in_) != len(cluster_features):
        raise ArtifactCompatibilityError("Scaler de K-Means tiene un esquema incompatible.")


def save_artifacts(
    classifier: dict[str, Any],
    clustering: dict[str, Any],
    fingerprint: str,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> Path:
    _validate_bundles(classifier, clustering)
    root = Path(model_dir)
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"run-{fingerprint[:12]}-{timestamp}-{uuid.uuid4().hex[:6]}"
    staging = root / f".staging-{uuid.uuid4().hex}"
    destination = root / run_id
    staging.mkdir()

    classifier_payload = {
        key: value
        for key, value in classifier.items()
        if key not in {"models", "validation"}
    }
    classifier_payload["models"] = {
        key: model
        for key, model in classifier["models"].items()
        if key != "xgboost"
    }
    try:
        joblib.dump(classifier_payload, staging / "classification.joblib", compress=3)
        joblib.dump(clustering, staging / "clustering.joblib", compress=3)
        classifier["models"]["xgboost"].save_model(staging / "xgboost_model.json")
        metadata = {
            "artifact_version": ARTIFACT_VERSION,
            "run_id": run_id,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "data_fingerprint": fingerprint,
            "classifier_features": classifier["feature_columns"],
            "cluster_features": clustering["feature_columns"],
            "classifier_config": classifier["training_config"],
            "cluster_config": clustering["config"],
            "metrics": classifier["metrics"],
            "training_rows": {
                "classification": classifier["training_rows"],
                "clustering": clustering["training_rows"],
            },
            "versions": package_versions(),
            "files": ["classification.joblib", "clustering.joblib", "xgboost_model.json"],
        }
        (staging / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        staging.rename(destination)
    except Exception:
        for path in staging.iterdir():
            path.unlink()
        staging.rmdir()
        raise
    return destination


def load_artifacts(
    artifact_dir: str | Path,
    expected_fingerprint: str | None = None,
) -> dict[str, Any]:
    directory = Path(artifact_dir)
    metadata_path = directory / "metadata.json"
    if not metadata_path.is_file():
        raise ArtifactCompatibilityError(f"No existe metadata.json en {directory}.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("artifact_version") != ARTIFACT_VERSION:
        raise ArtifactCompatibilityError("Versión de esquema de artefactos no compatible.")
    if expected_fingerprint and metadata.get("data_fingerprint") != expected_fingerprint:
        raise ArtifactCompatibilityError("Los artefactos pertenecen a otro contenido de datos.")
    _validate_versions(metadata.get("versions", {}), package_versions())

    classifier = joblib.load(directory / "classification.joblib")
    clustering = joblib.load(directory / "clustering.joblib")
    try:
        from xgboost import XGBClassifier
    except Exception as exc:
        raise ArtifactCompatibilityError(
            "XGBoost no carga en este entorno. En macOS comprueba libomp antes de abrir artefactos."
        ) from exc
    xgboost_model = XGBClassifier()
    xgboost_model._estimator_type = "classifier"
    xgboost_model.load_model(directory / "xgboost_model.json")
    classifier["models"]["xgboost"] = xgboost_model
    classifier["validation"] = {}
    _validate_bundles(classifier, clustering)
    if classifier["feature_columns"] != metadata.get("classifier_features"):
        raise ArtifactCompatibilityError("El orden de features del clasificador cambió.")
    if clustering["feature_columns"] != metadata.get("cluster_features"):
        raise ArtifactCompatibilityError("El orden de features de K-Means cambió.")
    return {"classifier": classifier, "clustering": clustering, "metadata": metadata}


def load_latest_artifacts(
    fingerprint: str,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> dict[str, Any] | None:
    root = Path(model_dir)
    if not root.is_dir():
        return None
    candidates = sorted(
        (path for path in root.glob("run-*") if path.is_dir()), reverse=True
    )
    for candidate in candidates:
        metadata_path = candidate / "metadata.json"
        if not metadata_path.is_file():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("data_fingerprint") == fingerprint:
            return load_artifacts(candidate, expected_fingerprint=fingerprint)
    return None
