from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class ExplainabilityError(RuntimeError):
    pass


def _shap_values_matrix(explanation: Any) -> np.ndarray:
    values = np.asarray(explanation.values)
    if values.ndim == 3:
        if values.shape[-1] < 2:
            return values[..., 0]
        return values[..., 1]
    if values.ndim != 2:
        raise ExplainabilityError(f"Dimensión SHAP inesperada: {values.shape}.")
    return values


def build_tree_explainer(classifier_bundle: dict[str, Any]) -> Any:
    try:
        import shap
    except Exception as exc:
        raise ExplainabilityError("No se pudo importar SHAP en este entorno.") from exc
    model = classifier_bundle["models"].get("xgboost")
    if model is None:
        raise ExplainabilityError("No está cargado el XGBoost que debe explicar SHAP.")
    return shap.TreeExplainer(model)


def compute_global_shap(
    classifier_bundle: dict[str, Any],
    rows: pd.DataFrame,
    max_rows: int = 1200,
    random_state: int = 42,
) -> dict[str, Any]:
    if rows.empty:
        raise ExplainabilityError("No hay filas para calcular la explicación global.")
    sample = rows.sample(min(len(rows), max_rows), random_state=random_state)
    features = sample[classifier_bundle["feature_columns"]]
    explainer = build_tree_explainer(classifier_bundle)
    explanation = explainer(features)
    values = _shap_values_matrix(explanation)
    if values.shape != features.shape:
        raise ExplainabilityError(
            f"SHAP devolvió {values.shape}, pero XGBoost esperaba {features.shape}."
        )
    return {
        "explainer": explainer,
        "values": values,
        "base_values": np.asarray(explanation.base_values),
        "features": features.copy(),
        "feature_names": features.columns.tolist(),
        "model_key": "xgboost",
        "rows_explained": len(features),
    }


def explain_instance(
    classifier_bundle: dict[str, Any],
    explainer: Any,
    encoded_instance: pd.DataFrame,
) -> dict[str, Any]:
    expected_columns = classifier_bundle["feature_columns"]
    if encoded_instance.columns.tolist() != expected_columns:
        raise ExplainabilityError("La fila explicada no respeta el orden del preprocesador.")
    explanation = explainer(encoded_instance)
    values = _shap_values_matrix(explanation)[0]
    base = np.asarray(explanation.base_values)
    if base.ndim == 0:
        base_value = float(base)
    elif base.ndim == 1:
        base_value = float(base[0])
    elif base.ndim == 2 and base.shape[-1] > 1:
        base_value = float(base[0, 1])
    else:
        base_value = float(base.reshape(-1)[0])
    return {
        "explanation": explanation[0],
        "values": values,
        "base_value": base_value,
        "feature_values": encoded_instance.iloc[0].copy(),
        "feature_names": expected_columns,
    }


def global_importance(global_result: dict[str, Any]) -> pd.DataFrame:
    values = global_result["values"]
    return (
        pd.DataFrame(
            {
                "feature": global_result["feature_names"],
                "mean_abs_shap": np.abs(values).mean(axis=0),
                "mean_shap": values.mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def contribution_table(instance_result: dict[str, Any], limit: int = 15) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "feature": instance_result["feature_names"],
            "feature_value": instance_result["feature_values"].to_numpy(),
            "shap_value": instance_result["values"],
        }
    )
    return table.reindex(
        table["shap_value"].abs().sort_values(ascending=False).index
    ).head(limit)


def natural_language_summary(
    instance_result: dict[str, Any], probability_one: float
) -> list[str]:
    table = contribution_table(instance_result, limit=len(instance_result["values"]))
    positive = table.loc[table["shap_value"] > 0].head(1)
    negative = table.loc[table["shap_value"] < 0].head(1)
    statements = [
        f"XGBoost estima una probabilidad del {probability_one:.1%} de situar este anuncio "
        "entre los que superan el P75 de ingresos estimados.",
        "Las contribuciones SHAP describen el efecto en la salida del modelo; no son efectos causales.",
    ]
    if not positive.empty:
        row = positive.iloc[0]
        statements.append(
            f"La mayor contribución positiva entre las variables de esta fila es "
            f"{row['feature']} ({row['shap_value']:+.3f} en la salida raw del modelo)."
        )
    if not negative.empty:
        row = negative.iloc[0]
        statements.append(
            f"La mayor contribución negativa es {row['feature']} "
            f"({row['shap_value']:+.3f} en la salida raw del modelo)."
        )
    return statements


def dependence_frame(
    global_result: dict[str, Any], primary: str, interaction: str
) -> pd.DataFrame:
    names = global_result["feature_names"]
    if primary not in names or interaction not in names:
        raise ExplainabilityError("Las variables seleccionadas no están en XGBoost.")
    column = names.index(primary)
    return pd.DataFrame(
        {
            "feature_value": global_result["features"][primary].to_numpy(),
            "shap_value": global_result["values"][:, column],
            "interaction_value": global_result["features"][interaction].to_numpy(),
        }
    )
