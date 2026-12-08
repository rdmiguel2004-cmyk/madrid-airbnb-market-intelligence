from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from src.metrics import evaluate_classifier
from src.preprocessing import (
    CLASSIFIER_CATEGORICAL_FEATURES,
    CLASSIFIER_NUMERIC_FEATURES,
    TARGET_COLUMN,
    fit_tfg_classifier_preprocessor,
    transform_tfg_classifier_features,
)

NUMERIC_FEATURES = CLASSIFIER_NUMERIC_FEATURES
CATEGORICAL_FEATURES = CLASSIFIER_CATEGORICAL_FEATURES


ORIGINAL_MODEL_NAMES = {
    "logistic_regression": "Regresión Logística",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}
ORIGINAL_TFG_METRICS = {
    "logistic_regression": {"accuracy": 0.7903, "recall": 0.4583, "roc_auc": 0.8387, "f1": 0.5221},
    "random_forest": {"accuracy": 0.8503, "recall": 0.5915, "roc_auc": 0.9222, "f1": 0.6639},
    "xgboost": {"accuracy": 0.8690, "recall": 0.7555, "roc_auc": 0.9383, "f1": 0.7424},
}
CLASSIFIER_CONFIG = {
    "split": {"test_size": 0.20, "random_state": 42, "stratify": True},
    "validation": {
        "method": "StratifiedKFold",
        "n_splits": 5,
        "shuffle": True,
        "random_state": 42,
    },
    "logistic_regression": {"max_iter": 1000, "random_state": 42},
    "random_forest": {
        "n_estimators": 200,
        "max_depth": 15,
        "random_state": 42,
        "n_jobs": -1,
    },
    "xgboost": {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.1,
        "random_state": 42,
        "eval_metric": "logloss",
        "n_jobs": -1,
    },
}


def _positive_probability(model: Any, values: pd.DataFrame | np.ndarray) -> np.ndarray:
    probabilities = model.predict_proba(values)
    positive_index = int(np.flatnonzero(np.asarray(model.classes_) == 1)[0])
    return probabilities[:, positive_index]


def _create_xgboost(config: dict[str, Any]) -> Any:
    try:
        from xgboost import XGBClassifier
    except Exception as exc:
        raise RuntimeError(
            "XGBoost no está disponible. En macOS instala libomp o usa el "
            "entorno del proyecto con DYLD_LIBRARY_PATH apuntando a sklearn/.dylibs."
        ) from exc
    model = XGBClassifier(**config)
    model._estimator_type = "classifier"
    return model


def _new_estimator(model_key: str) -> Any:
    if model_key == "logistic_regression":
        return LogisticRegression(**CLASSIFIER_CONFIG[model_key])
    if model_key == "random_forest":
        return RandomForestClassifier(**CLASSIFIER_CONFIG[model_key])
    if model_key == "xgboost":
        return _create_xgboost(CLASSIFIER_CONFIG[model_key])
    raise ValueError(f"Modelo desconocido: {model_key}")


def _scalar_metrics(y_true: pd.Series, predictions: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    result = evaluate_classifier(y_true, predictions, probabilities)
    return {key: result[key] for key in ("accuracy", "precision", "recall", "f1", "roc_auc")}


def _cross_validate_training_data(
    training_data: pd.DataFrame,
    folds: int = 5,
) -> dict[str, dict[str, Any]]:
    target = training_data[TARGET_COLUMN].astype(int)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    fold_results: dict[str, dict[str, list[dict[str, float]]]] = {
        key: {"train": [], "validation": []} for key in ORIGINAL_MODEL_NAMES
    }

    for train_positions, validation_positions in splitter.split(training_data, target):
        fold_train = training_data.iloc[train_positions]
        fold_validation = training_data.iloc[validation_positions]
        y_fold_train = fold_train[TARGET_COLUMN].astype(int)
        y_fold_validation = fold_validation[TARGET_COLUMN].astype(int)
        X_fold_train, schema = fit_tfg_classifier_preprocessor(fold_train)
        X_fold_validation = transform_tfg_classifier_features(fold_validation, schema)
        fold_scaler = StandardScaler()
        X_fold_train_scaled = fold_scaler.fit_transform(X_fold_train)
        X_fold_validation_scaled = fold_scaler.transform(X_fold_validation)

        for key in ORIGINAL_MODEL_NAMES:
            model = _new_estimator(key)
            train_features = X_fold_train_scaled if key == "logistic_regression" else X_fold_train
            validation_features = X_fold_validation_scaled if key == "logistic_regression" else X_fold_validation
            model.fit(train_features, y_fold_train)
            train_probabilities = _positive_probability(model, train_features)
            validation_probabilities = _positive_probability(model, validation_features)
            fold_results[key]["train"].append(
                _scalar_metrics(
                    y_fold_train,
                    (train_probabilities >= 0.5).astype(int),
                    train_probabilities,
                )
            )
            fold_results[key]["validation"].append(
                _scalar_metrics(
                    y_fold_validation,
                    (validation_probabilities >= 0.5).astype(int),
                    validation_probabilities,
                )
            )

    summary: dict[str, dict[str, Any]] = {}
    score_names = ("accuracy", "precision", "recall", "f1", "roc_auc")
    for key, split_results in fold_results.items():
        train_scores = split_results["train"]
        validation_scores = split_results["validation"]
        validation_mean = {
            name: float(np.mean([score[name] for score in validation_scores]))
            for name in score_names
        }
        validation_std = {
            name: float(np.std([score[name] for score in validation_scores], ddof=1))
            for name in score_names
        }
        train_auc = float(np.mean([score["roc_auc"] for score in train_scores]))
        gap = train_auc - validation_mean["roc_auc"]
        if gap > 0.15:
            signal = "Brecha alta; posible sobreajuste"
        elif gap > 0.05:
            signal = "Brecha moderada; revisar generalización"
        elif gap >= 0:
            signal = "Brecha pequeña en esta validación"
        else:
            signal = "Validación supera train; no hay señal de sobreajuste por AUC"
        summary[key] = {
            "folds": folds,
            "train_roc_auc_mean": train_auc,
            "validation_mean": validation_mean,
            "validation_std": validation_std,
            "auc_gap": gap,
            "overfit_signal": signal,
        }
    return summary


def fit_tfg_classifiers(data: pd.DataFrame) -> dict[str, Any]:
    """Rebuild the three TFG classifiers with its split and model parameters."""
    if TARGET_COLUMN not in data:
        raise ValueError(f"Falta la variable objetivo {TARGET_COLUMN}.")
    target = data[TARGET_COLUMN].astype(int)
    if target.nunique() != 2 or target.value_counts().min() < 5:
        raise ValueError("Se necesitan al menos cinco filas de cada clase para el split 80/20.")

    train_data, test_data, y_train, y_test = train_test_split(
        data,
        target,
        test_size=0.20,
        random_state=42,
        stratify=target,
    )
    X_train, preprocessor = fit_tfg_classifier_preprocessor(train_data)
    X_test = transform_tfg_classifier_features(test_data, preprocessor)
    y_train = train_data[TARGET_COLUMN].astype(int)
    y_test = test_data[TARGET_COLUMN].astype(int)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    estimators = {key: _new_estimator(key) for key in ORIGINAL_MODEL_NAMES}
    estimators["logistic_regression"].fit(X_train_scaled, y_train)
    estimators["random_forest"].fit(X_train, y_train)
    estimators["xgboost"].fit(X_train, y_train)

    cross_validation = _cross_validate_training_data(
        train_data, folds=CLASSIFIER_CONFIG["validation"]["n_splits"]
    )

    model_inputs = {
        "logistic_regression": (X_train_scaled, X_test_scaled),
        "random_forest": (X_train, X_test),
        "xgboost": (X_train, X_test),
    }
    fitted: dict[str, dict[str, Any]] = {}
    metrics: dict[str, dict[str, Any]] = {}
    for key, model in estimators.items():
        X_fit, X_holdout = model_inputs[key]
        probabilities = _positive_probability(model, X_holdout)
        predictions = (probabilities >= 0.5).astype(int)
        metrics[key] = evaluate_classifier(y_test, predictions, probabilities)
        train_probabilities = _positive_probability(model, X_fit)
        train_auc = float(
            evaluate_classifier(
                y_train,
                (train_probabilities >= 0.5).astype(int),
                train_probabilities,
            )["roc_auc"]
        )
        metrics[key]["train_roc_auc"] = train_auc
        metrics[key]["holdout_roc_auc"] = metrics[key]["roc_auc"]
        metrics[key]["train_holdout_auc_gap"] = train_auc - metrics[key]["roc_auc"]
        metrics[key]["cross_validation"] = cross_validation[key]
        fitted[key] = {
            "model": model,
            "y_test": y_test.copy(),
            "predictions": predictions,
            "probabilities": probabilities,
            "X_test": X_test.copy(),
        }

    return {
        "models": estimators,
        "preprocessor": preprocessor,
        "logistic_scaler": scaler,
        "feature_columns": X_train.columns.tolist(),
        "metrics": metrics,
        "validation": fitted,
        "explanation_matrix": X_test.copy(),
        "training_config": CLASSIFIER_CONFIG,
        "training_rows": len(data),
    }


def predict_listing(
    bundle: dict[str, Any], listing: pd.DataFrame, model_key: str
) -> dict[str, Any]:
    if model_key not in bundle["models"]:
        raise ValueError(f"Modelo no disponible: {model_key}")
    features = transform_tfg_classifier_features(listing, bundle["preprocessor"])
    model = bundle["models"][model_key]
    model_input: pd.DataFrame | np.ndarray = features
    if model_key == "logistic_regression":
        model_input = bundle["logistic_scaler"].transform(features)
    probability_one = float(_positive_probability(model, model_input)[0])
    prediction = int(probability_one >= 0.5)
    return {
        "model_key": model_key,
        "model_name": ORIGINAL_MODEL_NAMES[model_key],
        "prediction": prediction,
        "probability_0": 1.0 - probability_one,
        "probability_1": probability_one,
        "features": features,
    }


def predict_all_models(bundle: dict[str, Any], listing: pd.DataFrame) -> dict[str, dict[str, Any]]:
    return {key: predict_listing(bundle, listing, key) for key in bundle["models"]}


def feature_importances(bundle: dict[str, Any]) -> pd.DataFrame:
    columns = bundle["feature_columns"]
    return pd.concat(
        [
            pd.Series(
                bundle["models"][key].feature_importances_,
                index=columns,
                name=ORIGINAL_MODEL_NAMES[key],
            )
            for key in ("random_forest", "xgboost")
        ],
        axis=1,
    ).fillna(0.0)


def compare_classifiers(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Compatibility wrapper retained for existing callers; includes TFG XGBoost."""
    bundle = fit_tfg_classifiers(data)
    rows = [
        {
            "Modelo": ORIGINAL_MODEL_NAMES[key],
            "Accuracy": bundle["metrics"][key]["accuracy"],
            "Precision": bundle["metrics"][key]["precision"],
            "Recall": bundle["metrics"][key]["recall"],
            "F1-Score": bundle["metrics"][key]["f1"],
            "ROC AUC": bundle["metrics"][key]["roc_auc"],
        }
        for key in ORIGINAL_MODEL_NAMES
    ]
    results = pd.DataFrame(rows).sort_values("ROC AUC", ascending=False)
    validation = {
        ORIGINAL_MODEL_NAMES[key]: bundle["validation"][key]
        for key in ORIGINAL_MODEL_NAMES
    }
    return results, validation
