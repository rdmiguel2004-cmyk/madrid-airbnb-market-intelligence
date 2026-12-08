import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.artifacts import (
    ArtifactCompatibilityError,
    dataframe_fingerprint,
    load_artifacts,
    save_artifacts,
)
from src.clustering import (
    assign_cluster,
    cluster_explorer_frame,
    experiment_cluster_counts,
    fit_tfg_clustering,
)
from src.market import prepare_market_data
from src.modeling import fit_tfg_classifiers, predict_listing
from src.preprocessing import (
    fit_tfg_classifier_preprocessor,
    transform_tfg_classifier_features,
)

try:
    from xgboost import XGBClassifier  # noqa: F401
except Exception:
    XGBOOST_AVAILABLE = False
else:
    XGBOOST_AVAILABLE = True


def market_data():
    rows = pd.concat([listing_fixture() for _ in range(20)], ignore_index=True)
    rows["neighbourhood_cleansed"] = [
        ("Centro", "Retiro", "Chamberi", "Salamanca")[index % 4]
        for index in range(len(rows))
    ]
    rows["room_type"] = [
        "Entire home/apt" if index % 3 else "Private room"
        for index in range(len(rows))
    ]
    rows["property_type"] = [
        "Rental unit" if index % 4 else "Condominium"
        for index in range(len(rows))
    ]
    rows["price"] = [70 + (index % 20) * 8 for index in range(len(rows))]
    rows["review_scores_rating"] = [4.1 + (index % 8) * 0.1 for index in range(len(rows))]
    rows["review_scores_cleanliness"] = [4.0 + (index % 9) * 0.1 for index in range(len(rows))]
    rows["estimated_revenue_l365d"] = [1000 + (index % 31) * 500 for index in range(len(rows))]
    rows["amenities"] = [
        '["Air conditioning", "Elevator"]' if index % 2 else '["Desk", "Patio"]'
        for index in range(len(rows))
    ]
    return prepare_market_data(rows, remove_outliers=False)


def listing_fixture():
    from test_market import listings

    return listings()


class TFGPreprocessingTests(unittest.TestCase):
    def test_feature_order_and_leakage_safe_single_listing_transform(self):
        data = market_data()
        encoded, schema = fit_tfg_classifier_preprocessor(data)
        unseen = data.iloc[[0]].copy()
        unseen["neighbourhood_cleansed"] = "Hortaleza"
        transformed = transform_tfg_classifier_features(unseen, schema)
        self.assertEqual(transformed.columns.tolist(), schema["feature_columns"])
        self.assertEqual(transformed.shape[1], encoded.shape[1])
        self.assertNotIn("estimated_revenue_l365d", transformed.columns)
        self.assertNotIn("availability_365", transformed.columns)


class TFGClusteringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = market_data()
        cls.bundle = fit_tfg_clustering(cls.data)

    def test_original_four_cluster_model_and_pca(self):
        self.assertEqual(self.bundle["config"]["n_clusters"], 4)
        self.assertEqual(self.bundle["pca_coordinates"].shape, (len(self.data), 2))
        self.assertEqual(len(self.bundle["feature_columns"]), 12)
        self.assertEqual(int(self.bundle["labels"][0]), assign_cluster(self.bundle, self.data.iloc[[0]]))
        self.assertEqual(len(cluster_explorer_frame(self.data, self.bundle)), len(self.data))

    def test_k_experiments_do_not_mutate_tfg_estimator(self):
        centers = self.bundle["model"].cluster_centers_.copy()
        results = experiment_cluster_counts(self.data, self.bundle, values=[2, 3])
        self.assertEqual(results["k"].tolist(), [2, 3])
        np.testing.assert_array_equal(centers, self.bundle["model"].cluster_centers_)


@unittest.skipUnless(XGBOOST_AVAILABLE, "XGBoost requiere un runtime OpenMP compatible")
class TFGClassifierAndArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = market_data()
        cls.classifier = fit_tfg_classifiers(cls.data)
        cls.clustering = fit_tfg_clustering(cls.data)

    def test_three_models_predict_with_class_order(self):
        result = predict_listing(self.classifier, self.data.iloc[[0]], "xgboost")
        self.assertIn(result["prediction"], (0, 1))
        self.assertAlmostEqual(result["probability_0"] + result["probability_1"], 1.0)
        self.assertEqual(set(self.classifier["models"]), {"logistic_regression", "random_forest", "xgboost"})

    def test_cross_validation_reports_fold_variation_and_generalization_gap(self):
        for metrics in self.classifier["metrics"].values():
            cv = metrics["cross_validation"]
            self.assertEqual(cv["folds"], 5)
            self.assertGreaterEqual(cv["validation_std"]["roc_auc"], 0)
            self.assertAlmostEqual(
                cv["auc_gap"],
                cv["train_roc_auc_mean"] - cv["validation_mean"]["roc_auc"],
            )
            self.assertIn("train_holdout_auc_gap", metrics)

    def test_versioned_artifacts_round_trip_without_overwriting(self):
        fingerprint = dataframe_fingerprint(self.data)
        with tempfile.TemporaryDirectory() as temporary:
            model_dir = Path(temporary) / "models"
            saved = save_artifacts(self.classifier, self.clustering, fingerprint, model_dir)
            restored = load_artifacts(saved, expected_fingerprint=fingerprint)
            self.assertTrue((saved / "xgboost_model.json").is_file())
            self.assertEqual(restored["classifier"]["feature_columns"], self.classifier["feature_columns"])
            with self.assertRaises(ArtifactCompatibilityError):
                load_artifacts(saved, expected_fingerprint="different-data")

    def test_shap_uses_saved_xgboost_for_global_and_single_row(self):
        from src.explainability import compute_global_shap, explain_instance
        from src.preprocessing import transform_tfg_classifier_features

        validation_rows = self.classifier["validation"]["xgboost"]["X_test"].iloc[:12]
        global_result = compute_global_shap(self.classifier, validation_rows, max_rows=12)
        raw_listing = self.data.iloc[[0]]
        encoded = transform_tfg_classifier_features(raw_listing, self.classifier["preprocessor"])
        local_result = explain_instance(self.classifier, global_result["explainer"], encoded)
        self.assertEqual(global_result["values"].shape, (12, len(self.classifier["feature_columns"])))
        self.assertEqual(len(local_result["values"]), len(self.classifier["feature_columns"]))


if __name__ == "__main__":
    unittest.main()
