import unittest

import pandas as pd

from src.market import (
    DatasetValidationError,
    parse_numeric,
    prepare_market_data,
    validate_madrid_dataset,
)
from src.modeling import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def listings(latitude=40.4168, longitude=-3.7038):
    return pd.DataFrame(
        {
            "neighbourhood_cleansed": ["Centro"] * 8,
            "room_type": ["Entire home/apt"] * 8,
            "property_type": ["Rental unit"] * 8,
            "accommodates": [2, 2, 3, 3, 4, 4, 5, 5],
            "bedrooms": [1, 1, 1, 1, 2, 2, 2, 2],
            "bathrooms": [1] * 8,
            "price": [80, 90, 100, 110, 120, 130, 140, 150],
            "minimum_nights": [2] * 8,
            "host_listings_count": [1, 1, 2, 2, 3, 3, 4, 4],
            "host_is_superhost": ["t", "f"] * 4,
            "host_response_rate": ["100%"] * 8,
            "instant_bookable": ["t", "f"] * 4,
            "availability_365": [180] * 8,
            "estimated_revenue_l365d": [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500],
            "latitude": [latitude] * 8,
            "longitude": [longitude] * 8,
            "amenities": ['["Air conditioning", "Elevator"]'] * 8,
        }
    )


class MarketDataTests(unittest.TestCase):
    def test_numeric_parser_handles_currency_and_locale_separators(self):
        parsed = parse_numeric(pd.Series(["€1.234,56", "$1,234.56", "1,25"]))
        self.assertEqual(parsed.tolist(), [1234.56, 1234.56, 1.25])

    def test_madrid_data_is_accepted_and_filtered(self):
        result = validate_madrid_dataset(listings())
        self.assertEqual(len(result), 8)
        self.assertAlmostEqual(result["distancia_centro_km"].iloc[0], 0, places=5)

    def test_non_madrid_data_is_rejected(self):
        with self.assertRaisesRegex(DatasetValidationError, "no parece corresponder a Madrid"):
            validate_madrid_dataset(listings(latitude=45.76, longitude=4.84))

    def test_target_uses_upper_quartile_and_preserves_amenities(self):
        result = prepare_market_data(listings(), remove_outliers=False)
        self.assertEqual(int(result["objetivo_tension"].sum()), 2)
        self.assertTrue(result["tiene_ac"].eq(1).all())
        self.assertTrue(result["tiene_ascensor"].eq(1).all())
        self.assertIn("distancia_centro_km", NUMERIC_FEATURES)
        self.assertNotIn("latitude", NUMERIC_FEATURES)
        self.assertNotIn("longitude", NUMERIC_FEATURES)
        self.assertIn("estimated_revenue_l365d", result.columns)
        model_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
        self.assertNotIn("estimated_revenue_l365d", model_features)
        self.assertNotIn("availability_365", model_features)


if __name__ == "__main__":
    unittest.main()
