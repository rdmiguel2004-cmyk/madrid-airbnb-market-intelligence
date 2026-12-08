import unittest

import pandas as pd

from src.economics import (
    AIRBNB_COMPARISON_MIN_REVENUE_EUR,
    IDEALISTA_RENT_EUR_M2_MONTH,
    RESIDENTIAL_REFERENCE_M2,
    annualize_cost_inputs,
    build_district_comparison,
    calculate_operating_result,
    residential_rent_table,
)


class EconomicCalculationTests(unittest.TestCase):
    def test_residential_annual_rent_uses_tfg_70_square_metre_formula(self):
        rent = residential_rent_table().set_index("distrito")
        self.assertEqual(RESIDENTIAL_REFERENCE_M2, 70)
        self.assertEqual(
            rent.loc["Centro", "alquiler_residencial_bruto_anual"],
            IDEALISTA_RENT_EUR_M2_MONTH["Centro"] * 70 * 12,
        )
        self.assertEqual(rent.loc["Centro", "alquiler_residencial_bruto_anual"], 22_260)

    def test_district_comparison_preserves_cutoff_and_gap_formulas(self):
        data = pd.DataFrame(
            {
                "neighbourhood_group_cleansed": ["Centro", "Centro", "Retiro", "Retiro"],
                "estimated_revenue_l365d": [16_500, 20_000, 17_000, 18_000],
            }
        )
        result = build_district_comparison(data).set_index("distrito")
        self.assertEqual(AIRBNB_COMPARISON_MIN_REVENUE_EUR, 16_500)
        self.assertEqual(result.loc["Centro", "anuncios_airbnb_comparables"], 1)
        self.assertEqual(result.loc["Centro", "facturacion_airbnb_bruta_media"], 20_000)
        residential = 26.5 * 70 * 12
        self.assertEqual(result.loc["Centro", "diferencia_absoluta_eur"], 20_000 - residential)
        self.assertAlmostEqual(
            result.loc["Centro", "diferencia_porcentual"],
            (20_000 - residential) / residential * 100,
        )

    def test_cost_modes_and_operating_metrics(self):
        costs = annualize_cost_inputs(
            100_000,
            {"limpieza": (500, "annual"), "gestion": (10, "percent")},
        )
        self.assertEqual(costs, {"limpieza": 500, "gestion": 10_000})
        result = calculate_operating_result(
            100_000,
            costs,
            acquisition_price=240_000,
            purchase_expenses=10_000,
        )
        self.assertEqual(result["total_operating_costs"], 10_500)
        self.assertEqual(result["operating_result"], 89_500)
        self.assertAlmostEqual(result["operating_margin_percent"], 89.5)
        self.assertAlmostEqual(result["operating_return_percent"], 89_500 / 250_000 * 100)

    def test_zero_gross_revenue_does_not_divide_by_zero(self):
        costs = annualize_cost_inputs(0, {"limpieza": (0, "percent")})
        result = calculate_operating_result(0, costs, acquisition_price=100_000)
        self.assertEqual(result["operating_result"], 0)
        self.assertIsNone(result["operating_margin_percent"])
        self.assertEqual(result["operating_return_percent"], 0)

    def test_invalid_or_negative_cost_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            annualize_cost_inputs(10_000, {"limpieza": (-1, "annual")})
        with self.assertRaises(ValueError):
            annualize_cost_inputs(10_000, {"limpieza": (1, "mensual")})
        with self.assertRaises(ValueError):
            calculate_operating_result(10_000, {"limpieza": -1})


if __name__ == "__main__":
    unittest.main()
