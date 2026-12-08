from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import pandas as pd


IDEALISTA_SOURCE_DATE = "septiembre de 2025"
RESIDENTIAL_REFERENCE_M2 = 70
AIRBNB_COMPARISON_MIN_REVENUE_EUR = 16_500
TFG_REPORTED_TARGET_P75_EUR = 16_535
TARGET_INTERPRETATION_ES = (
    "La clasificación representa la pertenencia al grupo de mayor facturación bruta estimada "
    "del mercado analizado. No equivale a una clasificación de rentabilidad neta"
)
IDEALISTA_RENT_EUR_M2_MONTH = {
    "Centro": 26.5,
    "Salamanca": 27.6,
    "Chamberí": 25.5,
    "Retiro": 23.7,
    "Arganzuela": 21.2,
    "Moncloa-Aravaca": 21.3,
    "Chamartín": 22.9,
    "Tetuán": 22.2,
    "Puente de Vallecas": 19.7,
    "Usera": 19.1,
}


def residential_rent_table() -> pd.DataFrame:
    """Return the TFG's unchanged Idealista district rents for a 70 m² home."""
    result = pd.DataFrame(
        [
            {
                "distrito": district,
                "alquiler_eur_m2_mes": price,
                "alquiler_residencial_bruto_anual": price * RESIDENTIAL_REFERENCE_M2 * 12,
            }
            for district, price in IDEALISTA_RENT_EUR_M2_MONTH.items()
        ]
    )
    return result


def build_district_comparison(data: pd.DataFrame) -> pd.DataFrame:
    """Reproduce TFG section 4.5 and rank districts by gross-revenue gap."""
    required = {"neighbourhood_group_cleansed", "estimated_revenue_l365d"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError("Faltan columnas para la comparación por distrito: " + ", ".join(sorted(missing)))

    districts = data["neighbourhood_group_cleansed"].astype("string").str.strip()
    revenue = pd.to_numeric(data["estimated_revenue_l365d"], errors="coerce")
    eligible = pd.DataFrame({"distrito": districts, "facturacion_airbnb_bruta_media": revenue})
    eligible = eligible.loc[
        eligible["distrito"].notna()
        & eligible["facturacion_airbnb_bruta_media"].gt(AIRBNB_COMPARISON_MIN_REVENUE_EUR)
    ]
    airbnb = (
        eligible.groupby("distrito", as_index=False)
        .agg(
            facturacion_airbnb_bruta_media=("facturacion_airbnb_bruta_media", "mean"),
            anuncios_airbnb_comparables=("facturacion_airbnb_bruta_media", "size"),
        )
    )
    comparison = residential_rent_table().merge(airbnb, on="distrito", how="inner")
    comparison["diferencia_absoluta_eur"] = (
        comparison["facturacion_airbnb_bruta_media"]
        - comparison["alquiler_residencial_bruto_anual"]
    )
    comparison["diferencia_porcentual"] = (
        comparison["diferencia_absoluta_eur"]
        / comparison["alquiler_residencial_bruto_anual"].where(
            comparison["alquiler_residencial_bruto_anual"].ne(0)
        )
        * 100
    )
    comparison = comparison.sort_values("diferencia_absoluta_eur", ascending=False).reset_index(drop=True)
    comparison.insert(0, "ranking_brecha", range(1, len(comparison) + 1))
    return comparison


def annualize_cost_inputs(
    gross_revenue: float,
    cost_inputs: Mapping[str, tuple[float, str]],
) -> dict[str, float]:
    """Convert each single-mode cost entry to an annual amount."""
    gross = _nonnegative_finite(gross_revenue, "La facturación bruta")
    annual_costs: dict[str, float] = {}
    for name, (value, mode) in cost_inputs.items():
        amount = _nonnegative_finite(value, f"El coste {name}")
        if mode == "annual":
            annual_costs[name] = amount
        elif mode == "percent":
            annual_costs[name] = gross * amount / 100
        else:
            raise ValueError(f"Tipo de coste desconocido para {name}: {mode}")
    return annual_costs


def calculate_operating_result(
    gross_revenue: float,
    annual_costs: Mapping[str, float],
    acquisition_price: float = 0,
    purchase_expenses: float = 0,
) -> dict[str, Any]:
    """Calculate an assumption-based operating result and optional capital yield."""
    gross = _nonnegative_finite(gross_revenue, "La facturación bruta")
    costs = {
        name: _nonnegative_finite(value, f"El coste {name}")
        for name, value in annual_costs.items()
    }
    acquisition = _nonnegative_finite(acquisition_price, "El precio de adquisición")
    purchase = _nonnegative_finite(purchase_expenses, "Los gastos de compra")
    total_costs = float(sum(costs.values()))
    operating_result = gross - total_costs
    invested_capital = acquisition + purchase
    return {
        "gross_revenue": gross,
        "annual_costs": costs,
        "total_operating_costs": total_costs,
        "operating_result": operating_result,
        "operating_margin_percent": operating_result / gross * 100 if gross > 0 else None,
        "invested_capital": invested_capital,
        "operating_return_percent": operating_result / invested_capital * 100
        if invested_capital > 0
        else None,
    }


def _nonnegative_finite(value: float, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} debe ser un número no negativo.") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} debe ser un número no negativo.")
    return number
