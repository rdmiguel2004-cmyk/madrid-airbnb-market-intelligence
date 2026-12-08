from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.market import (
    DatasetValidationError,
    local_madrid_csv_path,
    prepare_market_data,
    read_csv,
)
from src.economics import TARGET_INTERPRETATION_ES


st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
      :root { --ink:#142722; --muted:#63736d; --paper:#f4f6f2; --line:#dce4dc; --green:#16745c; --coral:#d85d47; }
      html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
      .stApp { background:var(--paper); color:var(--ink); }
      [data-testid="stSidebar"] { background:#e9eee8; border-right:1px solid var(--line); }
      h1,h2,h3 { font-family:'Manrope',sans-serif; color:var(--ink); letter-spacing:0 !important; }
      .masthead { display:flex; justify-content:space-between; align-items:flex-end; padding:1.15rem 0 1.35rem; border-bottom:1px solid var(--line); margin-bottom:1.2rem; }
      .eyebrow { color:var(--green); font:500 0.72rem 'DM Mono',monospace; text-transform:uppercase; letter-spacing:0.08em; }
      .masthead h1 { font-size:2rem; line-height:1.08; margin:0.35rem 0 0; }
      .masthead p { margin:0.35rem 0 0; color:var(--muted); font-size:0.92rem; }
      .stamp { font:500 0.72rem 'DM Mono',monospace; color:var(--muted); text-align:right; }
      .section-label { color:var(--muted); font:500 0.7rem 'DM Mono',monospace; text-transform:uppercase; margin:0.3rem 0 0.7rem; }
      [data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:5px; padding:0.95rem 1rem; }
    [data-testid="stMetricLabel"] { color:var(--muted); font-size:0.72rem; white-space:normal !important; overflow:visible !important; text-overflow:clip !important; }
    [data-testid="stMetricValue"] { font-family:'Manrope',sans-serif; color:var(--ink); font-size:1.55rem !important; line-height:1.2; overflow-wrap:anywhere; }
      div[data-testid="stTabs"] button { font-weight:600; }
      .note { border-left:3px solid var(--coral); padding:0.35rem 0 0.35rem 0.8rem; color:var(--muted); font-size:0.88rem; }
      .mono { font-family:'DM Mono',monospace; }
      footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_data(
    file_bytes: bytes | None,
    local_path: str | None,
    local_signature: tuple[int, int] | None,
) -> pd.DataFrame:
    if file_bytes is not None:
        import io

        raw = read_csv(io.BytesIO(file_bytes))
    elif local_path:
        raw = read_csv(local_path)
    else:
        raise DatasetValidationError("Selecciona un archivo CSV para comenzar.")
    return raw


with st.sidebar:
    st.markdown("### Madrid / Airbnb")
    st.caption("Market Intelligence · Trabajo de Fin de Grado")
    uploaded_file = st.file_uploader("Dataset Inside Airbnb (.csv)", type=["csv"])
    st.divider()
    min_availability = st.slider(
        "Disponibilidad mínima anual", min_value=0, max_value=300, value=90, step=15,
        help="El TFG utiliza más de 90 días para aproximar anuncios activos en el mercado.",
    )
    remove_outliers = st.toggle("Aplicar limpieza de outliers del TFG", value=True)
    currency_factor = st.number_input(
        "Conversión de precio a EUR", min_value=0.01, max_value=2.0, value=0.85,
        step=0.01, help="Factor 0.85 usado en el notebook original para convertir USD a EUR.",
    )
    st.divider()
    st.caption("Validación geográfica: coordenadas dentro del área de Madrid.")

local_csv = local_madrid_csv_path()
file_bytes = uploaded_file.getvalue() if uploaded_file else None
source_path = str(local_csv) if uploaded_file is None and local_csv.exists() else None
local_signature = (
    (local_csv.stat().st_mtime_ns, local_csv.stat().st_size)
    if source_path
    else None
)

try:
    raw_data = load_data(file_bytes, source_path, local_signature)
    raw_rows = len(raw_data)
    prepared = prepare_market_data(
        raw_data,
        min_availability=min_availability,
        remove_outliers=remove_outliers,
    )
except (DatasetValidationError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
    st.markdown(
        '<div class="masthead"><div><div class="eyebrow">Portfolio · Data Science</div>'
        '<h1>Madrid Airbnb<br>Market Intelligence</h1>'
        '<p>Exploración del mercado turístico y modelado de intensidad de explotación.</p>'
        '</div><div class="stamp">MADRID · ESPAÑA<br>INSIDE AIRBNB</div></div>',
        unsafe_allow_html=True,
    )
    st.error(str(exc))
    if source_path:
        st.info(
            "El archivo local `madrid.csv` no representa Madrid. Sube aquí la descarga "
            "correcta de Inside Airbnb para continuar."
        )
    else:
        st.info(
            "El CSV debe incluir coordenadas y las columnas de precio, ingresos, "
            "disponibilidad, barrio y tipo de habitación usadas en el TFG."
        )
    st.stop()
except (UnicodeDecodeError, OSError) as exc:
    st.error(f"No se pudo abrir el archivo: {exc}")
    st.stop()

prepared["price"] = prepared["price"] * currency_factor
prepared["estimated_revenue_l365d"] = prepared["estimated_revenue_l365d"] * currency_factor
prepared.attrs["revenue_p75"] = prepared["estimated_revenue_l365d"].quantile(0.75)

neighbourhoods = sorted(prepared["neighbourhood_cleansed"].dropna().unique().tolist())
room_types = sorted(prepared["room_type"].dropna().unique().tolist())
with st.sidebar:
    selected_neighbourhoods = st.multiselect(
        "Barrios", neighbourhoods, placeholder="Todos los barrios"
    )
    selected_room_types = st.multiselect(
        "Tipo de alojamiento", room_types, default=room_types
    )
    upper_price = int(max(50, prepared["price"].quantile(0.99)))
    max_price = st.slider(
        "Precio máximo por noche (EUR)",
        min_value=25,
        max_value=upper_price,
        value=upper_price,
        step=max(1, upper_price // 100),
    )

filtered = prepared.loc[
    (prepared["availability_365"] >= min_availability)
    & (prepared["room_type"].isin(selected_room_types))
    & (prepared["price"].le(max_price))
].copy()
if selected_neighbourhoods:
    filtered = filtered.loc[
        filtered["neighbourhood_cleansed"].isin(selected_neighbourhoods)
    ]
if filtered.empty:
    st.warning("No hay anuncios con estos filtros. Amplía la selección para continuar.")
    st.stop()

threshold = float(prepared.attrs["revenue_p75"])
tension_rate = float(filtered["objetivo_tension"].mean())
median_price = float(filtered["price"].median())
median_revenue = float(filtered["estimated_revenue_l365d"].median())

st.markdown(
    '<div class="masthead"><div><div class="eyebrow">Portfolio · Data Science</div>'
    '<h1>Madrid Airbnb<br>Market Intelligence</h1>'
    '<p>Intensidad de explotación, precios y estructura del mercado turístico.</p>'
    '</div><div class="stamp">INSIDE AIRBNB<br>ANÁLISIS DE MERCADO</div></div>',
    unsafe_allow_html=True,
)
st.markdown('<div class="section-label">Indicadores del mercado filtrado</div>', unsafe_allow_html=True)
metric_cols = st.columns(4)
metric_cols[0].metric("Anuncios", f"{len(filtered):,}")
metric_cols[1].metric("Precio mediano", f"€{median_price:,.0f}")
metric_cols[2].metric("Ingresos medianos", f"€{median_revenue / 1000:.1f}k")
metric_cols[3].metric("Anuncios de alta intensidad", f"{tension_rate:.1%}")
st.caption(
    f"P75 de ingresos estimados: €{threshold:,.0f} anuales · conversión aplicada: {currency_factor:.2f} · "
    "la etiqueta indica anuncios en el 25% superior de facturación bruta estimada."
)
st.info(TARGET_INTERPRETATION_ES)

overview_tab, map_tab = st.tabs(["Mercado", "Geografía"])

with overview_tab:
    left, right = st.columns([1.2, 0.8], gap="large")
    with left:
        st.markdown("#### Ingresos estimados por barrio")
        by_neighbourhood = (
            filtered.groupby("neighbourhood_cleansed", as_index=False)
            .agg(
                ingresos_medianos=("estimated_revenue_l365d", "median"),
                anuncios=("id", "count") if "id" in filtered else ("price", "count"),
                intensidad=("objetivo_tension", "mean"),
            )
            .sort_values("ingresos_medianos", ascending=True)
        )
        chart = px.bar(
            by_neighbourhood.tail(18),
            x="ingresos_medianos",
            y="neighbourhood_cleansed",
            color="intensidad",
            color_continuous_scale=["#8dc6aa", "#e4b85e", "#d85d47"],
            labels={
                "ingresos_medianos": "Ingresos estimados medianos (EUR)",
                "neighbourhood_cleansed": "Barrio",
                "intensidad": "Anuncios de alta intensidad",
            },
            hover_data={"anuncios": True, "intensidad": ":.1%"},
        )
        chart.update_layout(
            height=540,
            margin=dict(l=5, r=10, t=10, b=5),
            coloraxis_colorbar=dict(title="Tasa alta intensidad"),
        )
        st.plotly_chart(chart, width="stretch")
    with right:
        st.markdown("#### Precio y capacidad")
        scatter = px.scatter(
            filtered,
            x="accommodates",
            y="price",
            color="room_type",
            opacity=0.55,
            hover_data=["neighbourhood_cleansed", "estimated_revenue_l365d"],
            labels={
                "accommodates": "Huéspedes",
                "price": "Precio / noche (EUR)",
                "room_type": "Tipo",
            },
            color_discrete_sequence=["#16745c", "#d85d47", "#dfad4c", "#5576a7"],
        )
        scatter.update_layout(height=540, margin=dict(l=5, r=5, t=10, b=5))
        st.plotly_chart(scatter, width="stretch")
    st.markdown('<div class="section-label">Composición del mercado</div>', unsafe_allow_html=True)
    type_counts = filtered["room_type"].value_counts().rename_axis("Tipo").reset_index(name="Anuncios")
    types_chart = px.bar(
        type_counts,
        x="Tipo",
        y="Anuncios",
        color="Tipo",
        color_discrete_sequence=["#16745c", "#dfad4c", "#d85d47", "#5576a7"],
    )
    types_chart.update_layout(showlegend=False, height=280, margin=dict(l=5, r=5, t=10, b=5))
    st.plotly_chart(types_chart, width="stretch")

with map_tab:
    st.markdown("#### Distribución espacial de anuncios")
    map_color = st.selectbox(
        "Colorear por",
        ["objetivo_tension", "price", "estimated_revenue_l365d", "room_type"],
        format_func=lambda value: {
            "objetivo_tension": "Alta intensidad de facturación bruta",
            "price": "Precio por noche",
            "estimated_revenue_l365d": "Ingresos estimados",
            "room_type": "Tipo de alojamiento",
        }[value],
    )
    map_data = filtered.dropna(subset=["latitude", "longitude"]).copy()
    if len(map_data) > 8000:
        map_data = map_data.sample(8000, random_state=42)
        st.caption("Vista limitada a una muestra aleatoria de 8.000 anuncios para mejorar el rendimiento.")
    geo = px.scatter_map(
        map_data,
        lat="latitude",
        lon="longitude",
        color=map_color,
        hover_name="neighbourhood_cleansed",
        hover_data={"price": ":.0f", "estimated_revenue_l365d": ":.0f", "latitude": False, "longitude": False},
        color_continuous_scale=["#8dc6aa", "#e4b85e", "#d85d47"] if map_color != "room_type" else None,
        color_discrete_sequence=["#16745c", "#d85d47", "#dfad4c", "#5576a7"] if map_color == "room_type" else None,
        zoom=10,
        map_style="open-street-map",
        height=650,
        labels={
            "objetivo_tension": "Alta intensidad",
            "price": "Precio (EUR)",
            "estimated_revenue_l365d": "Ingresos (EUR)",
            "room_type": "Tipo",
        },
    )
    geo.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend_title_text="")
    st.plotly_chart(geo, width="stretch")
    st.caption("La validación del dataset comprueba coordenadas en el área metropolitana de Madrid.")
