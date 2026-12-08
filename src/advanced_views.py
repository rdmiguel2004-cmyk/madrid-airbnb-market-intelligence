from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.app_state import artifacts_for_data, current_project_data
from src.artifacts import dataframe_fingerprint, load_latest_artifacts
from src.clustering import (
    TFG_SEGMENT_NAMES,
    assign_cluster,
    cluster_explorer_frame,
    experiment_cluster_counts,
    recluster_tfg_data,
)
from src.explainability import (
    _shap_values_matrix,
    build_tree_explainer,
    contribution_table,
    dependence_frame,
    explain_instance,
    global_importance,
    natural_language_summary,
)
from src.economics import (
    AIRBNB_COMPARISON_MIN_REVENUE_EUR,
    IDEALISTA_SOURCE_DATE,
    RESIDENTIAL_REFERENCE_M2,
    TARGET_INTERPRETATION_ES,
    TFG_REPORTED_TARGET_P75_EUR,
    annualize_cost_inputs,
    build_district_comparison,
    calculate_operating_result,
    residential_rent_table,
)
from src.modeling import (
    ORIGINAL_MODEL_NAMES,
    feature_importances,
    predict_all_models,
    predict_listing,
)
from src.market import filter_market_data
from src.preprocessing import transform_tfg_classifier_features


PALETTE = ["#16745c", "#d85d47", "#dfad4c", "#5576a7"]
SEGMENT_PALETTE = PALETTE + ["#8b6bb1", "#4e9a98", "#c17a3c", "#8d6a5d"]


@st.cache_resource(show_spinner=False)
def _cached_explainer(run_id: str, _classifier: dict[str, Any]) -> Any:
    return build_tree_explainer(_classifier)


@st.cache_data(show_spinner=False, max_entries=4)
def _cached_global_shap(
    run_id: str,
    features: pd.DataFrame,
    _classifier: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    explainer = _cached_explainer(run_id, _classifier)
    explanation = explainer(features)
    values = _shap_values_matrix(explanation)
    return values, np.asarray(explanation.base_values), features.copy()


def _dataset_and_artifacts(page_key: str) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    try:
        data = current_project_data()
    except (OSError, ValueError) as exc:
        st.error(f"No se pudieron cargar los datos de Madrid: {exc}")
        st.stop()
    return data, artifacts_for_data(data, page_key)


def _training_required(artifacts: dict[str, Any] | None) -> bool:
    return artifacts is None


def _numeric(data: pd.DataFrame, column: str, fallback: float = 0.0) -> float:
    if column not in data:
        return fallback
    value = pd.to_numeric(data[column], errors="coerce").median()
    return float(value) if pd.notna(value) else fallback


def _segment_name_suggestions(profiles: pd.DataFrame, n_clusters: int) -> dict[int, str]:
    if n_clusters == 4 and set(profiles["cluster"]) == set(TFG_SEGMENT_NAMES):
        return TFG_SEGMENT_NAMES.copy()

    price_rank = profiles["price_median"].rank(pct=True, method="average")
    capacity_midpoint = profiles["capacity_mean"].median()
    suggestions = {}
    for row_index, row in profiles.iterrows():
        cluster_id = int(row["cluster"])
        rank = float(price_rank.loc[row_index])
        if rank > 2 / 3:
            price_profile = "Tarifa alta"
        elif rank <= 1 / 3:
            price_profile = "Tarifa accesible"
        else:
            price_profile = "Tarifa intermedia"
        capacity_profile = "capacidad amplia" if row["capacity_mean"] >= capacity_midpoint else "capacidad contenida"
        suggestions[cluster_id] = f"{price_profile} · {capacity_profile}"
    return suggestions


def _segment_display_name(cluster_bundle: dict[str, Any], cluster_id: int) -> str:
    n_clusters = int(cluster_bundle.get("config", {}).get("n_clusters", 4))
    default = TFG_SEGMENT_NAMES.get(cluster_id, f"Perfil {cluster_id + 1}") if n_clusters == 4 else f"Perfil {cluster_id + 1}"
    name = st.session_state.get(f"segment-name-{n_clusters}-{cluster_id}", default)
    name = str(name).strip() or default
    return f"Clúster {cluster_id} · {name}"


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_recluster(
    run_id: str,
    data_fingerprint: str,
    n_clusters: int,
    data: pd.DataFrame,
    _cluster_bundle: dict[str, Any],
) -> dict[str, Any]:
    return recluster_tfg_data(data, _cluster_bundle, n_clusters)


def _overfit_readout(gap: float) -> str:
    if gap > 0.15:
        return "La diferencia es grande; hay indicios fuertes de sobreajuste."
    if gap > 0.05:
        return "La diferencia es moderada; conviene revisar el sobreajuste."
    if gap >= 0:
        return "La diferencia es pequeña; no se aprecia una señal fuerte de sobreajuste."
    return "La validación rindió mejor que el entrenamiento; revisa la variación entre muestras."


def _categorical_options(data: pd.DataFrame, column: str) -> list[str]:
    if column not in data:
        return ["Desconocido"]
    return sorted(data[column].dropna().astype(str).unique().tolist()) or ["Desconocido"]


def _build_prediction_form(data: pd.DataFrame, key: str) -> pd.DataFrame | None:
    with st.form(key):
        st.markdown("#### Características del alojamiento")
        first, second, third = st.columns(3)
        with first:
            price = st.number_input("Precio / noche (EUR)", 0.0, 5000.0, _numeric(data, "price", 120.0), 5.0)
            guests = st.number_input("Capacidad", 1, 30, int(max(1, _numeric(data, "accommodates", 2))), 1)
            bedrooms = st.number_input("Dormitorios", 0, 20, int(max(0, _numeric(data, "bedrooms", 1))), 1)
            bathrooms = st.number_input("Baños", 0.0, 20.0, _numeric(data, "bathrooms", 1.0), 0.5)
            min_nights = st.number_input("Estancia mínima", 1, 365, int(max(1, _numeric(data, "minimum_nights", 2))), 1)
        with second:
            host_listings = st.number_input("Anuncios del anfitrión", 1, 10000, int(max(1, _numeric(data, "host_listings_count", 1))), 1)
            response_rate = st.slider("Tasa de respuesta (%)", 0.0, 100.0, _numeric(data, "host_response_rate", 90.0))
            rating = st.slider("Valoración general", 0.0, 5.0, min(5.0, _numeric(data, "review_scores_rating", 4.7)), 0.1)
            cleanliness = st.slider("Limpieza", 0.0, 5.0, min(5.0, _numeric(data, "review_scores_cleanliness", 4.7)), 0.1)
            distance = st.number_input("Distancia a Puerta del Sol (km)", 0.0, 80.0, _numeric(data, "distancia_centro_km", 3.0), 0.1)
        with third:
            property_type = st.selectbox("Tipo de propiedad", _categorical_options(data, "property_type"))
            room_type = st.selectbox("Tipo de habitación", _categorical_options(data, "room_type"))
            neighbourhood = st.selectbox("Barrio", _categorical_options(data, "neighbourhood_cleansed"))
            is_superhost = st.checkbox("Superhost", bool(round(_numeric(data, "host_is_superhost", 0))))
            instant_bookable = st.checkbox("Reserva inmediata", bool(round(_numeric(data, "instant_bookable", 0))))
        st.markdown("#### Servicios")
        amenity_columns = st.columns(4)
        amenities = {}
        for index, (column, label) in enumerate(
            [
                ("tiene_ac", "Aire acondicionado"),
                ("tiene_ascensor", "Ascensor"),
                ("tiene_piscina", "Piscina"),
                ("tiene_parking", "Parking"),
                ("tiene_terraza", "Terraza / balcón"),
                ("tiene_workspace", "Espacio de trabajo"),
                ("llegada_autonoma", "Llegada autónoma"),
            ]
        ):
            with amenity_columns[index % len(amenity_columns)]:
                amenities[column] = st.checkbox(label, bool(round(_numeric(data, column, 0))))
        submitted = st.form_submit_button("Predecir y asignar segmento", type="primary")

    if not submitted:
        return None
    row = {
        "price": price,
        "accommodates": guests,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "minimum_nights": min_nights,
        "host_listings_count": host_listings,
        "host_response_rate": response_rate,
        "review_scores_rating": rating,
        "review_scores_cleanliness": cleanliness,
        "distancia_centro_km": distance,
        "host_is_superhost": int(is_superhost),
        "instant_bookable": int(instant_bookable),
        "property_type": property_type,
        "room_type": room_type,
        "neighbourhood_cleansed": neighbourhood,
        **{column: int(value) for column, value in amenities.items()},
    }
    return pd.DataFrame([row])


def _prediction_cards(data: pd.DataFrame, artifacts: dict[str, Any], listing: pd.DataFrame) -> None:
    classifier = artifacts["classifier"]
    cluster_bundle = artifacts["clustering"]
    predictions = predict_all_models(classifier, listing)
    selected_cluster = assign_cluster(cluster_bundle, listing)
    st.session_state["ml_listing_input"] = listing.copy()
    st.session_state["ml_predictions"] = predictions
    st.session_state["ml_cluster"] = selected_cluster
    metrics = classifier["metrics"]

    st.markdown("#### ¿Cómo se sitúa este alojamiento?")
    st.info(TARGET_INTERPRETATION_ES)
    st.caption(
        "La probabilidad mostrada corresponde a pertenecer al grupo de mayor intensidad de facturación "
        "estimada del mercado analizado. No es una probabilidad de obtener beneficios."
    )
    cards = st.columns(4)
    for index, key in enumerate(classifier["models"]):
        prediction = predictions[key]
        label = "Clase predicha: alta intensidad" if prediction["prediction"] == 1 else "Clase predicha: baja intensidad"
        cards[index % 4].metric(
            ORIGINAL_MODEL_NAMES[key], label, f"Prob. grupo de alta facturación: {prediction['probability_1']:.1%}"
        )
    st.caption(
        f"Segmento K-Means: {_segment_display_name(cluster_bundle, selected_cluster)}. "
        "La probabilidad de clase 1 no representa una probabilidad de beneficio; una mayor facturación no implica necesariamente mayores beneficios."
    )
    profile = cluster_bundle["profiles"].set_index("cluster").loc[selected_cluster]
    profile_cols = st.columns(4)
    profile_cols[0].metric("Alojamientos del segmento", f"{int(profile['n_listings']):,}")
    profile_cols[1].metric("Precio medio", f"€{profile['price_mean']:,.0f}")
    profile_cols[2].metric("Capacidad media", f"{profile['capacity_mean']:.1f}")
    profile_cols[3].metric("Anuncios en grupo superior", f"{profile['tension_rate']:.1%}")

    selected_key = st.selectbox(
        "Modelo para explicar el resultado",
        list(classifier["models"]),
        format_func=lambda key: ORIGINAL_MODEL_NAMES[key],
        key="prediction_explain_model",
    )
    selected_prediction = predictions[selected_key]
    model_metrics = metrics[selected_key]
    cv = model_metrics["cross_validation"]
    validation_cols = st.columns(3)
    validation_cols[0].metric(
        "AUC · anuncios reservados para prueba",
        f"{model_metrics['holdout_roc_auc']:.3f}",
        help="AUC resume qué tan bien ordena el modelo los anuncios con ingresos sobre el P75 frente al resto.",
    )
    validation_cols[1].metric(
        "AUC medio · 5 pruebas",
        f"{cv['validation_mean']['roc_auc']:.3f} ± {cv['validation_std']['roc_auc']:.3f}",
    )
    validation_cols[2].metric("Diferencia entrenamiento-validación", f"{cv['auc_gap']:+.3f}")
    st.caption(
        f"{_overfit_readout(cv['auc_gap'])} La validación cruzada usa cinco particiones; "
        "AUC mide ordenación de casos y no es la probabilidad de que este anuncio alcance esos ingresos."
    )
    if selected_key == "xgboost":
        _render_local_shap(data, artifacts, listing, selected_prediction)


def _render_local_shap(
    data: pd.DataFrame,
    artifacts: dict[str, Any],
    listing: pd.DataFrame,
    prediction: dict[str, Any],
) -> None:
    classifier = artifacts["classifier"]
    run_id = artifacts["metadata"]["run_id"]
    explainer = _cached_explainer(run_id, classifier)
    encoded = prediction["features"]
    local = explain_instance(classifier, explainer, encoded)
    st.markdown("##### Explicación SHAP de la predicción")
    contributions = contribution_table(local, limit=12).sort_values("shap_value")
    figure = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=["absolute"] + ["relative"] * len(contributions) + ["total"],
            y=["Valor base"] + contributions["feature"].tolist() + ["Salida del modelo"],
            x=[local["base_value"]] + contributions["shap_value"].tolist() + [0],
            connector={"line": {"color": "#aebbb2"}},
            increasing={"marker": {"color": "#16745c"}},
            decreasing={"marker": {"color": "#d85d47"}},
            totals={"marker": {"color": "#142722"}},
        )
    )
    figure.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Contribución a la salida raw (log-odds)")
    st.plotly_chart(figure, width="stretch")
    for statement in natural_language_summary(local, prediction["probability_1"]):
        st.write(statement)


def clustering_page() -> None:
    st.title("Market Segmentation — K-Means Explorer")
    data, artifacts = _dataset_and_artifacts("clustering")
    if _training_required(artifacts):
        return
    bundle = artifacts["clustering"]
    saved_k = int(bundle["config"]["n_clusters"])
    max_k = max(2, min(8, len(data) - 1))
    selected_k = st.slider(
        "Número de clústeres",
        min_value=2,
        max_value=max_k,
        value=min(saved_k, max_k),
        key="clustering-k-selector",
        help="El valor 4 reproduce el K-Means guardado del TFG. Otros valores se calculan para esta vista.",
    )
    if selected_k == saved_k:
        active_bundle = bundle
    else:
        with st.spinner(f"Calculando una segmentación temporal con {selected_k} clústeres..."):
            active_bundle = _cached_recluster(
                artifacts["metadata"]["run_id"],
                dataframe_fingerprint(data),
                selected_k,
                data,
                bundle,
            )
    st.caption(
        f"El K-Means guardado del TFG usa K={saved_k}. Cambiar el valor aquí no modifica los artefactos guardados."
    )
    st.caption(TARGET_INTERPRETATION_ES + ". La facturación del grupo no es beneficio neto.")
    frame = cluster_explorer_frame(data, active_bundle).reset_index(names="listing_index")
    clusters = sorted(frame["cluster"].unique().tolist())
    profiles = active_bundle["profiles"].copy()
    suggestions = _segment_name_suggestions(profiles, selected_k)
    st.markdown("#### Nombres de los segmentos")
    name_columns = st.columns(2)
    segment_names: dict[int, str] = {}
    for index, cluster_id in enumerate(clusters):
        with name_columns[index % 2]:
            segment_names[cluster_id] = st.text_input(
                f"Clúster {cluster_id} · nombre ficticio",
                value=suggestions[cluster_id],
                key=f"segment-name-{selected_k}-{cluster_id}",
                help="Puedes conservar la sugerencia o escribir el nombre que usáis en el TFG.",
            ).strip() or suggestions[cluster_id]
    if selected_k == 4:
        st.caption(
            "Las sugerencias de K=4 recogen la lectura espacial del TFG. La ubicación no es una variable usada por K-Means; "
            "para otros valores de K, las sugerencias se basan en precio y capacidad."
        )
    else:
        st.caption(
            "Con otro K, las sugerencias describen precio y capacidad del perfil. Puedes editarlas para usar la interpretación del TFG."
        )

    def segment_label(cluster_id: int) -> str:
        return f"Clúster {cluster_id} · {segment_names[cluster_id]}"

    frame["segmento"] = frame["cluster"].map(segment_label)
    selected_clusters = st.multiselect(
        "Segmentos visibles",
        clusters,
        default=clusters,
        format_func=segment_label,
        key=f"cluster-visible-{selected_k}",
    )
    visible = frame.loc[frame["cluster"].isin(selected_clusters)].copy()
    visible["segmento"] = visible["cluster"].map(segment_label)
    profiles["segmento"] = profiles["cluster"].map(segment_label)

    st.markdown("#### Tamaño y perfil de los segmentos")
    first, second = st.columns([1, 1.5], gap="large")
    with first:
        counts = profiles[["cluster", "segmento", "n_listings", "market_share"]].copy()
        counts["market_share_label"] = counts["market_share"].map(lambda value: f"{value:.1%}")
        figure = px.bar(
            counts,
            x="segmento",
            y="n_listings",
            color="segmento",
            text="market_share_label",
            color_discrete_sequence=SEGMENT_PALETTE,
            labels={"segmento": "Segmento", "n_listings": "Anuncios"},
        )
        figure.update_layout(showlegend=False, height=360, xaxis_tickangle=-18)
        st.plotly_chart(figure, width="stretch")
    with second:
        st.dataframe(
            profiles.rename(
                columns={
                    "cluster": "ID",
                    "segmento": "Segmento",
                    "n_listings": "Anuncios",
                    "market_share": "Cuota de mercado",
                    "price_mean": "Precio medio",
                    "price_median": "Precio mediano",
                    "capacity_mean": "Capacidad media",
                    "host_listings_mean": "Anuncios / anfitrión",
                    "rating_mean": "Valoración media",
                    "tension_rate": "Anuncios en grupo sobre P75",
                }
            ).style.format(
                {"Cuota de mercado": "{:.1%}", "Anuncios en grupo sobre P75": "{:.1%}", "Precio medio": "€{:,.0f}", "Precio mediano": "€{:,.0f}", "Valoración media": "{:.2f}"}
            ),
            width="stretch",
            hide_index=True,
        )

    st.markdown("#### PCA bidimensional")
    plot_columns = [
        column for column in ["listing_url", "neighbourhood_cleansed", "room_type", "price", "accommodates", "host_listings_count", "review_scores_rating"]
        if column in visible.columns
    ]
    pca_figure = px.scatter(
        visible,
        x="pca_1",
        y="pca_2",
        color="segmento",
        hover_data=plot_columns,
        custom_data=["listing_index"],
        color_discrete_sequence=SEGMENT_PALETTE,
        labels={"color": "Segmento", "pca_1": "Componente principal 1", "pca_2": "Componente principal 2"},
        opacity=0.68,
    )
    pca_figure.update_layout(height=620, legend_title_text="Segmento")
    event = st.plotly_chart(
        pca_figure,
        width="stretch",
        key=f"cluster-pca-selection-{selected_k}",
        on_select="rerun",
        selection_mode=("points", "box", "lasso"),
    )
    selected_points = event.selection.points if event and hasattr(event, "selection") else []
    if selected_points:
        listing_index = int(selected_points[0]["customdata"][0])
        selected_listing = data.iloc[[listing_index]]
        cluster_id = int(active_bundle["labels"][listing_index])
        st.info(
            f"Anuncio seleccionado: {segment_label(cluster_id)}, "
            f"{selected_listing.iloc[0]['neighbourhood_cleansed']}, "
            f"precio €{selected_listing.iloc[0]['price']:,.0f}."
        )

    st.markdown("#### Comparar segmentos")
    compare_columns = st.multiselect(
        "Perfiles a comparar",
        clusters,
        default=clusters[: min(3, len(clusters))],
        format_func=segment_label,
        key=f"cluster-compare-{selected_k}",
    )
    compare_features = [
        column for column in ["price_mean", "capacity_mean", "host_listings_mean", "rating_mean", "tension_rate"]
        if column in profiles
    ]
    if compare_columns:
        compare = profiles.loc[profiles["cluster"].isin(compare_columns)]
        measure = st.selectbox("Métrica del perfil", compare_features, format_func=lambda value: {
            "price_mean": "Precio medio", "capacity_mean": "Capacidad", "host_listings_mean": "Anuncios del anfitrión", "rating_mean": "Valoración", "tension_rate": "Tasa de alta intensidad (> P75)"
        }[value])
        chart = px.bar(compare, x="segmento", y=measure, color="segmento", color_discrete_sequence=SEGMENT_PALETTE)
        st.plotly_chart(chart, width="stretch")

    st.markdown("#### Asignar un alojamiento nuevo")
    with st.form("new-cluster-listing"):
        columns = st.columns(4)
        values = {}
        for index, feature in enumerate(bundle["feature_columns"]):
            default = _numeric(data, feature)
            if feature in {"host_is_superhost", "instant_bookable", "tiene_ac", "tiene_terraza", "tiene_workspace", "llegada_autonoma"}:
                with columns[index % 4]:
                    values[feature] = int(st.checkbox(feature.replace("_", " ").title(), key=f"cluster-new-{feature}"))
            else:
                with columns[index % 4]:
                    values[feature] = st.number_input(feature.replace("_", " ").title(), value=default, key=f"cluster-new-{feature}")
        assign_submitted = st.form_submit_button("Asignar con esta segmentación")
    if assign_submitted:
        listing = pd.DataFrame([values])
        assigned = assign_cluster(active_bundle, listing)
        st.success(f"Asignación: {segment_label(assigned)}")
        profile = profiles.set_index("cluster").loc[assigned]
        st.write(
            f"{segment_label(assigned)}: {int(profile['n_listings']):,} anuncios, "
            f"precio medio €{profile['price_mean']:,.0f}, capacidad media "
            f"{profile['capacity_mean']:.1f} y valoración {profile['rating_mean']:.2f}."
        )

    with st.expander("Experimentación aislada con K"):
        k_values = st.multiselect("Valores de K", list(range(2, 9)), default=[2, 3, 4, 5, 6])
        if st.button("Calcular experimentos", key="run-k-experiments"):
            results = experiment_cluster_counts(data, bundle, values=k_values)
            st.dataframe(results, width="stretch", hide_index=True)
            if not results.empty:
                left, right = st.columns(2)
                left.plotly_chart(px.line(results, x="k", y="inertia", markers=True, title="Método del codo"), width="stretch")
                right.plotly_chart(px.line(results, x="k", y="silhouette", markers=True, title="Silhouette (muestra)"), width="stretch")
        st.caption("Los experimentos usan copias temporales y no modifican el artefacto original K=4.")


def prediction_page() -> None:
    st.title("Predicción de ingresos del alojamiento")
    st.info(TARGET_INTERPRETATION_ES)
    st.caption("La salida es una clasificación de facturación bruta estimada; no predice beneficios ni rentabilidad.")
    data, artifacts = _dataset_and_artifacts("prediction")
    if _training_required(artifacts):
        return
    listing = _build_prediction_form(data, "prediction-form")
    if listing is not None:
        _prediction_cards(data, artifacts, listing)
    elif "ml_listing_input" in st.session_state:
        st.markdown("#### Última predicción de esta sesión")
        _prediction_cards(data, artifacts, st.session_state["ml_listing_input"])
    else:
        st.info("Introduce las características del alojamiento para obtener una estimación con los tres modelos.")


def _get_global_explanation(artifacts: dict[str, Any]) -> dict[str, Any]:
    classifier = artifacts["classifier"]
    run_id = artifacts["metadata"]["run_id"]
    matrix = classifier["explanation_matrix"]
    rows = matrix.sample(min(len(matrix), 1200), random_state=42)
    values, bases, features = _cached_global_shap(run_id, rows, classifier)
    return {
        "explainer": _cached_explainer(run_id, classifier),
        "values": values,
        "base_values": bases,
        "features": features,
        "feature_names": features.columns.tolist(),
        "rows_explained": len(features),
    }


def shap_page() -> None:
    st.title("Explainable AI — SHAP Intelligence")
    st.info(TARGET_INTERPRETATION_ES)
    st.caption("Las contribuciones SHAP explican la salida del clasificador, no efectos causales sobre ingresos o beneficios.")
    data, artifacts = _dataset_and_artifacts("shap")
    if _training_required(artifacts):
        return
    try:
        global_result = _get_global_explanation(artifacts)
    except Exception as exc:
        st.error(f"No se pudo calcular SHAP para el XGBoost cargado: {exc}")
        return
    importance = global_importance(global_result)
    max_display = st.slider("Variables en el resumen SHAP", 5, min(30, len(importance)), min(15, len(importance)))
    top = importance.head(max_display)

    st.markdown("#### Ranking global · mean absolute SHAP")
    importance_chart = px.bar(
        top.sort_values("mean_abs_shap"),
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        color="mean_shap",
        color_continuous_scale="RdBu",
        labels={"mean_abs_shap": "Media de |SHAP|", "feature": "Variable", "mean_shap": "SHAP medio"},
    )
    st.plotly_chart(importance_chart, width="stretch")
    st.caption("SHAP global mide contribución al output del XGBoost; no es causalidad ni equivale a feature importance de árboles.")

    st.markdown("#### Summary plot interactivo")
    summary = go.Figure()
    y_labels = top["feature"].tolist()[::-1]
    for position, feature in enumerate(y_labels):
        column = global_result["feature_names"].index(feature)
        summary.add_trace(
            go.Scatter(
                x=global_result["values"][:, column],
                y=np.full(global_result["rows_explained"], position),
                mode="markers",
                name=feature,
                marker={
                    "size": 6,
                    "opacity": 0.62,
                    "color": global_result["features"][feature],
                    "colorscale": "RdBu",
                    "showscale": position == 0,
                    "colorbar": {"title": "Valor feature"},
                },
                hovertemplate=f"{feature}<br>SHAP: %{{x:.3f}}<br>Valor: %{{marker.color}}<extra></extra>",
            )
        )
    summary.update_layout(
        height=max(420, 26 * len(y_labels)),
        yaxis={"tickmode": "array", "tickvals": list(range(len(y_labels))), "ticktext": y_labels},
        xaxis_title="Valor SHAP (salida raw del modelo)",
        showlegend=False,
        margin=dict(l=10, r=20, t=10, b=30),
    )
    st.plotly_chart(summary, width="stretch")

    st.markdown("#### Dependencias e interacciones")
    features = global_result["feature_names"]
    col_a, col_b = st.columns(2)
    with col_a:
        primary = st.selectbox("Variable principal", features, index=features.index("price") if "price" in features else 0)
    with col_b:
        default_interaction = "accommodates" if primary == "price" and "accommodates" in features else features[min(1, len(features)-1)]
        interaction = st.selectbox("Color / interacción", features, index=features.index(default_interaction))
    dependent = dependence_frame(global_result, primary, interaction)
    scatter = px.scatter(
        dependent,
        x="feature_value",
        y="shap_value",
        color="interaction_value",
        color_continuous_scale="RdBu",
        opacity=0.65,
        labels={"feature_value": primary, "shap_value": "Valor SHAP", "interaction_value": interaction},
    )
    st.plotly_chart(scatter, width="stretch")
    room_dummy = next((name for name in features if name.startswith("room_type_")), None)
    if "price" in features and "accommodates" in features:
        st.markdown("**Precio × capacidad**")
        price_capacity = px.scatter(
            dependence_frame(global_result, "price", "accommodates"),
            x="feature_value", y="shap_value", color="interaction_value", color_continuous_scale="RdBu", opacity=0.65,
            labels={"feature_value": "Precio", "shap_value": "SHAP precio", "interaction_value": "Capacidad"},
        )
        st.plotly_chart(price_capacity, width="stretch")
    if "host_listings_count" in features and room_dummy:
        st.markdown("**Tamaño del gestor × tipo de habitación**")
        manager_room = px.scatter(
            dependence_frame(global_result, "host_listings_count", room_dummy),
            x="feature_value", y="shap_value", color="interaction_value", color_continuous_scale="RdBu", opacity=0.65,
            labels={"feature_value": "Anuncios del anfitrión", "shap_value": "SHAP tamaño del gestor", "interaction_value": room_dummy},
        )
        st.plotly_chart(manager_room, width="stretch")

    st.markdown("#### Explicación individual y comparación")
    left, right = st.columns(2)
    with left:
        first_index = st.selectbox("Alojamiento A", range(len(data)), index=0, key="shap-listing-a")
    with right:
        second_index = st.selectbox("Alojamiento B", range(len(data)), index=min(1, len(data)-1), key="shap-listing-b")
    classifier = artifacts["classifier"]
    explainer = global_result["explainer"]
    results = []
    for position, row_index in enumerate((first_index, second_index)):
        raw_listing = data.iloc[[row_index]]
        prediction = predict_listing(classifier, raw_listing, "xgboost")
        local = explain_instance(classifier, explainer, prediction["features"])
        results.append((prediction, local))
        outcome = "alta" if prediction["prediction"] == 1 else "baja"
        st.markdown(
            f"**Alojamiento {('A', 'B')[position]}** · clase predicha: {outcome} intensidad · "
            f"probabilidad de grupo de alta facturación: {prediction['probability_1']:.1%}"
        )
        for statement in natural_language_summary(local, prediction["probability_1"]):
            st.write(statement)

    compare = pd.DataFrame(
        {
            "feature": classifier["feature_columns"],
            "A": results[0][1]["values"],
            "B": results[1][1]["values"],
        }
    )
    compare["difference"] = compare["B"] - compare["A"]
    compare = compare.reindex(compare["difference"].abs().sort_values(ascending=False).index).head(15)
    st.markdown("##### SHAP Waterfall · alojamiento A")
    _waterfall(results[0][1], "Alojamiento A")
    st.markdown("##### Diferencia de contribuciones B − A")
    diff_chart = px.bar(compare.sort_values("difference"), x="difference", y="feature", orientation="h", color="difference", color_continuous_scale="RdBu")
    st.plotly_chart(diff_chart, width="stretch")
    st.session_state["shap_current_listing"] = data.iloc[[first_index]].copy()


def _waterfall(local: dict[str, Any], title: str) -> None:
    contributions = contribution_table(local, limit=15).sort_values("shap_value")
    chart = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=["absolute"] + ["relative"] * len(contributions) + ["total"],
            y=["Valor base"] + contributions["feature"].tolist() + ["Salida del modelo"],
            x=[local["base_value"]] + contributions["shap_value"].tolist() + [0],
            increasing={"marker": {"color": "#16745c"}},
            decreasing={"marker": {"color": "#d85d47"}},
            totals={"marker": {"color": "#142722"}},
        )
    )
    chart.update_layout(title=title, height=470, xaxis_title="Contribución SHAP a la salida raw (log-odds)")
    st.plotly_chart(chart, width="stretch")


def scenario_page() -> None:
    st.title("Scenario Simulator")
    try:
        economic_data = current_project_data()
    except (OSError, ValueError) as exc:
        st.error(f"No se pudieron cargar los datos de Madrid: {exc}")
        st.stop()
    economic_filtered = _market_filters(economic_data, "scenario-economic")
    if not economic_filtered.empty:
        _render_economic_scenario(economic_filtered, "scenario-economic")
    st.divider()
    st.markdown("## Simulador de clasificación del modelo")
    data, artifacts = _dataset_and_artifacts("scenario")
    if _training_required(artifacts):
        return
    if "ml_listing_input" in st.session_state:
        baseline = st.session_state["ml_listing_input"].copy()
    else:
        baseline = data.iloc[[0]].copy()
    st.info(TARGET_INTERPRETATION_ES)
    st.caption("El escenario compara la clase y la probabilidad de alta intensidad antes y después. No estima beneficios: una mayor facturación no implica necesariamente mayores beneficios.")
    with st.form("scenario-form"):
        left, right, third = st.columns(3)
        with left:
            price = st.number_input("Precio (EUR)", 0.0, 5000.0, float(baseline.iloc[0]["price"]), 5.0)
            capacity = st.number_input("Capacidad", 1, 30, int(baseline.iloc[0]["accommodates"]), 1)
            bedrooms = st.number_input("Dormitorios", 0, 20, int(baseline.iloc[0]["bedrooms"] or 0), 1)
        with right:
            distance = st.number_input("Distancia al centro (km)", 0.0, 80.0, float(baseline.iloc[0]["distancia_centro_km"]), 0.1)
            host_count = st.number_input("Anuncios del anfitrión", 1, 10000, int(baseline.iloc[0]["host_listings_count"]), 1)
            room_type = st.selectbox("Tipo de habitación", _categorical_options(data, "room_type"), index=_categorical_options(data, "room_type").index(str(baseline.iloc[0]["room_type"])) if str(baseline.iloc[0]["room_type"]) in _categorical_options(data, "room_type") else 0)
        with third:
            property_type = st.selectbox("Tipo de propiedad", _categorical_options(data, "property_type"), index=_categorical_options(data, "property_type").index(str(baseline.iloc[0]["property_type"])) if str(baseline.iloc[0]["property_type"]) in _categorical_options(data, "property_type") else 0)
            response = st.slider("Tasa de respuesta (%)", 0.0, 100.0, float(baseline.iloc[0]["host_response_rate"] or 0.0))
            superhost = st.checkbox("Superhost", bool(baseline.iloc[0]["host_is_superhost"]))
        model_key = st.selectbox("Modelo", list(ORIGINAL_MODEL_NAMES), format_func=lambda key: ORIGINAL_MODEL_NAMES[key])
        submitted = st.form_submit_button("Comparar escenario", type="primary")
    if not submitted:
        return

    changed = baseline.copy()
    changed.loc[:, "price"] = price
    changed.loc[:, "accommodates"] = capacity
    changed.loc[:, "bedrooms"] = bedrooms
    changed.loc[:, "distancia_centro_km"] = distance
    changed.loc[:, "host_listings_count"] = host_count
    changed.loc[:, "room_type"] = room_type
    changed.loc[:, "property_type"] = property_type
    changed.loc[:, "host_response_rate"] = response
    changed.loc[:, "host_is_superhost"] = int(superhost)

    classifier = artifacts["classifier"]
    clustering = artifacts["clustering"]
    baseline_prediction = predict_listing(classifier, baseline, model_key)
    changed_prediction = predict_listing(classifier, changed, model_key)
    baseline_cluster = assign_cluster(clustering, baseline)
    changed_cluster = assign_cluster(clustering, changed)
    before, after = st.columns(2)
    before.metric(
        "Probabilidad grupo alta intensidad · escenario base",
        f"{baseline_prediction['probability_1']:.1%}",
        help="Probabilidad de pertenecer al grupo de alta facturación bruta estimada, no de obtener beneficios.",
    )
    after.metric(
        "Probabilidad grupo alta intensidad · escenario modificado",
        f"{changed_prediction['probability_1']:.1%}",
        delta=f"{changed_prediction['probability_1'] - baseline_prediction['probability_1']:+.1%}",
        help="Probabilidad de pertenecer al grupo de alta facturación bruta estimada, no de obtener beneficios.",
    )
    st.write(
        f"Clase predicha: {'alta' if baseline_prediction['prediction'] else 'baja'} intensidad → "
        f"{'alta' if changed_prediction['prediction'] else 'baja'} intensidad. "
        f"Segmento: {_segment_display_name(clustering, baseline_cluster)} → "
        f"{_segment_display_name(clustering, changed_cluster)}. "
        f"Modelo: {ORIGINAL_MODEL_NAMES[model_key]}."
    )
    st.caption("Las variaciones de probabilidad y SHAP son cambios en la predicción del modelo, no efectos causales en la facturación real o el beneficio. Las variables de coste no forman parte del modelo original.")

    if model_key == "xgboost":
        try:
            run_id = artifacts["metadata"]["run_id"]
            explainer = _cached_explainer(run_id, classifier)
            local_before = explain_instance(classifier, explainer, baseline_prediction["features"])
            local_after = explain_instance(classifier, explainer, changed_prediction["features"])
            difference = pd.DataFrame(
                {"feature": classifier["feature_columns"], "base": local_before["values"], "scenario": local_after["values"]}
            )
            difference["delta"] = difference["scenario"] - difference["base"]
            difference = difference.reindex(difference["delta"].abs().sort_values(ascending=False).index).head(12)
            figure = px.bar(difference.sort_values("delta"), x="delta", y="feature", orientation="h", color="delta", color_continuous_scale="RdBu")
            figure.update_layout(title="Diferencia SHAP · escenario − base", xaxis_title="Cambio en salida raw del modelo")
            st.plotly_chart(figure, width="stretch")
        except Exception as exc:
            st.warning(f"No se pudo calcular SHAP para comparar el escenario: {exc}")


def model_performance_page() -> None:
    st.title("Model Performance")
    data, artifacts = _dataset_and_artifacts("performance")
    if _training_required(artifacts):
        return
    st.info(TARGET_INTERPRETATION_ES)
    st.caption("Accuracy, recall, F1 y ROC AUC evalúan la clasificación de intensidad de facturación, no la rentabilidad económica.")
    classifier = artifacts["classifier"]
    metrics = classifier["metrics"]
    rows = [
        {"Modelo": ORIGINAL_MODEL_NAMES[key], **{name: metrics[key][name] for name in ("accuracy", "precision", "recall", "f1", "roc_auc")}}
        for key in ORIGINAL_MODEL_NAMES
    ]
    results = pd.DataFrame(rows).rename(
        columns={"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC AUC"}
    )
    st.dataframe(results.style.format({column: "{:.3f}" for column in results.columns if column != "Modelo"}), width="stretch", hide_index=True)
    st.caption("Estas métricas usan un conjunto de prueba separado. La validación cruzada se calcula solo con los datos de entrenamiento; el test se reserva para una comprobación final.")

    st.markdown("#### ¿Cómo generaliza cada modelo?")
    overfit_rows = []
    for key in ORIGINAL_MODEL_NAMES:
        cv = metrics[key]["cross_validation"]
        overfit_rows.append(
            {
                "Modelo": ORIGINAL_MODEL_NAMES[key],
                "AUC entrenamiento": metrics[key]["train_roc_auc"],
                "AUC test": metrics[key]["holdout_roc_auc"],
                "AUC validación cruzada (media)": cv["validation_mean"]["roc_auc"],
                "Variación entre folds": cv["validation_std"]["roc_auc"],
                "Diferencia entrenamiento-validación": cv["auc_gap"],
                "Lectura sencilla": _overfit_readout(cv["auc_gap"]),
            }
        )
    overfit_table = pd.DataFrame(overfit_rows)
    st.dataframe(
        overfit_table.style.format(
            {
                "AUC entrenamiento": "{:.3f}",
                "AUC test": "{:.3f}",
                "AUC validación cruzada (media)": "{:.3f}",
                "Variación entre folds": "{:.3f}",
                "Diferencia entrenamiento-validación": "{:+.3f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Lectura orientativa basada en la diferencia de AUC entre entrenamiento y validación: ≤0,05 pequeña; "
        ">0,05 moderada; >0,15 alta. No es una prueba concluyente: también importan "
        "la variación entre folds, el conjunto de prueba y una validación con datos de otra fecha."
    )
    auc_comparison = pd.DataFrame(
        [
            {"Modelo": ORIGINAL_MODEL_NAMES[key], "Muestra": sample, "ROC AUC": value}
            for key in ORIGINAL_MODEL_NAMES
            for sample, value in [
                ("Entrenamiento", metrics[key]["train_roc_auc"]),
                ("Validación cruzada", metrics[key]["cross_validation"]["validation_mean"]["roc_auc"]),
                ("Test", metrics[key]["holdout_roc_auc"]),
            ]
        ]
    )
    st.plotly_chart(
        px.bar(auc_comparison, x="Modelo", y="ROC AUC", color="Muestra", barmode="group", range_y=[0, 1]),
        width="stretch",
    )

    st.caption("Las métricas históricas del notebook pertenecen a otra ejecución y se muestran aparte; no son directamente comparables con este run.")
    historical = pd.DataFrame(
        [
            {"Modelo": ORIGINAL_MODEL_NAMES[key], **values}
            for key, values in {
                "logistic_regression": {"Accuracy": 0.7903, "Recall": 0.4583, "ROC AUC": 0.8387, "F1": 0.5221},
                "random_forest": {"Accuracy": 0.8503, "Recall": 0.5915, "ROC AUC": 0.9222, "F1": 0.6639},
                "xgboost": {"Accuracy": 0.8690, "Recall": 0.7555, "ROC AUC": 0.9383, "F1": 0.7424},
            }.items()
        ]
    )
    with st.expander("Resultados guardados en la exportación del TFG (no comparables directamente)"):
        st.dataframe(historical, width="stretch", hide_index=True)

    roc = go.Figure()
    confusion_cols = st.columns(3)
    for index, key in enumerate(classifier["models"]):
        curves = metrics[key]["roc_curve"]
        roc.add_trace(
            go.Scatter(
                x=curves["false_positive_rate"],
                y=curves["true_positive_rate"],
                mode="lines",
                name=f"{ORIGINAL_MODEL_NAMES[key]} · AUC {metrics[key]['roc_auc']:.3f}",
            )
        )
        matrix = np.asarray(metrics[key]["confusion_matrix"])
        heatmap = px.imshow(matrix, text_auto=True, color_continuous_scale="Blues", labels={"x": "Predicción", "y": "Real", "color": "Anuncios"}, x=["Baja", "Alta"], y=["Baja", "Alta"], title=ORIGINAL_MODEL_NAMES[key])
        confusion_cols[index].plotly_chart(heatmap, width="stretch")
    roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "#aebbb2"}, showlegend=False))
    roc.update_layout(title="Curvas ROC · test estratificado", xaxis_title="Tasa de falsos positivos", yaxis_title="Tasa de verdaderos positivos", height=450)
    st.plotly_chart(roc, width="stretch")

    importances = feature_importances(classifier).reset_index(names="feature")
    importance_long = importances.melt(id_vars="feature", var_name="Modelo", value_name="Importancia")
    importance_chart = px.bar(importance_long.nlargest(45, "Importancia"), x="Importancia", y="feature", color="Modelo", barmode="group", orientation="h")
    st.markdown("#### Feature importance de árboles")
    st.plotly_chart(importance_chart, width="stretch")


def about_page() -> None:
    st.title("About the Project")
    st.markdown(
        """
        Esta aplicación desarrolla el TFG de análisis de alojamientos de Madrid. Los modelos conservan la etiqueta `objetivo_tension`: facturación anual bruta estimada por encima del percentil 75 del mercado analizado. No es una medida del alquiler residencial ni una garantía de rentabilidad.

        Los artefactos se entrenan bajo demanda y se guardan en una nueva carpeta por ejecución; no se reemplazan versiones anteriores. El notebook conserva la ejecución histórica. Los modelos reentrenados sobre el CSV actual se identifican como una ejecución nueva.
        """
    )
    st.info(TARGET_INTERPRETATION_ES)
    st.write("Huella del dataset, parámetros y versiones de paquetes quedan en `models/run-*/metadata.json`.")


def _market_filters(data: pd.DataFrame, key: str) -> pd.DataFrame:
    with st.sidebar:
        st.markdown("#### Filtros de mercado")
        neighbourhoods = sorted(data["neighbourhood_cleansed"].dropna().unique().tolist())
        room_types = sorted(data["room_type"].dropna().unique().tolist())
        selected_neighbourhoods = st.multiselect(
            "Barrios", neighbourhoods, key=f"{key}-neighbourhoods"
        )
        selected_room_types = st.multiselect(
            "Tipo de alojamiento", room_types, default=room_types, key=f"{key}-rooms"
        )
        min_availability = st.slider(
            "Disponibilidad mínima", 0, 300, 90, 15, key=f"{key}-availability"
        )
        max_price = st.slider(
            "Precio máximo (EUR)",
            25,
            int(max(50, data["price"].quantile(0.99))),
            int(max(50, data["price"].quantile(0.99))),
            key=f"{key}-price",
        )
    return filter_market_data(
        data,
        neighbourhoods=selected_neighbourhoods or None,
        room_types=selected_room_types or None,
        min_availability=min_availability,
        max_price=max_price,
    )


def _render_economic_scenario(data: pd.DataFrame, key: str) -> None:
    st.markdown("### Simulador experimental de costes")
    revenues = pd.to_numeric(data.get("estimated_revenue_l365d"), errors="coerce").dropna()
    if revenues.empty:
        st.warning("No hay facturación estimada válida para iniciar el simulador.")
        return

    initial_gross = max(0.0, float(revenues.median()))
    st.caption(
        f"La facturación inicial es la mediana observada en la muestra filtrada (€{initial_gross:,.0f}); "
        "puedes editarla. Todos los costes parten de cero y son supuestos que introduces tú."
    )
    gross = st.number_input(
        "Facturación bruta anual supuesta (EUR)",
        min_value=0.0,
        value=initial_gross,
        step=500.0,
        key=f"{key}-gross",
        help="Valor editable. La estimación del dataset no es un dato observado de reservas ni beneficio.",
    )

    cost_categories = [
        ("limpieza", "Limpieza"),
        ("suministros", "Suministros"),
        ("mantenimiento", "Mantenimiento"),
        ("gestion", "Gestión del alojamiento"),
        ("comunidad", "Comunidad"),
        ("seguros", "Seguros"),
        ("impuestos_otros", "Impuestos y otros gastos"),
        ("otros_operativos", "Otros costes operativos"),
    ]
    st.markdown("#### Costes operativos supuestos")
    st.caption(
        "Para cada categoría elige una sola modalidad: importe anual o porcentaje de la facturación bruta. "
        "No repitas un gasto en dos categorías."
    )
    cost_inputs: dict[str, tuple[float, str]] = {}
    columns = st.columns(2)
    for index, (cost_key, label) in enumerate(cost_categories):
        with columns[index % 2]:
            mode_label = st.selectbox(
                f"Modalidad · {label}",
                ["EUR anuales", "% de facturación"],
                key=f"{key}-{cost_key}-mode",
            )
            amount = st.number_input(
                f"{label} · {'%' if mode_label.startswith('%') else 'EUR/año'}",
                min_value=0.0,
                value=0.0,
                step=100.0 if mode_label.startswith("EUR") else 1.0,
                key=f"{key}-{cost_key}-amount",
            )
            cost_inputs[cost_key] = (amount, "percent" if mode_label.startswith("%") else "annual")

    try:
        annual_costs = annualize_cost_inputs(gross, cost_inputs)
        include_capital = st.checkbox(
            "Calcular también rentabilidad operativa aproximada sobre capital invertido",
            value=False,
            key=f"{key}-include-capital",
        )
        acquisition_price = 0.0
        purchase_expenses = 0.0
        if include_capital:
            capital_cols = st.columns(2)
            acquisition_price = capital_cols[0].number_input(
                "Precio de adquisición del inmueble (EUR)",
                min_value=0.0,
                value=0.0,
                step=10000.0,
                key=f"{key}-acquisition",
            )
            purchase_expenses = capital_cols[1].number_input(
                "Gastos de compra introducidos por ti (EUR)",
                min_value=0.0,
                value=0.0,
                step=1000.0,
                key=f"{key}-purchase-expenses",
            )
        result = calculate_operating_result(
            gross,
            annual_costs,
            acquisition_price=acquisition_price,
            purchase_expenses=purchase_expenses,
        )
    except ValueError as exc:
        st.error(str(exc))
        return

    total_costs = result["total_operating_costs"]
    operating_result = result["operating_result"]
    metrics = st.columns(4)
    metrics[0].metric("Facturación bruta anual", f"€{gross:,.0f}")
    metrics[1].metric("Costes operativos introducidos", f"€{total_costs:,.0f}")
    metrics[2].metric("Resultado operativo estimado", f"€{operating_result:,.0f}")
    margin = result["operating_margin_percent"]
    metrics[3].metric("Margen operativo estimado", "N/D" if margin is None else f"{margin:.1f}%")
    if include_capital:
        roi = result["operating_return_percent"]
        st.metric(
            "Rentabilidad operativa aproximada sobre capital introducido",
            "N/D" if roi is None else f"{roi:.2f}%",
            help="Resultado operativo estimado dividido por precio de adquisición más gastos de compra introducidos.",
        )
    st.caption(
        "Fórmulas: costes operativos = suma de costes anuales y porcentajes aplicados a la facturación; "
        "resultado operativo = facturación bruta − costes operativos; margen operativo = resultado operativo / "
        "facturación bruta × 100 (N/D si la facturación es cero). Rentabilidad sobre capital = resultado operativo / "
        "(precio de adquisición + gastos de compra) × 100 (N/D si el capital es cero)."
    )
    st.info(
        "Simulación editable, no dato real de Inside Airbnb ni predicción garantizada. El resultado es operativo, "
        "no beneficio neto después de impuestos. No se incluyen financiación, amortización ni otros conceptos "
        "salvo los que introduzcas expresamente; la partida de impuestos no calcula tu liquidación fiscal."
    )

    st.markdown("#### De facturación bruta a resultado operativo")
    waterfall = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=["absolute"] + ["relative"] * len(cost_categories) + ["total"],
            y=["Facturación bruta"]
            + [label for _, label in cost_categories]
            + ["Resultado operativo estimado"],
            x=[gross]
            + [-annual_costs[cost_key] for cost_key, _ in cost_categories]
            + [0],
            connector={"line": {"color": "#aebbb2"}},
            increasing={"marker": {"color": "#16745c"}},
            decreasing={"marker": {"color": "#d85d47"}},
            totals={"marker": {"color": "#142722"}},
        )
    )
    waterfall.update_layout(height=390, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="EUR anuales")
    st.plotly_chart(waterfall, width="stretch")

    fixed_costs = sum(value for value, mode in cost_inputs.values() if mode == "annual")
    variable_cost_percent = sum(value for value, mode in cost_inputs.values() if mode == "percent")
    max_percent = max(100.0, variable_cost_percent * 1.25)
    cost_rates = np.linspace(0, max_percent, 51)
    sensitivity = pd.DataFrame(
        {
            "Porcentaje variable agregado de la facturación": cost_rates,
            "Resultado operativo ilustrativo (EUR)": gross - fixed_costs - gross * cost_rates / 100,
        }
    )
    sensitivity_chart = px.line(
        sensitivity,
        x="Porcentaje variable agregado de la facturación",
        y="Resultado operativo ilustrativo (EUR)",
        labels={
            "Porcentaje variable agregado de la facturación": "% de facturación aplicado a costes variables",
            "Resultado operativo ilustrativo (EUR)": "Resultado operativo estimado (EUR)",
        },
    )
    sensitivity_chart.add_vline(x=variable_cost_percent, line_dash="dash", line_color="#d85d47")
    sensitivity_chart.update_layout(height=340, margin=dict(l=10, r=10, t=15, b=10))
    st.plotly_chart(sensitivity_chart, width="stretch")
    st.caption(
        f"Sensibilidad: mantiene los costes anuales fijos (€{fixed_costs:,.0f}) y cambia el porcentaje agregado "
        f"de costes variables. La línea discontinua marca tu supuesto actual ({variable_cost_percent:.1f}%)."
    )

    st.markdown("### Comparación de tres escenarios")
    try:
        district_table = build_district_comparison(data)
    except ValueError as exc:
        st.warning(f"No se puede construir la comparación residencial con esta muestra: {exc}")
        district_table = pd.DataFrame()
    if district_table.empty:
        st.warning(
            f"No hay distritos comparables tras los filtros y el corte original de facturación Airbnb "
            f"> €{AIRBNB_COMPARISON_MIN_REVENUE_EUR:,.0f}."
        )
        return
    district = st.selectbox(
        "Distrito residencial de referencia",
        district_table["distrito"].tolist(),
        key=f"{key}-scenario-district",
    )
    selected = district_table.loc[district_table["distrito"] == district].iloc[0]
    airbnb_gross = float(selected["facturacion_airbnb_bruta_media"])
    residential_gross = float(selected["alquiler_residencial_bruto_anual"])
    scenario_rows = pd.DataFrame(
        [
            {
                "Escenario": "Airbnb · facturación bruta media del distrito",
                "Ingreso bruto anual (EUR)": airbnb_gross,
                "Costes operativos supuestos (EUR)": 0.0,
                "Resultado operativo estimado (EUR)": np.nan,
                "Diferencia bruta vs residencial (EUR)": airbnb_gross - residential_gross,
            },
            {
                "Escenario": f"Residencial · vivienda de {RESIDENTIAL_REFERENCE_M2} m²",
                "Ingreso bruto anual (EUR)": residential_gross,
                "Costes operativos supuestos (EUR)": 0.0,
                "Resultado operativo estimado (EUR)": np.nan,
                "Diferencia bruta vs residencial (EUR)": 0.0,
            },
            {
                "Escenario": "Airbnb · facturación editable menos tus costes",
                "Ingreso bruto anual (EUR)": gross,
                "Costes operativos supuestos (EUR)": total_costs,
                "Resultado operativo estimado (EUR)": operating_result,
                "Diferencia bruta vs residencial (EUR)": gross - residential_gross,
            },
        ]
    )
    scenario_rows["Diferencia operativa vs ingreso residencial bruto (EUR)"] = [
        np.nan,
        np.nan,
        operating_result - residential_gross,
    ]
    st.dataframe(
        scenario_rows.style.format(
            {
                "Ingreso bruto anual (EUR)": "€{:,.0f}",
                "Costes operativos supuestos (EUR)": "€{:,.0f}",
                "Resultado operativo estimado (EUR)": lambda value: "N/D" if pd.isna(value) else f"€{value:,.0f}",
                "Diferencia bruta vs residencial (EUR)": "€{:+,.0f}",
                "Diferencia operativa vs ingreso residencial bruto (EUR)": lambda value: "N/D" if pd.isna(value) else f"€{value:+,.0f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    comparison_chart = px.bar(
        scenario_rows,
        x="Escenario",
        y="Ingreso bruto anual (EUR)",
        color="Escenario",
        color_discrete_sequence=PALETTE,
        title="Ingresos brutos de referencia por escenario",
    )
    comparison_chart.add_scatter(
        x=scenario_rows["Escenario"],
        y=scenario_rows["Resultado operativo estimado (EUR)"],
        mode="markers",
        name="Resultado operativo Airbnb simulado",
        marker={"size": 13, "symbol": "diamond", "color": "#d85d47"},
    )
    comparison_chart.update_layout(height=430, showlegend=False, xaxis_tickangle=-15, yaxis_title="EUR anuales")
    st.plotly_chart(comparison_chart, width="stretch")
    st.warning(
        "La comparación mezcla facturación bruta Airbnb de una muestra heterogénea, una vivienda residencial "
        f"de referencia de {RESIDENTIAL_REFERENCE_M2} m² y un resultado operativo turístico con costes supuestos. "
        "El ingreso residencial no descuenta gastos, por lo que la diferencia operativa no es una comparación "
        "homogénea de beneficio ni una garantía de mayor rentabilidad."
    )


def economic_performance_page() -> None:
    st.title("Economic Performance Analyzer")
    st.caption("Facturación estimada, costes introducidos y resultado operativo: conceptos distintos.")
    try:
        data = current_project_data()
    except (OSError, ValueError) as exc:
        st.error(f"No se pudieron cargar los datos de Madrid: {exc}")
        st.stop()
    filtered = _market_filters(data, "economic-page")
    if filtered.empty:
        st.warning("No hay alojamientos con esos filtros.")
        return
    revenues = pd.to_numeric(filtered["estimated_revenue_l365d"], errors="coerce").dropna()
    if revenues.empty:
        st.warning("No hay facturación estimada válida con esos filtros.")
        return

    st.info(TARGET_INTERPRETATION_ES)
    current_threshold = float(data.attrs.get("revenue_p75", TFG_REPORTED_TARGET_P75_EUR))
    st.caption(
        f"La clase del TFG se define con facturación bruta > P75. Referencia histórica aproximada del TFG: "
        f"€{TFG_REPORTED_TARGET_P75_EUR:,.0f}; P75 del conjunto actual preparado: €{current_threshold:,.0f}. "
        "El cambio al reproducir puede deberse a la muestra, fecha, filtros y preparación del dataset."
    )
    st.markdown("### A. Facturación bruta estimada")
    mean_revenue = float(revenues.mean())
    median_revenue = float(revenues.median())
    metrics = st.columns(3)
    metrics[0].metric("Anuncios en la muestra", f"{len(revenues):,}")
    metrics[1].metric("Facturación media por anuncio", f"€{mean_revenue:,.0f}")
    metrics[2].metric("Facturación mediana por anuncio", f"€{median_revenue:,.0f}")
    st.caption(
        "`estimated_revenue_l365d` es una estimación anual bruta de Inside Airbnb. El dataset no contiene "
        "una medición fiable de costes que permita calcular beneficio neto."
    )

    tab_neighbourhood, tab_type, tab_capacity, tab_intensity = st.tabs(
        ["Por barrio", "Por tipo", "Por capacidad", "Alta / baja intensidad"]
    )
    with tab_neighbourhood:
        neighborhood = (
            filtered.groupby("neighbourhood_cleansed", as_index=False)
            .agg(
                anuncios=("estimated_revenue_l365d", "size"),
                facturacion_media=("estimated_revenue_l365d", "mean"),
                facturacion_mediana=("estimated_revenue_l365d", "median"),
            )
            .nlargest(20, "facturacion_media")
            .sort_values("facturacion_media")
        )
        chart = px.bar(
            neighborhood,
            x="facturacion_media",
            y="neighbourhood_cleansed",
            color="facturacion_mediana",
            hover_data={"anuncios": True, "facturacion_mediana": ":.0f"},
            color_continuous_scale=["#8dc6aa", "#e4b85e", "#d85d47"],
            labels={
                "facturacion_media": "Facturación bruta media anual (EUR)",
                "facturacion_mediana": "Mediana anual (EUR)",
                "neighbourhood_cleansed": "Barrio",
            },
        )
        st.plotly_chart(chart, width="stretch")
    with tab_type:
        room_summary = (
            filtered.groupby("room_type", as_index=False)
            .agg(
                anuncios=("estimated_revenue_l365d", "size"),
                facturacion_media=("estimated_revenue_l365d", "mean"),
                facturacion_mediana=("estimated_revenue_l365d", "median"),
            )
            .sort_values("facturacion_media", ascending=False)
        )
        st.plotly_chart(
            px.bar(
                room_summary,
                x="room_type",
                y="facturacion_media",
                color="room_type",
                color_discrete_sequence=PALETTE,
                hover_data={"anuncios": True, "facturacion_mediana": ":.0f"},
                labels={"room_type": "Tipo de alojamiento", "facturacion_media": "Facturación bruta media anual (EUR)"},
            ),
            width="stretch",
        )
        st.dataframe(room_summary, width="stretch", hide_index=True)
    with tab_capacity:
        capacity = pd.to_numeric(filtered["accommodates"], errors="coerce")
        capacity_data = filtered.loc[capacity.gt(0)].copy()
        capacity_data["grupo_capacidad"] = pd.cut(
            pd.to_numeric(capacity_data["accommodates"], errors="coerce"),
            bins=[0, 1, 2, 4, 6, np.inf],
            labels=["1 huésped", "2 huéspedes", "3–4 huéspedes", "5–6 huéspedes", "7+ huéspedes"],
        )
        capacity_summary = (
            capacity_data.groupby("grupo_capacidad", observed=True, as_index=False)
            .agg(
                anuncios=("estimated_revenue_l365d", "size"),
                facturacion_media=("estimated_revenue_l365d", "mean"),
                facturacion_mediana=("estimated_revenue_l365d", "median"),
            )
        )
        st.plotly_chart(
            px.bar(
                capacity_summary,
                x="grupo_capacidad",
                y="facturacion_media",
                color="grupo_capacidad",
                color_discrete_sequence=PALETTE,
                hover_data={"anuncios": True, "facturacion_mediana": ":.0f"},
                labels={"grupo_capacidad": "Capacidad", "facturacion_media": "Facturación bruta media anual (EUR)"},
            ),
            width="stretch",
        )
    with tab_intensity:
        intensity_data = filtered.copy()
        intensity_data["grupo_intensidad"] = np.where(
            intensity_data["objetivo_tension"].eq(1),
            "Alta intensidad · sobre P75",
            "Resto · hasta P75",
        )
        intensity_summary = (
            intensity_data.groupby("grupo_intensidad", as_index=False)
            .agg(
                anuncios=("estimated_revenue_l365d", "size"),
                facturacion_media=("estimated_revenue_l365d", "mean"),
                facturacion_mediana=("estimated_revenue_l365d", "median"),
            )
        )
        st.plotly_chart(
            px.bar(
                intensity_summary,
                x="grupo_intensidad",
                y="facturacion_media",
                color="grupo_intensidad",
                color_discrete_sequence=PALETTE,
                hover_data={"anuncios": True, "facturacion_mediana": ":.0f"},
                labels={"grupo_intensidad": "Grupo de facturación", "facturacion_media": "Facturación bruta media anual (EUR)"},
            ),
            width="stretch",
        )
        st.caption(TARGET_INTERPRETATION_ES + ". Una facturación mayor no implica necesariamente mayores beneficios.")

    st.markdown("### B. Beneficio neto y rentabilidad")
    st.warning(
        "No se pueden calcular directamente con este dataset: no hay datos fiables de costes operativos, "
        "financiación, impuestos, amortización o capital invertido. No se presenta la facturación bruta como beneficio."
    )
    _render_economic_scenario(filtered, "economic-page")


def airbnb_residential_page() -> None:
    st.title("Airbnb vs Residential")
    st.caption("Comparación de ingresos brutos por distrito según la sección 4.5 del TFG.")
    try:
        data = current_project_data()
    except (OSError, ValueError) as exc:
        st.error(f"No se pudieron cargar los datos de Madrid: {exc}")
        st.stop()
    filtered = _market_filters(data, "residential-page")
    if filtered.empty:
        st.warning("No hay alojamientos con esos filtros.")
        return
    st.info(
        f"Metodología conservada: Idealista, {IDEALISTA_SOURCE_DATE}, en EUR/m²/mes; "
        f"vivienda residencial de {RESIDENTIAL_REFERENCE_M2} m²; ingreso anual = precio/m²/mes × "
        f"{RESIDENTIAL_REFERENCE_M2} × 12. Airbnb es la media de estimated_revenue_l365d de anuncios "
        f"con facturación > €{AIRBNB_COMPARISON_MIN_REVENUE_EUR:,.0f}, como en el notebook."
    )
    st.caption(
        "Diferencia absoluta de ingresos = facturación Airbnb bruta − ingreso residencial bruto. "
        "Diferencia porcentual = diferencia absoluta / ingreso residencial bruto × 100."
    )
    try:
        comparison = build_district_comparison(filtered)
    except ValueError as exc:
        st.error(str(exc))
        return
    if comparison.empty:
        st.warning("Los filtros actuales no dejan distritos con datos comparables del TFG.")
        st.dataframe(residential_rent_table(), width="stretch", hide_index=True)
        return

    top = comparison.iloc[0]
    metrics = st.columns(3)
    metrics[0].metric(
        f"Ingreso residencial bruto anual · {top['distrito']} · 70 m²",
        f"€{top['alquiler_residencial_bruto_anual']:,.0f}",
    )
    metrics[1].metric(
        f"Facturación Airbnb bruta media · {top['distrito']}",
        f"€{top['facturacion_airbnb_bruta_media']:,.0f}",
        help=f"Media de {int(top['anuncios_airbnb_comparables']):,} anuncios que superan el corte de €{AIRBNB_COMPARISON_MIN_REVENUE_EUR:,.0f}.",
    )
    metrics[2].metric("Diferencia absoluta", f"€{top['diferencia_absoluta_eur']:+,.0f}")
    display = comparison.rename(
        columns={
            "ranking_brecha": "Ranking por diferencia",
            "distrito": "Distrito",
            "alquiler_eur_m2_mes": "Idealista (EUR/m²/mes)",
            "alquiler_residencial_bruto_anual": "Ingreso residencial bruto anual (EUR)",
            "facturacion_airbnb_bruta_media": "Facturación bruta media Airbnb (EUR)",
            "anuncios_airbnb_comparables": "Anuncios Airbnb > 16.500 EUR",
            "diferencia_absoluta_eur": "Diferencia absoluta (EUR)",
            "diferencia_porcentual": "Diferencia vs residencial (%)",
        }
    )
    st.markdown("### Distritos ordenados por diferencia absoluta de ingresos")
    st.dataframe(
        display.style.format(
            {
                "Idealista (EUR/m²/mes)": "€{:,.2f}",
                "Ingreso residencial bruto anual (EUR)": "€{:,.0f}",
                "Facturación bruta media Airbnb (EUR)": "€{:,.0f}",
                "Diferencia absoluta (EUR)": "€{:+,.0f}",
                "Diferencia vs residencial (%)": "{:+.1f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    chart_data = comparison.melt(
        id_vars="distrito",
        value_vars=["alquiler_residencial_bruto_anual", "facturacion_airbnb_bruta_media"],
        var_name="tipo_ingreso",
        value_name="ingreso_bruto_anual",
    )
    chart_data["tipo_ingreso"] = chart_data["tipo_ingreso"].map(
        {
            "alquiler_residencial_bruto_anual": "Alquiler residencial · 70 m² · bruto",
            "facturacion_airbnb_bruta_media": "Facturación Airbnb media · bruta",
        }
    )
    figure = px.bar(
        chart_data,
        x="distrito",
        y="ingreso_bruto_anual",
        color="tipo_ingreso",
        barmode="group",
        color_discrete_sequence=PALETTE,
        labels={"distrito": "Distrito", "ingreso_bruto_anual": "EUR anuales", "tipo_ingreso": "Ingreso bruto"},
    )
    figure.update_layout(height=500, xaxis_tickangle=-25)
    st.plotly_chart(figure, width="stretch")
    st.warning(
        "Nota metodológica: la referencia residencial es una vivienda de 70 m² y usa precios de Idealista de "
        f"{IDEALISTA_SOURCE_DATE}; Airbnb procede de una muestra de anuncios con características distintas. "
        "Se comparan ingresos brutos, no beneficios netos, y no existe una comparación homogénea de gastos. "
        "El resultado no demuestra que Airbnb sea más rentable en todos los inmuebles."
    )
    st.caption(
        "La comparación reutiliza los precios y la regla de corte del notebook. Al ejecutarse sobre el CSV y "
        "los filtros actuales de Streamlit, sus medias pueden diferir de la tabla guardada en la exportación histórica del TFG."
    )


def market_explorer_page() -> None:
    st.title("Market Explorer")
    data = current_project_data()
    filtered = _market_filters(data, "market-page")
    if filtered.empty:
        st.warning("No hay alojamientos con esos filtros.")
        return
    st.caption(TARGET_INTERPRETATION_ES + ". Los importes mostrados son facturación bruta estimada.")
    st.caption(f"{len(filtered):,} anuncios de {len(data):,} tras la preparación del TFG.")
    summary = (
        filtered.groupby("neighbourhood_cleansed", as_index=False)
        .agg(
            anuncios=("price", "size"),
            precio_mediano=("price", "median"),
            ingresos_medianos=("estimated_revenue_l365d", "median"),
            intensidad=("objetivo_tension", "mean"),
        )
    )
    left, right = st.columns(2)
    with left:
        st.markdown("#### Ingresos estimados por barrio")
        chart = px.bar(
            summary.nlargest(20, "ingresos_medianos").sort_values("ingresos_medianos"),
            x="ingresos_medianos",
            y="neighbourhood_cleansed",
            color="intensidad",
            color_continuous_scale=["#8dc6aa", "#e4b85e", "#d85d47"],
            hover_data={"anuncios": True, "intensidad": ":.1%"},
            labels={"ingresos_medianos": "Ingresos medianos (EUR)", "neighbourhood_cleansed": "Barrio", "intensidad": "Anuncios sobre P75"},
        )
        chart.update_layout(height=600, margin=dict(l=5, r=5, t=10, b=5))
        st.plotly_chart(chart, width="stretch")
    with right:
        st.markdown("#### Precio y capacidad")
        sample = filtered.sample(min(5000, len(filtered)), random_state=42)
        chart = px.scatter(
            sample,
            x="accommodates",
            y="price",
            color="room_type",
            hover_data=["neighbourhood_cleansed", "estimated_revenue_l365d"],
            opacity=0.55,
            color_discrete_sequence=PALETTE,
            labels={"accommodates": "Huéspedes", "price": "Precio / noche (EUR)", "room_type": "Tipo"},
        )
        chart.update_layout(height=600, margin=dict(l=5, r=5, t=10, b=5))
        st.plotly_chart(chart, width="stretch")
    st.markdown("#### Distribución del mercado")
    type_counts = filtered["room_type"].value_counts().rename_axis("Tipo").reset_index(name="Anuncios")
    st.plotly_chart(px.bar(type_counts, x="Tipo", y="Anuncios", color="Tipo", color_discrete_sequence=PALETTE), width="stretch")
    st.dataframe(summary.sort_values("anuncios", ascending=False), width="stretch", hide_index=True)


def madrid_tension_map_page() -> None:
    st.title("Madrid Tension Map")
    data = current_project_data()
    filtered = _market_filters(data, "map-page")
    if filtered.empty:
        st.warning("No hay alojamientos con esos filtros.")
        return
    st.info(TARGET_INTERPRETATION_ES)
    color = st.selectbox(
        "Variable del mapa",
        ["objetivo_tension", "price", "estimated_revenue_l365d", "room_type"],
        format_func=lambda value: {
            "objetivo_tension": "Ingresos Airbnb en el grupo superior",
            "price": "Precio por noche",
            "estimated_revenue_l365d": "Ingresos estimados",
            "room_type": "Tipo de alojamiento",
        }[value],
    )
    points = filtered.dropna(subset=["latitude", "longitude"]).copy()
    if len(points) > 8000:
        points = points.sample(8000, random_state=42)
        st.caption("Mapa limitado a una muestra aleatoria de 8.000 anuncios; los agregados se calculan sobre todos los filtros.")
    color_is_categorical = color == "room_type"
    chart = px.scatter_map(
        points,
        lat="latitude",
        lon="longitude",
        color=color,
        hover_name="neighbourhood_cleansed",
        hover_data={"price": ":.0f", "estimated_revenue_l365d": ":.0f", "latitude": False, "longitude": False},
        color_discrete_sequence=PALETTE if color_is_categorical else None,
        color_continuous_scale=None if color_is_categorical else ["#8dc6aa", "#e4b85e", "#d85d47"],
        map_style="open-street-map",
        zoom=10,
        height=680,
        labels={"objetivo_tension": "Ingresos Airbnb sobre P75", "price": "Precio (EUR)", "estimated_revenue_l365d": "Ingresos (EUR)", "room_type": "Tipo"},
    )
    chart.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(chart, width="stretch")

    by_neighbourhood = (
        filtered.groupby("neighbourhood_cleansed", as_index=False)
        .agg(
            anuncios=("price", "size"),
            precio_medio=("price", "mean"),
            tasa_alta_intensidad=("objetivo_tension", "mean"),
        )
        .sort_values("tasa_alta_intensidad", ascending=False)
    )
    st.markdown("#### Comparación de barrios")
    selected = st.selectbox("Barrio para consultar", by_neighbourhood["neighbourhood_cleansed"].tolist())
    neighborhood_row = by_neighbourhood.loc[by_neighbourhood["neighbourhood_cleansed"] == selected].iloc[0]
    metrics = st.columns(3)
    metrics[0].metric("Anuncios", f"{int(neighborhood_row['anuncios']):,}")
    metrics[1].metric("Precio medio", f"€{neighborhood_row['precio_medio']:,.0f}")
    metrics[2].metric("Anuncios Airbnb sobre P75", f"{neighborhood_row['tasa_alta_intensidad']:.1%}")
    st.caption("Esta tasa se refiere a ingresos estimados de Airbnb; no es una medida de tensión del alquiler residencial.")

    try:
        artifacts = load_latest_artifacts(dataframe_fingerprint(data))
    except Exception:
        artifacts = None
    if artifacts:
        clustered = filtered.copy()
        cluster_labels = artifacts["clustering"]["model"].predict(
            artifacts["clustering"]["scaler"].transform(
                clustered[artifacts["clustering"]["feature_columns"]].fillna(
                    pd.Series(artifacts["clustering"]["preprocessor"]["medians"])
                )
            )
        )
        clustered["cluster"] = cluster_labels
        clustered["segmento"] = clustered["cluster"].map(
            lambda cluster_id: _segment_display_name(artifacts["clustering"], int(cluster_id))
        )
        cluster_counts = pd.crosstab(clustered["neighbourhood_cleansed"], clustered["segmento"])
        if selected in cluster_counts.index:
            st.markdown(f"#### Distribución de clústeres · {selected}")
            st.bar_chart(cluster_counts.loc[[selected]])


def data_explorer_page() -> None:
    st.title("Data Explorer")
    data = current_project_data()
    filtered = _market_filters(data, "data-page")
    if filtered.empty:
        st.warning("No hay filas con los filtros seleccionados.")
        return
    st.caption(TARGET_INTERPRETATION_ES + ". La columna de clase no representa beneficio neto ni tensión residencial.")
    st.caption(f"Mostrando {len(filtered):,} anuncios. La descarga respeta todos los filtros activos.")
    columns = [
        column for column in [
            "neighbourhood_cleansed", "room_type", "property_type", "price", "accommodates", "bedrooms", "bathrooms", "minimum_nights", "availability_365", "host_listings_count", "estimated_revenue_l365d", "objetivo_tension", "latitude", "longitude"
        ] if column in filtered.columns
    ]
    renamed = filtered[columns].rename(
        columns={
            "neighbourhood_cleansed": "Barrio", "room_type": "Habitación", "property_type": "Propiedad", "price": "Precio EUR", "accommodates": "Huéspedes", "bedrooms": "Dormitorios", "bathrooms": "Baños", "minimum_nights": "Noches mínimas", "availability_365": "Disponibilidad", "host_listings_count": "Anuncios anfitrión", "estimated_revenue_l365d": "Ingresos EUR", "objetivo_tension": "Sobre P75 de ingresos", "latitude": "Latitud", "longitude": "Longitud"
        }
    )
    st.dataframe(renamed, width="stretch", hide_index=True, height=620)
    st.download_button(
        "Descargar datos filtrados",
        data=renamed.to_csv(index=False).encode("utf-8"),
        file_name="madrid_airbnb_filtrado.csv",
        mime="text/csv",
    )
