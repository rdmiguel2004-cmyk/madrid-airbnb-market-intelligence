# Auditoría técnica — Madrid Airbnb Market Intelligence

Fecha de auditoría: 2026-12-07

## Inventario

- `app.py`: Streamlit actual; carga el CSV local o un CSV subido, aplica filtros, presenta dashboard/mapa/datos y permite entrenar dos clasificadores a demanda.
- `src/market.py`: validación geográfica, limpieza, ingeniería de amenities, objetivo por P75 e ingeniería de distancia al centro.
- `src/modeling.py`: pipelines actuales de Regresión Logística y Random Forest.
- `tests/test_market.py`: cuatro pruebas de parsing, límites de Madrid, objetivo y fuga de información.
- `tfg_airbnb_madrid.ipynb` y `tfg (1).html`: fuente y exportación del TFG; el notebook es JSON nbformat 4, con 52 celdas y resultados guardados.
- `madrid.csv`: dataset local de 23.109 registros. Sus coordenadas y barrios corresponden a Madrid. El CSV está excluido de Git.
- No se encontraron modelos o transformadores serializados en el proyecto.

## Metodología recuperada del TFG

### Preparación y clasificación

El notebook selecciona variables de vivienda, anfitrión, barrio y amenities; elimina registros sin precio/ingresos, filtra `availability_365 > 90`, limita `minimum_nights <= 31` y aplica los cortes de outliers indicados en el propio notebook. La clase `objetivo_tension` es `estimated_revenue_l365d > P75`; después se excluyen ingresos y disponibilidad de los predictores.

Las categorías minoritarias se agrupan antes de `get_dummies(drop_first=True)`: `property_type` por debajo de 1% y barrio por debajo de 0,5%. Se recuperan coordenadas y se calcula `distancia_centro_km`; latitud/longitud e identificadores no entran al modelo. La división original es 80/20, estratificada, `random_state=42`. El notebook escala el conjunto de features para Regresión Logística y usa las features sin escalar para Random Forest y XGBoost.

Parámetros originales:

- Regresión Logística: `max_iter=1000`, `random_state=42`.
- Random Forest: 200 árboles, `max_depth=15`, `random_state=42`, `n_jobs=-1`.
- XGBoost: 200 estimadores, `max_depth=6`, `learning_rate=0.1`, `random_state=42`, `eval_metric='logloss'`, `n_jobs=-1`.

Resultados guardados en la exportación del TFG (no son resultados del CSV actual):

| Modelo | Accuracy | Recall | ROC AUC | F1 |
|---|---:|---:|---:|---:|
| Regresión Logística | 0.7903 | 0.4583 | 0.8387 | 0.5221 |
| Random Forest | 0.8503 | 0.5915 | 0.9222 | 0.6639 |
| XGBoost | 0.8690 | 0.7555 | 0.9383 | 0.7424 |

### Clustering y PCA

El código original aparece duplicado en dos celdas. La matriz de clustering contiene estas 12 columnas: `price`, `accommodates`, `minimum_nights`, `host_listings_count`, `host_response_rate`, `review_scores_rating`, `host_is_superhost`, `instant_bookable`, `tiene_ac`, `tiene_terraza`, `tiene_workspace` y `llegada_autonoma`. Usa `StandardScaler`, explora K de 2 a 8 y fija `K=4` (`random_state=42`, `n_init=10`). El PCA original usa dos componentes sobre la matriz ya escalada.

La salida guardada muestra 926, 3.744, 5.837 y 3.151 alojamientos en los clústeres 0–3, con tasas de clase 1 de 4,1%, 10,0%, 27,4% y 44,7%, respectivamente. Son resultados de la ejecución exportada; no deben atribuirse al CSV actual. El notebook no guarda los estimadores K-Means, scaler ni PCA.

### SHAP

El TFG construye `shap.TreeExplainer(xgb)`, calcula valores para `X_test` y usa el mismo XGBoost del notebook para ranking mean-absolute-SHAP, summary, waterfall y dependence plots. Las interacciones expresamente estudiadas incluyen precio/capacidad y tamaño del gestor/tipo de habitación. No hay un explicador ni valores SHAP serializados.

## Estado de Streamlit

La versión funcional existente conserva el dashboard, filtros, mapa, exploración/descarga, Regresión Logística y Random Forest. En la app, los dos pipelines actuales se entrenan al pulsar el botón; no hay persistencia. El preprocesamiento actual difiere del notebook: emplea `OneHotEncoder` y transforma con imputación/scaling en pipelines, no incluye todas las variables categóricas/numericas del TFG y no ofrece XGBoost. Las métricas observadas previamente en Streamlit corresponden a ese entrenamiento nuevo, no a las salidas guardadas del TFG.

## Propuesta de implementación

1. Conservar las vistas actuales y añadir navegación por secciones.
2. Crear un entrenamiento reproducible a partir del `prepare_market_data` existente, con listas de features, transformadores, split y parámetros explícitos; incluir los tres modelos originales y el K-Means/PCA del TFG.
3. Guardar preprocesadores, orden de columnas, estimadores, métricas, configuración, fingerprint del CSV y versiones de paquetes como un conjunto versionado de artefactos. No sobrescribir por defecto; si se solicita reemplazo, guardar copia previa.
4. Añadir clustering (perfiles, PCA, comparación, asignación de nuevo anuncio y experimentos K separados) y predicción (clase y probabilidades de los tres modelos).
5. Añadir SHAP global e individual para el XGBoost efectivamente entrenado, con cálculo global limitado/cacheado y explicaciones con valores reales del estimador.
6. Añadir escenarios que comparen predicción, clúster y SHAP manteniendo el resto de inputs constante; presentarlos como escenarios no causales.
7. Conservar los resultados históricos del notebook como referencia separada. No declarar equivalencia entre resultados guardados y modelos reentrenados sobre el CSV actual.
8. Extender pruebas para serialización/carga, orden y compatibilidad de features, predicción, asignación de clúster, PCA y SHAP; ejecutar pruebas y un smoke test de Streamlit.

## Criterios de integridad

- Los estimadores reentrenados son reconstrucciones con el código/configuración del TFG y el dataset disponible; no son los objetos de la ejecución histórica, que no fueron serializados.
- No incluir `estimated_revenue_l365d`, `availability_365`, reviews u otras métricas de demanda observada como predictores del clasificador.
- No inventar nombres económicos para los segmentos: usar sus índices y describir solo sus estadísticas recalculadas.
- Mantener la validación geográfica de Madrid y señalar que la tensión de ingresos estimados de Airbnb no mide directamente el alquiler residencial.

## Ampliación económica — 2026-12-08

- `objetivo_tension` y el entrenamiento de los clasificadores permanecen intactos. La clase 1 sigue siendo `estimated_revenue_l365d > P75`; el umbral histórico aproximado del TFG se documenta como 16.535 EUR. El P75 de la aplicación puede variar al reproducir sobre otra muestra o con filtros distintos.
- Las páginas de predicción, rendimiento, SHAP, mapa y exploración explican que la clase mide intensidad de facturación bruta estimada y no rentabilidad neta, beneficio ni tensión del mercado residencial.
- `src/economics.py` conserva la tabla de alquiler Idealista por distrito de septiembre de 2025 y calcula una vivienda de referencia con `EUR/m²/mes × 70 × 12`. El ingreso Airbnb de la sección 4.5 sigue siendo la media de anuncios con ingresos estimados por encima de 16.500 EUR; este filtro es independiente del P75 que define la etiqueta de ML.
- `Economic Performance Analyzer` muestra facturación bruta por barrio, tipo, capacidad e intensidad, y advierte que no hay costes reales fiables en Inside Airbnb. El simulador recibe costes editables del usuario, en EUR anuales o porcentaje por categoría.
- Fórmulas: costes operativos = suma de importes anuales y porcentajes aplicados a facturación; resultado operativo = facturación bruta − costes operativos; margen operativo = resultado operativo / facturación bruta × 100 (N/D si facturación = 0); rentabilidad operativa aproximada sobre capital = resultado operativo / (precio de adquisición + gastos de compra) × 100.
- La comparación de escenarios enfrenta los ingresos brutos turísticos y residenciales con un resultado operativo Airbnb simulado. No es una comparación homogénea, porque el alquiler residencial no descuenta gastos. No se estiman impuestos, financiación ni amortización salvo supuestos expresos del usuario; los campos de coste no calculan beneficio neto.
- La tabla y gráfico residenciales usan el CSV y filtros actuales, mientras que los precios Idealista y la regla de corte proceden del notebook. Diferencias con las cifras históricas guardadas pueden resultar de muestra, fecha, filtros y preparación; no se actualizan ni inventan precios externos.
- Se añaden pruebas unitarias para las fórmulas, el corte estricto de 16.500 EUR, la referencia de 70 m², los costes porcentuales/anuales, la rentabilidad sobre capital y el caso de ingresos cero.

## Estado de implementación — 2026-12-07

- Hecho: router Streamlit con las nueve secciones solicitadas y el dashboard inicial preservado como Executive Dashboard.
- Hecho: entrenamiento bajo demanda de los tres clasificadores y K-Means/PCA; artefactos versionados en dos runs locales, sin sobrescritura.
- Hecho: predicción individual, asignación K-Means, PCA interactivo, experimentos de K, métricas, matrices/ROC, SHAP global/local y simulador de escenarios.
- Hecho: auditoría y pruebas básicas automatizadas.
- Hecho: validación cruzada estratificada de cinco folds dentro del entrenamiento; medianas, agrupación de categorías y escalado se ajustan solo dentro de cada fold. Model Performance separa AUC train/test/CV, desviación entre folds y brecha train-CV.
- Run actual (schema v3): Logistic AUC train/test/CV = 0,861/0,856/0,853, brecha train-CV 0,008; Random Forest = 0,995/0,928/0,922, brecha 0,074; XGBoost = 0,986/0,940/0,936, brecha 0,054 (desviación CV XGBoost 0,005).
- Lectura orientativa: según los umbrales heurísticos heredados del TFG, el run actual muestra brecha pequeña para Logística y moderada para Random Forest y XGBoost; no concluye por sí sola si el modelo está o no sobreajustado.
- Limitación de reproducción: los objetos estimadores de la ejecución histórica no existían; los artefactos actuales fueron reentrenados sobre el CSV local y no se declaran idénticos a los originales.
- Limitación macOS: el XGBoost instalado requiere OpenMP. El servidor de desarrollo se probó con el `libomp` del entorno aislado; en instalaciones normales se recomienda `brew install libomp`.
