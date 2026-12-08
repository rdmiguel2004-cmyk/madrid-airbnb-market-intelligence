# Madrid Airbnb Market Intelligence

![Madrid skyline](assets/madrid.jpg)

🚀 **Live Demo:** [Open the interactive application](https://madrid-airbnb-market-intelligence-wkw4ndhcdhvf2bhnwift9u.streamlit.app/)

> **Datos:** `data/madrid.csv` (o, como alternativa, `madrid.csv` en la raíz) se valida por coordenadas antes del análisis. El CSV local actual contiene 23.109 anuncios de Madrid. Los CSV y los runs de modelos generados se excluyen de Git; cada persona debe descargar sus propios datos de Inside Airbnb.

## Estructura

```text
.
├── app.py                    # Aplicación interactiva Streamlit
├── data                      # Datos de Airbnb 
├── dashboard.py              # Dashboard inicial preservado como Executive Dashboard
├── pages/                    # Vistas multipágina
├── data/
│   └── madrid.csv            # Dataset local, excluido de Git
├── src/
│   ├── market.py             # Validación geográfica y preparación del mercado
│   ├── preprocessing.py      # Esquemas TFG y transformaciones reproducibles
│   ├── modeling.py           # Logística, Random Forest y XGBoost
│   ├── clustering.py         # K-Means K=4, PCA y experimentos aislados
│   ├── explainability.py     # SHAP global, local y dependencias
│   ├── economics.py          # Fórmulas y datos estáticos del apartado económico del TFG
│   ├── metrics.py            # Métricas y matrices/curvas de validación
│   ├── artifacts.py          # Persistencia versionada y compatibilidad
│   ├── training.py           # Entrenamiento conjunto bajo demanda
│   └── advanced_views.py     # Vistas multipágina del dashboard
├── tests/
│   ├── test_market.py        # Pruebas del pipeline y validación de ciudad
│   ├── test_advanced_ml.py   # Pruebas ML, SHAP, clustering y artefactos
│   └── test_economics.py     # Pruebas de costes, rentas y brechas de ingresos
├── AUDIT.md                  # Auditoría del TFG y propuesta técnica
├── requirements.txt          # Dependencias de la aplicación
└── requirements-notebook.txt # Dependencias adicionales del notebook
```

## Inicio rápido

Requiere Python 3.10 o posterior. XGBoost necesita el runtime OpenMP `libomp` en macOS. En Apple Silicon se puede instalar con Homebrew (`brew install libomp`); en Intel, instala MacPorts y ejecuta `sudo port install libomp`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

En Mac Intel con MacPorts, añade la ruta de `libomp` antes de iniciar Streamlit:

```bash
export DYLD_LIBRARY_PATH="/opt/local/lib/libomp${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
.venv/bin/python -m streamlit run app.py
```

Si el entorno usa el `libomp` incluido en scikit-learn:

```bash
export DYLD_LIBRARY_PATH="$(.venv/bin/python -c 'import pathlib, sklearn; print(pathlib.Path(sklearn.__file__).parent / ".dylibs")')"
.venv/bin/python -m streamlit run app.py
```

La navegación conserva todas las vistas existentes y las agrupa en **Market Intelligence**, **Exploitation Intensity**, **Model Performance**, **Economic Performance Analyzer**, **Airbnb vs Residential**, **Scenario Simulator** y **Data Explorer**. También permite subir un CSV desde Executive Dashboard; las vistas avanzadas usan el archivo local `data/madrid.csv` (o `madrid.csv` en la raíz si no existe el primero). Para una única ejecución coherente entre páginas, usa ese archivo local.

El CSV requiere las variables de Inside Airbnb que usa el notebook, incluyendo `neighbourhood_cleansed`, `room_type`, `property_type`, `price`, `estimated_revenue_l365d`, `availability_365`, `latitude` y `longitude`, y los atributos de anfitrión y calidad. Las coordenadas se validan en Madrid.

En la primera ejecución, una página ML informa de que no existe un run compatible. Pulsa **Entrenar y guardar nueva versión** una sola vez. Se crea una carpeta inmutable `models/run-<fingerprint>-<fecha>-<id>/`; las ejecuciones anteriores no se sobrescriben. La app carga automáticamente el run cuyo fingerprint coincide con el dataset y las versiones principales de scikit-learn/XGBoost. Los artefactos incluyen los tres clasificadores, el scaler de Logística, el preprocesador y orden de features, K-Means, scaler, PCA, parámetros, métricas, versiones, fingerprint y matriz holdout para SHAP. XGBoost se guarda además en JSON nativo.

Para preparar el entorno del notebook original:

```bash
python -m pip install -r requirements-notebook.txt
jupyter lab tfg_airbnb_madrid.ipynb
```

El notebook recupera el código, texto renderizado, resultados, tablas e imágenes de la exportación HTML. Como esa exportación no contiene la fuente Markdown original, esas celdas conservan el HTML renderizado. La ejecución completa requiere el CSV original de Madrid; los resultados guardados en el notebook pertenecen a la exportación y no se recalculan automáticamente.

## Metodología

- Se valida que las coordenadas correspondan al área de Madrid antes de analizar el archivo.
- Se consideran anuncios con disponibilidad superior al umbral elegido (90 días por defecto) y se descartan filas sin precio o ingresos estimados.
- La limpieza opcional aplica los criterios del TFG para precio, noches mínimas, tamaño del gestor y dimensiones del alojamiento.
- La etiqueta `objetivo_tension` identifica los anuncios por encima del percentil 75 de ingresos estimados de la muestra filtrada.
- La etiqueta se conserva como clase de intensidad de facturación bruta estimada; no mide beneficio neto, rentabilidad ni tensión residencial. Su umbral histórico en el TFG es aproximadamente 16.535 EUR y el P75 reproducido puede cambiar con la muestra y filtros.
- `Economic Performance Analyzer` resume facturación bruta anual estimada por barrio, tipo de alojamiento, capacidad e intensidad. El dataset no aporta costes fiables para calcular beneficio neto.
- El simulador recibe costes editables del usuario. Cada categoría se expresa como una cantidad anual o un porcentaje de facturación, no ambas. Resultado operativo = facturación bruta − costes introducidos; margen operativo = resultado operativo / facturación bruta × 100. Si la facturación es cero, el margen se muestra como N/D. La rentabilidad operativa aproximada sobre capital usa el resultado operativo dividido por precio de compra más gastos de compra introducidos.
- La comparación de la sección 4.5 mantiene los alquileres Idealista por distrito de septiembre de 2025 y el supuesto residencial de 70 m² (EUR/m²/mes × 70 × 12). La media Airbnb incluye anuncios con `estimated_revenue_l365d` > 16.500 EUR, que es el corte del análisis del notebook y no sustituye al P75 de `objetivo_tension`. La app usa el CSV y filtros actuales, por lo que las medias pueden diferir de los resultados guardados en la exportación del TFG.
- La comparación entre Airbnb y alquiler residencial enfrenta ingresos brutos de una muestra de anuncios heterogénea con una vivienda tipo; no homogeneiza gastos ni demuestra mayor rentabilidad para todos los inmuebles.
- La ubicación se transforma en distancia al centro de Madrid (Puerta del Sol); latitud y longitud se reservan para el mapa y no entran directamente al modelo.
- Ingresos y disponibilidad no se utilizan como predictores del modelo, para reducir fuga de información.
- La evaluación usa un holdout estratificado 80/20 y validación cruzada estratificada de 5 folds sobre el 80% de entrenamiento. El preprocesamiento se ajusta dentro de cada split para no aprender medianas/categorías del test. Se muestran AUC de train/test/CV, media y desviación entre folds, y brecha train-CV.
- La brecha de AUC usa los umbrales orientativos del TFG (más de 0,05 moderada; más de 0,15 alta). No constituye una prueba concluyente: también deben considerarse la variación de folds, un test separado y datos de otra fecha.
- Se reproduce K-Means del TFG con sus 12 variables, `StandardScaler`, `K=4`, `random_state=42` y PCA en dos dimensiones. Los experimentos con otros K usan estimadores temporales separados.
- Los clasificadores siguen los parámetros originales del notebook. El escalado se aplica solo a Regresión Logística; Random Forest y XGBoost reciben la matriz codificada sin escalar.
- SHAP usa `TreeExplainer` sobre el XGBoost realmente cargado. El summary global se cachea sobre una muestra de holdout; las explicaciones locales se calculan para cada alojamiento solicitado.
- Los resultados guardados en el HTML/notebook se presentan como histórico y no como métricas del nuevo split. Los runs reentrenados sobre el CSV actual son resultados distintos.
- El factor de conversión a EUR parte del valor `0.85` utilizado en el notebook original y puede ajustarse desde la barra lateral.

Los ingresos son estimaciones de Inside Airbnb, no importes observados de reservas. El dashboard es analítico y no constituye una recomendación de inversión.

En el simulador, los impuestos y demás costes son valores introducidos por el usuario; el campo no calcula una liquidación fiscal. No se estiman costes financieros, amortización ni otros importes que el usuario no añada. El resultado operativo no equivale al beneficio neto.

## Pruebas

```bash
DYLD_LIBRARY_PATH="$(.venv/bin/python -c 'import pathlib, sklearn; print(pathlib.Path(sklearn.__file__).parent / ".dylibs")')" .venv/bin/python -m unittest discover -s tests -v
```

En sistemas con `libomp` disponible por defecto, también funciona `python -m unittest discover -s tests -v`.

## Fuente

Inside Airbnb: [Get the Data](https://insideairbnb.com/get-the-data/). Comprueba la fecha y cobertura geográfica de cada descarga antes de comparar resultados.
