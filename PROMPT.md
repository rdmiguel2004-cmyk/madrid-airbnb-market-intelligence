# PROYECTO: MADRID AIRBNB MARKET INTELLIGENCE — ADVANCED ML DASHBOARD

Actúa como un ingeniero senior de Machine Learning, Data Scientist y desarrollador especializado en Python, Streamlit, Scikit-learn, XGBoost, SHAP y visualización de datos.

Quiero desarrollar una aplicación web profesional, completamente interactiva y funcional, basada en mi Trabajo de Fin de Grado sobre el mercado de Airbnb en Madrid.

La aplicación debe transformar los análisis de mi TFG en una herramienta de exploración, segmentación, predicción y explicabilidad de Machine Learning.

No quiero un dashboard estático con gráficos decorativos. Quiero que el usuario pueda introducir datos, modificar parámetros, explorar segmentos, ejecutar predicciones, comparar modelos y comprender por qué se producen los resultados.

## 1. REGLA PRINCIPAL: REUTILIZAR EL TFG

Antes de programar:

- Lee el HTML original y el notebook reconstruido.
- Identifica todos los modelos y transformaciones existentes.
- Recupera el código de K-Means y PCA.
- Recupera los modelos de clasificación.
- Recupera el código de SHAP.
- Identifica las variables originales de cada modelo.
- Comprueba qué resultados están realmente disponibles.

No sustituyas los análisis originales por implementaciones inventadas.

Si necesitas mejorar algún componente, conserva primero la versión original y documenta las mejoras como una ampliación independiente.

## 2. ARQUITECTURA DE MACHINE LEARNING

Crear módulos separados para:

- Carga y limpieza de datos.
- Preprocesamiento.
- Clustering.
- Clasificación.
- Predicción.
- Interpretabilidad SHAP.
- Métricas.
- Visualizaciones.

Guardar los modelos y sus transformaciones en archivos reutilizables.

Por ejemplo:

models/
- kmeans_model.joblib
- kmeans_scaler.joblib
- pca_model.joblib
- logistic_regression.joblib
- random_forest.joblib
- xgboost_model.json
- classification_preprocessor.joblib
- shap_explainer.joblib (si es compatible y necesario)

No guardar únicamente el estimador: conservar también los transformadores, columnas, orden de variables, codificadores y parámetros necesarios para reproducir las predicciones.

Crear una función común para cargar los artefactos y verificar su compatibilidad.

## 3. MÓDULO DE CLUSTERING INTERACTIVO

Crear una sección completa llamada:

**Market Segmentation — K-Means Explorer**

Quiero poder explorar todos los resultados del clustering realizado en el TFG.

### A. Visualización de los clústeres

Mostrar:

- Número de alojamientos por clúster.
- Porcentaje de mercado de cada clúster.
- Precio medio y mediano.
- Capacidad media.
- Número medio de anuncios por anfitrión.
- Calidad y valoraciones.
- Características de explotación.
- Distribución de las variables principales.

Crear gráficos interactivos con Plotly.

### B. Visualización PCA

Incluir un gráfico PCA bidimensional donde:

- Cada punto represente un alojamiento.
- El color represente su clúster.
- Se pueda pasar el cursor para ver información del alojamiento.
- Se pueda filtrar por clúster.
- Se puedan seleccionar observaciones.
- Se puedan comparar los perfiles de los distintos grupos.

Utilizar el PCA y el escalado del TFG cuando estén disponibles.

### C. Perfil de cada clúster

Crear fichas dinámicas para cada segmento.

Mostrar:

- Tamaño del clúster.
- Características distintivas.
- Variables con valores más elevados o reducidos.
- Precio y capacidad.
- Perfil del anfitrión.
- Calidad del alojamiento.
- Interpretación económica del segmento.

Utilizar los nombres y descripciones existentes en el TFG si están fundamentados en sus resultados.

No inventar nombres ni conclusiones.

### D. Comparación de clústeres

Permitir seleccionar dos o más clústeres y comparar:

- Precio.
- Capacidad.
- Gestión profesional.
- Calidad.
- Valoraciones.
- Características del alojamiento.

Incluir gráficos de radar, barras y distribuciones.

### E. Asignación de nuevos alojamientos a clústeres

Crear un formulario interactivo donde el usuario pueda introducir las características de un alojamiento nuevo.

Al pulsar un botón, la aplicación debe:

1. Validar los datos.
2. Aplicar exactamente el mismo preprocesamiento utilizado en K-Means.
3. Aplicar el scaler original.
4. Ejecutar `predict()` sobre el modelo K-Means.
5. Mostrar el clúster asignado.
6. Mostrar el perfil de ese clúster.
7. Comparar el nuevo alojamiento con el perfil medio de su segmento.

Importante: el nuevo alojamiento debe recibir un clúster mediante el modelo entrenado, sin volver a entrenar K-Means en cada predicción.

### F. Experimentación con K-Means

Incluir una zona avanzada para experimentar con el número de clústeres.

Permitir:

- Seleccionar diferentes valores de K.
- Comparar resultados.
- Mostrar Inertia.
- Mostrar Silhouette Score, si se puede calcular correctamente.
- Mostrar el método del codo.
- Representar los resultados mediante PCA.

Diferenciar claramente el modelo original del TFG de los modelos experimentales. Nunca sobrescribir el modelo original automáticamente.

## 4. MÓDULO DE PREDICCIÓN

Crear una sección llamada:

**Rental Intelligence — Prediction Engine**

El usuario debe poder introducir las características de un alojamiento y conocer la predicción del modelo.

### A. Formulario de predicción

Incluir campos para las variables que realmente utiliza el modelo:

- Precio por noche.
- Tipo de propiedad.
- Tipo de habitación.
- Capacidad de huéspedes.
- Número de dormitorios.
- Número de baños.
- Estancia mínima.
- Número de anuncios del anfitrión.
- Porcentaje de respuesta del anfitrión.
- Superhost.
- Puntuaciones de calidad.
- Distancia al centro.
- Otras variables disponibles en el pipeline original.

Revisar el notebook para determinar las variables exactas.

No introducir variables que fueron excluidas del modelo por Data Leakage.

### B. Selección de modelo

Permitir elegir entre:

- Regresión Logística.
- Random Forest.
- XGBoost.

Mostrar los resultados históricos de evaluación de cada modelo y permitir comparar sus predicciones para un mismo alojamiento.

### C. Resultado de predicción

Al pulsar el botón de predicción, mostrar:

- Clasificación estimada.
- Probabilidad de clase 0.
- Probabilidad de clase 1.
- Modelo utilizado.
- Interpretación sencilla del resultado.
- Comparación con los resultados de validación del modelo.

Utilizar indicadores visuales y gráficos.

No confundir la probabilidad del modelo con una garantía de rentabilidad.

### D. Simulador de escenarios

Permitir modificar las características de un alojamiento y observar cómo cambia la predicción.

Por ejemplo:

- Modificar el precio.
- Cambiar la capacidad.
- Modificar el tipo de alojamiento.
- Cambiar la distancia al centro.
- Modificar las características del anfitrión.

Mostrar una comparación entre el escenario inicial y el nuevo escenario.

No presentar las diferencias como efectos causales. Son cambios en las predicciones del modelo, manteniendo el resto de características constantes.

## 5. MÓDULO SHAP INTEGRADO EN STREAMLIT

Esta sección debe tener especial importancia.

Crear un apartado llamado:

**Explainable AI — SHAP Intelligence**

Quiero que SHAP funcione dentro de Streamlit, no solamente mostrar imágenes estáticas exportadas desde Jupyter.

Utilizar el modelo XGBoost del TFG como modelo principal de explicabilidad, si se confirma que es compatible con los artefactos entrenados.

Utilizar `shap.TreeExplainer` cuando corresponda.

### A. SHAP Global — Summary Plot

Mostrar un gráfico SHAP Summary interactivo o renderizado correctamente en Streamlit.

Debe permitir:

- Identificar las variables más influyentes.
- Observar si valores altos o bajos aumentan o reducen la predicción.
- Seleccionar el número de variables mostradas.
- Filtrar la información cuando sea técnicamente válido.

Incluir una explicación en lenguaje natural de las principales variables.

### B. SHAP Feature Importance

Mostrar un ranking de variables basado en la media del valor absoluto de SHAP.

Permitir seleccionar variables y consultar su importancia.

Comparar, cuando sea posible:

- Feature Importance de Random Forest.
- Feature Importance de XGBoost.
- SHAP Importance de XGBoost.

Explicar que son métodos de importancia diferentes.

### C. SHAP Waterfall — Predicción individual

Esta será una de las funcionalidades principales.

Cuando el usuario introduzca un alojamiento en el módulo de predicción:

- Calcular sus valores SHAP.
- Generar un gráfico Waterfall.
- Mostrar las variables que más contribuyen a la predicción.
- Mostrar las contribuciones positivas.
- Mostrar las contribuciones negativas.
- Mostrar el valor base y el resultado del modelo.

El gráfico debe actualizarse cuando el usuario modifique los datos del alojamiento.

### D. SHAP Dependence Plots

Incorporar gráficos de dependencia para estudiar cómo afectan las variables al resultado.

Reproducir especialmente las interacciones estudiadas en el TFG:

1. Precio × Capacidad.
2. Tamaño del gestor × Tipo de alojamiento.

Permitir seleccionar la variable principal y la variable de interacción.

### E. Explicación automática

Crear un resumen en lenguaje natural de la explicación SHAP.

Ejemplo de estructura:

- La variable con mayor contribución positiva es X.
- La variable con mayor contribución negativa es Y.
- El precio tiene una contribución determinada.
- La capacidad modifica el comportamiento observado.
- El modelo ha estimado una probabilidad de clase 1 determinada.

Las explicaciones deben derivarse de los valores SHAP reales de la observación.

No inventar explicaciones ni interpretar una contribución SHAP como causalidad.

### F. Comparación SHAP entre alojamientos

Permitir comparar dos alojamientos:

- Predicción de cada uno.
- Probabilidad estimada.
- Variables más influyentes.
- Diferencias en los valores SHAP.
- Gráficos comparativos.

## 6. CONEXIÓN ENTRE CLUSTERING, PREDICCIÓN Y SHAP

Quiero que los módulos estén conectados entre sí.

Ejemplo de flujo:

1. El usuario introduce las características de un alojamiento.
2. K-Means asigna el alojamiento a un clúster.
3. El modelo seleccionado predice su clasificación.
4. SHAP explica la predicción.
5. La aplicación muestra el perfil del clúster.
6. Se compara el alojamiento con otros alojamientos del mismo segmento.

Crear una ficha final de inteligencia del alojamiento con:

- Clúster asignado.
- Perfil de mercado.
- Predicción de alta o baja intensidad de explotación.
- Probabilidad estimada.
- Principales factores explicativos.
- Comparación con el mercado.

Esta ficha debe ser clara y visual.

## 7. MAPA GEOGRÁFICO

Mantener el mapa de Madrid por barrios.

Incluir:

- Tasa de alojamientos clasificados como alta tensión.
- Número de anuncios.
- Distribución de clústeres por barrio.
- Precio medio.
- Comparación entre barrios.
- Filtros interactivos.

Permitir seleccionar un barrio y analizar sus segmentos y predicciones.

No confundir la intensidad de explotación de Airbnb con la tensión del alquiler residencial.

## 8. INTERFAZ STREAMLIT

Organizar la aplicación mediante un menú lateral:

1. Executive Dashboard.
2. Madrid Tension Map.
3. Market Segmentation.
4. Clustering Explorer.
5. Prediction Engine.
6. Explainable AI — SHAP.
7. Model Performance.
8. Scenario Simulator.
9. About the Project.

Diseñar una interfaz profesional con:

- KPIs.
- Tabs.
- Selectores.
- Sliders.
- Formularios.
- Gráficos interactivos.
- Tablas filtrables.
- Mapas.
- Explicaciones dinámicas.

Utilizar `st.session_state` para conservar selecciones cuando sea necesario.

Utilizar `st.cache_data` y `st.cache_resource` para optimizar la carga de datos y modelos.

Evitar recalcular SHAP completo en cada interacción. Calcular explicaciones globales una vez, guardar los resultados cuando proceda y calcular explicaciones individuales cuando el usuario solicite una predicción.

## 9. VALIDACIÓN Y CONTROL DE CALIDAD

Antes de entregar:

- Comprobar que los modelos cargan correctamente.
- Comprobar que los predictores reciben las columnas adecuadas.
- Comprobar que el preprocesamiento es idéntico al entrenamiento.
- Comprobar que las probabilidades corresponden a las clases correctas.
- Comprobar que SHAP explica el modelo y los datos correctos.
- Comprobar que las predicciones individuales cambian al modificar los datos.
- Comprobar que los nuevos alojamientos reciben correctamente su clúster.
- Comprobar que los filtros funcionan.
- Comprobar que no hay errores en Streamlit.

Incluir pruebas básicas con casos conocidos y datos de prueba.

Si no existe un modelo serializado o un pipeline completo, reconstruirlo a partir del notebook y los datos originales, documentando el procedimiento y comparando sus métricas con los resultados originales.

No afirmar que se ha reproducido exactamente un modelo si no se puede verificar.

## 10. RESULTADO FINAL

Quiero un repositorio funcional y profesional con:

- Aplicación Streamlit.
- Modelos serializados.
- Pipelines de preprocesamiento.
- Módulo de clustering.
- Módulo de predicción.
- Módulo SHAP.
- Visualizaciones.
- Tests.
- Requirements.
- README profesional.
- Instrucciones de ejecución y despliegue.

La aplicación debe ejecutarse mediante:

streamlit run app.py

El resultado debe parecer una herramienta profesional de inteligencia de mercado inmobiliario basada en Data Science, no una simple presentación de mi TFG.

Prioriza la fidelidad metodológica, la interactividad real, la reproducibilidad y la calidad técnica del código.