# Laboratorio interactivo de aprendizaje automático

Este proyecto amplía el trabajo original de árboles de decisión con una aplicación
interactiva para experimentar y comparar modelos supervisados sobre un mismo dataset.
La interfaz está construida con Streamlit y permite cargar archivos CSV, elegir el
objetivo, configurar la partición de evaluación, ejecutar modelos por grupos, visualizar
resultados y descargar predicciones, tablas e informes.

## Métodos disponibles

### Clasificación

- Árbol CART, Random Forest y Gradient Boosting.
- SVM con kernel lineal y RBF.
- Perceptrón, perceptrón multicapa (MLP) y red de base radial (RBF).
- Regresión logística.
- Red convolucional 1D (CNN), con PyTorch opcional.

### Regresión

- Árbol CART, Random Forest y Gradient Boosting.
- SVM con kernel RBF.
- Perceptrón multicapa (MLP), red de base radial (RBF) y CNN 1D.
- Regresión lineal.

El explorador original de árboles ID3 implementados desde cero se conserva en la
aplicación como herramienta didáctica, separado de las comparaciones de modelos de
scikit-learn.

## Requisitos

- Python 3.10 o superior.
- Dependencias principales de `requirements.txt`.
- Para usar la CNN, PyTorch instalado mediante `requirements-deep-learning.txt`.

## Instalación y ejecución

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Si PowerShell bloquea la activación del entorno, ejecuta sus programas por ruta
directa, sin activar scripts:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Para habilitar también la CNN:

```powershell
python -m pip install -r requirements-deep-learning.txt
```

La aplicación se abrirá normalmente en `http://localhost:8501`.

## Primeros pasos

1. Selecciona Iris, uno de los datasets de agricultura, Play Tennis o carga un CSV.
2. Elige la columna objetivo y especifica si es clasificación o regresión.
3. Selecciona los métodos, el tamaño del conjunto de prueba y la semilla.
4. Ejecuta la comparación. Los métodos comparten la misma partición de prueba.
5. Explora las métricas, gráficos, matriz de confusión o predicciones.
6. Descarga el informe Markdown, la tabla CSV o las predicciones del modelo.

El preprocesamiento se ajusta dentro del pipeline de cada modelo usando solo el
conjunto de entrenamiento. Las columnas numéricas se imputan con la mediana y se
escalan; las categóricas se imputan con el valor más frecuente y se codifican con
one-hot encoding.

## Datasets incluidos

Los cuatro archivos están en [`data/`](./data/):

- `agricultura_completo.csv`: datos para clasificación y regresión. El objetivo inicial
  es `estres`; para regresión, selecciona `rendimiento_t_ha`.
- `agricultura_id3.csv`: versión categórica para experimentar con los árboles ID3;
  el objetivo inicial es `estres`.
- `agricultura_clasificacion.csv`: características agrícolas y etiqueta `estres`.
- `play_tennis.csv`: dataset didáctico de 14 ejemplos, con `play` como objetivo.

También se incluye la demo Iris de scikit-learn. Los CSV agrícolas fueron proporcionados
para este proyecto y se copian sin modificar; Play Tennis es un pequeño ejemplo incluido
para practicar clasificación con atributos categóricos.

## Interpretación y límites

Los resultados son exploratorios: las métricas se estiman con una partición
entrenamiento/prueba, no con validación cruzada repetida ni búsqueda exhaustiva de
hiperparámetros. Para estudios formales, conviene evaluar estabilidad con validación
cruzada y ajustar los modelos según el contexto del problema.

La CNN 1D trata las columnas del dataset como una secuencia. En tablas donde el orden
de las columnas no representa una estructura real, la convolución puede no ser adecuada;
se incluye como demostración comparativa, no como recomendación automática.

También se pueden cargar datasets CSV propios desde la aplicación.

## Pruebas

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```
