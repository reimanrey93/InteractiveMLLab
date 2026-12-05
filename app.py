from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.metrics import confusion_matrix

from ml_workbench import (
    CLASSIFICATION_METRICS,
    MODEL_GROUPS,
    REGRESSION_METRICS,
    BenchmarkResult,
    build_markdown_report,
    results_frame,
    run_benchmark,
    validate_dataset,
)


st.set_page_config(
    page_title="Laboratorio de modelos",
    page_icon="🧪",
    layout="wide",
)

DATA_DIRECTORY = Path(__file__).resolve().parent / "data"
PRELOADED_DATASETS = {
    "Agricultura completa": ("agricultura_completo.csv", "estres"),
    "Agricultura ID3": ("agricultura_id3.csv", "estres"),
    "Agricultura clasificación": ("agricultura_clasificacion.csv", "estres"),
    "Play Tennis (14 ejemplos)": ("play_tennis.csv", "play"),
}


def _demo_dataset() -> pd.DataFrame:
    iris = load_iris(as_frame=True)
    data = iris.data.copy()
    data["especie"] = iris.target.map(dict(enumerate(iris.target_names)))
    return data


def _load_data() -> tuple[pd.DataFrame | None, str, str | None]:
    st.sidebar.header("1. Dataset")
    source = st.sidebar.selectbox(
        "Dataset",
        ["Demo Iris", *PRELOADED_DATASETS, "Subir CSV"],
    )
    if source == "Demo Iris":
        return _demo_dataset(), "Iris (demo incluida)", "especie"

    if source in PRELOADED_DATASETS:
        filename, default_target = PRELOADED_DATASETS[source]
        try:
            data = pd.read_csv(DATA_DIRECTORY / filename)
        except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
            st.sidebar.error(f"No se pudo cargar el dataset {filename}: {error}")
            return None, "", None
        return data, source, default_target

    uploaded_file = st.sidebar.file_uploader("Selecciona un archivo CSV", type=["csv"])
    if uploaded_file is None:
        return None, "", None
    try:
        data = pd.read_csv(uploaded_file)
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
        st.sidebar.error(f"No se pudo leer el CSV: {error}")
        return None, "", None
    return data, uploaded_file.name, None


def _render_data_summary(data: pd.DataFrame, target: str) -> None:
    first, second, third = st.columns(3)
    first.metric("Filas", f"{len(data):,}")
    second.metric("Columnas", f"{len(data.columns):,}")
    third.metric("Valores faltantes", f"{int(data.isna().sum().sum()):,}")
    st.dataframe(data.head(20), width="stretch")
    st.caption(
        f"Objetivo actual: **{target}**. Las columnas con valores faltantes se imputan "
        "dentro del pipeline de cada modelo."
    )


def _choose_models(task: str) -> list[str]:
    st.sidebar.header("3. Métodos")
    model_groups = MODEL_GROUPS[task]
    defaults = {
        "Árbol CART",
        "Random Forest",
        "Gradient Boosting",
        "SVM (kernel RBF)",
        "Regresión logística",
        "Regresión lineal",
    }
    selected = []
    for group, models in model_groups.items():
        with st.sidebar.expander(group, expanded=True):
            for model in models:
                available_by_default = model in defaults
                if st.checkbox(model, value=available_by_default, key=f"{task}-{model}"):
                    selected.append(model)
    return selected


def _render_comparison(
    results: list[BenchmarkResult],
    task: str,
    report_settings: dict[str, Any],
) -> None:
    st.subheader("Comparación")
    frame = results_frame(results)
    succeeded = frame[frame["Estado"] == "Correcto"].copy()
    failures = frame[frame["Estado"] == "Error"]

    if not failures.empty:
        with st.expander(f"Métodos que no terminaron ({len(failures)})", expanded=True):
            for _, row in failures.iterrows():
                st.error(f"{row['Método']}: {row['Detalle']}")
    if succeeded.empty:
        st.warning("No hay resultados válidos para comparar.")
        return

    available_metrics = [
        metric
        for metric in (CLASSIFICATION_METRICS if task == "classification" else REGRESSION_METRICS)
        if metric in succeeded.columns and succeeded[metric].notna().any()
    ]
    default_metric = "F1 macro" if task == "classification" else "R²"
    metric = st.selectbox(
        "Métrica para ordenar y graficar",
        available_metrics,
        index=available_metrics.index(default_metric) if default_metric in available_metrics else 0,
    )
    ascending = metric in {"RMSE", "MAE"}
    ordered = succeeded.sort_values(metric, ascending=ascending)
    best = ordered.iloc[0]
    st.success(f"Mejor resultado en **{metric}**: **{best['Método']}** ({best[metric]:.4f})")

    chart = px.bar(
        ordered,
        x="Método",
        y=metric,
        color="Grupo",
        hover_data=["Tiempo (s)"],
        title=f"Comparación de modelos — {metric}",
        text_auto=".3f",
    )
    chart.update_layout(xaxis_title=None, yaxis_title=metric, legend_title="Grupo")
    st.plotly_chart(chart, width="stretch")
    st.dataframe(
        succeeded.drop(columns=["Detalle"]).sort_values(metric, ascending=ascending),
        width="stretch",
        hide_index=True,
    )

    model_names = [result.model_name for result in results if result.error is None]
    selected_name = st.selectbox("Inspeccionar predicciones", model_names)
    selected = next(result for result in results if result.model_name == selected_name)
    actual = selected.y_test.reset_index(drop=True)
    predictions = pd.Series(selected.predictions, name="Predicción")
    prediction_frame = pd.DataFrame(
        {
            "Fila": selected.y_test.index,
            "Real": actual,
            "Predicción": predictions,
        }
    )

    if task == "classification":
        labels = sorted(set(actual.tolist()) | set(predictions.tolist()), key=str)
        matrix = confusion_matrix(actual, predictions, labels=labels)
        matrix_frame = pd.DataFrame(matrix, index=labels, columns=labels)
        matrix_frame.index.name = "Real"
        matrix_frame.columns.name = "Predicción"
        st.plotly_chart(
            px.imshow(
                matrix_frame,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="Blues",
                title=f"Matriz de confusión — {selected_name}",
            ),
            width="stretch",
        )
    else:
        prediction_frame = prediction_frame.rename(columns={"Real": "Valor real"})
        scatter = px.scatter(
            prediction_frame,
            x="Valor real",
            y="Predicción",
            title=f"Valores reales vs. predichos — {selected_name}",
        )
        lower = min(prediction_frame["Valor real"].min(), prediction_frame["Predicción"].min())
        upper = max(prediction_frame["Valor real"].max(), prediction_frame["Predicción"].max())
        scatter.add_shape(
            type="line",
            x0=lower,
            y0=lower,
            x1=upper,
            y1=upper,
            line={"dash": "dash", "color": "gray"},
        )
        st.plotly_chart(scatter, width="stretch")

    st.download_button(
        "Descargar predicciones del modelo",
        prediction_frame.to_csv(index=False).encode("utf-8"),
        file_name=f"predicciones_{selected_name.lower().replace(' ', '_')}.csv",
        mime="text/csv",
    )

    report = build_markdown_report(results, **report_settings)
    st.download_button(
        "Descargar informe Markdown",
        report.encode("utf-8"),
        file_name="informe_modelos.md",
        mime="text/markdown",
    )
    st.download_button(
        "Descargar tabla de resultados CSV",
        frame.to_csv(index=False).encode("utf-8"),
        file_name="comparacion_modelos.csv",
        mime="text/csv",
    )


def main() -> None:
    st.title("Laboratorio interactivo de aprendizaje automático")
    st.write(
        "Carga un dataset, configura el experimento y compara modelos de árboles, "
        "ensambles, SVM, redes neuronales y regresión con una partición de prueba común."
    )
    data, dataset_name, default_target = _load_data()
    if data is None:
        st.info("Elige la demo Iris o sube un CSV para comenzar.")
        return
    if data.empty or len(data.columns) < 2:
        st.error("El dataset debe tener al menos una fila, una característica y una columna objetivo.")
        return

    st.sidebar.header("2. Experimento")
    target_index = data.columns.get_loc(default_target) if default_target in data.columns else len(data.columns) - 1
    target = st.sidebar.selectbox("Columna objetivo", data.columns, index=target_index)
    task_label = st.sidebar.radio("Tipo de problema", ["Clasificación", "Regresión"])
    task = "classification" if task_label == "Clasificación" else "regression"
    excluded = st.sidebar.multiselect(
        "Excluir características (opcional)",
        [column for column in data.columns if column != target],
    )
    test_size = st.sidebar.slider("Porcentaje para prueba", 10, 40, 20, format="%d%%") / 100
    random_state = st.sidebar.number_input("Semilla aleatoria", min_value=0, value=42, step=1)
    selected_models = _choose_models(task)

    with st.expander("Vista previa del dataset", expanded=True):
        _render_data_summary(data, target)
    if excluded:
        st.caption("Características excluidas: " + ", ".join(excluded))
    if "CNN" in " ".join(selected_models):
        st.info(
            "La CNN interpreta el orden actual de las columnas como una secuencia. "
            "En datos tabulares esa estructura puede no tener significado."
        )

    run_clicked = st.sidebar.button("Ejecutar comparación", type="primary", use_container_width=True)
    if run_clicked:
        if not selected_models:
            st.sidebar.error("Selecciona al menos un método.")
        else:
            experiment_data = data.drop(columns=excluded)
            with st.spinner("Entrenando y evaluando los modelos..."):
                try:
                    validate_dataset(experiment_data, target, task)
                    results = run_benchmark(
                        experiment_data,
                        target,
                        task,
                        selected_models,
                        test_size=test_size,
                        random_state=int(random_state),
                    )
                    st.session_state["benchmark"] = {
                        "results": results,
                        "task": task,
                        "settings": {
                            "dataset_name": dataset_name,
                            "target": target,
                            "task": task,
                            "row_count": len(experiment_data),
                            "feature_count": len(experiment_data.columns) - 1,
                            "test_size": test_size,
                            "random_state": int(random_state),
                        },
                    }
                except ValueError as error:
                    st.sidebar.error(str(error))

    benchmark = st.session_state.get("benchmark")
    if benchmark:
        st.divider()
        st.subheader("Último experimento")
        _render_comparison(
            benchmark["results"],
            benchmark["task"],
            benchmark["settings"],
        )
        with st.expander("Configuración y límites de la comparación"):
            st.write(
                "Se usa una partición entrenamiento/prueba con semilla fija y el mismo conjunto "
                "de prueba para todos los métodos. Los datos faltantes se imputan dentro de cada "
                "pipeline, evitando ajustar el preprocesamiento con los datos de prueba. "
                "Las métricas son exploratorias; no sustituyen validación cruzada ni ajuste "
                "sistemático de hiperparámetros."
            )

    with st.expander("Árboles de decisión implementados desde cero"):
        st.write(
            "El constructor ID3 original se conserva como herramienta didáctica independiente "
            "del banco de comparación."
        )
        try:
            from decision_tree import (
                construir_arbol_binario,
                construir_arbol_binario_categorico,
                construir_arbol_binario_numerico,
                construir_arbol_id3,
                extraer_reglas,
                visualizar_arbol,
            )
        except ImportError as error:
            st.error(f"No se pudo cargar el módulo de árboles heredado: {error}")
        else:
            tree_kind = st.selectbox(
                "Algoritmo desde cero",
                [
                    "ID3 clásico",
                    "ID3 adaptado a numéricos",
                    "Árbol binario categórico",
                    "Árbol binario numérico",
                ],
            )
            criterion = st.selectbox("Criterio", ["entropía", "índice Gini"])
            if st.button("Construir árbol desde cero"):
                tree_data = data.drop(columns=excluded).dropna(subset=[target])
                features = [column for column in tree_data.columns if column != target]
                if tree_kind == "ID3 clásico":
                    tree = construir_arbol_id3(tree_data, features, target)
                elif tree_kind == "ID3 adaptado a numéricos":
                    tree = construir_arbol_binario(tree_data, features, target)
                elif tree_kind == "Árbol binario categórico":
                    tree = construir_arbol_binario_categorico(tree_data, features, target, criterion)
                else:
                    numeric_features = [
                        column
                        for column in features
                        if pd.api.types.is_numeric_dtype(tree_data[column])
                    ]
                    tree = construir_arbol_binario_numerico(
                        tree_data,
                        numeric_features,
                        target,
                        criterion,
                    )
                st.graphviz_chart(visualizar_arbol(tree).source)
                st.write("Reglas de decisión")
                st.code("\n".join(extraer_reglas(tree)) or "No se generaron reglas.")


if __name__ == "__main__":
    main()
