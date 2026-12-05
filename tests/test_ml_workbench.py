from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from decision_tree import construir_arbol_binario_categorico, construir_arbol_binario_numerico
from ml_workbench import (
    build_markdown_report,
    results_frame,
    run_benchmark,
    validate_dataset,
)

DATA_DIRECTORY = Path(__file__).resolve().parents[1] / "data"


def classification_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "medida": np.tile(np.arange(30), 3),
            "grupo": np.repeat(["a", "b", "c"], 30),
            "clase": np.repeat(["uno", "dos", "tres"], 30),
        }
    )


@pytest.mark.parametrize(
    ("filename", "target"),
    [
        ("agricultura_completo.csv", "estres"),
        ("agricultura_id3.csv", "estres"),
        ("agricultura_clasificacion.csv", "estres"),
        ("play_tennis.csv", "play"),
    ],
)
def test_preloaded_datasets_are_available_with_their_default_target(
    filename: str,
    target: str,
) -> None:
    data = pd.read_csv(DATA_DIRECTORY / filename)

    assert len(data) >= 10
    assert target in data.columns
    assert data[target].notna().all()


def test_classification_models_share_test_rows_and_report_metrics() -> None:
    data = classification_data()

    results = run_benchmark(
        data,
        target="clase",
        task="classification",
        model_names=["Árbol CART", "Regresión logística", "Red de base radial (RBF)"],
        test_size=0.25,
    )

    assert all(result.error is None for result in results)
    assert len({tuple(result.y_test.index) for result in results}) == 1
    assert all("F1 macro" in result.metrics for result in results)
    table = results_frame(results)
    assert set(table["Estado"]) == {"Correcto"}
    report = build_markdown_report(
        results,
        dataset_name="demo.csv",
        target="clase",
        task="classification",
        row_count=len(data),
        feature_count=2,
        test_size=0.25,
        random_state=42,
    )
    assert "Informe de comparación" in report
    assert "Red de base radial" in report


def test_regression_models_return_regression_metrics() -> None:
    x = np.linspace(-3, 3, 80)
    data = pd.DataFrame({"x": x, "x2": x**2, "objetivo": 2 * x + 0.5})

    results = run_benchmark(
        data,
        target="objetivo",
        task="regression",
        model_names=["Regresión lineal", "Árbol CART", "Red de base radial (RBF)"],
        test_size=0.2,
    )

    assert all(result.error is None for result in results)
    assert all({"R²", "RMSE", "MAE"} <= result.metrics.keys() for result in results)
    assert all(len(result.predictions) == len(result.y_test) for result in results)


def test_rbf_models_handle_sparse_one_hot_features() -> None:
    rows = 90
    data = pd.DataFrame(
        {
            "categoria": [f"categoria_{index % 30}" for index in range(rows)],
            "valor": np.arange(rows) % 7,
            "clase": ["si" if index % 2 else "no" for index in range(rows)],
            "objetivo": np.arange(rows) * 0.5,
        }
    )

    classification = run_benchmark(
        data,
        target="clase",
        task="classification",
        model_names=["Red de base radial (RBF)"],
    )[0]
    regression = run_benchmark(
        data,
        target="objetivo",
        task="regression",
        model_names=["Red de base radial (RBF)"],
    )[0]

    assert classification.error is None
    assert regression.error is None


def test_missing_cnn_dependency_is_reported_in_results() -> None:
    data = classification_data()

    with patch.dict(sys.modules, {"torch": None}):
        result = run_benchmark(
            data,
            target="clase",
            task="classification",
            model_names=["Red convolucional 1D (CNN)"],
        )[0]

    assert result.error is not None
    assert "requirements-deep-learning.txt" in result.error


def test_validation_drops_empty_features_and_rejects_one_class() -> None:
    data = classification_data()
    data["vacia"] = np.nan

    cleaned = validate_dataset(data, "clase", "classification")

    assert "vacia" not in cleaned.columns
    with np.testing.assert_raises_regex(ValueError, "dos valores distintos"):
        validate_dataset(data.assign(clase="una"), "clase", "classification")


def test_custom_binary_trees_stop_when_features_have_no_information() -> None:
    data = pd.DataFrame(
        {
            "constante": ["igual"] * 8,
            "valor": [1] * 8,
            "clase": ["a", "a", "a", "a", "b", "b", "b", "b"],
        }
    )

    categorical_tree = construir_arbol_binario_categorico(
        data, ["constante"], "clase"
    )
    numeric_tree = construir_arbol_binario_numerico(data, ["valor"], "clase")

    assert categorical_tree == "a"
    assert numeric_tree == "a"
