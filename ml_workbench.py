"""Model registry and evaluation helpers for the interactive ML workbench."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Perceptron, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    pairwise_distances,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.utils.validation import check_is_fitted


MODEL_GROUPS: dict[str, dict[str, list[str]]] = {
    "classification": {
        "Árboles y ensambles": ["Árbol CART", "Random Forest", "Gradient Boosting"],
        "Máquinas de soporte": ["SVM (kernel lineal)", "SVM (kernel RBF)"],
        "Redes neuronales": [
            "Perceptrón",
            "Perceptrón multicapa (MLP)",
            "Red de base radial (RBF)",
            "Red convolucional 1D (CNN)",
        ],
        "Modelos lineales": ["Regresión logística"],
    },
    "regression": {
        "Árboles y ensambles": ["Árbol CART", "Random Forest", "Gradient Boosting"],
        "Máquinas de soporte": ["SVM (kernel RBF)"],
        "Redes neuronales": [
            "Perceptrón multicapa (MLP)",
            "Red de base radial (RBF)",
            "Red convolucional 1D (CNN)",
        ],
        "Modelos lineales": ["Regresión lineal"],
    },
}

CLASSIFICATION_METRICS = (
    "Exactitud",
    "Exactitud balanceada",
    "Precisión macro",
    "Recall macro",
    "F1 macro",
    "ROC AUC",
)
REGRESSION_METRICS = ("R²", "RMSE", "MAE")


@dataclass
class BenchmarkResult:
    """Evaluation output for one model, including its shared holdout predictions."""

    model_name: str
    group: str
    metrics: dict[str, float]
    elapsed_seconds: float
    predictions: np.ndarray
    y_test: pd.Series
    error: str | None = None


class RBFNetworkClassifier(ClassifierMixin, BaseEstimator):
    """RBF feature map followed by logistic regression."""

    def __init__(self, centers: int = 20, random_state: int = 42):
        self.centers = centers
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> RBFNetworkClassifier:
        self.label_encoder_ = LabelEncoder().fit(y)
        encoded_y = self.label_encoder_.transform(y)
        self.classes_ = self.label_encoder_.classes_
        self.centers_ = KMeans(
            n_clusters=min(self.centers, X.shape[0]),
            n_init=10,
            random_state=self.random_state,
        ).fit(X).cluster_centers_
        self.gamma_ = _rbf_gamma(self.centers_)
        self.classifier_ = LogisticRegression(max_iter=1000)
        self.classifier_.fit(self._features(X), encoded_y)
        return self

    def _features(self, X: Any) -> np.ndarray:
        distances = pairwise_distances(X, self.centers_)
        return np.exp(-self.gamma_ * np.square(distances))

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "classifier_")
        encoded = self.classifier_.predict(self._features(X))
        return self.label_encoder_.inverse_transform(encoded)

    def predict_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "classifier_")
        return self.classifier_.predict_proba(self._features(X))


class RBFNetworkRegressor(RegressorMixin, BaseEstimator):
    """RBF feature map followed by ridge regression."""

    def __init__(self, centers: int = 20, random_state: int = 42):
        self.centers = centers
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> RBFNetworkRegressor:
        self.centers_ = KMeans(
            n_clusters=min(self.centers, X.shape[0]),
            n_init=10,
            random_state=self.random_state,
        ).fit(X).cluster_centers_
        self.gamma_ = _rbf_gamma(self.centers_)
        self.regressor_ = Ridge()
        self.regressor_.fit(self._features(X), y)
        return self

    def _features(self, X: Any) -> np.ndarray:
        distances = pairwise_distances(X, self.centers_)
        return np.exp(-self.gamma_ * np.square(distances))

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "regressor_")
        return self.regressor_.predict(self._features(X))


class TabularCNN:
    """Small optional PyTorch 1D CNN for treating ordered columns as a sequence."""

    def __init__(self, task: str, random_state: int = 42, epochs: int = 30):
        self.task = task
        self.random_state = random_state
        self.epochs = epochs

    def fit(self, X: Any, y: Any) -> TabularCNN:
        try:
            import torch
            from torch import nn
        except ImportError as error:
            raise ImportError(
                "La CNN requiere PyTorch. Instálalo con: "
                "pip install -r requirements-deep-learning.txt"
            ) from error

        torch.manual_seed(self.random_state)
        features = _to_dense_array(X).astype(np.float32)
        self.n_features_in_ = features.shape[1]
        if self.task == "classification":
            self.label_encoder_ = LabelEncoder().fit(y)
            targets = self.label_encoder_.transform(y).astype(np.int64)
            self.classes_ = self.label_encoder_.classes_
            output_count = len(self.classes_)
        else:
            targets = np.asarray(y, dtype=np.float32).reshape(-1, 1)
            output_count = 1

        self.network_ = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(16, output_count),
        )
        optimizer = torch.optim.Adam(self.network_.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss() if self.task == "classification" else nn.MSELoss()
        feature_tensor = torch.tensor(features).unsqueeze(1)
        target_tensor = torch.tensor(targets)
        self.network_.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            output = self.network_(feature_tensor)
            loss = criterion(output, target_tensor)
            loss.backward()
            optimizer.step()
        return self

    def _predict_logits(self, X: Any) -> Any:
        check_is_fitted(self, "network_")
        import torch

        features = _to_dense_array(X).astype(np.float32)
        self.network_.eval()
        with torch.no_grad():
            return self.network_(torch.tensor(features).unsqueeze(1))

    def predict(self, X: Any) -> np.ndarray:
        logits = self._predict_logits(X)
        if self.task == "classification":
            return self.label_encoder_.inverse_transform(logits.argmax(dim=1).cpu().numpy())
        return logits.cpu().numpy().reshape(-1)

    def predict_proba(self, X: Any) -> np.ndarray:
        import torch

        return torch.softmax(self._predict_logits(X), dim=1).cpu().numpy()


def _to_dense_array(values: Any) -> np.ndarray:
    return values.toarray() if hasattr(values, "toarray") else np.asarray(values)


def _rbf_gamma(centers: np.ndarray) -> float:
    center_distances = pairwise_distances(centers)
    distinct_distances = center_distances[np.triu_indices_from(center_distances, k=1)]
    positive_distances = distinct_distances[distinct_distances > 0]
    median_distance = float(np.median(positive_distances)) if len(positive_distances) else 1.0
    return 1.0 / max(2 * median_distance**2, 1e-8)


def _preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = frame.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = [column for column in frame.columns if column not in numeric_columns]
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        transformers.append(("numeric", numeric, numeric_columns))
    if categorical_columns:
        transformers.append(("categorical", categorical, categorical_columns))
    return ColumnTransformer(transformers, remainder="drop")


def validate_dataset(data: pd.DataFrame, target: str, task: str) -> pd.DataFrame:
    """Validate a dataset and return a copy with unusable rows/columns removed."""
    if task not in MODEL_GROUPS:
        raise ValueError("El tipo de problema debe ser 'classification' o 'regression'.")
    if target not in data.columns:
        raise ValueError("La columna objetivo no existe en el dataset.")
    if len(data.columns) < 2:
        raise ValueError("El dataset debe tener una columna objetivo y al menos una característica.")
    cleaned = data.dropna(subset=[target]).copy()
    empty_features = [column for column in cleaned.columns if column != target and cleaned[column].isna().all()]
    cleaned = cleaned.drop(columns=empty_features)
    if len(cleaned) < 10:
        raise ValueError("Se necesitan al menos 10 filas con objetivo no vacío.")
    if cleaned[target].nunique() < 2:
        raise ValueError("La columna objetivo debe contener al menos dos valores distintos.")
    if not any(column != target for column in cleaned.columns):
        raise ValueError("No quedan características utilizables después de limpiar el dataset.")
    return cleaned


def _make_model(name: str, task: str, random_state: int) -> Any:
    classification = task == "classification"
    if name == "Árbol CART":
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

        return DecisionTreeClassifier(random_state=random_state) if classification else DecisionTreeRegressor(random_state=random_state)
    if name == "Random Forest":
        return (
            RandomForestClassifier(n_estimators=150, random_state=random_state, n_jobs=-1)
            if classification
            else RandomForestRegressor(n_estimators=150, random_state=random_state, n_jobs=-1)
        )
    if name == "Gradient Boosting":
        return GradientBoostingClassifier(random_state=random_state) if classification else GradientBoostingRegressor(random_state=random_state)
    if name == "SVM (kernel lineal)":
        return CalibratedClassifierCV(
            estimator=SVC(kernel="linear", random_state=random_state),
            cv=3,
        )
    if name == "SVM (kernel RBF)":
        return (
            CalibratedClassifierCV(
                estimator=SVC(kernel="rbf", random_state=random_state),
                cv=3,
            )
            if classification
            else SVR(kernel="rbf")
        )
    if name == "Perceptrón":
        return Perceptron(max_iter=1000, random_state=random_state)
    if name == "Perceptrón multicapa (MLP)":
        return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True, random_state=random_state) if classification else MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True, random_state=random_state)
    if name == "Red de base radial (RBF)":
        return RBFNetworkClassifier(random_state=random_state) if classification else RBFNetworkRegressor(random_state=random_state)
    if name == "Red convolucional 1D (CNN)":
        return TabularCNN(task, random_state=random_state)
    if name == "Regresión logística" and classification:
        return LogisticRegression(max_iter=1000, random_state=random_state)
    if name == "Regresión lineal" and not classification:
        return LinearRegression()
    raise ValueError(f"El método '{name}' no está disponible para {task}.")


def _calculate_metrics(
    task: str,
    estimator: Any,
    X_test: Any,
    y_test: pd.Series,
    predictions: np.ndarray,
) -> dict[str, float]:
    if task == "regression":
        return {
            "R²": float(r2_score(y_test, predictions)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "MAE": float(mean_absolute_error(y_test, predictions)),
        }

    metrics = {
        "Exactitud": float(accuracy_score(y_test, predictions)),
        "Exactitud balanceada": float(balanced_accuracy_score(y_test, predictions)),
        "Precisión macro": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "Recall macro": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "F1 macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
    }
    if hasattr(estimator, "predict_proba"):
        try:
            probabilities = estimator.predict_proba(X_test)
            metrics["ROC AUC"] = float(
                roc_auc_score(y_test, probabilities, multi_class="ovr", average="macro")
                if len(np.unique(y_test)) > 2
                else roc_auc_score(y_test, probabilities[:, 1])
            )
        except (ValueError, IndexError):
            pass
    return metrics


def run_benchmark(
    data: pd.DataFrame,
    target: str,
    task: str,
    model_names: list[str],
    test_size: float = 0.2,
    random_state: int = 42,
) -> list[BenchmarkResult]:
    """Train selected models against one shared holdout split and return each result."""
    if not 0 < test_size < 1:
        raise ValueError("El porcentaje de prueba debe estar entre 0 y 1.")
    cleaned = validate_dataset(data, target, task)
    features = cleaned.drop(columns=[target])
    labels = cleaned[target]
    stratify = None
    if task == "classification":
        class_counts = labels.value_counts()
        if class_counts.min() >= 2 and int(np.ceil(len(labels) * test_size)) >= labels.nunique():
            stratify = labels
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    groups = MODEL_GROUPS[task]
    results = []

    for model_name in dict.fromkeys(model_names):
        if model_name not in [name for names in groups.values() for name in names]:
            raise ValueError(f"El método '{model_name}' no está disponible para {task}.")
        started = perf_counter()
        try:
            model = _make_model(model_name, task, random_state)
            if isinstance(model, TabularCNN):
                preprocessor = _preprocessor(features)
                X_train_transformed = preprocessor.fit_transform(X_train)
                X_test_transformed = preprocessor.transform(X_test)
                model.fit(X_train_transformed, y_train)
                predictions = model.predict(X_test_transformed)
                metrics = _calculate_metrics(task, model, X_test_transformed, y_test, predictions)
            else:
                estimator = Pipeline(
                    [
                        ("preprocess", _preprocessor(features)),
                        ("model", model),
                    ]
                )
                estimator.fit(X_train, y_train)
                predictions = estimator.predict(X_test)
                metrics = _calculate_metrics(task, estimator, X_test, y_test, predictions)
            results.append(
                BenchmarkResult(
                    model_name=model_name,
                    group=next(group for group, names in groups.items() if model_name in names),
                    metrics=metrics,
                    elapsed_seconds=perf_counter() - started,
                    predictions=np.asarray(predictions),
                    y_test=y_test.copy(),
                )
            )
        except (ImportError, ValueError, RuntimeError, TypeError) as error:
            results.append(
                BenchmarkResult(
                    model_name=model_name,
                    group=next(group for group, names in groups.items() if model_name in names),
                    metrics={},
                    elapsed_seconds=perf_counter() - started,
                    predictions=np.array([]),
                    y_test=y_test.copy(),
                    error=f"{type(error).__name__}: {error}",
                )
            )
    return results


def results_frame(results: list[BenchmarkResult]) -> pd.DataFrame:
    """Flatten benchmark outputs into a table suitable for charts and exports."""
    rows = []
    for result in results:
        rows.append(
            {
                "Método": result.model_name,
                "Grupo": result.group,
                **result.metrics,
                "Tiempo (s)": round(result.elapsed_seconds, 3),
                "Estado": "Correcto" if result.error is None else "Error",
                "Detalle": result.error or "",
            }
        )
    return pd.DataFrame(rows)


def build_markdown_report(
    results: list[BenchmarkResult],
    dataset_name: str,
    target: str,
    task: str,
    row_count: int,
    feature_count: int,
    test_size: float,
    random_state: int,
) -> str:
    """Create a portable report with experiment settings, results, and caveats."""
    frame = results_frame(results)
    successful = frame[frame["Estado"] == "Correcto"]
    lines = [
        "# Informe de comparación de modelos",
        "",
        f"- **Dataset:** {dataset_name}",
        f"- **Tipo de problema:** {'Clasificación' if task == 'classification' else 'Regresión'}",
        f"- **Objetivo:** {target}",
        f"- **Filas evaluadas:** {row_count}",
        f"- **Características:** {feature_count}",
        f"- **Partición de prueba:** {test_size:.0%}",
        f"- **Semilla aleatoria:** {random_state}",
        "",
        "## Resultados",
        "",
    ]
    if successful.empty:
        lines.append("No se completó correctamente ningún modelo.")
    else:
        columns = ["Método", "Grupo", *[name for name in successful.columns if name in CLASSIFICATION_METRICS + REGRESSION_METRICS], "Tiempo (s)"]
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("| " + " | ".join("---" for _ in columns) + " |")
        for _, row in successful[columns].iterrows():
            lines.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    failures = frame[frame["Estado"] == "Error"]
    if not failures.empty:
        lines.extend(["", "## Métodos con error", ""])
        lines.extend(f"- **{row['Método']}:** {row['Detalle']}" for _, row in failures.iterrows())
    lines.extend(
        [
            "",
            "## Cómo interpretar",
            "",
            "Los modelos se evaluaron sobre una partición de prueba compartida. "
            "Las métricas reportadas provienen de esa única partición; no se promedian "
            "mediante validación cruzada ni se realiza ajuste exhaustivo de hiperparámetros.",
        ]
    )
    return "\n".join(lines)
