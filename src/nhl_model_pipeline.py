"""Train and evaluate classical NHL outcome models for the submission.

This module contains the model-building and evaluation helpers used by the
submission notebook and the export script. The design stays close to the course
material: validation-driven hyperparameter selection, chronological splits,
explicit metric computation, and a focused optimization-sensitivity check for
Logistic Regression.

Example:
    from nhl_data_pipeline import (
        get_feature_sets,
        prepare_submission_tables,
        build_split_tables,
    )
    from nhl_model_pipeline import run_submission_experiment

    feature_sets = get_feature_sets()
    all_features = sorted(
        {column for columns in feature_sets.values() for column in columns}
    )
    tables = prepare_submission_tables("kaggle_data.csv", "moneypuck_all_teams.csv")
    splits = build_split_tables(tables.model_df, all_features)
    experiment = run_submission_experiment(splits, feature_sets)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from nhl_data_pipeline import RANDOM_STATE, SplitTables, get_feature_sets


@dataclass
class ExperimentResults:
    """Container for tuning tables, metrics, and raw plotting artifacts."""

    tuning_results: pd.DataFrame
    selected_models: dict[str, dict[str, Any]]
    selected_model_report: pd.DataFrame
    all_results: pd.DataFrame
    train_results: pd.DataFrame
    validation_results: pd.DataFrame
    test_results: pd.DataFrame
    gap_table: pd.DataFrame
    convergence_report: pd.DataFrame
    optimization_df: pd.DataFrame
    artifacts: dict[tuple[str, str, str], Any]


def build_model_search_space(
    random_state: int = RANDOM_STATE,
) -> dict[str, list[tuple[str, Any]]]:
    """Build the validation tuning grid for each model family.

    Args:
        random_state:
            Random seed shared across the stochastic scikit-learn models.

    Returns:
        dict:
            Mapping from model family to candidate configurations.

    Example:
        >>> search_space = build_model_search_space()
        >>> "Logistic Regression" in search_space
        True
    """

    return {
        "DummyClassifier": [
            ("strategy=most_frequent", DummyClassifier(strategy="most_frequent")),
        ],
        "Logistic Regression": [
            (
                "C=0.10",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "model",
                            LogisticRegression(
                                max_iter=2000,
                                C=0.10,
                                random_state=random_state,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "C=1.00",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "model",
                            LogisticRegression(
                                max_iter=2000,
                                C=1.00,
                                random_state=random_state,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "C=3.00",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "model",
                            LogisticRegression(
                                max_iter=2000,
                                C=3.00,
                                random_state=random_state,
                            ),
                        ),
                    ]
                ),
            ),
        ],
        "SVM": [
            (
                "RBF, C=0.50",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "model",
                            SVC(
                                kernel="rbf",
                                C=0.50,
                                probability=True,
                                random_state=random_state,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "RBF, C=1.00",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "model",
                            SVC(
                                kernel="rbf",
                                C=1.00,
                                probability=True,
                                random_state=random_state,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "RBF, C=2.00",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "model",
                            SVC(
                                kernel="rbf",
                                C=2.00,
                                probability=True,
                                random_state=random_state,
                            ),
                        ),
                    ]
                ),
            ),
        ],
        "Decision Tree": [
            (
                "max_depth=4, min_leaf=25",
                DecisionTreeClassifier(
                    max_depth=4,
                    min_samples_leaf=25,
                    random_state=random_state,
                ),
            ),
            (
                "max_depth=6, min_leaf=25",
                DecisionTreeClassifier(
                    max_depth=6,
                    min_samples_leaf=25,
                    random_state=random_state,
                ),
            ),
            (
                "max_depth=8, min_leaf=10",
                DecisionTreeClassifier(
                    max_depth=8,
                    min_samples_leaf=10,
                    random_state=random_state,
                ),
            ),
        ],
        "Random Forest": [
            (
                "n=150, depth=6, min_leaf=10",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=6,
                    min_samples_leaf=10,
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
            (
                "n=200, depth=8, min_leaf=10",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=8,
                    min_samples_leaf=10,
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
            (
                "n=250, depth=8, min_leaf=5",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=8,
                    min_samples_leaf=5,
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ],
    }


def get_prediction_scores(model: Any, features: pd.DataFrame) -> np.ndarray:
    """Return continuous decision scores for ROC-AUC.

    Args:
        model:
            Fitted classifier.
        features:
            Feature matrix for the split being evaluated.

    Returns:
        np.ndarray:
            Continuous scores for ranking-based metrics.
    """

    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]
    return model.decision_function(features)


def get_probability_scores(model: Any, features: pd.DataFrame) -> np.ndarray:
    """Return positive-class probabilities for log loss.

    Args:
        model:
            Fitted classifier.
        features:
            Feature matrix for the split being evaluated.

    Returns:
        np.ndarray:
            Positive-class probabilities.
    """

    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]

    scores = get_prediction_scores(model, features)
    return 1.0 / (1.0 + np.exp(-scores))


def evaluate_split(
    model: Any,
    features: pd.DataFrame,
    targets: pd.Series,
) -> dict[str, Any]:
    """Compute metrics and retain raw outputs for a split.

    Args:
        model:
            Fitted classifier.
        features:
            Feature matrix for one split.
        targets:
            Ground-truth labels for one split.

    Returns:
        dict:
            Accuracy, F1, ROC-AUC, log loss, and raw predictions.

    Example:
        >>> # metrics = evaluate_split(fitted_model, X_validation, y_validation)
    """

    predictions = model.predict(features)
    scores = get_prediction_scores(model, features)
    probabilities = get_probability_scores(model, features)
    return {
        "accuracy": accuracy_score(targets, predictions),
        "f1": f1_score(targets, predictions, zero_division=0),
        "roc_auc": roc_auc_score(targets, scores),
        "log_loss": log_loss(
            targets,
            np.column_stack([1 - probabilities, probabilities]),
            labels=[0, 1],
        ),
        "y_true": targets.to_numpy(),
        "y_pred": predictions,
        "y_score": scores,
        "y_prob": probabilities,
    }


def select_model_configurations(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    baseline_features: list[str],
    model_search_space: dict[str, list[tuple[str, Any]]],
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Tune one configuration per model family on baseline features only.

    Args:
        train_df:
            Chronological training split.
        validation_df:
            Chronological validation split.
        baseline_features:
            Feature columns for the baseline experiment.
        model_search_space:
            Candidate configuration grid.

    Returns:
        tuple:
            ``(tuning_results, selected_models)``.
    """

    x_train = train_df[baseline_features]
    y_train = train_df["target"]
    x_validation = validation_df[baseline_features]
    y_validation = validation_df["target"]

    tuning_rows: list[dict[str, Any]] = []
    selected_models: dict[str, dict[str, Any]] = {}

    for model_name, candidates in model_search_space.items():
        best_tuple = None

        for configuration, estimator in candidates:
            fitted_model = clone(estimator)
            fitted_model.fit(x_train, y_train)
            validation_metrics = evaluate_split(
                fitted_model,
                x_validation,
                y_validation,
            )
            score_tuple = (
                validation_metrics["roc_auc"],
                validation_metrics["accuracy"],
                validation_metrics["f1"],
                -validation_metrics["log_loss"],
            )
            tuning_rows.append(
                {
                    "model": model_name,
                    "configuration": configuration,
                    "validation_accuracy": validation_metrics["accuracy"],
                    "validation_f1": validation_metrics["f1"],
                    "validation_roc_auc": validation_metrics["roc_auc"],
                    "validation_log_loss": validation_metrics["log_loss"],
                }
            )

            if best_tuple is None or score_tuple > best_tuple[0]:
                best_tuple = (score_tuple, configuration, estimator)

        selected_models[model_name] = {
            "configuration": best_tuple[1],
            "estimator": best_tuple[2],
        }

    return pd.DataFrame(tuning_rows), selected_models


def run_experiment(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    selected_models: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, dict[tuple[str, str, str], Any]]:
    """Train every frozen model on every feature set and evaluate all splits.

    Args:
        train_df:
            Chronological training split.
        validation_df:
            Chronological validation split.
        test_df:
            Chronological test split.
        feature_sets:
            Mapping from feature-set name to feature columns.
        selected_models:
            Validation-selected model configurations.

    Returns:
        tuple:
            ``(metrics_df, artifacts)`` where ``artifacts`` contains raw
            predictions and fitted estimators for plotting.
    """

    metric_rows: list[dict[str, Any]] = []
    artifacts: dict[tuple[str, str, str], Any] = {}
    split_frames = {
        "train": train_df,
        "validation": validation_df,
        "test": test_df,
    }

    for feature_set_name, columns in feature_sets.items():
        x_train = train_df[columns]
        y_train = train_df["target"]

        for model_name, model_spec in selected_models.items():
            fitted_model = clone(model_spec["estimator"])
            fitted_model.fit(x_train, y_train)
            artifacts[(feature_set_name, model_name, "model")] = fitted_model

            for split_name, split_df in split_frames.items():
                metrics = evaluate_split(
                    fitted_model,
                    split_df[columns],
                    split_df["target"],
                )
                metric_rows.append(
                    {
                        "feature_set": feature_set_name,
                        "model": model_name,
                        "configuration": model_spec["configuration"],
                        "split": split_name,
                        "accuracy": metrics["accuracy"],
                        "f1": metrics["f1"],
                        "roc_auc": metrics["roc_auc"],
                        "log_loss": metrics["log_loss"],
                    }
                )
                artifacts[(feature_set_name, model_name, split_name)] = metrics

    return pd.DataFrame(metric_rows), artifacts


def extract_inner_model(fitted_model: Any) -> Any:
    """Return the inner estimator if the fitted object is a Pipeline.

    Args:
        fitted_model:
            Scikit-learn estimator or Pipeline.

    Returns:
        Any:
            The underlying estimator instance.
    """

    if hasattr(
            fitted_model,
            "named_steps") and "model" in fitted_model.named_steps:
        return fitted_model.named_steps["model"]
    return fitted_model


def build_gap_table(
    train_results: pd.DataFrame,
    validation_results: pd.DataFrame,
    test_results: pd.DataFrame,
) -> pd.DataFrame:
    """Build ROC-AUC and log-loss gap summaries.

    Args:
        train_results:
            Metrics for the training split.
        validation_results:
            Metrics for the validation split.
        test_results:
            Metrics for the test split.

    Returns:
        pd.DataFrame:
            Summary table of generalization gaps.
    """

    gap_table = (train_results[["feature_set",
                                "model",
                                "configuration",
                                "roc_auc",
                                "log_loss"]] .rename(columns={"roc_auc": "train_roc_auc",
                                                              "log_loss": "train_log_loss"}) .merge(validation_results[["feature_set",
                                                                                                                        "model",
                                                                                                                        "configuration",
                                                                                                                        "roc_auc",
                                                                                                                        "log_loss"]].rename(columns={"roc_auc": "validation_roc_auc",
                                                                                                                                                     "configuration": "validation_configuration",
                                                                                                                                                     "log_loss": "validation_log_loss",
                                                                                                                                                     }),
                                                                                                    on=["feature_set",
                                                                                                        "model"],
                                                                                                    ) .merge(test_results[["feature_set",
                                                                                                                           "model",
                                                                                                                           "configuration",
                                                                                                                           "roc_auc",
                                                                                                                           "log_loss"]].rename(columns={"roc_auc": "test_roc_auc",
                                                                                                                                                        "configuration": "test_configuration",
                                                                                                                                                        "log_loss": "test_log_loss",
                                                                                                                                                        }),
                                                                                                             on=["feature_set",
                                                                                                                 "model"],
                                                                                                             ))
    gap_table = gap_table.rename(
        columns={"configuration": "train_configuration"})
    gap_table["train_validation_gap"] = (
        gap_table["train_roc_auc"] - gap_table["validation_roc_auc"]
    )
    gap_table["validation_test_gap"] = (
        gap_table["validation_roc_auc"] - gap_table["test_roc_auc"]
    )
    gap_table["train_validation_loss_gap"] = (
        gap_table["validation_log_loss"] - gap_table["train_log_loss"]
    )
    gap_table["validation_test_loss_gap"] = (
        gap_table["test_log_loss"] - gap_table["validation_log_loss"]
    )
    return gap_table


def build_convergence_report(
    feature_sets: dict[str, list[str]],
    selected_models: dict[str, dict[str, Any]],
    artifacts: dict[tuple[str, str, str], Any],
) -> pd.DataFrame:
    """Collect convergence information for iterative models.

    Args:
        feature_sets:
            Mapping from feature-set name to feature columns.
        selected_models:
            Frozen model configurations.
        artifacts:
            Raw artifact dictionary returned by ``run_experiment``.

    Returns:
        pd.DataFrame:
            Table containing ``max_iter`` and observed iterations.
    """

    convergence_rows: list[dict[str, Any]] = []
    for feature_set_name in feature_sets:
        for model_name in selected_models:
            fitted_model = artifacts[(feature_set_name, model_name, "model")]
            inner_model = extract_inner_model(fitted_model)
            n_iter_value = getattr(inner_model, "n_iter_", np.nan)
            if isinstance(n_iter_value, np.ndarray):
                n_iter_value = int(np.max(n_iter_value))
            elif pd.isna(n_iter_value):
                n_iter_value = np.nan

            convergence_rows.append(
                {
                    "feature_set": feature_set_name,
                    "model": model_name,
                    "configuration": selected_models[model_name]["configuration"],
                    "max_iter": getattr(
                        inner_model,
                        "max_iter",
                        np.nan),
                    "observed_iterations": n_iter_value,
                })

    return pd.DataFrame(convergence_rows)


def build_best_test_predictions(
    test_results: pd.DataFrame,
    artifacts: dict[tuple[str, str, str], Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Export raw test predictions for the best model in each feature set.

    Args:
        test_results:
            Test-split summary metrics for every model and feature set.
        artifacts:
            Raw artifact dictionary returned by ``run_experiment``.

    Returns:
        tuple:
            ``(best_model_report, prediction_rows)`` where the second table is
            long-form and contains one row per test example.

    Example:
        >>> # report_df, predictions_df = build_best_test_predictions(
        ... #     experiment.test_results, experiment.artifacts
        ... # )
    """

    ranking_columns = ["roc_auc", "accuracy", "f1", "log_loss"]
    best_report = (
        test_results.sort_values(
            by=["feature_set", "roc_auc", "accuracy", "f1", "log_loss"],
            ascending=[True, False, False, False, True],
        )
        .drop_duplicates(subset=["feature_set"])
        .sort_values("feature_set")
        .reset_index(drop=True)
    )

    prediction_frames: list[pd.DataFrame] = []
    for row in best_report.itertuples(index=False):
        metrics = artifacts[(row.feature_set, row.model, "test")]
        prediction_frames.append(
            pd.DataFrame(
                {
                    "feature_set": row.feature_set,
                    "model": row.model,
                    "configuration": row.configuration,
                    "y_true": metrics["y_true"],
                    "y_pred": metrics["y_pred"],
                    "y_score": metrics["y_score"],
                    "y_prob": metrics["y_prob"],
                }
            )
        )

    prediction_rows = pd.concat(prediction_frames, ignore_index=True)
    best_report = best_report[
        ["feature_set", "model", "configuration", *ranking_columns]
    ].copy()
    return best_report, prediction_rows


def run_logistic_iteration_sweep(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    selected_logreg_c: float,
    max_iter_grid: list[int] | None = None,
) -> pd.DataFrame:
    """Run a ``max_iter`` sensitivity sweep for Logistic Regression.

    Args:
        train_df:
            Chronological training split.
        validation_df:
            Chronological validation split.
        test_df:
            Chronological test split.
        feature_sets:
            Mapping from feature-set name to columns.
        selected_logreg_c:
            Validation-selected regularization strength for Logistic Regression.
        max_iter_grid:
            Optional list of ``max_iter`` values to try.

    Returns:
        pd.DataFrame:
            Long-form table of ROC-AUC and log loss vs. iteration budget.
    """

    if max_iter_grid is None:
        max_iter_grid = [1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 2000]

    optimization_rows: list[dict[str, Any]] = []
    for feature_set_name, columns in feature_sets.items():
        for max_iter in max_iter_grid:
            candidate_model = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=max_iter,
                            C=selected_logreg_c,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=ConvergenceWarning)
                candidate_model.fit(train_df[columns], train_df["target"])

            inner_model = candidate_model.named_steps["model"]
            for split_name, split_df in [
                ("train", train_df),
                ("validation", validation_df),
                ("test", test_df),
            ]:
                metrics = evaluate_split(
                    candidate_model,
                    split_df[columns],
                    split_df["target"],
                )
                optimization_rows.append(
                    {
                        "feature_set": feature_set_name,
                        "max_iter": max_iter,
                        "observed_iterations": int(
                            np.max(
                                inner_model.n_iter_)),
                        "split": split_name,
                        "roc_auc": metrics["roc_auc"],
                        "log_loss": metrics["log_loss"],
                    })

    return pd.DataFrame(optimization_rows)


def run_submission_experiment(
    split_tables: SplitTables,
    feature_sets: dict[str, list[str]] | None = None,
    model_search_space: dict[str, list[tuple[str, Any]]] | None = None,
) -> ExperimentResults:
    """Run tuning, training, evaluation, and the optimization sensitivity sweep.

    Args:
        split_tables:
            Chronological split container.
        feature_sets:
            Optional feature-set mapping. Defaults to the project's three sets.
        model_search_space:
            Optional tuning grid. Defaults to the built-in search space.

    Returns:
        ExperimentResults:
            Dataclass containing tables and raw artifacts used by the notebook.

    Example:
        >>> from nhl_data_pipeline import (
        ...     get_feature_sets,
        ...     prepare_submission_tables,
        ...     build_split_tables,
        ... )
        >>> features = get_feature_sets()
        >>> tables = prepare_submission_tables("kaggle_data.csv", "moneypuck_all_teams.csv")
        >>> all_features = sorted({c for cols in features.values() for c in cols})
        >>> splits = build_split_tables(tables.model_df, all_features)
        >>> experiment = run_submission_experiment(splits, features)
        >>> len(experiment.test_results) > 0
        True
    """

    if feature_sets is None:
        feature_sets = get_feature_sets()
    if model_search_space is None:
        model_search_space = build_model_search_space()

    baseline_features = feature_sets["Baseline"]
    tuning_results, selected_models = select_model_configurations(
        split_tables.train_df,
        split_tables.validation_df,
        baseline_features,
        model_search_space,
    )
    selected_model_report = (
        pd.DataFrame(
            [
                {
                    "model": model_name,
                    "selected_configuration": model_spec["configuration"],
                }
                for model_name, model_spec in selected_models.items()
            ]
        )
        .sort_values("model")
        .reset_index(drop=True)
    )

    all_results, artifacts = run_experiment(
        split_tables.train_df,
        split_tables.validation_df,
        split_tables.test_df,
        feature_sets,
        selected_models,
    )
    train_results = all_results[all_results["split"] == "train"].copy()
    validation_results = all_results[all_results["split"]
                                     == "validation"].copy()
    test_results = all_results[all_results["split"] == "test"].copy()

    gap_table = build_gap_table(
        train_results,
        validation_results,
        test_results)
    convergence_report = build_convergence_report(
        feature_sets,
        selected_models,
        artifacts,
    )

    selected_logreg_c = float(
        selected_models["Logistic Regression"]["configuration"].split("=")[1]
    )
    optimization_df = run_logistic_iteration_sweep(
        split_tables.train_df,
        split_tables.validation_df,
        split_tables.test_df,
        feature_sets,
        selected_logreg_c,
    )

    return ExperimentResults(
        tuning_results=tuning_results,
        selected_models=selected_models,
        selected_model_report=selected_model_report,
        all_results=all_results,
        train_results=train_results,
        validation_results=validation_results,
        test_results=test_results,
        gap_table=gap_table,
        convergence_report=convergence_report,
        optimization_df=optimization_df,
        artifacts=artifacts,
    )
