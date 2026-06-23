"""
Model Enhancements — Walk-Forward Validation Persistence, Hyperparameter Tuning,
and Quantile Confidence Intervals.

Public functions:
  run_hyperparameter_tuning()      — RandomizedSearchCV for RF/GBT
  walk_forward_with_persistence()  — expanding-window backtest with DB persistence
  train_quantile_models()          — quantile regression for confidence intervals
  predict_with_confidence()        — predict with quantile-based CI bands
  get_persisted_metrics()          — load historical validation metrics from DB
"""
import json
import os
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from config.settings import MODEL_FOLDER, RANDOM_STATE
from ml.train_model import calculate_metrics, _safe_mape



_RF_PARAM_DIST = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [4, 6, 8, 10, 12, None],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 4, 8],
    "max_features": ["sqrt", "log2", 0.5, 0.8, 1.0],
}

_GBT_PARAM_DIST = {
    "n_estimators": [100, 200, 300, 500],
    "learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1, 0.15],
    "max_depth": [2, 3, 4, 5, 6],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "subsample": [0.7, 0.8, 0.9, 1.0],
}



def run_hyperparameter_tuning(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    n_iter: int = 30,
    cv_splits: int = 3,
    scoring: str = "neg_mean_absolute_error",
    progress_callback=None,
) -> dict:
    """
    Runs RandomizedSearchCV with TimeSeriesSplit for a given model type.

    Args:
        model_name: 'random_forest' or 'gradient_boosting'
        X, y: training data
        n_iter: number of random parameter combinations to try
        cv_splits: number of time-series folds
        scoring: sklearn scoring metric
        progress_callback: optional callable(step_msg)

    Returns:
        {
            "best_params": dict,
            "best_score": float,
            "cv_results_df": DataFrame,
            "best_model": fitted estimator,
            "improvement_pct": float (vs default params)
        }
    """
    if model_name == "random_forest":
        base_model = RandomForestRegressor(random_state=RANDOM_STATE)
        param_dist = _RF_PARAM_DIST
    elif model_name == "gradient_boosting":
        base_model = GradientBoostingRegressor(random_state=RANDOM_STATE)
        param_dist = _GBT_PARAM_DIST
    elif model_name == "linear_regression":
        lr = LinearRegression()
        lr.fit(X, y)
        return {
            "best_params": {},
            "best_score": 0.0,
            "cv_results_df": pd.DataFrame(),
            "best_model": lr,
            "improvement_pct": 0.0,
        }
    else:
        raise ValueError(f"Unsupported model for tuning: {model_name}")

    if progress_callback:
        progress_callback(f"Tuning {model_name}: {n_iter} combinatii, {cv_splits} folds...")

    tscv = TimeSeriesSplit(n_splits=cv_splits)

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_dist,
        n_iter=min(n_iter, _max_combinations(param_dist)),
        scoring=scoring,
        cv=tscv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
        error_score="raise",
    )
    search.fit(X, y)

    default_model = clone(base_model)
    default_model.fit(X, y)
    default_pred = default_model.predict(X)
    default_mae = np.mean(np.abs(y - default_pred))

    tuned_pred = search.best_estimator_.predict(X)
    tuned_mae = np.mean(np.abs(y - tuned_pred))

    improvement = ((default_mae - tuned_mae) / default_mae * 100) if default_mae > 0 else 0.0

    cv_results_df = pd.DataFrame(search.cv_results_).sort_values(
        "rank_test_score"
    )[["params", "mean_test_score", "std_test_score", "rank_test_score"]].head(10)

    if progress_callback:
        progress_callback(f"Tuning complet. Imbunatatire: {improvement:.1f}%")

    return {
        "best_params": search.best_params_,
        "best_score": float(search.best_score_),
        "cv_results_df": cv_results_df,
        "best_model": search.best_estimator_,
        "improvement_pct": float(improvement),
    }


def _max_combinations(param_dist: dict) -> int:
    """Approximate max combinations in the search space."""
    total = 1
    for v in param_dist.values():
        total *= len(v) if isinstance(v, list) else 10
    return total



def walk_forward_with_persistence(
    model,
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    scenario_code: str | None = None,
    min_train_ratio: float = 0.5,
    test_window: int = 1,
    persist: bool = True,
    progress_callback=None,
) -> dict:
    """
    Expanding-window walk-forward validation with optional DB persistence.

    Returns:
        {
            "metrics_summary": dict (mean/std per metric),
            "fold_details": DataFrame,
            "model_name": str,
            "n_folds": int,
            "persisted": bool,
        }
    """
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    min_train_size = max(3, int(len(X) * min_train_ratio))

    if len(X) < (min_train_size + test_window):
        raise ValueError(
            f"Insuficiente date: {len(X)} randuri, necesar minim {min_train_size + test_window}."
        )

    fold_results = []
    total_folds = len(X) - min_train_size - test_window + 1

    for i, split_end in enumerate(range(min_train_size, len(X) - test_window + 1)):
        X_train = X.iloc[:split_end]
        y_train = y.iloc[:split_end]
        X_test = X.iloc[split_end:split_end + test_window]
        y_test = y.iloc[split_end:split_end + test_window]

        model_instance = clone(model)
        model_instance.fit(X_train, y_train)
        y_pred = model_instance.predict(X_test)

        fold_metrics = calculate_metrics(y_test, y_pred)
        fold_metrics["fold"] = i + 1
        fold_metrics["train_size"] = len(X_train)
        fold_metrics["test_size"] = len(X_test)
        fold_results.append(fold_metrics)

        if progress_callback and (i % max(1, total_folds // 10) == 0):
            progress_callback(f"Walk-forward fold {i+1}/{total_folds}")

    fold_df = pd.DataFrame(fold_results)

    metric_cols = ["MAE", "RMSE", "MAPE", "sMAPE", "WAPE", "Bias", "R2"]
    summary = {}
    for col in metric_cols:
        if col in fold_df.columns:
            summary[f"{col}_mean"] = float(fold_df[col].mean(skipna=True))
            summary[f"{col}_std"] = float(fold_df[col].std(skipna=True))
    summary["n_folds"] = len(fold_df)

    persisted = False
    if persist:
        try:
            persisted = _persist_metrics_local(model_name, scenario_code, summary)
        except Exception:
            pass

    return {
        "metrics_summary": summary,
        "fold_details": fold_df,
        "model_name": model_name,
        "n_folds": len(fold_df),
        "persisted": persisted,
    }


def _persist_metrics_local(model_name: str, scenario_code: str | None, metrics: dict) -> bool:
    """Saves validation metrics to a local JSON file for historical tracking."""
    os.makedirs(MODEL_FOLDER, exist_ok=True)
    metrics_file = os.path.join(MODEL_FOLDER, "validation_history.json")

    history = []
    if os.path.exists(metrics_file):
        try:
            with open(metrics_file, "r", encoding="utf-8") as f:
                history = json.load(f)
        except Exception:
            history = []

    entry = {
        "model_name": model_name,
        "scenario_code": scenario_code,
        "timestamp": datetime.now().isoformat(),
        "metrics": metrics,
    }
    history.append(entry)

    history = history[-100:]

    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    return True


def get_persisted_metrics(model_name: str | None = None) -> pd.DataFrame:
    """
    Load historical validation metrics from local store.
    Optionally filter by model_name.
    Returns DataFrame with columns: model_name, scenario_code, timestamp, + metric columns.
    """
    metrics_file = os.path.join(MODEL_FOLDER, "validation_history.json")
    if not os.path.exists(metrics_file):
        return pd.DataFrame()

    try:
        with open(metrics_file, "r", encoding="utf-8") as f:
            history = json.load(f)
    except Exception:
        return pd.DataFrame()

    rows = []
    for entry in history:
        row = {
            "model_name": entry.get("model_name"),
            "scenario_code": entry.get("scenario_code"),
            "timestamp": entry.get("timestamp"),
        }
        row.update(entry.get("metrics", {}))
        rows.append(row)

    df = pd.DataFrame(rows)
    if model_name and not df.empty:
        df = df[df["model_name"] == model_name]
    return df.reset_index(drop=True)



_QUANTILE_LOW = 0.10
_QUANTILE_HIGH = 0.90


def train_quantile_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str = "gradient_boosting",
    base_params: dict | None = None,
) -> dict:
    """
    Trains quantile regression models for confidence interval estimation.
    Only GradientBoosting supports quantile loss natively.
    For RF, uses percentile of tree predictions.

    Returns:
        {
            "model_low": fitted model (quantile=0.10),
            "model_high": fitted model (quantile=0.90),
            "model_name": str,
            "method": "quantile_regression" | "tree_percentile",
        }
    """
    params = base_params or {}

    if model_name == "gradient_boosting":
        common = {
            "n_estimators": params.get("n_estimators", 200),
            "learning_rate": params.get("learning_rate", 0.05),
            "max_depth": params.get("max_depth", 3),
            "random_state": RANDOM_STATE,
        }
        model_low = GradientBoostingRegressor(loss="quantile", alpha=_QUANTILE_LOW, **common)
        model_high = GradientBoostingRegressor(loss="quantile", alpha=_QUANTILE_HIGH, **common)

        model_low.fit(X_train, y_train)
        model_high.fit(X_train, y_train)

        return {
            "model_low": model_low,
            "model_high": model_high,
            "model_name": model_name,
            "method": "quantile_regression",
        }

    elif model_name == "random_forest":
        rf = RandomForestRegressor(
            n_estimators=params.get("n_estimators", 200),
            max_depth=params.get("max_depth", 8),
            random_state=RANDOM_STATE,
        )
        rf.fit(X_train, y_train)
        return {
            "model_low": rf,
            "model_high": rf,
            "model_name": model_name,
            "method": "tree_percentile",
        }

    else:
        lr = LinearRegression()
        lr.fit(X_train, y_train)
        residuals = y_train - lr.predict(X_train)
        return {
            "model_low": lr,
            "model_high": lr,
            "model_name": model_name,
            "method": "residual_based",
            "_residual_std": float(residuals.std()),
        }


def predict_with_confidence(
    X: pd.DataFrame,
    quantile_models: dict,
    point_predictions: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Generates confidence bands from trained quantile models.

    Args:
        X: features for prediction
        quantile_models: output of train_quantile_models()
        point_predictions: optional pre-computed point predictions (if None, uses median)

    Returns:
        DataFrame with columns: prediction, confidence_low, confidence_high
    """
    method = quantile_models.get("method", "quantile_regression")
    model_low = quantile_models["model_low"]
    model_high = quantile_models["model_high"]

    if method == "quantile_regression":
        low = model_low.predict(X)
        high = model_high.predict(X)
        if point_predictions is None:
            point_predictions = (low + high) / 2

    elif method == "tree_percentile":
        rf = model_low
        tree_preds = np.array([tree.predict(X.values) for tree in rf.estimators_])
        low = np.percentile(tree_preds, _QUANTILE_LOW * 100, axis=0)
        high = np.percentile(tree_preds, _QUANTILE_HIGH * 100, axis=0)
        if point_predictions is None:
            point_predictions = np.mean(tree_preds, axis=0)

    elif method == "residual_based":
        residual_std = quantile_models.get("_residual_std", 0.0)
        z_low = -1.28
        z_high = 1.28
        if point_predictions is None:
            point_predictions = model_low.predict(X)
        low = point_predictions + z_low * residual_std
        high = point_predictions + z_high * residual_std

    else:
        raise ValueError(f"Unknown confidence method: {method}")

    low_final = np.minimum(low, high)
    high_final = np.maximum(low, high)

    return pd.DataFrame({
        "prediction": point_predictions,
        "confidence_low": low_final,
        "confidence_high": high_final,
    })



def winsorize_target(
    y: pd.Series,
    lower_pct: float = 1.0,
    upper_pct: float = 99.0,
) -> pd.Series:
    """
    Clips target values at lower/upper percentiles to reduce outlier impact.
    Returns a new Series with clipped values.
    """
    lower_bound = np.percentile(y.dropna(), lower_pct)
    upper_bound = np.percentile(y.dropna(), upper_pct)
    return y.clip(lower=lower_bound, upper=upper_bound)



def select_features_by_importance(
    X: pd.DataFrame,
    y: pd.Series,
    min_correlation: float = 0.01,
    max_features: int | None = None,
) -> list[str]:
    """
    Selects features based on absolute correlation with target.
    Drops features with correlation < min_correlation.
    Optionally limits to top max_features.

    Returns: list of selected column names.
    """
    correlations = X.corrwith(y).abs().dropna().sort_values(ascending=False)
    selected = correlations[correlations >= min_correlation].index.tolist()

    if max_features and len(selected) > max_features:
        selected = selected[:max_features]

    if len(selected) < 3:
        selected = correlations.head(3).index.tolist()

    return selected
