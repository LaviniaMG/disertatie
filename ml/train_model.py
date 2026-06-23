import os
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from config.settings import MODEL_FOLDER, RANDOM_STATE, TEST_SIZE
from ml.feature_engineering import get_training_columns



def _ensure_model_folder():
    os.makedirs(MODEL_FOLDER, exist_ok=True)


def _safe_mape(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan

    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def _safe_smape(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    mask = denominator != 0

    if mask.sum() == 0:
        return np.nan

    return np.mean(np.abs(y_true[mask] - y_pred[mask]) / denominator[mask]) * 100


def _safe_wape(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    denominator = np.sum(np.abs(y_true))
    if denominator == 0:
        return np.nan

    return np.sum(np.abs(y_true - y_pred)) / denominator * 100


def _forecast_bias(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    denominator = np.sum(np.abs(y_true))
    if denominator == 0:
        return np.nan

    return np.sum(y_pred - y_true) / denominator * 100


def calculate_metrics(y_true, y_pred):
    r2 = np.nan
    if len(y_true) >= 2:
        try:
            r2 = r2_score(y_true, y_pred)
        except Exception:
            r2 = np.nan

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAPE": _safe_mape(y_true, y_pred),
        "sMAPE": _safe_smape(y_true, y_pred),
        "WAPE": _safe_wape(y_true, y_pred),
        "Bias": _forecast_bias(y_true, y_pred),
        "R2": r2,
    }



def prepare_training_data(feature_df: pd.DataFrame, min_non_null_ratio: float = 0.6):
    training_columns = get_training_columns()

    required_columns = training_columns + ["target_amount", "fiscal_year", "period_id"]
    missing = [c for c in required_columns if c not in feature_df.columns]
    if missing:
        raise ValueError(f"Missing columns for training: {missing}")

    df = feature_df.copy()
    df = df[df["target_amount"].notna()].copy()

    if df.empty:
        raise ValueError("Training dataset is empty because target_amount is null.")

    usable_training_columns = []
    for col in training_columns:
        non_null_ratio = df[col].notna().mean()
        if non_null_ratio >= min_non_null_ratio:
            usable_training_columns.append(col)

    if not usable_training_columns:
        raise ValueError("No usable training columns available after null filtering.")

    for col in usable_training_columns:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    df = df.sort_values(["fiscal_year", "period_id"]).reset_index(drop=True)
    X = df[usable_training_columns].copy()
    y = df["target_amount"].copy()

    return df, X, y, usable_training_columns

def time_based_train_test_split(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, test_size: float = TEST_SIZE):
    df = df.sort_values(["fiscal_year", "period_id"]).reset_index(drop=True)
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    split_index = int(len(df) * (1 - test_size))

    if split_index <= 0 or split_index >= len(df):
        raise ValueError("Not enough data for time-based train/test split.")

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    return X_train, X_test, y_train, y_test


def get_available_models():
    return {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            min_samples_split=5,
            max_samples=0.3,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=4,
            subsample=0.3,
            random_state=RANDOM_STATE,
        )
    }


def get_advanced_model(model_name: str, params: dict):
    if model_name == "linear_regression":
        return LinearRegression(**params)

    if model_name == "random_forest":
        return RandomForestRegressor(random_state=RANDOM_STATE, **params)

    if model_name == "gradient_boosting":
        return GradientBoostingRegressor(random_state=RANDOM_STATE, **params)

    raise ValueError(f"Unsupported model_name: {model_name}")


def get_model_explainability_score(model_name: str) -> int:
    """
    Higher = more explainable
    """
    scores = {
        "linear_regression": 3,
        "random_forest": 2,
        "gradient_boosting": 1,
    }
    return scores.get(model_name, 0)



def train_single_model(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = calculate_metrics(y_test, predictions)

    return model, predictions, metrics


def walk_forward_validation_for_model(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    min_train_size: int = 3,
    test_window: int = 1,
    n_folds: int = 3,
):
    """
    Expanding-window backtest. Returns per-fold metrics AND collects
    all (y_true, y_pred) pairs for aggregate WAPE/Bias calculation.
    """
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    n = len(X)

    if n < (min_train_size + test_window):
        raise ValueError("Not enough rows for walk-forward validation.")

    available = n - min_train_size
    actual_window = max(test_window, available // n_folds)

    fold_results = []
    all_y_true = []
    all_y_pred = []

    split = min_train_size
    while split + actual_window <= n and len(fold_results) < n_folds:
        X_train, y_train = X.iloc[:split], y.iloc[:split]
        X_test, y_test = X.iloc[split:split + actual_window], y.iloc[split:split + actual_window]

        model_instance = clone(model)
        model_instance.fit(X_train, y_train)
        y_pred = model_instance.predict(X_test)

        all_y_true.append(y_test.values)
        all_y_pred.append(y_pred)

        fold_metrics = calculate_metrics(y_test, y_pred)
        fold_metrics["train_size"] = len(X_train)
        fold_metrics["test_size"] = len(X_test)
        fold_results.append(fold_metrics)

        split += actual_window

    results_df = pd.DataFrame(fold_results)
    results_df.attrs["all_y_true"] = np.concatenate(all_y_true)
    results_df.attrs["all_y_pred"] = np.concatenate(all_y_pred)

    return results_df


def aggregate_backtest_metrics(backtest_df: pd.DataFrame) -> dict:
    if backtest_df.empty:
        raise ValueError("backtest_df is empty.")

    all_y_true = backtest_df.attrs.get("all_y_true")
    all_y_pred = backtest_df.attrs.get("all_y_pred")

    if all_y_true is not None and all_y_pred is not None:
        wape_agg = _safe_wape(all_y_true, all_y_pred)
        bias_agg = _forecast_bias(all_y_true, all_y_pred)
        rmse_agg = np.sqrt(mean_squared_error(all_y_true, all_y_pred))
        mae_agg = mean_absolute_error(all_y_true, all_y_pred)
        n_predictions = len(all_y_true)
    else:
        wape_agg = backtest_df["WAPE"].mean(skipna=True)
        bias_agg = backtest_df["Bias"].mean(skipna=True)
        rmse_agg = backtest_df["RMSE"].mean(skipna=True)
        mae_agg = backtest_df["MAE"].mean(skipna=True)
        n_predictions = backtest_df["test_size"].sum() if "test_size" in backtest_df.columns else len(backtest_df)

    return {
        "WAPE_mean": wape_agg,
        "Bias_mean": bias_agg,
        "RMSE_mean": rmse_agg,
        "MAE_mean": mae_agg,
        "Accuracy": 100.0 - wape_agg if pd.notna(wape_agg) else np.nan,
        "MAPE_mean": backtest_df["MAPE"].mean(skipna=True),
        "n_folds": len(backtest_df),
        "n_predictions": int(n_predictions),
    }


def recommend_best_model(results_df: pd.DataFrame) -> str:
    """
    Recommendation logic:
    1. prioritize lower RMSE_mean
    2. if models are very close, prefer more explainable one
    """
    df = results_df.copy()

    if "RMSE_mean" not in df.columns:
        raise ValueError("results_df must contain RMSE_mean.")

    df["explainability_score"] = df["model_name"].apply(get_model_explainability_score)

    best_rmse = df["RMSE_mean"].min()

    threshold = best_rmse * 1.05
    candidates = df[df["RMSE_mean"] <= threshold].copy()

    candidates = candidates.sort_values(
        by=["explainability_score", "RMSE_mean"],
        ascending=[False, True]
    ).reset_index(drop=True)

    return candidates.iloc[0]["model_name"]



def standard_mode_training(feature_df: pd.DataFrame):
    df, X, y, training_columns = prepare_training_data(feature_df)

    results = []
    trained_models = {}
    backtest_outputs = {}
    for model_name, model in get_available_models().items():
        backtest_df = walk_forward_validation_for_model(
            model=model,
            X=X,
            y=y,
            min_train_size=max(3, int(len(X) * 0.5)),
            n_folds=3,
        )

        aggregated = aggregate_backtest_metrics(backtest_df)
        aggregated["model_name"] = model_name
        results.append(aggregated)
        backtest_outputs[model_name] = backtest_df

        final_model = clone(model)
        final_model.fit(X, y)
        trained_models[model_name] = final_model

    results_df = pd.DataFrame(results).sort_values(by="RMSE_mean",
                                                   ascending=True).reset_index(drop=True)
    recommended_model_name = recommend_best_model(results_df)
    recommended_model = trained_models[recommended_model_name]

    return {
        "results_table": results_df,
        "recommended_model_name": recommended_model_name,
        "recommended_model": recommended_model,
        "trained_models": trained_models,
        "training_columns": training_columns,
        "n_training_rows": len(X),
        "backtest_outputs": backtest_outputs,
    }



def advanced_mode_training(feature_df: pd.DataFrame, model_name: str, model_params: dict | None = None):
    if model_params is None:
        model_params = {}

    df, X, y, training_columns = prepare_training_data(feature_df)

    model = get_advanced_model(model_name, model_params)

    backtest_df = walk_forward_validation_for_model(
        model=model,
        X=X,
        y=y,
        min_train_size=max(3, int(len(X) * 0.5)),
        test_window=1
    )

    aggregated = aggregate_backtest_metrics(backtest_df)

    final_model = clone(model)
    final_model.fit(X, y)

    return {
        "model_name": model_name,
        "model": final_model,
        "metrics": aggregated,
        "training_columns": training_columns,
        "n_training_rows": len(X),
        "backtest_output": backtest_df,
    }



def save_trained_model(model, model_name: str, training_columns: list | None = None):
    """
    Saves the model as .pkl and (if provided) the training column list as
    a companion .cols.json so the UI can show correct feature importances.
    """
    import json
    _ensure_model_folder()
    model_path = os.path.join(MODEL_FOLDER, f"{model_name}.pkl")
    joblib.dump(model, model_path)

    if training_columns is not None:
        cols_path = os.path.join(MODEL_FOLDER, f"{model_name}.cols.json")
        with open(cols_path, "w", encoding="utf-8") as f:
            json.dump(training_columns, f)

    return model_path


def get_active_model_name() -> str | None:
    """Reads the currently active model name from active_model.json, or None."""
    import json
    path = os.path.join(MODEL_FOLDER, "active_model.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f).get("model_name")
        except Exception:
            pass
    return None


def set_active_model(model_name: str) -> None:
    """Writes the active model name to active_model.json."""
    import json
    _ensure_model_folder()
    path = os.path.join(MODEL_FOLDER, "active_model.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"model_name": model_name}, f)


def save_calibration_metrics(results_table: pd.DataFrame, recommended: str) -> None:
    import json
    from datetime import datetime
    _ensure_model_folder()
    path = os.path.join(MODEL_FOLDER, "calibration_metrics.json")
    data = {
        "timestamp": datetime.now().isoformat(),
        "recommended": recommended,
        "models": {},
    }
    for _, row in results_table.iterrows():
        mn = row["model_name"]
        data["models"][mn] = {
            "WAPE_mean": float(row.get("WAPE_mean", 0)) if pd.notna(row.get("WAPE_mean")) else None,
            "Bias_mean": float(row.get("Bias_mean", 0)) if pd.notna(row.get("Bias_mean")) else None,
            "Accuracy": float(row.get("Accuracy", 0)) if pd.notna(row.get("Accuracy")) else None,
            "RMSE_mean": float(row.get("RMSE_mean", 0)) if pd.notna(row.get("RMSE_mean")) else None,
            "MAE_mean": float(row.get("MAE_mean", 0)) if pd.notna(row.get("MAE_mean")) else None,
            "n_folds": int(row.get("n_folds", 0)) if pd.notna(row.get("n_folds")) else None,
            "n_predictions": int(row.get("n_predictions", 0)) if pd.notna(row.get("n_predictions")) else None,
        }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_calibration_metrics() -> dict | None:
    import json
    path = os.path.join(MODEL_FOLDER, "calibration_metrics.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return None


def load_training_columns(model_name: str, fallback_include_rf: bool = False) -> list:
    """
    Loads training columns from the companion .cols.json file.
    Falls back to get_training_columns() if the file does not exist.
    """
    import json
    cols_path = os.path.join(MODEL_FOLDER, f"{model_name}.cols.json")
    if os.path.exists(cols_path):
        try:
            with open(cols_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return get_training_columns(include_prev_rf=fallback_include_rf)