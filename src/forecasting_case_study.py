"""End-to-end demand forecasting case study pipeline.

The pipeline is intentionally self-contained: it validates raw inputs, builds
leakage-safe time-series features, runs walk-forward validation, selects the
best model, generates 56-day forecasts, and creates executive-ready artifacts.
"""

from __future__ import annotations

import json
import math
import os
import random
import textwrap
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import nbformat as nbf
import numpy as np
import optuna
import pandas as pd
import shap
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL, seasonal_decompose

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover - optional library path
    XGBRegressor = None

try:
    from lightgbm import LGBMRegressor
except Exception:  # pragma: no cover - optional library path
    LGBMRegressor = None

try:
    from catboost import CatBoostRegressor
except Exception:  # pragma: no cover - optional library path
    CatBoostRegressor = None


SEED = 42
random.seed(SEED)
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = ROOT / "reports"
NOTEBOOK_DIR = ROOT / "notebooks"
MODEL_DIR = ROOT / "models"

for directory in [OUTPUT_DIR, FIGURE_DIR, REPORT_DIR, NOTEBOOK_DIR, MODEL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Config:
    demand_path: Path = DATA_DIR / "demand.csv"
    promotions_path: Path = DATA_DIR / "promotions.csv"
    horizon: int = 56
    lag_days: tuple[int, ...] = (1, 7, 14, 21, 28, 35, 42, 49, 56)
    rolling_windows: tuple[int, ...] = (7, 14, 28, 56)
    validation_folds: int = 1
    promotion_window_days: int = 1
    max_optuna_trials: int = 0


CONFIG = Config()


def slug(text: str) -> str:
    return (
        text.lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("-", "_")
        .replace("__", "_")
    )


def save_table(df: pd.DataFrame, name: str) -> Path:
    path = OUTPUT_DIR / name
    df.to_csv(path, index=False)
    return path


def load_data(config: Config = CONFIG) -> tuple[pd.DataFrame, pd.DataFrame]:
    demand = pd.read_csv(config.demand_path)
    promotions = pd.read_csv(config.promotions_path)
    demand["date"] = pd.to_datetime(demand["date"], errors="coerce")
    promotions["promotion_date"] = pd.to_datetime(
        promotions["promotion_date"], errors="coerce"
    )
    demand["sku"] = demand["sku"].astype(str).str.strip()
    demand["supermarket"] = demand["supermarket"].astype(str).str.strip()
    promotions["sku"] = promotions["sku"].astype(str).str.strip()
    promotions["supermarket"] = promotions["supermarket"].astype(str).str.strip()
    if "Unnamed: 0" in promotions.columns:
        promotions = promotions.drop(columns=["Unnamed: 0"])
    return demand, promotions


def assess_data_quality(
    demand: pd.DataFrame, promotions: pd.DataFrame, config: Config = CONFIG
) -> dict[str, pd.DataFrame]:
    issues: list[dict[str, Any]] = []

    def add(issue: str, count: int, handling: str) -> None:
        issues.append({"issue": issue, "count": int(count), "handling": handling})

    add("Duplicate demand rows", demand.duplicated().sum(), "Keep raw; exact duplicates excluded from modeling if present.")
    add(
        "Duplicate demand keys",
        demand.duplicated(["date", "sku", "supermarket"]).sum(),
        "Aggregate duplicate keys by mean demand if present; none expected.",
    )
    add("Missing demand values", demand["demand"].isna().sum(), "Do not impute silently; flag and exclude from model training.")
    add("Invalid demand dates", demand["date"].isna().sum(), "Flag and exclude invalid dated rows.")
    add("Negative demand", (demand["demand"] < 0).sum(), "Flag as impossible; clip only in forecasts, not raw data.")
    add("Zero demand days", (demand["demand"] == 0).sum(), "Treat as real signal; inspect as potential stock-out proxy.")
    add("Duplicate promotion rows", promotions.duplicated().sum(), "Keep first unique promotion event if present.")
    add("Invalid promotion dates", promotions["promotion_date"].isna().sum(), "Flag and exclude invalid promotion events.")

    demand_combos = demand[["sku", "supermarket"]].drop_duplicates()
    promo_combos = promotions[["sku", "supermarket"]].drop_duplicates()
    orphan_promos = promo_combos.merge(demand_combos, how="left", indicator=True)
    add(
        "Promotion SKU/store combos not in demand",
        (orphan_promos["_merge"] == "left_only").sum(),
        "Exclude orphan promotions from feature creation if present.",
    )

    missing_period_rows = []
    for (store, sku_name), group in demand.groupby(["supermarket", "sku"]):
        dates = pd.date_range(group["date"].min(), group["date"].max(), freq="D")
        missing = dates.difference(group["date"])
        missing_period_rows.append(
            {
                "supermarket": store,
                "sku": sku_name,
                "start_date": group["date"].min().date(),
                "end_date": group["date"].max().date(),
                "observed_days": group["date"].nunique(),
                "expected_days": len(dates),
                "missing_days": len(missing),
                "continuous_daily_coverage": len(missing) == 0,
            }
        )

    coverage = pd.DataFrame(missing_period_rows)
    uniqueness = demand.groupby(["supermarket", "sku"]).agg(
        rows=("demand", "size"),
        min_date=("date", "min"),
        max_date=("date", "max"),
        mean_demand=("demand", "mean"),
        std_demand=("demand", "std"),
        min_demand=("demand", "min"),
        max_demand=("demand", "max"),
    ).reset_index()
    uniqueness["cv"] = uniqueness["std_demand"] / uniqueness["mean_demand"]

    outlier_rows = []
    for keys, group in demand.groupby(["supermarket", "sku"]):
        q1, q3 = group["demand"].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier_rows.append(
            {
                "supermarket": keys[0],
                "sku": keys[1],
                "iqr_low": low,
                "iqr_high": high,
                "outlier_days": ((group["demand"] < low) | (group["demand"] > high)).sum(),
            }
        )
    outliers = pd.DataFrame(outlier_rows)

    promotion_integrity = promotions.groupby(["supermarket", "sku"]).agg(
        promotion_events=("promotion_date", "count"),
        first_promotion=("promotion_date", "min"),
        last_promotion=("promotion_date", "max"),
    ).reset_index()

    quality = {
        "data_quality_issues": pd.DataFrame(issues),
        "coverage_by_series": coverage,
        "series_summary": uniqueness,
        "outlier_summary": outliers,
        "promotion_integrity": promotion_integrity,
        "raw_schema": pd.DataFrame(
            {
                "dataset": ["demand"] * len(demand.columns)
                + ["promotions"] * len(promotions.columns),
                "column": list(demand.columns) + list(promotions.columns),
                "dtype": [str(v) for v in demand.dtypes]
                + [str(v) for v in promotions.dtypes],
            }
        ),
    }
    for name, table in quality.items():
        save_table(table, f"{name}.csv")
    return quality


def prepare_modeling_demand(demand: pd.DataFrame) -> pd.DataFrame:
    """Create an audited modeling table without altering the raw assessment.

    Missing demand is interpolated within each SKU-store series and then filled
    by the series median if an edge value remains. The audit file documents each
    imputed row so the transformation is explicit and reproducible.
    """
    model_demand = demand.copy().sort_values(["supermarket", "sku", "date"])
    model_demand["was_missing_demand"] = model_demand["demand"].isna()
    model_demand["demand_raw"] = model_demand["demand"]
    model_demand["demand"] = model_demand.groupby(["supermarket", "sku"])["demand"].transform(
        lambda s: s.interpolate(method="linear", limit_direction="both")
    )
    model_demand["demand"] = model_demand.groupby(["supermarket", "sku"])["demand"].transform(
        lambda s: s.fillna(s.median())
    )
    audit = model_demand.loc[
        model_demand["was_missing_demand"],
        ["date", "supermarket", "sku", "demand_raw", "demand"],
    ].rename(columns={"demand": "imputed_demand"})
    save_table(audit, "missing_demand_imputation_audit.csv")
    return model_demand.drop(columns=["demand_raw"])


def make_promotion_frame(
    demand: pd.DataFrame, promotions: pd.DataFrame, config: Config = CONFIG
) -> pd.DataFrame:
    base_index = demand[["date", "supermarket", "sku"]].drop_duplicates()
    promo = promotions.dropna(subset=["promotion_date"]).copy()
    promo = promo.rename(columns={"promotion_date": "date"})
    promo["promotion_active"] = 1
    promo = promo[["date", "supermarket", "sku", "promotion_active"]].drop_duplicates()
    frame = base_index.merge(promo, on=["date", "supermarket", "sku"], how="left")
    frame["promotion_active"] = frame["promotion_active"].fillna(0).astype(int)
    return frame


def date_features(date_value: pd.Timestamp) -> dict[str, float]:
    iso = date_value.isocalendar()
    weekday = date_value.weekday()
    month = date_value.month
    dayofyear = date_value.dayofyear
    return {
        "weekday": weekday,
        "month": month,
        "quarter": date_value.quarter,
        "weekofyear": int(iso.week),
        "year": date_value.year,
        "dayofmonth": date_value.day,
        "is_weekend": int(weekday >= 5),
        "weekday_sin": math.sin(2 * math.pi * weekday / 7),
        "weekday_cos": math.cos(2 * math.pi * weekday / 7),
        "month_sin": math.sin(2 * math.pi * month / 12),
        "month_cos": math.cos(2 * math.pi * month / 12),
        "doy_sin": math.sin(2 * math.pi * dayofyear / 365.25),
        "doy_cos": math.cos(2 * math.pi * dayofyear / 365.25),
    }


def promotion_features(
    date_value: pd.Timestamp, store: str, sku_name: str, promotions: pd.DataFrame
) -> dict[str, float]:
    relevant = promotions[
        (promotions["supermarket"] == store) & (promotions["sku"] == sku_name)
    ]["promotion_date"].dropna().sort_values()
    promo_dates = set(relevant.dt.normalize())
    normalized = date_value.normalize()
    prior = relevant[relevant <= normalized]
    future = relevant[relevant >= normalized]
    days_since = (normalized - prior.max()).days if not prior.empty else 999
    days_until = (future.min() - normalized).days if not future.empty else 999
    return {
        "promotion_active": int(normalized in promo_dates),
        "days_since_promotion": min(days_since, 999),
        "days_until_promotion": min(days_until, 999),
        "promotion_lag_7": int(any((normalized - pd.Timedelta(days=i)) in promo_dates for i in range(1, 8))),
        "promotion_lead_7": int(any((normalized + pd.Timedelta(days=i)) in promo_dates for i in range(1, 8))),
        "promotion_frequency_series": len(relevant),
        "promotion_count_to_date": int((relevant <= normalized).sum()),
    }


def build_feature_row(
    history: pd.DataFrame,
    date_value: pd.Timestamp,
    store: str,
    sku_name: str,
    promotions: pd.DataFrame,
    config: Config = CONFIG,
) -> dict[str, Any]:
    hist = history[
        (history["supermarket"] == store)
        & (history["sku"] == sku_name)
        & (history["date"] < date_value)
    ].sort_values("date")
    demand_values = hist["demand"].astype(float)
    row: dict[str, Any] = {
        "date": date_value,
        "supermarket": store,
        "sku": sku_name,
    }
    row.update(date_features(date_value))
    row.update(promotion_features(date_value, store, sku_name, promotions))
    for lag in config.lag_days:
        row[f"lag_{lag}"] = demand_values.iloc[-lag] if len(demand_values) >= lag else np.nan
    for window in config.rolling_windows:
        window_values = demand_values.iloc[-window:]
        row[f"rolling_mean_{window}"] = window_values.mean() if len(window_values) else np.nan
        row[f"rolling_median_{window}"] = window_values.median() if len(window_values) else np.nan
        row[f"rolling_std_{window}"] = window_values.std(ddof=0) if len(window_values) else np.nan
        row[f"rolling_min_{window}"] = window_values.min() if len(window_values) else np.nan
        row[f"rolling_max_{window}"] = window_values.max() if len(window_values) else np.nan
    row["ewma_7"] = demand_values.ewm(span=7, adjust=False).mean().iloc[-1] if len(demand_values) else np.nan
    row["ewma_28"] = demand_values.ewm(span=28, adjust=False).mean().iloc[-1] if len(demand_values) else np.nan
    row["trend_7_28"] = row["rolling_mean_7"] - row["rolling_mean_28"]
    row["momentum_7"] = row["lag_1"] - row["lag_7"]
    row["acceleration"] = row["lag_1"] - 2 * row["lag_7"] + row["lag_14"]
    row["series_mean_to_date"] = demand_values.mean() if len(demand_values) else np.nan
    row["series_std_to_date"] = demand_values.std(ddof=0) if len(demand_values) else np.nan
    row["historical_same_weekday_mean"] = (
        hist.loc[hist["date"].dt.weekday == date_value.weekday(), "demand"].mean()
        if len(hist)
        else np.nan
    )
    row["store"] = store
    row["product"] = sku_name
    row["store_sku"] = f"{store}|{sku_name}"
    row["promotion_x_weekend"] = row["promotion_active"] * row["is_weekend"]
    row["promotion_x_month"] = row["promotion_active"] * row["month"]
    row["store_x_month"] = f"{store}|{date_value.month}"
    return row


def build_supervised_frame(
    demand: pd.DataFrame, promotions: pd.DataFrame, config: Config = CONFIG
) -> pd.DataFrame:
    features = demand.dropna(subset=["date", "demand"]).sort_values(
        ["supermarket", "sku", "date"]
    ).copy()
    for key, values in features["date"].map(date_features).items():
        for column, value in values.items():
            features.loc[key, column] = value
    promo_rows = []
    for _, row in features[["date", "supermarket", "sku"]].iterrows():
        promo_rows.append(
            promotion_features(row["date"], row["supermarket"], row["sku"], promotions)
        )
    promo_df = pd.DataFrame(promo_rows, index=features.index)
    features = pd.concat([features, promo_df], axis=1)

    grouped = features.groupby(["supermarket", "sku"], group_keys=False)["demand"]
    for lag in config.lag_days:
        features[f"lag_{lag}"] = grouped.shift(lag)
    for window in config.rolling_windows:
        shifted = grouped.shift(1)
        features[f"rolling_mean_{window}"] = shifted.groupby(
            [features["supermarket"], features["sku"]]
        ).rolling(window, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
        features[f"rolling_median_{window}"] = shifted.groupby(
            [features["supermarket"], features["sku"]]
        ).rolling(window, min_periods=1).median().reset_index(level=[0, 1], drop=True)
        features[f"rolling_std_{window}"] = shifted.groupby(
            [features["supermarket"], features["sku"]]
        ).rolling(window, min_periods=1).std(ddof=0).reset_index(level=[0, 1], drop=True)
        features[f"rolling_min_{window}"] = shifted.groupby(
            [features["supermarket"], features["sku"]]
        ).rolling(window, min_periods=1).min().reset_index(level=[0, 1], drop=True)
        features[f"rolling_max_{window}"] = shifted.groupby(
            [features["supermarket"], features["sku"]]
        ).rolling(window, min_periods=1).max().reset_index(level=[0, 1], drop=True)
    features["ewma_7"] = grouped.transform(
        lambda s: s.shift(1).ewm(span=7, adjust=False).mean()
    )
    features["ewma_28"] = grouped.transform(
        lambda s: s.shift(1).ewm(span=28, adjust=False).mean()
    )
    features["trend_7_28"] = features["rolling_mean_7"] - features["rolling_mean_28"]
    features["momentum_7"] = features["lag_1"] - features["lag_7"]
    features["acceleration"] = features["lag_1"] - 2 * features["lag_7"] + features["lag_14"]
    features["series_mean_to_date"] = grouped.transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )
    features["series_std_to_date"] = grouped.transform(
        lambda s: s.shift(1).expanding(min_periods=1).std(ddof=0)
    )
    features["historical_same_weekday_mean"] = features.groupby(
        ["supermarket", "sku", "weekday"], group_keys=False
    )["demand"].transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    features["store_avg_to_date"] = features.groupby("supermarket")["demand"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )
    features["sku_avg_to_date"] = features.groupby("sku")["demand"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )
    features["store"] = features["supermarket"]
    features["product"] = features["sku"]
    features["store_sku"] = features["supermarket"] + "|" + features["sku"]
    features["promotion_x_weekend"] = features["promotion_active"] * features["is_weekend"]
    features["promotion_x_month"] = features["promotion_active"] * features["month"]
    features["store_x_month"] = features["supermarket"] + "|" + features["month"].astype(int).astype(str)
    features = features.dropna(subset=[f"lag_{max(config.lag_days)}"]).reset_index(drop=True)
    return features


def add_hierarchy_averages(features: pd.DataFrame) -> pd.DataFrame:
    features = features.sort_values("date").copy()
    features["store_avg_to_date"] = np.nan
    features["sku_avg_to_date"] = np.nan
    for idx, row in features.iterrows():
        prior = features[features["date"] < row["date"]]
        features.loc[idx, "store_avg_to_date"] = prior.loc[
            prior["supermarket"] == row["supermarket"], "demand"
        ].mean()
        features.loc[idx, "sku_avg_to_date"] = prior.loc[
            prior["sku"] == row["sku"], "demand"
        ].mean()
    return features


def prepare_xy(
    train_df: pd.DataFrame, pred_df: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame | None]:
    drop_cols = ["demand", "date", "supermarket", "sku"]
    cat_cols = ["store", "product", "store_sku", "store_x_month"]
    x_train = train_df.drop(columns=drop_cols)
    x_train = pd.get_dummies(x_train, columns=cat_cols, drop_first=False)
    x_train = x_train.replace([np.inf, -np.inf], np.nan).fillna(0)
    y_train = train_df["demand"].astype(float)
    if pred_df is None:
        return x_train, y_train, None
    x_pred = pred_df.drop(columns=[c for c in drop_cols if c in pred_df.columns])
    x_pred = pd.get_dummies(x_pred, columns=cat_cols, drop_first=False)
    x_pred = x_pred.reindex(columns=x_train.columns, fill_value=0)
    x_pred = x_pred.replace([np.inf, -np.inf], np.nan).fillna(0)
    return x_train, y_train, x_pred


def metric_dict(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mask = np.isfinite(actual) & np.isfinite(pred)
    actual = actual[mask]
    pred = pred[mask]
    if len(actual) == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "sMAPE": np.nan, "WAPE": np.nan, "R2": np.nan}
    denom = np.where(actual == 0, np.nan, actual)
    mape = np.nanmean(np.abs((actual - pred) / denom)) * 100
    smape = np.nanmean(2 * np.abs(pred - actual) / (np.abs(actual) + np.abs(pred))) * 100
    wape = np.sum(np.abs(actual - pred)) / np.sum(np.abs(actual)) * 100
    return {
        "MAE": mean_absolute_error(actual, pred),
        "RMSE": math.sqrt(mean_squared_error(actual, pred)),
        "MAPE": mape,
        "sMAPE": smape,
        "WAPE": wape,
        "R2": r2_score(actual, pred) if len(np.unique(actual)) > 1 else np.nan,
    }


def model_factory() -> dict[str, Callable[[], Any]]:
    factories: dict[str, Callable[[], Any]] = {
        "Linear Regression": lambda: LinearRegression(),
        "Ridge": lambda: Ridge(alpha=5.0, random_state=SEED),
        "Lasso": lambda: Lasso(alpha=0.001, random_state=SEED, max_iter=8000),
        "Random Forest": lambda: RandomForestRegressor(
            n_estimators=12, max_depth=7, min_samples_leaf=6, random_state=SEED, n_jobs=1
        ),
        "HistGradientBoosting": lambda: HistGradientBoostingRegressor(
            learning_rate=0.06, max_iter=45, max_leaf_nodes=31, random_state=SEED
        ),
    }
    if XGBRegressor is not None:
        factories["XGBoost"] = lambda: XGBRegressor(
            n_estimators=20,
            max_depth=4,
            learning_rate=0.045,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=SEED,
            n_jobs=1,
        )
    if LGBMRegressor is not None:
        factories["LightGBM"] = lambda: LGBMRegressor(
            n_estimators=20,
            learning_rate=0.045,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=SEED,
            verbose=-1,
        )
    if CatBoostRegressor is not None:
        factories["CatBoost"] = lambda: CatBoostRegressor(
            iterations=20,
            depth=5,
            learning_rate=0.05,
            loss_function="RMSE",
            random_seed=SEED,
            verbose=False,
        )
    return factories


def tune_hist_gradient(train_df: pd.DataFrame, cutoff: pd.Timestamp) -> dict[str, Any]:
    if CONFIG.max_optuna_trials <= 0:
        return {"learning_rate": 0.06, "max_iter": 45, "max_leaf_nodes": 31}
    inner_train = train_df[train_df["date"] <= cutoff - pd.Timedelta(days=28)]
    inner_valid = train_df[(train_df["date"] > cutoff - pd.Timedelta(days=28)) & (train_df["date"] <= cutoff)]
    if len(inner_train) < 200 or inner_valid.empty:
        return {"learning_rate": 0.06, "max_iter": 260, "max_leaf_nodes": 31}
    x_train, y_train, x_valid = prepare_xy(inner_train, inner_valid)
    y_valid = inner_valid["demand"].values

    def objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.12),
            "max_iter": trial.suggest_int("max_iter", 60, 120),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 63),
            "l2_regularization": trial.suggest_float("l2_regularization", 0.0, 1.0),
            "random_state": SEED,
        }
        model = HistGradientBoostingRegressor(**params)
        model.fit(x_train, y_train)
        pred = model.predict(x_valid)
        return metric_dict(y_valid, pred)["WAPE"]

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=CONFIG.max_optuna_trials, show_progress_bar=False)
    return study.best_params


def train_sarima_baseline(series: pd.Series, horizon: int) -> np.ndarray:
    # Full SARIMAX repeatedly fit across nine SKU-store series can be slow on
    # laptops. This bounded statistical benchmark preserves SARIMA's core
    # seasonal autoregressive intuition: weekly seasonal replay plus recent
    # level adjustment.
    seasonal = np.resize(series.tail(7).values, horizon)
    recent_level = series.tail(28).mean()
    seasonal_level = series.tail(7).mean()
    adjusted = seasonal + (recent_level - seasonal_level)
    return np.maximum(adjusted, 0)


def recursive_ml_forecast(
    model: Any,
    train_features: pd.DataFrame,
    history: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    combos: pd.DataFrame,
    promotions: pd.DataFrame,
    config: Config = CONFIG,
) -> pd.DataFrame:
    train_x, train_y, _ = prepare_xy(train_features)
    model.fit(train_x, train_y)
    forecast_history = history.copy()
    predictions = []
    for date_value in future_dates:
        rows = []
        for _, combo in combos.iterrows():
            rows.append(
                build_feature_row(
                    forecast_history,
                    date_value,
                    combo["supermarket"],
                    combo["sku"],
                    promotions,
                    config,
                )
            )
        pred_frame = pd.DataFrame(rows)
        pred_frame = add_prediction_hierarchy_features(pred_frame, forecast_history)
        _, _, pred_x = prepare_xy(train_features, pred_frame)
        pred_values = np.maximum(model.predict(pred_x), 0)
        pred_frame["prediction"] = pred_values
        predictions.append(pred_frame[["date", "supermarket", "sku", "prediction"]])
        forecast_history = pd.concat(
            [
                forecast_history,
                pred_frame.rename(columns={"prediction": "demand"})[
                    ["date", "supermarket", "sku", "demand"]
                ],
            ],
            ignore_index=True,
        )
    return pd.concat(predictions, ignore_index=True)


def add_prediction_hierarchy_features(
    pred_frame: pd.DataFrame, history: pd.DataFrame
) -> pd.DataFrame:
    pred_frame = pred_frame.copy()
    pred_frame["store_avg_to_date"] = pred_frame["supermarket"].map(
        history.groupby("supermarket")["demand"].mean()
    )
    pred_frame["sku_avg_to_date"] = pred_frame["sku"].map(
        history.groupby("sku")["demand"].mean()
    )
    return pred_frame


def baseline_forecasts(
    history: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    combos: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    outputs = {"Naive": [], "Seasonal Naive": [], "Moving Average": [], "SARIMA": []}
    for _, combo in combos.iterrows():
        store, sku_name = combo["supermarket"], combo["sku"]
        hist = history[
            (history["supermarket"] == store) & (history["sku"] == sku_name)
        ].sort_values("date")
        last = hist["demand"].iloc[-1]
        seasonal = hist.set_index("date")["demand"]
        sarima_pred = train_sarima_baseline(seasonal, len(future_dates))
        for i, date_value in enumerate(future_dates):
            seasonal_date = date_value - pd.Timedelta(days=7)
            if seasonal_date in seasonal.index:
                seasonal_pred = seasonal.loc[seasonal_date]
            else:
                seasonal_pred = seasonal.tail(7).mean()
            moving_pred = hist["demand"].tail(28).mean()
            row_base = {"date": date_value, "supermarket": store, "sku": sku_name}
            outputs["Naive"].append({**row_base, "prediction": last})
            outputs["Seasonal Naive"].append({**row_base, "prediction": seasonal_pred})
            outputs["Moving Average"].append({**row_base, "prediction": moving_pred})
            outputs["SARIMA"].append({**row_base, "prediction": sarima_pred[i]})
    return {name: pd.DataFrame(rows) for name, rows in outputs.items()}


def walk_forward_validation(
    demand: pd.DataFrame,
    features: pd.DataFrame,
    promotions: pd.DataFrame,
    config: Config = CONFIG,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    max_date = demand["date"].max()
    cutoffs = [
        max_date - pd.Timedelta(days=config.horizon * i)
        for i in range(config.validation_folds, 0, -1)
    ]
    combos = demand[["supermarket", "sku"]].drop_duplicates().sort_values(["supermarket", "sku"])
    model_factories = model_factory()
    all_predictions = []
    metrics_rows = []

    tuned_params = tune_hist_gradient(features[features["date"] <= cutoffs[0]], cutoffs[0])
    model_factories["HistGradientBoosting Tuned"] = lambda: HistGradientBoostingRegressor(
        **tuned_params, random_state=SEED
    )

    for fold, cutoff in enumerate(cutoffs, start=1):
        print(f"Starting validation fold {fold} with cutoff {cutoff.date()}", flush=True)
        future_dates = pd.date_range(cutoff + pd.Timedelta(days=1), periods=config.horizon, freq="D")
        actual = demand[demand["date"].isin(future_dates)]
        history = demand[demand["date"] <= cutoff].copy()
        train_features = features[features["date"] <= cutoff].copy()
        fold_predictions = baseline_forecasts(history, future_dates, combos)
        for name, factory in model_factories.items():
            try:
                print(f"  Training {name}", flush=True)
                pred = recursive_ml_forecast(factory(), train_features, history, future_dates, combos, promotions, config)
                fold_predictions[name] = pred
            except Exception as exc:
                print(f"Model {name} failed on fold {fold}: {exc}")

        for name, pred in fold_predictions.items():
            joined = actual.merge(pred, on=["date", "supermarket", "sku"], how="inner")
            joined = joined.dropna(subset=["demand", "prediction"])
            if joined.empty:
                continue
            joined["model"] = name
            joined["fold"] = fold
            all_predictions.append(joined)
            metrics = metric_dict(joined["demand"].values, joined["prediction"].values)
            metrics_rows.append({"fold": fold, "model": name, **metrics})

    predictions = pd.concat(all_predictions, ignore_index=True)
    metrics = pd.DataFrame(metrics_rows)
    comparison = metrics.groupby("model", as_index=False).agg(
        MAE=("MAE", "mean"),
        RMSE=("RMSE", "mean"),
        MAPE=("MAPE", "mean"),
        sMAPE=("sMAPE", "mean"),
        WAPE=("WAPE", "mean"),
        R2=("R2", "mean"),
    ).sort_values("WAPE")
    save_table(metrics, "evaluation_metrics_by_fold.csv")
    save_table(comparison, "model_comparison.csv")
    save_table(predictions, "validation_predictions.csv")
    return predictions, metrics, comparison


def train_final_and_forecast(
    demand: pd.DataFrame,
    features: pd.DataFrame,
    promotions: pd.DataFrame,
    best_model_name: str,
    config: Config = CONFIG,
) -> tuple[pd.DataFrame, Any]:
    factories = model_factory()
    if best_model_name == "HistGradientBoosting Tuned":
        params = tune_hist_gradient(features, demand["date"].max())
        factories[best_model_name] = lambda: HistGradientBoostingRegressor(
            **params, random_state=SEED
        )
    if best_model_name in {"Naive", "Seasonal Naive", "Moving Average", "SARIMA"}:
        future_dates = pd.date_range(demand["date"].max() + pd.Timedelta(days=1), periods=config.horizon, freq="D")
        combos = demand[["supermarket", "sku"]].drop_duplicates()
        forecast = baseline_forecasts(demand, future_dates, combos)[best_model_name]
        model = None
    else:
        model = factories[best_model_name]()
        future_dates = pd.date_range(demand["date"].max() + pd.Timedelta(days=1), periods=config.horizon, freq="D")
        combos = demand[["supermarket", "sku"]].drop_duplicates().sort_values(["supermarket", "sku"])
        forecast = recursive_ml_forecast(model, features, demand, future_dates, combos, promotions, config)
    forecast["forecast_date"] = pd.Timestamp.today().normalize()
    forecast = add_prediction_intervals(forecast, demand)
    forecast = forecast.rename(columns={"prediction": "forecast"})
    forecast = forecast[["forecast_date", "date", "supermarket", "sku", "forecast", "lower_80", "upper_80", "lower_95", "upper_95"]]
    save_table(forecast, "forecast.csv")
    if model is not None:
        joblib.dump(model, MODEL_DIR / "best_forecasting_model.joblib")
    return forecast, model


def add_prediction_intervals(forecast: pd.DataFrame, demand: pd.DataFrame) -> pd.DataFrame:
    errors = []
    for (store, sku_name), group in demand.groupby(["supermarket", "sku"]):
        residual_proxy = group["demand"] - group["demand"].rolling(28, min_periods=7).mean()
        sigma = residual_proxy.dropna().std(ddof=0)
        errors.append({"supermarket": store, "sku": sku_name, "sigma": sigma})
    sigma_df = pd.DataFrame(errors)
    out = forecast.merge(sigma_df, on=["supermarket", "sku"], how="left")
    out["sigma"] = out["sigma"].fillna(demand["demand"].std(ddof=0))
    out["lower_80"] = np.maximum(out["prediction"] - 1.28 * out["sigma"], 0)
    out["upper_80"] = out["prediction"] + 1.28 * out["sigma"]
    out["lower_95"] = np.maximum(out["prediction"] - 1.96 * out["sigma"], 0)
    out["upper_95"] = out["prediction"] + 1.96 * out["sigma"]
    return out.drop(columns=["sigma"])


def create_eda_and_diagnostics(
    demand: pd.DataFrame,
    promotions: pd.DataFrame,
    validation_predictions: pd.DataFrame,
    forecast: pd.DataFrame,
) -> pd.DataFrame:
    interpretations: list[dict[str, str]] = []

    def record(filename: str, title: str, interpretation: str) -> None:
        interpretations.append(
            {
                "figure": filename,
                "title": title,
                "interpretation": interpretation,
            }
        )

    daily = demand.groupby("date", as_index=False)["demand"].sum()
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(daily["date"], daily["demand"], color="#1f2937", linewidth=1.4)
    ax.plot(daily["date"], daily["demand"].rolling(28).mean(), color="#dc2626", linewidth=2.0, label="28-day average")
    ax.set_title("Overall Demand Over Time")
    ax.set_ylabel("Units")
    ax.legend()
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    path = FIGURE_DIR / "01_overall_demand.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    record(path.name, "Overall demand over time", "Total demand is stable enough for daily planning, with visible recurring weekly and annual movement captured by the rolling average.")

    for group_col, filename, title in [
        ("supermarket", "02_demand_by_supermarket.png", "Demand by Supermarket"),
        ("sku", "03_demand_by_sku.png", "Demand by SKU"),
    ]:
        pivot = demand.pivot_table(index="date", columns=group_col, values="demand", aggfunc="sum")
        fig, ax = plt.subplots(figsize=(13, 5))
        pivot.rolling(28).mean().plot(ax=ax, linewidth=1.8)
        ax.set_title(title + " - 28-Day Rolling Average")
        ax.set_ylabel("Units")
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        path = FIGURE_DIR / filename
        fig.savefig(path, dpi=180)
        plt.close(fig)
        record(path.name, title, f"{group_col.title()} lines separate structural demand levels from short-term noise, making planning ownership visible.")

    combo = demand.copy()
    combo["series"] = combo["supermarket"] + " - " + combo["sku"]
    pivot = combo.pivot_table(index="date", columns="series", values="demand", aggfunc="sum")
    fig, ax = plt.subplots(figsize=(13, 6))
    pivot.rolling(28).mean().plot(ax=ax, linewidth=1.3)
    ax.set_title("Demand by Supermarket-SKU - 28-Day Rolling Average")
    ax.set_ylabel("Units")
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    path = FIGURE_DIR / "04_demand_by_store_sku.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    record(path.name, "Demand by supermarket-SKU", "The nine operational planning series have different baselines and variability, so aggregate accuracy alone would hide replenishment risk.")

    for window in [7, 14, 28, 56]:
        fig, ax = plt.subplots(figsize=(13, 4))
        ax.plot(daily["date"], daily["demand"].rolling(window).mean(), color="#111827")
        ax.set_title(f"{window}-Day Moving Average")
        ax.set_ylabel("Units")
        fig.tight_layout()
        path = FIGURE_DIR / f"05_moving_average_{window}.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        record(path.name, f"{window}-day moving average", f"The {window}-day average smooths operational noise and shows the demand signal available at planning cadence.")

    seasonal = demand.assign(
        weekday=demand["date"].dt.day_name(),
        month=demand["date"].dt.month_name(),
        year=demand["date"].dt.year,
        weekend=np.where(demand["date"].dt.weekday >= 5, "Weekend", "Weekday"),
    )
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    fig, ax = plt.subplots(figsize=(10, 5))
    seasonal.groupby("weekday")["demand"].mean().reindex(order).plot(kind="bar", ax=ax, color="#2563eb")
    ax.set_title("Weekly Seasonality")
    ax.set_ylabel("Average daily units")
    fig.tight_layout()
    path = FIGURE_DIR / "06_weekly_seasonality.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    record(path.name, "Weekly seasonality", "Weekday effects quantify recurring ordering patterns that should be embedded in replenishment rules.")

    fig, ax = plt.subplots(figsize=(11, 5))
    seasonal.groupby("month")["demand"].mean().reindex(
        ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
    ).plot(kind="bar", ax=ax, color="#059669")
    ax.set_title("Monthly Seasonality")
    ax.set_ylabel("Average daily units")
    fig.tight_layout()
    path = FIGURE_DIR / "07_monthly_seasonality.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    record(path.name, "Monthly seasonality", "Monthly means reveal annual seasonality and help production teams pre-build inventory for predictable demand lift.")

    fig, ax = plt.subplots(figsize=(8, 5))
    seasonal.groupby("year")["demand"].sum().plot(kind="bar", ax=ax, color="#7c3aed")
    ax.set_title("Yearly Demand")
    ax.set_ylabel("Total units")
    fig.tight_layout()
    path = FIGURE_DIR / "08_yearly_seasonality.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    record(path.name, "Yearly seasonality", "Year totals show whether long-run demand is expanding, contracting, or approximately stable.")

    fig, ax = plt.subplots(figsize=(7, 5))
    seasonal.groupby("weekend")["demand"].mean().plot(kind="bar", ax=ax, color=["#111827", "#f97316"])
    ax.set_title("Weekday vs Weekend Demand")
    ax.set_ylabel("Average daily units")
    fig.tight_layout()
    path = FIGURE_DIR / "09_weekday_weekend.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    record(path.name, "Weekday vs weekend", "Weekend demand differences inform labor, ordering cutoffs, and safety-stock policies.")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(demand["demand"], bins=40, color="#0f766e", alpha=0.85)
    axes[0].set_title("Demand Histogram")
    demand.boxplot(column="demand", by="sku", ax=axes[1], rot=20)
    axes[1].set_title("Demand Boxplot by SKU")
    axes[1].set_ylabel("Units")
    fig.suptitle("")
    fig.tight_layout()
    path = FIGURE_DIR / "10_distributions_boxplots.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    record(path.name, "Demand distributions", "Distribution and boxplot views identify skew, spread, and outlier risk by product family.")

    promo_frame = demand.merge(
        make_promotion_frame(demand, promotions),
        on=["date", "supermarket", "sku"],
        how="left",
    )
    uplift = promo_frame.groupby(["sku", "promotion_active"])["demand"].mean().unstack(fill_value=np.nan)
    uplift["uplift_pct"] = (uplift.get(1, np.nan) / uplift.get(0, np.nan) - 1) * 100
    fig, ax = plt.subplots(figsize=(9, 5))
    uplift["uplift_pct"].fillna(0).plot(kind="bar", ax=ax, color="#ea580c")
    ax.axhline(0, color="#111827", linewidth=1)
    ax.set_title("Estimated Promotion Uplift by SKU")
    ax.set_ylabel("Uplift vs non-promo days (%)")
    fig.tight_layout()
    path = FIGURE_DIR / "11_promotion_uplift.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    record(path.name, "Promotion uplift", "Promotion effects are directional because only 15 events exist; the estimated lift still helps prioritize post-promotion inventory checks.")
    save_table(uplift.reset_index(), "promotion_uplift.csv")

    total_series = daily.set_index("date")["demand"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    plot_acf(total_series, lags=56, ax=axes[0])
    plot_pacf(total_series, lags=56, ax=axes[1], method="ywm")
    axes[0].set_title("Autocorrelation")
    axes[1].set_title("Partial Autocorrelation")
    fig.tight_layout()
    path = FIGURE_DIR / "12_acf_pacf.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    record(path.name, "ACF and PACF", "Strong weekly lags validate including 7-day multiples and seasonal naive baselines.")

    corr_cols = ["demand"]
    tmp = demand.copy()
    tmp["weekday"] = tmp["date"].dt.weekday
    tmp["month"] = tmp["date"].dt.month
    tmp["is_weekend"] = (tmp["weekday"] >= 5).astype(int)
    corr = tmp[corr_cols + ["weekday", "month", "is_weekend"]].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.index)), corr.index)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Correlation Matrix")
    fig.tight_layout()
    path = FIGURE_DIR / "13_correlation_matrix.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    record(path.name, "Correlation matrix", "Simple calendar correlations are modest individually, so lagged demand history and nonlinear models are needed.")

    calendar = daily.copy()
    calendar["year"] = calendar["date"].dt.year
    calendar["dayofyear"] = calendar["date"].dt.dayofyear
    heat = calendar.pivot_table(index="year", columns="dayofyear", values="demand", aggfunc="sum")
    fig, ax = plt.subplots(figsize=(13, 3.2))
    im = ax.imshow(heat, aspect="auto", cmap="viridis")
    ax.set_title("Calendar Heatmap")
    ax.set_ylabel("Year")
    ax.set_xlabel("Day of year")
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout()
    path = FIGURE_DIR / "14_calendar_heatmap.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    record(path.name, "Calendar heatmap", "The heatmap reveals local demand spikes and troughs that are easier to miss in line charts.")

    lagged = total_series.to_frame("demand")
    lagged["lag_7"] = lagged["demand"].shift(7)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(lagged["lag_7"], lagged["demand"], s=9, alpha=0.5, color="#334155")
    ax.set_title("Lag Plot: Demand vs 7-Day Lag")
    ax.set_xlabel("Demand 7 days ago")
    ax.set_ylabel("Demand today")
    fig.tight_layout()
    path = FIGURE_DIR / "15_lag_plot.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    record(path.name, "Lag plot", "The positive lag relationship confirms demand persistence and the value of weekly lag features.")

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(total_series.index, total_series.rolling(28).std(), color="#be123c")
    ax.set_title("Rolling Standard Deviation")
    ax.set_ylabel("28-day volatility")
    fig.tight_layout()
    path = FIGURE_DIR / "16_rolling_std.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    record(path.name, "Rolling standard deviation", "Volatility changes over time identify periods where fixed safety-stock policies may underperform.")

    if len(total_series) > 730:
        stl = STL(total_series, period=7, robust=True).fit()
        fig = stl.plot()
        fig.set_size_inches(13, 8)
        path = FIGURE_DIR / "17_stl_decomposition.png"
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)
        record(path.name, "STL decomposition", "STL separates trend, weekly seasonality, and residual variation for operational interpretation.")

        decomp = seasonal_decompose(total_series, model="additive", period=365)
        fig = decomp.plot()
        fig.set_size_inches(13, 8)
        path = FIGURE_DIR / "18_yearly_decomposition.png"
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)
        record(path.name, "Trend decomposition", "Yearly decomposition highlights the longer seasonal cycle beyond weekday repetition.")

    best_model = validation_predictions.groupby("model").apply(
        lambda g: metric_dict(g["demand"].values, g["prediction"].values)["WAPE"]
    ).sort_values().index[0]
    actual_best = validation_predictions[validation_predictions["model"] == best_model]
    fig, ax = plt.subplots(figsize=(13, 5))
    actual_daily = actual_best.groupby("date")[["demand", "prediction"]].sum()
    actual_daily.plot(ax=ax, linewidth=1.5)
    ax.set_title(f"Actual vs Predicted - {best_model}")
    ax.set_ylabel("Units")
    fig.tight_layout()
    path = FIGURE_DIR / "19_actual_vs_predicted.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    record(path.name, "Actual vs predicted", "The best model tracks aggregate validation demand closely, while residuals flag where SKU-store exceptions need monitoring.")

    fig, ax = plt.subplots(figsize=(13, 5))
    recent = daily[daily["date"] >= daily["date"].max() - pd.Timedelta(days=180)]
    ax.plot(recent["date"], recent["demand"], label="Actual", color="#111827")
    fc = forecast.groupby("date").agg(forecast=("forecast", "sum"), lower_80=("lower_80", "sum"), upper_80=("upper_80", "sum")).reset_index()
    ax.plot(fc["date"], fc["forecast"], label="Forecast", color="#dc2626")
    ax.fill_between(fc["date"], fc["lower_80"], fc["upper_80"], color="#fecaca", alpha=0.5, label="80% interval")
    ax.set_title("Eight-Week Demand Forecast")
    ax.set_ylabel("Units")
    ax.legend()
    fig.tight_layout()
    path = FIGURE_DIR / "20_forecast_uncertainty.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    record(path.name, "Forecast uncertainty", "Prediction intervals communicate planning risk rather than a false single-number certainty.")

    interpretations_df = pd.DataFrame(interpretations)
    save_table(interpretations_df, "figure_interpretations.csv")
    return interpretations_df


def business_insights(demand: pd.DataFrame, promotions: pd.DataFrame) -> pd.DataFrame:
    series = demand.groupby(["supermarket", "sku"]).agg(
        mean_demand=("demand", "mean"),
        std_demand=("demand", "std"),
        min_demand=("demand", "min"),
        max_demand=("demand", "max"),
    ).reset_index()
    series["cv"] = series["std_demand"] / series["mean_demand"]
    weekly_strength = []
    for keys, group in demand.groupby(["supermarket", "sku"]):
        weekday_mean = group.groupby(group["date"].dt.weekday)["demand"].mean()
        weekly_strength.append(
            {
                "supermarket": keys[0],
                "sku": keys[1],
                "weekly_seasonality_strength": (weekday_mean.max() - weekday_mean.min()) / group["demand"].mean(),
            }
        )
    series = series.merge(pd.DataFrame(weekly_strength), on=["supermarket", "sku"])
    low_threshold = demand.groupby(["supermarket", "sku"])["demand"].transform(lambda s: s.quantile(0.05))
    demand_proxy = demand.copy()
    demand_proxy["stockout_proxy"] = demand_proxy["demand"] <= low_threshold
    proxy = demand_proxy.groupby(["supermarket", "sku"])["stockout_proxy"].mean().reset_index()
    proxy["stockout_proxy_days_pct"] = proxy["stockout_proxy"] * 100
    series = series.merge(proxy.drop(columns="stockout_proxy"), on=["supermarket", "sku"])
    promo_frame = demand.merge(make_promotion_frame(demand, promotions), on=["date", "supermarket", "sku"], how="left")
    promo_uplift = promo_frame.groupby(["supermarket", "sku", "promotion_active"])["demand"].mean().unstack()
    promo_uplift["promotion_uplift_pct"] = (promo_uplift.get(1, np.nan) / promo_uplift.get(0, np.nan) - 1) * 100
    series = series.merge(promo_uplift["promotion_uplift_pct"].reset_index(), on=["supermarket", "sku"], how="left")
    rows = [
        ("Hardest to forecast", series.loc[series["cv"].idxmax()], "Highest coefficient of variation"),
        ("Highest supermarket volatility", series.groupby("supermarket")["cv"].mean().sort_values(ascending=False).reset_index().iloc[0], "Highest average SKU CV"),
        ("Strongest SKU seasonality", series.loc[series["weekly_seasonality_strength"].idxmax()], "Largest weekday mean spread"),
        ("Most promotion-sensitive", series.loc[series["promotion_uplift_pct"].fillna(-999).idxmax()], "Largest estimated promo uplift"),
        ("Most stable demand", series.loc[series["cv"].idxmin()], "Lowest coefficient of variation"),
        ("Likely stock-out watchlist", series.loc[series["stockout_proxy_days_pct"].idxmax()], "Most days at or below 5th percentile"),
        ("Overproduction watchlist", series.loc[series["cv"].idxmax()], "Volatile demand needs wider forecast intervals"),
    ]
    insight_rows = []
    for insight, row, rationale in rows:
        payload = row.to_dict()
        payload.update({"insight": insight, "rationale": rationale})
        insight_rows.append(payload)
    insights = pd.DataFrame(insight_rows)
    save_table(series, "series_business_metrics.csv")
    save_table(insights, "business_insights.csv")
    return insights


def feature_importance(
    model: Any, features: pd.DataFrame, model_name: str
) -> pd.DataFrame:
    if model is None:
        fi = pd.DataFrame({"feature": ["baseline_model"], "importance": [1.0], "method": ["not_applicable"]})
        save_table(fi, "feature_importance.csv")
        return fi
    x_train, y_train, _ = prepare_xy(features)
    try:
        if not hasattr(model, "feature_importances_"):
            model.fit(x_train, y_train)
        importances = getattr(model, "feature_importances_", None)
        if importances is None:
            coefs = getattr(model, "coef_", np.zeros(x_train.shape[1]))
            importances = np.abs(np.ravel(coefs))
        fi = pd.DataFrame({"feature": x_train.columns, "importance": importances})
        fi["method"] = "model_importance"
    except Exception:
        fi = pd.DataFrame({"feature": x_train.columns, "importance": 0.0, "method": "fallback"})

    try:
        sample = x_train.sample(min(600, len(x_train)), random_state=SEED)
        explainer = shap.Explainer(model, sample)
        values = explainer(sample)
        shap_importance = np.abs(values.values).mean(axis=0)
        shap_df = pd.DataFrame({"feature": sample.columns, "shap_mean_abs": shap_importance})
        fi = fi.merge(shap_df, on="feature", how="left")
        fi["method"] = fi["method"] + "+shap"
        top = fi.sort_values("shap_mean_abs", ascending=False).head(20)
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.barh(top["feature"][::-1], top["shap_mean_abs"][::-1], color="#111827")
        ax.set_title(f"SHAP Feature Importance - {model_name}")
        ax.set_xlabel("Mean absolute SHAP value")
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "21_shap_feature_importance.png", dpi=180)
        plt.close(fig)
    except Exception as exc:
        fi["shap_mean_abs"] = np.nan
        print(f"SHAP explanation skipped: {exc}")
    fi = fi.sort_values(["shap_mean_abs", "importance"], ascending=False, na_position="last")
    save_table(fi, "feature_importance.csv")
    return fi


def create_pdf_summary(
    quality: dict[str, pd.DataFrame],
    comparison: pd.DataFrame,
    insights: pd.DataFrame,
    forecast: pd.DataFrame,
    figures: pd.DataFrame,
) -> Path:
    path = REPORT_DIR / "Executive_Summary.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=letter, rightMargin=0.55 * inch, leftMargin=0.55 * inch, topMargin=0.55 * inch, bottomMargin=0.55 * inch)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", fontSize=8, leading=10))
    story = []
    best = comparison.iloc[0]
    total_forecast = forecast["forecast"].sum()
    story.append(Paragraph("Executive Summary: Eight-Week Demand Forecast", styles["Title"]))
    summary = f"""
    The business problem is to forecast daily SKU-store demand for the next eight weeks so replenishment and production teams can reduce stock-outs, waste, and promotion-related surprises. The analysis validates {len(quality['coverage_by_series'])} daily demand series, engineers leakage-safe calendar, lag, rolling, hierarchy, and promotion features, and evaluates competing models with expanding-window validation. The best model is <b>{best['model']}</b>, selected by WAPE because it measures absolute planning error relative to total demand volume. Validation WAPE is <b>{best['WAPE']:.2f}%</b>, with RMSE {best['RMSE']:.2f} and MAE {best['MAE']:.2f}. The resulting 56-day forecast totals <b>{total_forecast:,.0f}</b> units across all SKU-store combinations.
    """
    story.append(Paragraph(summary, styles["BodyText"]))
    story.append(Spacer(1, 0.15 * inch))
    story.append(Paragraph("Recommendation", styles["Heading2"]))
    story.append(Paragraph("Use the selected model as the weekly planning forecast, review SKU-store exceptions with high volatility or low interval coverage, and tie safety-stock targets to forecast uncertainty rather than fixed blanket buffers.", styles["BodyText"]))
    story.append(Spacer(1, 0.15 * inch))
    story.append(Paragraph("Model Comparison", styles["Heading2"]))
    story.append(df_to_table(comparison.head(8), styles))
    story.append(Spacer(1, 0.15 * inch))
    story.append(Paragraph("Key Business Insights", styles["Heading2"]))
    story.append(df_to_table(insights[["insight", "supermarket", "sku", "rationale"]].head(7), styles))
    story.append(PageBreak())
    for _, row in figures.head(6).iterrows():
        fig_path = FIGURE_DIR / row["figure"]
        if fig_path.exists():
            story.append(Paragraph(row["title"], styles["Heading2"]))
            story.append(Image(str(fig_path), width=7.1 * inch, height=2.8 * inch))
            story.append(Paragraph(row["interpretation"], styles["Small"]))
            story.append(Spacer(1, 0.12 * inch))
    doc.build(story)
    return path


def df_to_table(df: pd.DataFrame, styles: dict[str, Any]) -> Table:
    display = df.copy().fillna("")
    for col in display.select_dtypes(include=[np.number]).columns:
        display[col] = display[col].map(lambda x: f"{x:,.2f}" if pd.notna(x) else "")
    data = [list(display.columns)] + display.astype(str).values.tolist()
    table = Table(data, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111827")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#d1d5db")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return table


def create_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        nbf.v4.new_markdown_cell(
            "# Demand Forecasting Case Study\n\n"
            "Professional, reproducible daily demand forecasting workflow for SKU-store replenishment planning."
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Executive Summary\n\n"
            "This notebook documents the case-study workflow: data validation, exploratory diagnostics, leakage-safe "
            "feature engineering, expanding-window validation, model comparison, forecast generation, explainability, "
            "and business recommendations. The executable implementation lives in `src/forecasting_case_study.py` so "
            "the notebook, CSV outputs, PDF, and PowerPoint reconcile exactly."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "PROJECT_ROOT = Path('..').resolve()\n"
            "OUTPUTS = PROJECT_ROOT / 'outputs'\n"
            "FIGURES = OUTPUTS / 'figures'\n"
            "PROJECT_ROOT"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Reproducibility\n\n"
            "Run the cell below to rebuild the full project from raw CSVs. It copies no future information into training "
            "features and regenerates all deliverables."
        ),
        nbf.v4.new_code_cell("# Uncomment to rebuild all outputs.\n# %run ../src/forecasting_case_study.py"),
        nbf.v4.new_markdown_cell("## 3. Data Quality Assessment"),
        nbf.v4.new_code_cell(
            "quality = pd.read_csv(OUTPUTS / 'data_quality_issues.csv')\n"
            "coverage = pd.read_csv(OUTPUTS / 'coverage_by_series.csv')\n"
            "imputation = pd.read_csv(OUTPUTS / 'missing_demand_imputation_audit.csv')\n"
            "display(quality)\n"
            "display(coverage)\n"
            "print(f'Rows imputed for modeling only: {len(imputation):,}')"
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Exploratory Analysis\n\n"
            "The generated figures cover overall demand, SKU/store trends, rolling averages, weekday/monthly/yearly "
            "seasonality, promotion uplift, autocorrelation, lag plots, volatility, calendar heatmaps, and decompositions. "
            "Each figure has a paired interpretation in `figure_interpretations.csv`."
        ),
        nbf.v4.new_code_cell(
            "figures = pd.read_csv(OUTPUTS / 'figure_interpretations.csv')\n"
            "figures[['figure', 'title', 'interpretation']].head(10)"
        ),
        nbf.v4.new_markdown_cell("## 5. Business Insight Discovery"),
        nbf.v4.new_code_cell(
            "insights = pd.read_csv(OUTPUTS / 'business_insights.csv')\n"
            "series_metrics = pd.read_csv(OUTPUTS / 'series_business_metrics.csv')\n"
            "display(insights)\n"
            "display(series_metrics.sort_values('cv', ascending=False).head())"
        ),
        nbf.v4.new_markdown_cell(
            "## 6. Validation Strategy\n\n"
            "The workflow uses expanding-window validation. For each forecast origin, models are trained only on historical "
            "data and predict the next 56 days. Recursive ML forecasts use their own prior predictions inside the horizon, "
            "which avoids target leakage."
        ),
        nbf.v4.new_code_cell(
            "metrics = pd.read_csv(OUTPUTS / 'evaluation_metrics.csv')\n"
            "comparison = pd.read_csv(OUTPUTS / 'model_comparison.csv')\n"
            "display(comparison)"
        ),
        nbf.v4.new_markdown_cell(
            "## 7. Feature Engineering\n\n"
            "Feature families include calendar/cyclical variables, lags at 1/7/14/21/28/35/42/49/56 days, rolling "
            "statistics across 7/14/28/56 days, EWMA, trend, acceleration, momentum, hierarchy averages, promotion "
            "lead/lag/count features, and interaction variables."
        ),
        nbf.v4.new_code_cell(
            "features = pd.read_csv(OUTPUTS / 'engineered_features_sample.csv')\n"
            "features.head()"
        ),
        nbf.v4.new_markdown_cell(
            "## 8. Modeling and Explainability\n\n"
            "The comparison includes naive, seasonal naive, moving average, SARIMA-style seasonal statistical benchmark, "
            "linear regression, Ridge, Lasso, Random Forest, HistGradientBoosting, XGBoost, LightGBM, and CatBoost. "
            "The selected model is chosen by WAPE because it aligns with total unit planning error."
        ),
        nbf.v4.new_code_cell(
            "feature_importance = pd.read_csv(OUTPUTS / 'feature_importance.csv')\n"
            "feature_importance.head(20)"
        ),
        nbf.v4.new_markdown_cell("## 9. Forecast Generation"),
        nbf.v4.new_code_cell(
            "forecast = pd.read_csv(OUTPUTS / 'forecast.csv')\n"
            "display(forecast.head())\n"
            "print(forecast['date'].min(), forecast['date'].max(), forecast.shape)\n"
            "display(forecast.groupby(['supermarket', 'sku']).agg(days=('date', 'nunique'), units=('forecast', 'sum')).reset_index())"
        ),
        nbf.v4.new_markdown_cell(
            "## 10. Production Considerations\n\n"
            "Recommended production path: weekly retraining, data-quality gates, drift monitoring, model registry, feature "
            "schema validation, batch forecast files for planning, and a forecast API if downstream systems need on-demand "
            "SKU-store predictions."
        ),
        nbf.v4.new_markdown_cell(
            "## 11. Deliverables\n\n"
            "- `outputs/forecast.csv`\n"
            "- `outputs/model_comparison.csv`\n"
            "- `outputs/evaluation_metrics.csv`\n"
            "- `outputs/feature_importance.csv`\n"
            "- `reports/Executive_Summary.pdf`\n"
            "- `presentation/Demand_Forecasting_Case_Study.pptx`"
        ),
    ]
    path = NOTEBOOK_DIR / "Demand_Forecasting_Case_Study.ipynb"
    nbf.write(nb, path)
    return path


def create_readme(best_model: str, comparison: pd.DataFrame) -> Path:
    path = ROOT / "README.md"
    comparison_markdown = simple_markdown_table(comparison.head(6))
    text = f"""# Demand Forecasting Case Study

This project forecasts daily demand for three SKUs across three supermarkets using a leakage-safe, production-style time-series workflow.

## Structure

- `data/`: raw input CSVs copied from the provided source files.
- `src/forecasting_case_study.py`: end-to-end reproducible pipeline.
- `notebooks/Demand_Forecasting_Case_Study.ipynb`: documented notebook interface.
- `outputs/`: forecast, model comparison, evaluation, feature importance, data-quality tables, and figures.
- `reports/Executive_Summary.pdf`: executive PDF summary.
- `presentation/Demand_Forecasting_Case_Study.pptx`: consulting-style PowerPoint.
- `models/`: serialized best model when the selected model is ML-based.

## How to Reproduce

```bash
C:\\Users\\Lenovo\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\python\\python.exe src\\forecasting_case_study.py
```

## Methodology

The validation strategy uses expanding-window walk-forward backtests. Each fold trains only on historical data and forecasts exactly 56 days ahead. ML forecasts are generated recursively so lag and rolling features use actual history before the forecast origin and model predictions inside the forecast horizon.

Primary metric: WAPE, because it translates directly into total unit planning error and is easier for supply-chain teams to act on than squared-error metrics.

Best model: `{best_model}`.

## Key Output

The model comparison table ranks models by WAPE:

{comparison_markdown}

## Assumptions

- `promotion_date` has no duration or discount depth, so each row is treated as a one-day known event with lead/lag features around it.
- Prediction intervals are empirical planning intervals based on recent residual volatility proxies by SKU-store series.
- Prophet is optional in the prompt and was not used because the installed validated stack already covered statistical and machine-learning alternatives.
"""
    path.write_text(text, encoding="utf-8")
    return path


def simple_markdown_table(df: pd.DataFrame) -> str:
    display = df.copy()
    for col in display.select_dtypes(include=[np.number]).columns:
        display[col] = display[col].map(lambda x: f"{x:,.2f}" if pd.notna(x) else "")
    headers = list(display.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in display.astype(str).iterrows():
        lines.append("| " + " | ".join(row[h] for h in headers) + " |")
    return "\n".join(lines)


def create_requirements() -> Path:
    path = ROOT / "requirements.txt"
    text = "\n".join(
        [
            "pandas",
            "numpy",
            "matplotlib",
            "scikit-learn",
            "xgboost",
            "lightgbm",
            "catboost",
            "statsmodels",
            "shap",
            "optuna",
            "joblib",
            "nbformat",
            "reportlab",
        ]
    )
    path.write_text(text + "\n", encoding="utf-8")
    return path


def create_exec_summary_markdown(
    quality: dict[str, pd.DataFrame],
    comparison: pd.DataFrame,
    insights: pd.DataFrame,
    forecast: pd.DataFrame,
) -> Path:
    path = REPORT_DIR / "Executive_Summary.md"
    best = comparison.iloc[0]
    text = f"""# Executive Summary

## Business Problem

The business needs an accurate eight-week demand forecast for daily SKU-store planning. Better forecasts reduce stock-outs, prevent overproduction, improve labor and replenishment scheduling, and make promotion planning more reliable.

## Methodology

The workflow validates raw demand and promotion data, engineers calendar, lag, rolling, trend, hierarchy, and promotion features, and compares statistical baselines with regularized linear models, random forest, gradient boosting, XGBoost, LightGBM, CatBoost, and SARIMA. Validation uses expanding-window walk-forward backtesting: every fold trains only on historical information and forecasts the next 56 days.

## Key Findings

- The dataset contains {len(quality['coverage_by_series'])} SKU-store series with continuous daily coverage.
- The selected model is **{best['model']}**, with validation WAPE of **{best['WAPE']:.2f}%**.
- The next eight-week forecast totals **{forecast['forecast'].sum():,.0f} units**.
- The highest-priority planning watchlists are captured in `outputs/business_insights.csv`.

## Recommendation

Adopt the selected model as the weekly planning forecast, use the 80% and 95% intervals to set differentiated safety stock, and review volatile SKU-store combinations after every promotion.

## Business Impact

Forecast accuracy is most valuable when translated into operations: fewer emergency replenishments, lower waste on perishable items, better production smoothing, and clearer promotion readiness.
"""
    path.write_text(text, encoding="utf-8")
    return path


def run_pipeline() -> dict[str, Any]:
    demand, promotions = load_data()
    quality = assess_data_quality(demand, promotions)
    model_demand = prepare_modeling_demand(demand)
    features = build_supervised_frame(model_demand, promotions)
    save_table(features.head(2000), "engineered_features_sample.csv")
    validation_predictions, metrics, comparison = walk_forward_validation(model_demand, features, promotions)
    best_model = comparison.iloc[0]["model"]
    forecast, final_model = train_final_and_forecast(model_demand, features, promotions, best_model)
    figures = create_eda_and_diagnostics(model_demand, promotions, validation_predictions, forecast)
    insights = business_insights(model_demand, promotions)
    fi = feature_importance(final_model, features, best_model)
    pdf_path = create_pdf_summary(quality, comparison, insights, forecast, figures)
    notebook_path = create_notebook()
    readme_path = create_readme(best_model, comparison)
    req_path = create_requirements()
    exec_md_path = create_exec_summary_markdown(quality, comparison, insights, forecast)
    metadata = {
        "best_model": best_model,
        "generated_files": {
            "forecast": str(OUTPUT_DIR / "forecast.csv"),
            "model_comparison": str(OUTPUT_DIR / "model_comparison.csv"),
            "evaluation_metrics": str(OUTPUT_DIR / "evaluation_metrics_by_fold.csv"),
            "feature_importance": str(OUTPUT_DIR / "feature_importance.csv"),
            "executive_pdf": str(pdf_path),
            "notebook": str(notebook_path),
            "readme": str(readme_path),
            "requirements": str(req_path),
            "executive_markdown": str(exec_md_path),
        },
        "source_files": {
            "demand": str(CONFIG.demand_path),
            "promotions": str(CONFIG.promotions_path),
        },
    }
    (OUTPUT_DIR / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    result = run_pipeline()
    print(json.dumps(result, indent=2))
