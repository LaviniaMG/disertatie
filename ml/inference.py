"""
[WORKTREE-CHECK-v3] Batch recursive inference — generates forecast for all series simultaneously.

Key design: instead of predicting one series at a time (O(N_series × N_periods) separate
model calls), this builds the full feature matrix for all series at each period and does
a single model.predict(X_all_series) call per period. This is typically 100-500× faster
than the per-series loop approach for large portfolios.
"""
import numpy as np
import pandas as pd
print("[INFERENCE-LOAD] inference.py din WORKTREE v3 — fara ytd fix, fara seasonality")
from typing import Callable

from ml.feature_engineering import SERIES_KEYS


def build_forecast_periods(start_fy: int, start_pid: int, n_months: int) -> list[tuple[int, int]]:
    """Generate sequential (fiscal_year, period_id) tuples for n_months."""
    periods: list[tuple[int, int]] = []
    fy, pid = int(start_fy), int(start_pid)
    for _ in range(n_months):
        periods.append((fy, pid))
        pid += 1
        if pid > 12:
            pid = 1
            fy += 1
    return periods


def copy_from_baseline(
    baseline_df: pd.DataFrame,
    forecast_periods: list[tuple[int, int]],
    fallback_seasonal: bool = True,
) -> pd.DataFrame:
    """
    Extract rows from baseline_df matching forecast_periods.
    When a period is not present in baseline and fallback_seasonal=True,
    uses the seasonal average from baseline (same period_id, different fiscal_year).
    """
    if baseline_df is None or baseline_df.empty or not forecast_periods:
        return pd.DataFrame()

    period_df = pd.DataFrame(forecast_periods, columns=["fiscal_year", "period_id"])
    matched = baseline_df.merge(period_df, on=["fiscal_year", "period_id"], how="inner")
    if not matched.empty:
        return matched.copy().reset_index(drop=True)

    if not fallback_seasonal:
        return pd.DataFrame()

    group_cols = [c for c in SERIES_KEYS + ["statement_type", "period_id"]
                  if c in baseline_df.columns]
    amount_cols = [c for c in ["mtd_rpt_amount", "ytd_rpt_amount"]
                   if c in baseline_df.columns]
    if not amount_cols:
        return pd.DataFrame()

    seasonal = (
        baseline_df.groupby(group_cols, dropna=False)[amount_cols]
        .mean().reset_index()
    )
    rows = []
    for fy, pid in forecast_periods:
        chunk = seasonal[seasonal["period_id"] == pid].copy()
        if chunk.empty:
            continue
        chunk["fiscal_year"] = fy
        rows.append(chunk)

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True, sort=False)


def _ensure_target_amount(df: pd.DataFrame) -> pd.DataFrame:
    if "target_amount" in df.columns:
        return df
    df = df.copy()
    if "statement_type" in df.columns and "ytd_rpt_amount" in df.columns and "mtd_rpt_amount" in df.columns:
        is_bs = df["statement_type"].str.upper() == "BS"
        df["target_amount"] = np.where(is_bs, df["ytd_rpt_amount"], df["mtd_rpt_amount"])
    elif "mtd_rpt_amount" in df.columns:
        df["target_amount"] = df["mtd_rpt_amount"]
    else:
        df["target_amount"] = np.nan
    return df


def _build_feature_matrix(working: pd.DataFrame, fy: int, pid: int) -> pd.DataFrame:
    """
    Vectorised feature computation for all series in `working`, for forecast period (fy, pid).

    Approach: add a reverse-rank column (_rrank=0 → most recent observation) and use
    grouped filter + merge operations instead of per-series Python loops.
    Returns one row per unique series with all training features.
    """
    sk = [c for c in SERIES_KEYS if c in working.columns]
    has_stmt = "statement_type" in working.columns
    sk_full = sk + (["statement_type"] if has_stmt else [])

    if "fiscal_year" in working.columns and "period_id" in working.columns:
        _before = (
            (working["fiscal_year"] < fy)
            | ((working["fiscal_year"] == fy) & (working["period_id"] < pid))
        )
        working = working[_before]

    sort_cols = sk_full + ["fiscal_year", "period_id"]
    hist = working.sort_values(sort_cols).reset_index(drop=True)

    hist["_rrank"] = hist.groupby(sk_full, dropna=False).cumcount(ascending=False)

    feat = hist[hist["_rrank"] == 0][sk_full].copy().reset_index(drop=True)

    for lag_k, rrank in [(1, 0), (2, 1), (3, 2), (6, 5), (12, 11)]:
        sub = (
            hist[hist["_rrank"] == rrank][sk_full + ["target_amount"]]
            .rename(columns={"target_amount": f"lag_{lag_k}"})
        )
        feat = feat.merge(sub, on=sk_full, how="left")

    for n in [3, 6]:
        tail_n = hist[hist["_rrank"] < n]
        rm = (
            tail_n.groupby(sk_full, dropna=False)["target_amount"]
            .mean().reset_index(name=f"rolling_mean_{n}")
        )
        rs = (
            tail_n.groupby(sk_full, dropna=False)["target_amount"]
            .std().reset_index(name=f"rolling_std_{n}")
        )
        feat = feat.merge(rm, on=sk_full, how="left")
        feat = feat.merge(rs, on=sk_full, how="left")

    cnt = hist.groupby(sk_full, dropna=False).size().reset_index(name="history_count")
    feat = feat.merge(cnt, on=sk_full, how="left")

    if "rolling_mean_3" in feat.columns:
        feat["ytd_previous"] = feat["rolling_mean_3"].fillna(0) * (pid - 1)
    else:
        feat["ytd_previous"] = 0.0

    if "mtd_lcl_amount" in hist.columns:
        ccy = hist[hist["_rrank"] == 0][sk_full + ["mtd_rpt_amount", "mtd_lcl_amount"]].copy()
        rpt = ccy["mtd_rpt_amount"].fillna(0)
        lcl = ccy["mtd_lcl_amount"].fillna(0)
        ccy["currency_effect_abs"] = rpt - lcl
        ccy["currency_effect_pct"] = np.where(lcl != 0, ccy["currency_effect_abs"] / lcl.abs(), np.nan)
        feat = feat.merge(ccy[sk_full + ["currency_effect_abs", "currency_effect_pct"]], on=sk_full, how="left")
    else:
        feat["currency_effect_abs"] = np.nan
        feat["currency_effect_pct"] = np.nan

    quarter = ((pid - 1) // 3) + 1
    feat["fiscal_year"]    = fy
    feat["period_id"]      = pid
    feat["month_number"]   = pid
    feat["year_number"]    = fy
    feat["quarter"]        = quarter
    feat["is_quarter_end"] = int(pid in (3, 6, 9, 12))
    feat["is_year_end"]    = int(pid == 12)

    if "statement_type" in feat.columns:
        st_upper = feat["statement_type"].str.upper()
        feat["is_pl"] = (st_upper == "PL").astype(int)
        feat["is_bs"] = (st_upper == "BS").astype(int)
    else:
        feat["is_pl"] = 1
        feat["is_bs"] = 0

    feat["run_rate_recent"] = feat.get("rolling_mean_3", pd.Series(np.nan, index=feat.index))

    if "lag_2" in feat.columns:
        valid = feat["lag_1"].notna() & feat["lag_2"].notna() & (feat["lag_2"] != 0)
        feat["mom_change"] = np.where(
            valid, (feat["lag_1"] - feat["lag_2"]) / feat["lag_2"].abs(), np.nan
        )
    else:
        feat["mom_change"] = np.nan

    if "lag_12" in feat.columns:
        valid12 = feat["lag_1"].notna() & feat["lag_12"].notna()
        feat["actual_vs_previous_year_abs"] = np.where(valid12, feat["lag_1"] - feat["lag_12"], np.nan)
        feat["actual_vs_previous_year_pct"] = np.where(
            valid12 & (feat["lag_12"] != 0),
            feat["actual_vs_previous_year_abs"] / feat["lag_12"].abs(), np.nan
        )
    else:
        feat["actual_vs_previous_year_abs"] = np.nan
        feat["actual_vs_previous_year_pct"] = np.nan

    hc = feat["history_count"].fillna(0)
    feat["has_quarter_history"]   = (hc >= 3).astype(int)
    feat["has_half_year_history"] = (hc >= 6).astype(int)
    feat["has_full_year_history"] = (hc >= 12).astype(int)

    if "rolling_std_6" in feat.columns and "rolling_mean_6" in feat.columns:
        rm6 = feat["rolling_mean_6"].abs()
        feat["volatility_ratio"] = np.where(
            rm6 > 0, feat["rolling_std_6"].fillna(0) / rm6, np.nan
        )
    else:
        feat["volatility_ratio"] = np.nan

    return feat.reset_index(drop=True)


def _compute_yoy_bounds(
    history_df: pd.DataFrame,
    sk_full: list[str],
    default_lo: float = 0.85,
    default_hi: float = 1.15,
    floor_lo: float = 0.50,
    ceil_hi: float = 2.00,
    min_obs: int = 3,
) -> pd.DataFrame:
    """
    Per-series year-over-year stability bounds, derived from each series' own
    historical YoY volatility (data-driven — no global fixed cap).

    For each series we compute the historical ratios value[t] / value[t-12]
    (same-month, one year earlier). The 10th/90th percentile of those ratios
    becomes the series' allowed YoY band. Series with too few YoY observations
    fall back to a conservative default band; all bounds are clamped to
    [floor_lo, 1.0] × [1.0, ceil_hi] so a single historical outlier can't open
    the band absurdly wide.

    Returns DataFrame: sk_full + ['_yoy_lo', '_yoy_hi'].
    """
    if history_df.empty or "target_amount" not in history_df.columns:
        return pd.DataFrame(columns=sk_full + ["_yoy_lo", "_yoy_hi"])

    h = history_df.sort_values(sk_full + ["fiscal_year", "period_id"]).copy()
    h["_lag12"] = h.groupby(sk_full, dropna=False)["target_amount"].shift(12)
    m = (h["_lag12"].abs() > 1e-3) & h["target_amount"].notna()
    h = h[m].copy()
    h["_ratio"] = h["target_amount"] / h["_lag12"]
    h = h[h["_ratio"] > 0]
    if h.empty:
        return pd.DataFrame(columns=sk_full + ["_yoy_lo", "_yoy_hi"])

    g = h.groupby(sk_full, dropna=False)["_ratio"]
    bounds = g.agg(
        _yoy_lo=lambda s: s.quantile(0.10),
        _yoy_hi=lambda s: s.quantile(0.90),
        _n="count",
    ).reset_index()

    _few = bounds["_n"] < min_obs
    bounds.loc[_few, "_yoy_lo"] = default_lo
    bounds.loc[_few, "_yoy_hi"] = default_hi

    bounds["_yoy_lo"] = bounds["_yoy_lo"].clip(floor_lo, 1.0)
    bounds["_yoy_hi"] = bounds["_yoy_hi"].clip(1.0, ceil_hi)
    return bounds[sk_full + ["_yoy_lo", "_yoy_hi"]]


def recursive_predict(
    model,
    training_columns: list[str],
    history_df: pd.DataFrame,
    forecast_periods: list[tuple[int, int]],
    include_prev_rf: bool = False,
    history_window_months: int = 18,
    progress_callback: Callable | None = None,
) -> pd.DataFrame:
    """
    Batch recursive forecast for all series in history_df simultaneously.

    Algorithm (one iteration per forecast period):
      1. Compute feature matrix for ALL series at once via vectorised groupby ops.
      2. Call model.predict(X) once — single sklearn call for all N series.
      3. Append predictions to working history for the next period's feature computation.
      4. Trim working history to history_window_months to keep memory bounded.

    Returns DataFrame: SERIES_KEYS + [fiscal_year, period_id, statement_type,
                                       mtd_rpt_amount, ytd_rpt_amount]
    """
    if history_df is None or history_df.empty or not forecast_periods or model is None:
        return pd.DataFrame()

    sk = [c for c in SERIES_KEYS if c in history_df.columns]
    has_stmt = "statement_type" in history_df.columns
    sk_full = sk + (["statement_type"] if has_stmt else [])
    working = _ensure_target_amount(history_df.copy())

    for col in sk:
        working[col] = pd.to_numeric(working[col], errors="coerce").astype("float64")

    if forecast_periods and "fiscal_year" in working.columns and "period_id" in working.columns:
        _fy0, _pid0 = forecast_periods[0]
        _before_start = (
            (working["fiscal_year"] < _fy0)
            | ((working["fiscal_year"] == _fy0) & (working["period_id"] < _pid0))
        )
        working = working[_before_start].copy()

    _yoy_bounds = _compute_yoy_bounds(working, sk)

    sort_cols = sk_full + ["fiscal_year", "period_id"]
    working = (
        working.sort_values(sort_cols)
               .drop_duplicates(subset=sk_full + ["fiscal_year", "period_id"], keep="last")
               .groupby(sk_full, dropna=False)
               .tail(history_window_months)
               .reset_index(drop=True)
    )

    all_pred_rows: list[pd.DataFrame] = []

    for fy, pid in forecast_periods:
        feat = _build_feature_matrix(working, fy, pid)
        if feat.empty:
            continue

        X = pd.DataFrame(index=feat.index)
        for col in training_columns:
            X[col] = feat[col].fillna(0) if col in feat.columns else 0.0
        X = X[training_columns].fillna(0)

        if hasattr(model, "n_features_in_") and X.shape[1] != model.n_features_in_:
            n_exp = model.n_features_in_
            if X.shape[1] > n_exp:
                X = X.iloc[:, :n_exp]
            else:
                for _i in range(n_exp - X.shape[1]):
                    X[f"_pad_{_i}"] = 0.0

        try:
            preds = model.predict(X.values)
        except Exception:
            preds = np.zeros(len(X))

        if "run_rate_recent" in feat.columns:
            rr = feat["run_rate_recent"].fillna(0).values.astype(float)
            pos_rr = rr > 1e-3
            neg_rr = rr < -1e-3
            preds = np.where(pos_rr, np.clip(preds, rr * 0.5, rr * 1.5), preds)
            preds = np.where(neg_rr, np.clip(preds, rr * 1.5, rr * 0.5), preds)

        # anchored. Per series & per period — no scenario/year hardcoding.
        if "lag_12" in feat.columns:
            l12 = feat["lag_12"].fillna(0).values.astype(float)
            if not _yoy_bounds.empty:
                _fb = feat.merge(_yoy_bounds, on=sk, how="left")
                lo_b = _fb["_yoy_lo"].fillna(0.85).values.astype(float)
                hi_b = _fb["_yoy_hi"].fillna(1.15).values.astype(float)
            else:
                lo_b = np.full(len(l12), 0.85)
                hi_b = np.full(len(l12), 1.15)
            pos12 = l12 > 1e-3
            neg12 = l12 < -1e-3
            preds = np.where(pos12, np.clip(preds, l12 * lo_b, l12 * hi_b), preds)
            preds = np.where(neg12, np.clip(preds, l12 * hi_b, l12 * lo_b), preds)

        out = feat[sk + (["statement_type"] if "statement_type" in feat.columns else [])].copy()
        out["fiscal_year"]    = fy
        out["period_id"]      = pid
        out["mtd_rpt_amount"] = preds
        out["ytd_rpt_amount"] = np.nan
        all_pred_rows.append(out)

        append_rows = out.copy()
        append_rows["target_amount"] = preds
        working = pd.concat([working, append_rows], ignore_index=True, sort=False)
        working = (
            working.sort_values(sort_cols)
                   .groupby(sk, dropna=False)
                   .tail(history_window_months)
                   .reset_index(drop=True)
        )

    if not all_pred_rows:
        return pd.DataFrame()

    return pd.concat(all_pred_rows, ignore_index=True, sort=False)
