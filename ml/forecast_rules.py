"""
Forecast post-processing rules — applied AFTER raw ML inference.

Each function is pure: takes a predictions DataFrame and returns a transformed one,
without DB I/O or side effects.

Distinct from ml/business_rules.py (which contains plausibility flags for outputs).

Expected input schema for predictions_df:
  series keys: entity_id, coverage_id, department_id, segment_id, account_id
  time:        fiscal_year, period_id
  amounts:     mtd_rpt_amount, ytd_rpt_amount (predicted)
               mtd_lcl_amount, mtd_ccy_amount, ytd_lcl_amount, ytd_ccy_amount (optional)
  metadata:    statement_type (PL | BS)

All amount columns are float; NaN is allowed and is treated as "unknown".
"""
import numpy as np
import pandas as pd

SERIES_KEYS = ["entity_id", "coverage_id", "department_id", "segment_id", "account_id"]

_SEASON_IDX_CACHE: dict = {}
_ZERO_PROFILE_CACHE: dict = {}


def clear_run_caches() -> None:
    """Clear per-run caches. Call once at the start of each forecast run."""
    _SEASON_IDX_CACHE.clear()
    _ZERO_PROFILE_CACHE.clear()


def _coerce_series_keys(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize SERIES_KEYS to float64 so merges never fail on type mismatch.
    Fast path: if all SERIES_KEYS are already float64, skip copy+coercion.
    """
    needs_coerce = any(
        col in df.columns and df[col].dtype != np.float64
        for col in SERIES_KEYS
    )
    if not needs_coerce:
        return df
    df = df.copy()
    for col in SERIES_KEYS:
        if col in df.columns and df[col].dtype != np.float64:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df



def apply_bs_carry_forward(
    predictions_df: pd.DataFrame,
    history_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Synchronize BS mtd_rpt_amount with ytd_rpt_amount.

    Data convention (matches ACT/BDG in this DB): for BS rows, both MTD and YTD
    store the snapshot balance for that period — not a period-over-period change.
    So MTD = YTD must hold. _build_bs_no_ml_rows already sets them equal, but
    other post-processing steps (BDG anchor, smoothing, etc.) may write to MTD
    only; this step re-syncs them.

    Non-BS rows pass through unchanged.
    """
    if predictions_df.empty:
        return predictions_df
    df = _coerce_series_keys(predictions_df)
    bs_mask = df["statement_type"].astype(str).str.upper() == "BS"
    if not bs_mask.any():
        return df
    df = df.copy()
    df.loc[bs_mask, "ytd_rpt_amount"] = df.loc[bs_mask, "ytd_rpt_amount"].fillna(
        df.loc[bs_mask, "mtd_rpt_amount"]
    )
    df.loc[bs_mask, "mtd_rpt_amount"] = df.loc[bs_mask, "ytd_rpt_amount"]
    return df



def apply_capex_zero_inflated(
    predictions_df: pd.DataFrame,
    history_df: pd.DataFrame,
    capex_account_ids: list[int] | None = None,
    zero_threshold: float = 0.80,
) -> pd.DataFrame:
    """
    For CAPEX-like series (zero-inflated behavior): if a given (series, month-of-year)
    has been zero in >= zero_threshold of historical observations, force the prediction
    to 0 for that month-of-year in forecast periods.

    Zero-profile is cached by id(history_df) to avoid recomputing on repeated calls.
    """
    if predictions_df.empty or history_df.empty:
        return predictions_df

    df = _coerce_series_keys(predictions_df)

    hist_id = id(history_df)
    if capex_account_ids is None:
        if hist_id not in _ZERO_PROFILE_CACHE:
            hist = _coerce_series_keys(history_df)
            hist["_is_zero"] = (hist["mtd_rpt_amount"].fillna(0).abs() < 0.01).astype(int)

            per_series = (
                hist.groupby(SERIES_KEYS, dropna=False)["_is_zero"]
                    .mean()
                    .reset_index(name="_zero_ratio")
            )
            zi_keys = per_series[per_series["_zero_ratio"] > 0.50][SERIES_KEYS]

            if zi_keys.empty:
                _ZERO_PROFILE_CACHE[hist_id] = pd.DataFrame()
            else:
                hist_zi = hist.merge(zi_keys, on=SERIES_KEYS, how="inner")
                zero_profile = (
                    hist_zi.groupby(SERIES_KEYS + ["period_id"], dropna=False)["_is_zero"]
                           .mean()
                           .reset_index(name="zero_fraction")
                )
                _ZERO_PROFILE_CACHE[hist_id] = zero_profile

        zero_profile = _ZERO_PROFILE_CACHE[hist_id]
    else:
        hist = _coerce_series_keys(history_df)
        hist = hist[hist["account_id"].isin(capex_account_ids)]
        if hist.empty:
            return df
        hist["_is_zero"] = (hist["mtd_rpt_amount"].fillna(0).abs() < 0.01).astype(int)
        zero_profile = (
            hist.groupby(SERIES_KEYS + ["period_id"], dropna=False)["_is_zero"]
                .mean()
                .reset_index(name="zero_fraction")
        )

    if zero_profile.empty:
        return df

    zero_months = zero_profile[zero_profile["zero_fraction"] >= zero_threshold]
    if zero_months.empty:
        return df

    mark = df.merge(
        zero_months[SERIES_KEYS + ["period_id"]],
        on=SERIES_KEYS + ["period_id"], how="left", indicator=True,
    )
    is_zero_month = (mark["_merge"] == "both").values

    df = df.copy()
    df.loc[is_zero_month, "mtd_rpt_amount"] = 0.0
    pl_mask = df["statement_type"].str.upper() == "PL"
    df.loc[pl_mask & is_zero_month, "ytd_rpt_amount"] = np.nan
    return df



def _compute_seasonal_index(
    history_df: pd.DataFrame,
    statement_types: tuple[str, ...],
    min_history_months: int,
) -> pd.DataFrame | None:
    """
    Compute per-(series, period_id) seasonal index from ACT history.
    Result is cached by (id(history_df), statement_types, min_history_months)
    so repeated calls within the same forecast run are free.
    """
    cache_key = (id(history_df), statement_types, min_history_months)
    if cache_key in _SEASON_IDX_CACHE:
        return _SEASON_IDX_CACHE[cache_key]

    types_upper = tuple(s.upper() for s in statement_types)
    hist = _coerce_series_keys(
        history_df[history_df["statement_type"].str.upper().isin(types_upper)]
    )
    if hist.empty:
        _SEASON_IDX_CACHE[cache_key] = None
        return None

    series_lengths = hist.groupby(SERIES_KEYS, dropna=False).size().reset_index(name="_cnt")
    long_keys = series_lengths[series_lengths["_cnt"] >= min_history_months][SERIES_KEYS]
    if long_keys.empty:
        _SEASON_IDX_CACHE[cache_key] = None
        return None

    hist_long = hist.merge(long_keys, on=SERIES_KEYS, how="inner")
    seasonal = (
        hist_long.groupby(SERIES_KEYS + ["period_id"], dropna=False)["mtd_rpt_amount"]
                 .mean().reset_index(name="month_mean")
    )
    yearly = (
        hist_long.groupby(SERIES_KEYS, dropna=False)["mtd_rpt_amount"]
                 .mean().reset_index(name="year_mean")
    )
    seasonal = seasonal.merge(yearly, on=SERIES_KEYS, how="left")
    seasonal["seasonal_index"] = np.where(
        seasonal["year_mean"].abs() > 1e-6,
        seasonal["month_mean"] / seasonal["year_mean"],
        1.0,
    )
    result = (
        seasonal[SERIES_KEYS + ["period_id", "seasonal_index"]]
        .drop_duplicates(subset=SERIES_KEYS + ["period_id"], keep="first")
        .reset_index(drop=True)
    )
    _SEASON_IDX_CACHE[cache_key] = result
    return result


def _compute_baseline_index(
    baseline_df: pd.DataFrame,
    statement_types: tuple[str, ...],
) -> pd.DataFrame | None:
    """Compute per-(series, period_id) seasonal index from baseline RF scenario."""
    types_upper = tuple(s.upper() for s in statement_types)
    base = _coerce_series_keys(
        baseline_df[baseline_df["statement_type"].str.upper().isin(types_upper)]
    )
    if base.empty:
        return None

    yearly = (
        base.groupby(SERIES_KEYS, dropna=False)["mtd_rpt_amount"]
            .mean().reset_index(name="year_mean")
    )
    base_idx = base[SERIES_KEYS + ["period_id", "mtd_rpt_amount"]].copy()
    base_idx = base_idx.merge(yearly, on=SERIES_KEYS, how="left")
    base_idx["seasonal_index"] = np.where(
        base_idx["year_mean"].abs() > 1e-6,
        base_idx["mtd_rpt_amount"] / base_idx["year_mean"],
        1.0,
    )
    return (
        base_idx[SERIES_KEYS + ["period_id", "seasonal_index"]]
        .drop_duplicates(subset=SERIES_KEYS + ["period_id"], keep="first")
        .reset_index(drop=True)
    )


def apply_seasonality_overlay(
    predictions_df: pd.DataFrame,
    history_df: pd.DataFrame,
    baseline_df: pd.DataFrame | None = None,
    baseline_weight: float = 0.0,
    statement_types: tuple[str, ...] = ("PL",),
    min_history_months: int = 12,
) -> pd.DataFrame:
    """
    Redistribute predicted yearly totals across months using a seasonal index.

    The seasonal index is computed from ACT history. When a baseline RF scenario
    is provided with baseline_weight > 0, the index is a weighted average:
        final_index = ACT_index × (1 - baseline_weight) + baseline_index × baseline_weight

    This consolidates two previously separate operations (seasonality + blend)
    into a single coherent step that controls both the monthly mix and the
    anchoring to a previous forecast.

    Preserves the annual total predicted by the model; only changes the monthly mix.
    Only applies to PL series with >= min_history_months of ACT data.
    """
    if predictions_df.empty or history_df.empty:
        return predictions_df

    df = _coerce_series_keys(predictions_df)
    types_upper = tuple(s.upper() for s in statement_types)

    act_idx = _compute_seasonal_index(history_df, statement_types, min_history_months)
    if act_idx is None:
        return df

    baseline_weight = max(0.0, min(1.0, float(baseline_weight or 0)))
    base_idx = None
    if baseline_df is not None and not baseline_df.empty and baseline_weight > 0:
        base_idx = _compute_baseline_index(baseline_df, statement_types)

    if base_idx is not None:
        merged_idx = act_idx.merge(
            base_idx.rename(columns={"seasonal_index": "_base_idx"}),
            on=SERIES_KEYS + ["period_id"],
            how="left",
        )
        merged_idx["_base_idx"] = merged_idx["_base_idx"].fillna(merged_idx["seasonal_index"])
        merged_idx["seasonal_index"] = (
            merged_idx["seasonal_index"] * (1 - baseline_weight)
            + merged_idx["_base_idx"] * baseline_weight
        )
        idx_table = merged_idx[SERIES_KEYS + ["period_id", "seasonal_index"]]
    else:
        idx_table = act_idx

    pl_mask = df["statement_type"].str.upper().isin(types_upper)
    pl_df = df[pl_mask].copy()
    other_df = df[~pl_mask].copy()
    if pl_df.empty:
        return df

    print(f"[DIAG] seasonality pl_df before merge: {len(pl_df):,} rows")
    print(f"[DIAG] seasonality idx_table: {len(idx_table):,} rows, unique keys: {idx_table.drop_duplicates(subset=SERIES_KEYS+['period_id']).shape[0]:,}")
    pl_df = pl_df.merge(idx_table, on=SERIES_KEYS + ["period_id"], how="left")
    print(f"[DIAG] seasonality pl_df after merge: {len(pl_df):,} rows")
    pl_df["seasonal_index"] = pl_df["seasonal_index"].fillna(1.0)

    group_keys = SERIES_KEYS + ["fiscal_year"]
    sum_amount = pl_df.groupby(group_keys, dropna=False)["mtd_rpt_amount"].transform("sum")
    sum_index = pl_df.groupby(group_keys, dropna=False)["seasonal_index"].transform("sum")
    safe_sum_index = sum_index.replace(0, np.nan)

    redistributed = sum_amount * pl_df["seasonal_index"] / safe_sum_index
    pl_df["mtd_rpt_amount"] = np.where(
        redistributed.notna(), redistributed, pl_df["mtd_rpt_amount"]
    )
    pl_df["ytd_rpt_amount"] = np.nan
    pl_df = pl_df.drop(columns=["seasonal_index"], errors="ignore")

    return pd.concat([pl_df, other_df], ignore_index=True, sort=False)



def apply_growth_multiplier(
    predictions_df: pd.DataFrame,
    multiplier: float | None,
) -> pd.DataFrame:
    """Multiply mtd_rpt_amount of PL rows by the multiplier. BS rows untouched."""
    if predictions_df.empty or multiplier is None or multiplier == 1.0:
        return predictions_df
    df = predictions_df.copy()
    pl_mask = df["statement_type"].str.upper() == "PL"
    df.loc[pl_mask, "mtd_rpt_amount"] = df.loc[pl_mask, "mtd_rpt_amount"] * float(multiplier)
    df.loc[pl_mask, "ytd_rpt_amount"] = np.nan
    return df



def smooth_predictions(
    predictions_df: pd.DataFrame,
    window: int | None,
) -> pd.DataFrame:
    """Rolling mean on mtd_rpt_amount per series. window=0 or 1 = no-op."""
    if predictions_df.empty or window is None or window <= 1:
        return predictions_df
    w = int(window)
    df = predictions_df.copy()
    df = df.sort_values(SERIES_KEYS + ["fiscal_year", "period_id"]).reset_index(drop=True)
    pl_mask = df["statement_type"].str.upper() == "PL"

    grp = df.groupby(SERIES_KEYS, dropna=False)["mtd_rpt_amount"]
    lag_cols = [grp.shift(i) for i in range(w)]
    _stack = pd.concat(lag_cols, axis=1)
    _cnt   = _stack.notna().sum(axis=1).clip(lower=1)
    smoothed = _stack.fillna(0).sum(axis=1) / _cnt

    df.loc[pl_mask, "mtd_rpt_amount"] = smoothed[pl_mask]
    df.loc[pl_mask, "ytd_rpt_amount"] = np.nan
    return df



def recompute_ytd_from_mtd(
    predictions_df: pd.DataFrame,
    history_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    For PL rows: ytd_rpt_amount = cumulative sum of mtd_rpt_amount per (series, fiscal_year).
    If history contains rows for the SAME fiscal_year preceding the forecast, the
    last historical ytd is used as the starting offset.
    For BS rows: ytd = prev_ytd + mtd (balance accumulation).
    """
    if predictions_df.empty:
        return predictions_df

    df = _coerce_series_keys(predictions_df)
    df = df.sort_values(SERIES_KEYS + ["fiscal_year", "period_id"]).reset_index(drop=True)
    pl_mask = df["statement_type"].str.upper() == "PL"

    _grp_pl_keys = SERIES_KEYS + ["fiscal_year"]
    _pl_sub = df.loc[pl_mask, _grp_pl_keys + ["mtd_rpt_amount"]].copy()
    _pl_sub["mtd_rpt_amount"] = _pl_sub["mtd_rpt_amount"].fillna(0)
    _pl_cumsum = _pl_sub.groupby(_grp_pl_keys, dropna=False)["mtd_rpt_amount"].cumsum()
    df.loc[pl_mask, "ytd_rpt_amount"] = _pl_cumsum.values

    bs_mask = df["statement_type"].str.upper() == "BS"

    if history_df is not None and not history_df.empty:
        hist_coerced = _coerce_series_keys(history_df)
        for mask, st_filter in [(pl_mask, "PL")]:
            if not mask.any():
                continue
            hist_sub = hist_coerced[hist_coerced["statement_type"].str.upper() == st_filter]
            if hist_sub.empty:
                continue
            hist_anchor = (
                hist_sub.sort_values(SERIES_KEYS + ["fiscal_year", "period_id"])
                        .groupby(SERIES_KEYS + ["fiscal_year"], dropna=False)
                        .tail(1)[SERIES_KEYS + ["fiscal_year", "ytd_rpt_amount"]]
                        .rename(columns={"ytd_rpt_amount": "_hist_ytd_last"})
            )
            df = df.merge(hist_anchor, on=SERIES_KEYS + ["fiscal_year"], how="left")
            df["_hist_ytd_last"] = df["_hist_ytd_last"].fillna(0)
            df.loc[mask, "ytd_rpt_amount"] = (
                df.loc[mask, "ytd_rpt_amount"].fillna(0)
                + df.loc[mask, "_hist_ytd_last"]
            )
            df = df.drop(columns=["_hist_ytd_last"], errors="ignore")

    return df



def add_confidence_bands(
    predictions_df: pd.DataFrame,
    band_pct: float | None,
    quantile_models: dict | None = None,
    quantile_columns: list[str] | None = None,
) -> pd.DataFrame:
    """
    Add confidence_low and confidence_high columns.

    If quantile_models are provided (from model_enhancements.train_quantile_models),
    uses real quantile regression (P10/P90) for data-driven intervals.
    Otherwise, falls back to ± band_pct around mtd_rpt_amount.
    """
    df = predictions_df.copy()

    if quantile_models and quantile_columns:
        try:
            from ml.model_enhancements import predict_with_confidence
            available_cols = [c for c in quantile_columns if c in df.columns]
            if len(available_cols) == len(quantile_columns):
                X_ci = df[quantile_columns].fillna(0)
                ci_df = predict_with_confidence(
                    X_ci, quantile_models,
                    point_predictions=df["mtd_rpt_amount"].values,
                )
                df["confidence_low"] = ci_df["confidence_low"].values
                df["confidence_high"] = ci_df["confidence_high"].values
                return df
        except Exception:
            pass

    if band_pct is None or band_pct <= 0:
        df["confidence_low"]  = df["mtd_rpt_amount"]
        df["confidence_high"] = df["mtd_rpt_amount"]
        return df
    factor = float(band_pct) / 100.0
    df["confidence_low"]  = df["mtd_rpt_amount"] * (1.0 - factor)
    df["confidence_high"] = df["mtd_rpt_amount"] * (1.0 + factor)
    return df



def fill_currency_amounts(predictions_df, **_kwargs):
    """
    Set mtd/ytd lcl and ccy columns equal to rpt amounts (all in AED).

    Design decision: the forecast engine plans in AED (group reporting currency).
    LCL = CCY = RPT = AED.  FX translation impact is captured as a separate
    account line in the P&L chart of accounts, not as a column-level conversion.

    Any extra kwargs (entity_lcl_map, fx_rates_map, etc.) are silently ignored
    for backward compatibility.
    """
    if predictions_df.empty:
        return predictions_df

    df = predictions_df.copy()

    for col_dst, col_src in [
        ("mtd_lcl_amount", "mtd_rpt_amount"),
        ("mtd_ccy_amount", "mtd_rpt_amount"),
        ("ytd_lcl_amount", "ytd_rpt_amount"),
        ("ytd_ccy_amount", "ytd_rpt_amount"),
    ]:
        if col_dst not in df.columns:
            df[col_dst] = df[col_src]
        else:
            df[col_dst] = df[col_dst].fillna(df[col_src])

    return df



def audit_bs_equation(
    predictions_df: pd.DataFrame,
    accounts_df: pd.DataFrame | None = None,
    tolerance_pct: float = 0.5,
    raise_on_break: bool = False,
) -> dict:
    """
    Verifică ecuația contabilă A + L + E = 0 per (entity, fiscal_year, period_id)
    în predictions_df, folosind convenția semn algebric (Assets pozitive,
    Liabilities și Equity negative — sumate algebraic dau 0).

    Clasificarea Assets/Liab/Equity se face după primul digit al account_code:
        '1xxxx' → Assets, '2xxxx' → Liabilities, '3xxxx' → Equity
    Conturile roll-up (10000 Total Assets, 20000 Total Liab, 30000 Total Equity)
    sunt excluse pentru a evita dubla numărare.

    Returns: {n_groups, n_balanced, n_unbalanced, max_residual_pct, worst_groups}

    Use case: chemată după toate transformările din pipeline, înainte de write,
    semnalează dacă vreo etapă a rupt coliniaritatea.
    """
    if predictions_df.empty or "statement_type" not in predictions_df.columns:
        return {"n_groups": 0, "n_balanced": 0, "n_unbalanced": 0,
                "max_residual_pct": 0.0, "worst_groups": pd.DataFrame()}

    bs = predictions_df[
        predictions_df["statement_type"].astype(str).str.upper() == "BS"
    ].copy()
    if bs.empty:
        return {"n_groups": 0, "n_balanced": 0, "n_unbalanced": 0,
                "max_residual_pct": 0.0, "worst_groups": pd.DataFrame()}

    if accounts_df is not None and not accounts_df.empty and "account_code" not in bs.columns:
        bs = bs.merge(accounts_df[["account_id", "account_code"]], on="account_id", how="left")

    if "account_code" not in bs.columns:
        return {"n_groups": 0, "n_balanced": 0, "n_unbalanced": 0,
                "max_residual_pct": 0.0, "worst_groups": pd.DataFrame(),
                "warning": "account_code lipsește — audit BS sărit"}

    bs["_code"] = bs["account_code"].astype(str)
    bs = bs[~bs["_code"].isin({"10000", "20000", "30000"})]
    bs["_cat"] = bs["_code"].str[0].map({"1": "A", "2": "L", "3": "E"})
    bs = bs[bs["_cat"].notna()]

    if bs.empty:
        return {"n_groups": 0, "n_balanced": 0, "n_unbalanced": 0,
                "max_residual_pct": 0.0, "worst_groups": pd.DataFrame()}

    group_cols = ["entity_id", "fiscal_year", "period_id"]
    by_grp = bs.groupby(group_cols + ["_cat"], dropna=False)["ytd_rpt_amount"].sum().unstack("_cat", fill_value=0)
    for col in ("A", "L", "E"):
        if col not in by_grp.columns:
            by_grp[col] = 0.0
    by_grp["sum_all"] = by_grp["A"] + by_grp["L"] + by_grp["E"]
    by_grp["abs_a"]   = by_grp["A"].abs()
    by_grp["res_pct"] = np.where(
        by_grp["abs_a"] > 1.0,
        100.0 * by_grp["sum_all"].abs() / by_grp["abs_a"],
        0.0,
    )
    unbalanced = by_grp[by_grp["res_pct"] > tolerance_pct]

    summary = {
        "n_groups":         int(len(by_grp)),
        "n_balanced":       int(len(by_grp) - len(unbalanced)),
        "n_unbalanced":     int(len(unbalanced)),
        "max_residual_pct": float(by_grp["res_pct"].max()),
        "worst_groups":     unbalanced.nlargest(5, "res_pct").reset_index(),
    }
    if summary["n_unbalanced"] and raise_on_break:
        raise ValueError(
            f"BS equation broken in {summary['n_unbalanced']}/{summary['n_groups']} groups "
            f"(max residual {summary['max_residual_pct']:.2f}%)"
        )

    return summary
