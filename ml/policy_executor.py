"""
Forecast Policy Executor — the orchestrator.

Ties together:
  - database/forecast_runs.py    (lifecycle + persistence)
  - ml/policy_configs.py         (policy parameters)
  - ml/inference.py              (recursive prediction + reference copy)
  - ml/forecast_rules.py         (post-processing transformations)
  - ml/train_model.py            (model loading)

Public entry point: run_forecast(...)
"""
import json
import logging
import os
import re
import time
import traceback
from datetime import datetime
from typing import Callable

log = logging.getLogger("finplan.forecast")

import joblib
import numpy as np
import pandas as pd

from config.settings import MODEL_FOLDER

from database.forecast_runs import (
    start_run, update_run_progress, complete_run, write_draft_rows,
    RUN_STATUS_RUNNING, RUN_STATUS_SUCCESS, RUN_STATUS_FAILED,
)
from database.load_data import (
    load_fact_by_scenario_code, load_draft_by_scenario_code,
    load_dim_hierarchy, load_dim_accounts,
)
from database.load_assumptions import load_assumptions_by_scenario

from ml.policy_configs import (
    get_policy, is_manual_only, is_reference_scenario,
)
from ml.feature_engineering import SERIES_KEYS
from ml.inference import (
    recursive_predict, copy_from_baseline, build_forecast_periods,
)
from ml.forecast_rules import (
    apply_bs_carry_forward, apply_capex_zero_inflated, apply_seasonality_overlay,
    apply_growth_multiplier, smooth_predictions,
    recompute_ytd_from_mtd, add_confidence_bands, fill_currency_amounts,
)
from ml.train_model import load_training_columns


STEPS = [
    ("Load Actuals",              10),
    ("Apply Continuity",          22),
    ("Detect Financial Signals",  35),
    ("Generate Baseline Forecast",55),
    ("Apply Financial Rules",     70),
    ("Apply Assumptions",         82),
    ("Apply Manual Overrides",    92),
    ("Publish Forecast",         100),
]



def _parse_target_scenario(target_scenario: str) -> dict:
    """
    Parses a target scenario code into start period and type.

    Returns:
      {"type": "RF"|"BDG"|"OTHER",
       "rf_month": int | None,
       "year": int,
       "start_fy": int, "start_pid": int,  # first forecast period
       "locked_months_current_year": int}  # 0 for BDG, rf_month for RF
    """
    code = target_scenario.upper().strip()
    m = re.match(r"RF(\d{2})_(\d{4})$", code)
    if m:
        rf_month = int(m.group(1))
        rf_year = int(m.group(2))
        if rf_month >= 12:
            return {"type": "RF", "rf_month": rf_month, "year": rf_year,
                    "start_fy": rf_year + 1, "start_pid": 1,
                    "locked_months_current_year": 12}
        return {"type": "RF", "rf_month": rf_month, "year": rf_year,
                "start_fy": rf_year, "start_pid": rf_month + 1,
                "locked_months_current_year": rf_month}
    m = re.match(r"BDG_(\d{4})$", code)
    if m:
        year = int(m.group(1))
        return {"type": "BDG", "rf_month": None, "year": year,
                "start_fy": year, "start_pid": 1,
                "locked_months_current_year": 0}
    return {"type": "OTHER", "rf_month": None,
            "year": datetime.now().year + 1,
            "start_fy": datetime.now().year + 1, "start_pid": 1,
            "locked_months_current_year": 0}


def _horizon_total_months(target_info: dict, horizon_years: int) -> int:
    """
    Number of months to predict given horizon_years (1..5).
    For RF: open months in start year + full years thereafter.
    For BDG: 12 months × horizon_years.
    """
    horizon_years = max(1, min(5, int(horizon_years)))
    if target_info["type"] == "RF":
        open_in_start_year = 12 - target_info["locked_months_current_year"]
        full_years_after = horizon_years
        return open_in_start_year + 12 * full_years_after
    return 12 * horizon_years



def _load_history(source_act_codes: list[str]) -> pd.DataFrame:
    """Loads ACT facts for all source scenarios in a single IN query (mai rapid decât N query-uri separate)."""
    if not source_act_codes:
        return pd.DataFrame()
    try:
        from database.load_data import load_fact_multi_scenario
        out = load_fact_multi_scenario(list(source_act_codes))
    except Exception:
        frames = []
        for code in source_act_codes:
            try:
                df = load_fact_by_scenario_code(code)
                if df is not None and not df.empty:
                    frames.append(df)
            except Exception:
                continue
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames, ignore_index=True, sort=False)
    if out.empty:
        return pd.DataFrame()
    out = out.sort_values("fiscal_year").drop_duplicates(
        subset=SERIES_KEYS + ["fiscal_year", "period_id"], keep="last"
    ).reset_index(drop=True)
    return out


def _load_baseline(baseline_rf_code: str | None) -> pd.DataFrame:
    if not baseline_rf_code:
        return pd.DataFrame()
    try:
        df = load_fact_by_scenario_code(baseline_rf_code)
        if df is None or df.empty:
            df = load_draft_by_scenario_code(baseline_rf_code)
        if df is None:
            return pd.DataFrame()
        return df
    except Exception:
        return pd.DataFrame()


def _apply_first_rf_bdg_anchor(
    predictions: pd.DataFrame,
    bdg_df: pd.DataFrame,
    alpha: float = 0.40,
) -> pd.DataFrame:
    """
    Blends ML predictions with BDG amounts at the MTD level — for PL rows only.

    Used for the first RF (no baseline RF exists) to prevent the model from
    extrapolating unconstrained from the recent actuals run-rate.

    pred_final = (1 - alpha) * pred_ml + alpha * pred_bdg

    BS rows are NEVER blended: their MTD comes from _build_bs_no_ml_rows as 0
    (carry-forward of last known balance). Blending would turn ytd to NaN, and
    the downstream apply_bs_carry_forward would then recompute mtd = 0 − prev_ytd,
    inverting BS signs by ~200 %.

    YTD is cleared on touched rows so it gets recomputed by recompute_ytd_from_mtd.
    """
    if bdg_df.empty or predictions.empty:
        return predictions

    merge_keys = [c for c in SERIES_KEYS + ["fiscal_year", "period_id"]
                  if c in bdg_df.columns and c in predictions.columns]

    bdg_slim = bdg_df[[c for c in merge_keys + ["mtd_rpt_amount"] if c in bdg_df.columns]].copy()
    bdg_slim = bdg_slim.rename(columns={"mtd_rpt_amount": "_bdg_mtd"})

    out = predictions.copy()

    _KEY = "__bdg_key__"
    def _int_key(df, cols):
        return (
            df[cols]
            .apply(lambda s: pd.to_numeric(s, errors="coerce").fillna(-1).round(0).astype("int64"))
            .astype(str)
            .apply("|".join, axis=1)
        )
    out[_KEY] = _int_key(out, merge_keys)
    bdg_slim[_KEY] = _int_key(bdg_slim, merge_keys)
    bdg_slim = bdg_slim.drop(columns=merge_keys, errors="ignore")

    merged = out.merge(bdg_slim, on=_KEY, how="left")
    merged = merged.drop(columns=[_KEY], errors="ignore")

    is_pl = merged["statement_type"].astype(str).str.upper() == "PL"
    has_bdg = merged["_bdg_mtd"].notna() & merged["mtd_rpt_amount"].notna() & is_pl
    merged.loc[has_bdg, "mtd_rpt_amount"] = (
        (1.0 - alpha) * merged.loc[has_bdg, "mtd_rpt_amount"]
        + alpha * merged.loc[has_bdg, "_bdg_mtd"]
    )
    merged.loc[has_bdg, "ytd_rpt_amount"] = np.nan

    return merged.drop(columns=["_bdg_mtd"], errors="ignore")


def _load_active_model_for_engine(engine_key: str):
    """Loads a model .pkl file by engine key. Returns (model, training_columns) or (None, None)."""
    path = os.path.join(MODEL_FOLDER, f"{engine_key}.pkl")
    if not os.path.exists(path):
        return None, None
    try:
        model = joblib.load(path)
    except Exception:
        return None, None
    cols = load_training_columns(engine_key, fallback_include_rf=False)
    return model, cols



def _build_locked_period_rows(
    history_df: pd.DataFrame,
    target_info: dict,
    target_scenario: str,
) -> pd.DataFrame:
    """
    For RF targets, copy ACT rows for locked months into the draft (re-tagged with
    target_scenario). For BDG targets, returns empty (no locked months).
    """
    if target_info["type"] != "RF" or target_info["locked_months_current_year"] == 0:
        return pd.DataFrame()

    rf_month = target_info["locked_months_current_year"]
    year = target_info["year"]

    locked = history_df[
        (history_df["fiscal_year"] == year)
        & (history_df["period_id"].between(1, rf_month))
    ].copy()
    if locked.empty:
        return pd.DataFrame()

    keep_cols = SERIES_KEYS + [
        "fiscal_year", "period_id", "statement_type",
        "mtd_rpt_amount", "ytd_rpt_amount",
        "mtd_lcl_amount", "mtd_ccy_amount",
        "ytd_lcl_amount", "ytd_ccy_amount",
    ]
    locked = locked[[c for c in keep_cols if c in locked.columns]].copy()
    return locked.reset_index(drop=True)





def _count_approved_overrides(target_scenario: str) -> int:
    """
    Counts approved ForecastAssumption rows for the target. The actual application
    logic (distribute over open periods) is handled by pag. 3 / pag. 4 reading
    these assumptions; in the draft pipeline we currently just note their existence.
    Returns 0 on any error (non-blocking).
    """
    try:
        df = load_assumptions_by_scenario(target_scenario)
        if df is None or df.empty:
            return 0
        return int(len(df))
    except Exception:
        return 0



_CATEGORY_ENGINE: dict[str, str | None] = {
    "REVENUE": None,
    "COST":    "linear_regression",
    "BS":      None,
    "CAPEX":   None,
}

CATEGORY_LABELS = {
    "REVENUE": "Venituri",
    "COST":    "Costuri / OPEX",
    "BS":      "Bilanț",
    "CAPEX":   "CAPEX",
}


def classify_series_by_type(history_df: pd.DataFrame) -> pd.DataFrame:
    """
    Classify each unique series (SERIES_KEYS + statement_type) into one of:
      REVENUE  — PL, historically positive average MTD
      COST     — PL, historically negative average MTD
      BS       — Balance Sheet (statement_type = 'BS')
      CAPEX    — PL, zero-inflated (>50 % of months are ~0)

    Returns a DataFrame with SERIES_KEYS + ['statement_type', 'acct_category'].
    """
    if history_df.empty:
        return pd.DataFrame()

    need = SERIES_KEYS + ["statement_type", "mtd_rpt_amount"]
    h = history_df[[c for c in need if c in history_df.columns]].copy()
    h["_is_zero"] = (h["mtd_rpt_amount"].fillna(0).abs() < 0.01).astype(int)
    h["mtd_rpt_amount"] = h["mtd_rpt_amount"].fillna(0)

    group_cols = [c for c in SERIES_KEYS + ["statement_type"] if c in h.columns]
    stats = h.groupby(group_cols, dropna=False).agg(
        mean_mtd  = ("mtd_rpt_amount", "mean"),
        zero_ratio= ("_is_zero",       "mean"),
    ).reset_index()

    def _cat(row) -> str:
        st = str(row.get("statement_type", "")).upper()
        if st == "BS":
            return "BS"
        if row["zero_ratio"] > 0.50:
            return "CAPEX"
        if (row["mean_mtd"] or 0.0) >= 0.0:
            return "REVENUE"
        return "COST"

    stats["acct_category"] = stats.apply(_cat, axis=1)
    return stats[group_cols + ["acct_category"]]


def _build_bs_no_ml_rows(
    history_df: pd.DataFrame,
    forecast_periods: list[tuple[int, int]],
) -> pd.DataFrame:
    """
    Balance Sheet carry-forward without ML inference.

    Data convention (consistent with ACT/BDG in this database):
        For BS, both MTD and YTD store the snapshot balance for that period
        (not a period-over-period change). So a flat forecast holds the last
        known balance constant across all open periods.

    For each BS series: take the last known balance from history and project it
    flat: MTD = YTD = last_known_balance. Planners can override via pag. 3.
    """
    if history_df.empty or not forecast_periods:
        return pd.DataFrame()

    bs = history_df[
        history_df["statement_type"].str.upper() == "BS"
    ].copy()
    if bs.empty:
        return pd.DataFrame()

    sorted_bs = bs.sort_values(SERIES_KEYS + ["fiscal_year", "period_id"])
    last_known = (
        sorted_bs.groupby(SERIES_KEYS, dropna=False)
                 .last()
                 .reset_index()
    )
    last_known["_last_bal"] = (
        last_known["ytd_rpt_amount"].fillna(last_known["mtd_rpt_amount"]).fillna(0.0)
    )
    last_known = last_known[SERIES_KEYS + ["_last_bal"]]

    rows = []
    for fy, pid in forecast_periods:
        chunk = last_known.copy()
        chunk["fiscal_year"]    = fy
        chunk["period_id"]      = pid
        chunk["statement_type"] = "BS"
        chunk["mtd_rpt_amount"] = chunk["_last_bal"]
        chunk["ytd_rpt_amount"] = chunk["_last_bal"]
        rows.append(chunk.drop(columns=["_last_bal"]))

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True, sort=False)



def run_forecast(
    target_scenario: str,
    source_act_codes: list[str],
    baseline_rf_code: str | None,
    policy_key: str,
    horizon_years: int,
    write_mode: str,
    started_by: str | None = None,
    progress_callback: Callable | None = None,
    amount_basis: str = "rpt",
) -> dict:
    """
    Executes the full forecast pipeline and persists the result in ForecastDraft.

    Args:
      target_scenario:      e.g. "RF09_2026" or "BDG_2027"
      source_act_codes:     list of ACT scenarios used as history (e.g. ["ACT_2024","ACT_2025","ACT_2026"])
      baseline_rf_code:     optional RF code used as continuity baseline (e.g. "RF06_2026")
      policy_key:           one of POLICY_CONFIGS keys
      horizon_years:        1..5
      write_mode:           Replace Open Periods | Incremental Merge | Simulation Only | Draft Forecast
      started_by:           user/system identifier for audit
      progress_callback:    callable(step_label: str, pct: int, run_id: int) — for live UI feedback
      amount_basis:         passed through (default 'rpt')

    Returns:
      dict with run_id, version, status, n_series_impacted, n_rows, error (optional), skipped_reason (optional)
    """
    target_scenario = target_scenario.upper().strip()
    source_act_codes = [c.upper().strip() for c in source_act_codes if c]
    baseline_rf_code = baseline_rf_code.upper().strip() if baseline_rf_code else None
    policy = get_policy(policy_key)
    horizon_years = max(1, min(5, int(horizon_years)))

    run_info = start_run(
        target_scenario=target_scenario,
        source_act_codes=source_act_codes,
        baseline_rf_code=baseline_rf_code,
        policy_key=policy_key,
        policy_config=policy,
        horizon_years=horizon_years,
        write_mode=write_mode,
        started_by=started_by,
        model_name=policy.get("engine") or policy_key,
        amount_basis=amount_basis,
        training_mode="standard",
    )
    run_id = run_info["run_id"]
    version = run_info["version"]

    def _emit(step_label: str, pct: int, status: str = RUN_STATUS_RUNNING):
        update_run_progress(run_id, step_label, pct, status=status)
        if progress_callback:
            try:
                progress_callback(step_label, pct, run_id)
            except Exception:
                pass

    try:
        t0_pipeline = time.perf_counter()
        target_info = _parse_target_scenario(target_scenario)
        horizon_months = _horizon_total_months(target_info, horizon_years)
        forecast_periods = build_forecast_periods(
            target_info["start_fy"], target_info["start_pid"], horizon_months
        )
        log.info("Pipeline start: target=%s, policy=%s, horizon=%d months, %d periods",
                 target_scenario, policy_key, horizon_months, len(forecast_periods))

        _emit(STEPS[0][0], STEPS[0][1])
        t1 = time.perf_counter()
        history_df = _load_history(source_act_codes)
        for col in SERIES_KEYS:
            if col in history_df.columns:
                history_df[col] = pd.to_numeric(history_df[col], errors="coerce").astype("float64")

        if (target_info["type"] == "RF"
                and target_info["locked_months_current_year"] > 0
                and not history_df.empty
                and {"fiscal_year", "period_id"}.issubset(history_df.columns)):
            _cutoff_y = target_info["year"]
            _cutoff_p = target_info["locked_months_current_year"]
            _n_before = len(history_df)
            history_df = history_df[
                ~((history_df["fiscal_year"] == _cutoff_y)
                  & (history_df["period_id"] > _cutoff_p))
            ].reset_index(drop=True)
            _n_dropped = _n_before - len(history_df)
            if _n_dropped:
                print(f"[DIAG] Step1 cutoff: drop {_n_dropped:,} rânduri ACT_{_cutoff_y} > P{_cutoff_p} (rolling-forecast horizon)")

        _n_sk = history_df.groupby(SERIES_KEYS, dropna=False).ngroups if not history_df.empty else 0
        _n_sk_stmt = history_df.groupby(SERIES_KEYS + ["statement_type"], dropna=False).ngroups if (not history_df.empty and "statement_type" in history_df.columns) else 0
        print(f"[DIAG] Step1 ACT: {len(history_df):,} rows | {_n_sk:,} serii (sk) | {_n_sk_stmt:,} serii (sk+stmt) | {time.perf_counter()-t1:.1f}s")
        log.info("  Step 1 Load Actuals: %.1fs, %d rows from %s",
                 time.perf_counter() - t1, len(history_df), source_act_codes)
        if history_df.empty:
            complete_run(run_id, status=RUN_STATUS_FAILED, n_series=0,
                         error=f"Nu exista date ACT pentru sursele: {source_act_codes}")
            return {"run_id": run_id, "version": version, "status": RUN_STATUS_FAILED,
                    "n_series_impacted": 0, "n_rows": 0,
                    "error": "No ACT data found in source scenarios."}

        _emit(STEPS[1][0], STEPS[1][1])
        baseline_df = _load_baseline(baseline_rf_code)
        include_prev_rf = not baseline_df.empty

        if is_manual_only(policy_key):
            _emit("Manual Only — skipping inference", 95)
            complete_run(run_id, status=RUN_STATUS_SUCCESS, n_series=0, error=None)
            _emit(STEPS[-1][0], STEPS[-1][1], status=RUN_STATUS_SUCCESS)
            return {"run_id": run_id, "version": version, "status": RUN_STATUS_SUCCESS,
                    "n_series_impacted": 0, "n_rows": 0,
                    "skipped_reason": "manual_only policy — completati overlay-uri manuale in pag. 3 / 4"}

        _emit(STEPS[2][0], STEPS[2][1])
        category_map = classify_series_by_type(history_df)
        _cat_counts: dict[str, int] = {}
        if not category_map.empty and "acct_category" in category_map.columns:
            _cat_counts = category_map["acct_category"].value_counts().to_dict()
        print(f"[DIAG] Step3 Clasificare serii: {_cat_counts}")
        log.info("  Step 3 Series classification: %s", _cat_counts)

        _emit(STEPS[3][0], STEPS[3][1])

        t4 = time.perf_counter()
        policy_engine = policy.get("engine")

        seed_history = history_df
        if include_prev_rf and not baseline_df.empty:
            base_for_history = baseline_df.copy()
            for _col in SERIES_KEYS:
                if _col in base_for_history.columns:
                    base_for_history[_col] = pd.to_numeric(
                        base_for_history[_col], errors="coerce"
                    ).astype("float64")
            seed_history = pd.concat([base_for_history, history_df], ignore_index=True, sort=False)
            seed_history = seed_history.sort_values("fiscal_year").drop_duplicates(
                subset=SERIES_KEYS + ["fiscal_year", "period_id"], keep="last"
            ).reset_index(drop=True)

        if is_reference_scenario(policy_key):
            if baseline_df.empty:
                complete_run(run_id, status=RUN_STATUS_FAILED, n_series=0,
                             error="Reference Scenario necesita un baseline RF.")
                return {"run_id": run_id, "version": version, "status": RUN_STATUS_FAILED,
                        "n_series_impacted": 0, "n_rows": 0,
                        "error": "Reference Scenario requires a baseline RF."}
            predictions = copy_from_baseline(baseline_df, forecast_periods, fallback_seasonal=True)

        else:
            if not category_map.empty:
                merge_cols = [c for c in SERIES_KEYS + ["statement_type"] if c in category_map.columns]
                h_tagged = seed_history.merge(category_map[merge_cols + ["acct_category"]],
                                              on=merge_cols, how="left")
                h_tagged["acct_category"] = h_tagged["acct_category"].fillna("REVENUE")
            else:
                h_tagged = seed_history.copy()
                h_tagged["acct_category"] = "REVENUE"

            prediction_parts: list[pd.DataFrame] = []

            bs_rows = _build_bs_no_ml_rows(history_df, forecast_periods)
            if not bs_rows.empty:
                prediction_parts.append(bs_rows)
                log.info("  Step 4 BS carry-forward: %d rows", len(bs_rows))

            for cat in ("REVENUE", "COST", "CAPEX"):
                h_cat = h_tagged[h_tagged["acct_category"] == cat].drop(
                    columns=["acct_category"], errors="ignore"
                )
                if h_cat.empty:
                    continue

                engine_key = _CATEGORY_ENGINE.get(cat) or policy_engine
                model, training_columns = _load_active_model_for_engine(engine_key)
                if model is None:
                    if engine_key != policy_engine:
                        model, training_columns = _load_active_model_for_engine(policy_engine)
                    if model is None:
                        _tried = {engine_key, policy_engine}
                        for _fb in ("random_forest", "gradient_boosting", "linear_regression"):
                            if _fb not in _tried:
                                model, training_columns = _load_active_model_for_engine(_fb)
                                if model is not None:
                                    log.warning(
                                        "  Engine '%s' indisponibil — fallback la '%s' pentru %s",
                                        engine_key, _fb, cat,
                                    )
                                    engine_key = _fb
                                    break
                    if model is None:
                        complete_run(
                            run_id, status=RUN_STATUS_FAILED, n_series=0,
                            error=(
                                f"Niciun engine calibrat nu a fost găsit pentru categoria {cat}. "
                                "Apasă Calibrare în tab-ul Tehnic mai întâi."
                            ),
                        )
                        return {"run_id": run_id, "version": version,
                                "status": RUN_STATUS_FAILED,
                                "n_series_impacted": 0, "n_rows": 0,
                                "error": "No calibrated engine found."}

                preds_cat = recursive_predict(
                    model=model,
                    training_columns=training_columns,
                    history_df=h_cat,
                    forecast_periods=forecast_periods,
                    include_prev_rf=include_prev_rf,
                    history_window_months=18,
                    progress_callback=None,
                )
                if not preds_cat.empty:
                    preds_cat["_acct_category"] = cat
                    prediction_parts.append(preds_cat)
                    print(f"[DIAG] Step4 {cat} ({engine_key}): {len(preds_cat):,} rânduri prognozate")
                log.info("  Step 4 %s (%s): %d rows", cat, engine_key, len(preds_cat))

            predictions = (
                pd.concat(prediction_parts, ignore_index=True, sort=False)
                  .drop(columns=["_acct_category"], errors="ignore")
                if prediction_parts else pd.DataFrame()
            )

        print(f"[DIAG] Step4 TOTAL predictions: {len(predictions):,} rânduri | {time.perf_counter()-t4:.1f}s")
        log.info("  Step 4 Generate Forecast: %.1fs, %d total prediction rows",
                 time.perf_counter() - t4, len(predictions))
        if predictions.empty:
            complete_run(run_id, status=RUN_STATUS_FAILED, n_series=0,
                         error="Inferenta a produs 0 randuri — verifica orizontul si datele.")
            return {"run_id": run_id, "version": version, "status": RUN_STATUS_FAILED,
                    "n_series_impacted": 0, "n_rows": 0,
                    "error": "Empty prediction set."}

        if not include_prev_rf and not predictions.empty:
            _bdg_anchor_code = f"BDG_{target_info['year']}"
            _bdg_anchor_df = _load_baseline(_bdg_anchor_code)
            if not _bdg_anchor_df.empty:
                _anchor_alpha = float(policy.get("continuity_weight") or 0.40)
                predictions = _apply_first_rf_bdg_anchor(
                    predictions, _bdg_anchor_df, alpha=_anchor_alpha
                )
                print(f"[DIAG] Step4b BDG anchor: {_bdg_anchor_code}, alpha={_anchor_alpha:.2f}")
                log.info("  Step 4b BDG anchor (%s) alpha=%.2f", _bdg_anchor_code, _anchor_alpha)

        _emit(STEPS[4][0], STEPS[4][1])

        predictions = apply_growth_multiplier(predictions, policy.get("growth_bias"))
        print(f"[DIAG] Step5a growth_multiplier: {len(predictions):,} rânduri")

        if policy.get("apply_business_rules"):
            predictions = apply_bs_carry_forward(predictions, history_df)
            print(f"[DIAG] Step5b bs_carry_forward: {len(predictions):,} rânduri")
            predictions = apply_capex_zero_inflated(predictions, history_df)
            print(f"[DIAG] Step5b capex_zero_inflated: {len(predictions):,} rânduri")
            if not baseline_df.empty:
                predictions = apply_seasonality_overlay(
                    predictions,
                    history_df,
                    baseline_df=baseline_df,
                    baseline_weight=policy.get("continuity_weight", 0.0),
                )
            print(f"[DIAG] Step5b seasonality_overlay: {len(predictions):,} rânduri")

        if policy.get("smooth_window", 0) > 1:
            predictions = smooth_predictions(predictions, window=policy["smooth_window"])
            print(f"[DIAG] Step5c smooth: {len(predictions):,} rânduri")

        _emit(STEPS[5][0], STEPS[5][1])

        _emit(STEPS[6][0], STEPS[6][1])
        n_approved_overrides = _count_approved_overrides(target_scenario)

        predictions = recompute_ytd_from_mtd(predictions, history_df=history_df)
        print(f"[DIAG] Step7 recompute_ytd: {len(predictions):,} rânduri")

        predictions = fill_currency_amounts(predictions)
        predictions = add_confidence_bands(predictions, band_pct=policy.get("confidence_band_pct"))
        print(f"[DIAG] Step7 fill+bands: {len(predictions):,} rânduri")

        locked_rows = _build_locked_period_rows(history_df, target_info, target_scenario)
        print(f"[DIAG] locked_rows: {len(locked_rows):,} rânduri")
        if not locked_rows.empty:
            locked_rows = fill_currency_amounts(locked_rows)
            locked_rows = add_confidence_bands(locked_rows, band_pct=0)
            draft_rows = pd.concat([locked_rows, predictions], ignore_index=True, sort=False)
        else:
            draft_rows = predictions

        try:
            from ml.forecast_rules import audit_bs_equation
            from database.load_data import load_dim_accounts
            _audit = audit_bs_equation(draft_rows, accounts_df=load_dim_accounts())
            _residual = _audit.get("max_residual_pct", 0.0)
            _unbal = _audit.get("n_unbalanced", 0)
            _total = _audit.get("n_groups", 0)
            if _unbal == 0:
                print(f"[AUDIT BS] ✓ Bilanț închis în toate {_total} grupuri (entity×fy×period)")
            else:
                print(f"[AUDIT BS] ⚠ Bilanț NEÎNCHIS în {_unbal}/{_total} grupuri "
                      f"(max reziduu = {_residual:.2f}% din Assets)")
        except Exception as _e:
            print(f"[AUDIT BS] audit a eșuat: {_e}")

        t8 = time.perf_counter()
        _emit(STEPS[7][0], 95)
        is_simulation = "simulation" in (write_mode or "").lower()
        n_series = int(
            draft_rows.groupby(SERIES_KEYS, dropna=False).ngroups
        ) if not draft_rows.empty else 0

        if is_simulation:
            n_rows = 0
        else:
            n_rows = write_draft_rows(
                run_id=run_id,
                target_scenario=target_scenario,
                version=version,
                predictions_df=draft_rows,
            )

        log.info("  Step 8 Persist: %.1fs, %d rows written (simulation=%s)",
                 time.perf_counter() - t8, n_rows, is_simulation)
        log.info("  TOTAL pipeline time: %.1fs", time.perf_counter() - t0_pipeline)

        complete_run(run_id, status=RUN_STATUS_SUCCESS, n_series=n_series, error=None)

        try:
            import json as _json
            _snap_payload = {}
            if not draft_rows.empty:
                _pl_only = draft_rows[draft_rows["statement_type"].astype(str).str.upper() == "PL"]
                if not _pl_only.empty and "fiscal_year" in _pl_only.columns:
                    _pl_year = _pl_only[_pl_only["fiscal_year"] == target_info["year"]]
                    _mtd = pd.to_numeric(_pl_year["mtd_rpt_amount"], errors="coerce").fillna(0)
                    _rev = float(_mtd[_mtd > 0].sum())
                    _cst = float(_mtd[_mtd < 0].sum())
                    _snap_payload = {
                        "fy":      int(target_info["year"]),
                        "revenue": _rev,
                        "costs":   _cst,
                        "net":     _rev + _cst,
                        "n_rows":  int(len(_pl_year)),
                    }
                try:
                    from ml.forecast_rules import audit_bs_equation
                    from database.load_data import load_dim_accounts
                    _ab = audit_bs_equation(draft_rows, accounts_df=load_dim_accounts())
                    _snap_payload["bs_audit"] = {
                        "n_groups":         int(_ab.get("n_groups", 0)),
                        "n_balanced":       int(_ab.get("n_balanced", 0)),
                        "max_residual_pct": float(_ab.get("max_residual_pct", 0)),
                    }
                except Exception:
                    pass
            if _snap_payload:
                from database.connection import get_connection as _gc_kpi
                _conn_kpi = _gc_kpi()
                _cur_kpi = _conn_kpi.cursor()
                _cur_kpi.execute(
                    "UPDATE dbo.ForecastRun SET kpi_snapshot_json = ? WHERE forecast_run_id = ?",
                    _json.dumps(_snap_payload), int(run_id),
                )
                _conn_kpi.commit()
                _conn_kpi.close()
                print(f"[DIAG] KPI snapshot salvat: net={_snap_payload.get('net', 0)/1e6:,.0f} M")
        except Exception as _e_snap:
            print(f"[DIAG] KPI snapshot eșuat (non-blocking): {_e_snap}")

        _emit(STEPS[7][0], STEPS[7][1], status=RUN_STATUS_SUCCESS)

        return {
            "run_id": run_id,
            "version": version,
            "status": RUN_STATUS_SUCCESS,
            "n_series_impacted": n_series,
            "n_rows": int(n_rows),
            "n_approved_overrides": n_approved_overrides,
            "horizon_months": horizon_months,
            "target_info": target_info,
            "category_counts": _cat_counts,
        }

    except Exception as e:
        err_msg = f"{type(e).__name__}: {e}"
        try:
            conn_cleanup = None
            try:
                from database.connection import get_connection as _gc
                conn_cleanup = _gc()
                cur = conn_cleanup.cursor()
                cur.execute("DELETE FROM dbo.ForecastDraft WHERE forecast_run_id = ?", int(run_id))
                conn_cleanup.commit()
            except Exception:
                pass
            finally:
                if conn_cleanup:
                    try:
                        conn_cleanup.close()
                    except Exception:
                        pass
            complete_run(run_id, status=RUN_STATUS_FAILED, n_series=0, error=err_msg)
        except Exception:
            pass
        if progress_callback:
            try:
                progress_callback("Failed", 0, run_id)
            except Exception:
                pass
        return {
            "run_id": run_id,
            "version": version,
            "status": RUN_STATUS_FAILED,
            "n_series_impacted": 0,
            "n_rows": 0,
            "error": err_msg,
            "traceback": traceback.format_exc(),
        }
