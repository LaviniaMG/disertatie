"""
Explicator Prognoze — Analiza cauzelor creșterilor și scăderilor față de referință.

Răspunde la întrebarea: "De ce s-a schimbat prognoza față de referință?"
  - Top mișcări per cont (bazat pe date reale)
  - Explicații generate din trend, sezonalitate și comparație YoY
  - Factori model (feature importance — real, din model antrenat)
  - Atenționări de business
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import joblib

from streamlit_app.utils.state import init_session_state
from streamlit_app.utils.cache import (
    get_actuals, get_dim_accounts, get_dim_scenarios,
    build_dim_lookup, get_business_warnings, get_fact_multi,
)
from streamlit_app.utils.formatters import fmt_currency, confidence_badge, MONTH_NAMES_RO
from streamlit_app.components.charts import feature_importance_bar
from streamlit_app.utils.theme import (
    apply_theme, page_header, section_header, apply_chart_layout,
    fmt_fin, C_NAVY_MID, C_GOLD, C_POS, C_NEG, C_NEUTRAL,
    CHART_POS, CHART_NEG, CHART_REF,
)
from config.settings import MODEL_FOLDER
from ml.explainability import get_model_feature_importance
from ml.train_model import load_training_columns

try:
    st.set_page_config(page_title="Explicator Prognoze — FinPlan", layout="wide")
except Exception:
    pass
init_session_state()
apply_theme()


def _safe_pct(a: float, b: float) -> float:
    return (a - b) / abs(b) * 100 if b != 0 else 0.


def _explain_account(
    fc_ytd: float,
    ref_ytd: float,
    act_series: pd.Series,
) -> list[str]:
    """
    Returns a list of data-driven explanation bullets for one account.
    Compares forecast to: rolling trend (6M), same period prev year (if available).
    """
    parts: list[str] = []
    delta_pct = _safe_pct(fc_ytd, ref_ytd)

    if len(act_series) >= 3:
        rolling6 = float(act_series.tail(6).mean())
        rolling3 = float(act_series.tail(3).mean())
        std6      = float(act_series.tail(6).std()) if len(act_series) >= 4 else 0.

        if len(act_series) >= 2:
            recent_slope = float(act_series.tail(3).diff().mean())
            if abs(recent_slope) > abs(rolling3) * 0.05:
                slope_dir = "ascendent" if recent_slope > 0 else "descendent"
                parts.append(f"Trend recent **{slope_dir}** în ultimele 3 luni actuale")

        if rolling6 != 0:
            fc_vs_trend = _safe_pct(fc_ytd, rolling6)
            if abs(fc_vs_trend) >= 5:
                dir_word = "peste" if fc_vs_trend > 0 else "sub"
                parts.append(
                    f"Prognoza este cu **{abs(fc_vs_trend):.1f}%** {dir_word} "
                    f"media ultimelor 6 luni ACT"
                )
            else:
                parts.append(
                    f"Aliniat cu trendul mediu din ultimele 6 luni "
                    f"(±{abs(fc_vs_trend):.1f}%)"
                )

        if len(act_series) >= 12:
            yoy_ref = float(act_series.iloc[-12])
            if yoy_ref != 0:
                yoy_pct = _safe_pct(fc_ytd, yoy_ref)
                dir_word = "creștere" if yoy_pct > 0 else "scădere"
                parts.append(
                    f"**{dir_word}** de {abs(yoy_pct):.1f}% față de aceeași perioadă "
                    f"a anului precedent (ACT)"
                )

        if std6 > 0 and abs(fc_ytd - rolling6) > 2 * std6:
            parts.append(
                "Valoarea depășește intervalul normal al istoricului "
                f"(>2σ față de media ultimelor 6 luni)"
            )
    else:
        dir_word = "creștere" if delta_pct > 0 else "scădere"
        parts.append(
            f"{dir_word} de **{abs(delta_pct):.1f}%** față de referință "
            f"(istoric insuficient pentru analiză trend)"
        )

    return parts



page_header("Explicator Prognoze")

_sel_col, _spacer = st.columns([2, 3])
with _sel_col:
    _sc_df   = get_dim_scenarios()
    _all_sc  = sorted(_sc_df["scenario_code"].dropna().tolist()) if not _sc_df.empty else []
    _fc_sel  = st.selectbox(
        "Scenariu prognoză",
        options=["— selectează —"] + _all_sc,
        key="expl_fc_sel",
        label_visibility="collapsed",
    )
    active_scenario = None if _fc_sel == "— selectează —" else _fc_sel

if not active_scenario:
    st.info(
        "Selectează un scenariu de prognoză (RF sau BDG) pentru a vedea explicațiile.",
    )
    st.stop()

def _stype(code: str) -> str:
    c = str(code).upper().strip()
    for t in ["BDG", "ACT", "RF", "SP"]:
        if c.startswith(t):
            return t
    return "OTHER"

def _year_from(code: str) -> str | None:
    for part in reversed(code.split("_")):
        if len(part) == 4 and part.isdigit():
            return part
    return None

import re as _re

def _rf_key(code: str):
    for pat in [r"^RF(\d{1,2})_(\d{4})$", r"^RF_(\d{1,2})_(\d{4})$"]:
        m = _re.match(pat, code.upper().strip())
        if m:
            mo, yr = int(m.group(1)), int(m.group(2))
            return (yr, mo) if 1 <= mo <= 12 else None
    return None

all_codes = set(_all_sc)
year = _year_from(active_scenario)
stype = _stype(active_scenario)

_ref_default: str | None = None
if year:
    _bdg = f"BDG_{year}"
    if _bdg in all_codes and _bdg != active_scenario:
        _ref_default = _bdg

if _ref_default is None:
    rf_codes = [c for c in all_codes if _rf_key(c) and c != active_scenario]
    if rf_codes:
        ak = _rf_key(active_scenario)
        if stype == "RF" and ak:
            prev = [c for c in rf_codes if _rf_key(c) < ak]
            _ref_default = max(prev, key=_rf_key) if prev else None
        else:
            _ref_default = max(rf_codes, key=_rf_key)

_ref_options = ["— fără referință —"] + sorted(all_codes - {active_scenario})
_ref_idx = 0
if _ref_default and _ref_default in _ref_options:
    _ref_idx = _ref_options.index(_ref_default)

with _sel_col:
    _ref_sel = st.selectbox(
        "Referință comparație",
        options=_ref_options,
        index=_ref_idx,
        key="expl_ref_sel",
    )
    ref_scenario: str | None = None if _ref_sel == "— fără referință —" else _ref_sel

_load = {active_scenario}
if ref_scenario:
    _load.add(ref_scenario)

_narr_loading = st.empty()
with _narr_loading.container():
    with st.spinner(f"Se încarcă datele pentru {active_scenario or '—'} …"):
        fact_df = get_fact_multi(tuple(sorted(_load)))
        actuals = get_actuals()
        acc_lkp = build_dim_lookup(get_dim_accounts(), "account_id", "account_name")
_narr_loading.empty()

fc_df  = fact_df[fact_df["scenario_code"] == active_scenario].copy() if not fact_df.empty else pd.DataFrame()
ref_df = fact_df[fact_df["scenario_code"] == ref_scenario].copy()    if ref_scenario and not fact_df.empty else pd.DataFrame()

st.markdown("---")

section_header("Top mișcări față de referință")

if fc_df.empty:
    st.info("Nu există date pentru scenariul selectat.")
    st.stop()

fc_acc = (
    fc_df.groupby("account_id")["ytd_rpt_amount"].sum()
    .reset_index().rename(columns={"ytd_rpt_amount": "fc_ytd"})
)
fc_acc["Cont"] = fc_acc["account_id"].map(acc_lkp).fillna("N/A")
fc_acc["Tip"]  = fc_acc["fc_ytd"].apply(lambda x: "Venit" if x > 0 else "Cheltuială")

if not ref_df.empty:
    ref_acc = (
        ref_df.groupby("account_id")["ytd_rpt_amount"].sum()
        .reset_index().rename(columns={"ytd_rpt_amount": "ref_ytd"})
    )
    fc_acc = fc_acc.merge(ref_acc, on="account_id", how="left")
    fc_acc["ref_ytd"] = fc_acc["ref_ytd"].fillna(0)
else:
    fc_acc["ref_ytd"] = 0.

fc_acc["delta"]     = fc_acc["fc_ytd"] - fc_acc["ref_ytd"]
fc_acc["delta_pct"] = fc_acc.apply(lambda r: _safe_pct(r["fc_ytd"], r["ref_ytd"]), axis=1)
fc_acc["semn"]      = fc_acc["delta"].apply(lambda x: "▲" if x > 0 else "▼")

top_movers = fc_acc.sort_values("delta", key=abs, ascending=False).head(15).reset_index(drop=True)

if not ref_df.empty:
    st.caption(
        f"Comparație **{active_scenario}** vs **{ref_scenario}** — primele 15 conturi "
        f"după abatere absolută YTD."
    )
    disp = top_movers[["semn", "Cont", "Tip", "fc_ytd", "ref_ytd", "delta", "delta_pct"]].copy()
    st.dataframe(
        disp.rename(columns={
            "semn":      "±",
            "fc_ytd":    f"{active_scenario} YTD",
            "ref_ytd":   f"{ref_scenario} YTD",
            "delta":     "Abatere",
            "delta_pct": "Abatere %",
        }),
        use_container_width=True, hide_index=True,
        column_config={
            f"{active_scenario} YTD": st.column_config.NumberColumn(format="%.1f M"),
            f"{ref_scenario} YTD":    st.column_config.NumberColumn(format="%.1f M"),
            "Abatere":                st.column_config.NumberColumn(format="%.1f M"),
            "Abatere %":              st.column_config.NumberColumn(format="%+.1f%%"),
        },
    )
else:
    st.caption("Selectează o referință pentru a vedea abaterile. Afișez valorile absolute ale prognoze.")
    st.dataframe(
        fc_acc.sort_values("fc_ytd", key=abs, ascending=False)
        [["Cont", "Tip", "fc_ytd"]].head(15)
        .rename(columns={"fc_ytd": f"{active_scenario} YTD"}),
        use_container_width=True, hide_index=True,
    )

st.markdown("---")

section_header("De ce s-a schimbat prognoza?")
st.caption(
    "Explicațiile de mai jos sunt generate automat din date: trend actuale recente, "
    "comparație an-pe-an și detecție anomalie. Nu sunt hardcodate — reflectă datele reale."
)

_cont_options = top_movers["Cont"].tolist()
if _cont_options:
    _sel_cont_name = st.selectbox(
        "Selectează contul pentru detaliu",
        options=_cont_options,
        key="expl_cont_sel",
    )
    _sel_row = top_movers[top_movers["Cont"] == _sel_cont_name].iloc[0]
    _sel_acc_id = int(_sel_row["account_id"])
    _sel_fc_ytd  = float(_sel_row["fc_ytd"])
    _sel_ref_ytd = float(_sel_row["ref_ytd"]) if not ref_df.empty else 0.
    _sel_delta   = float(_sel_row["delta"])
    _sel_delta_pct = float(_sel_row["delta_pct"])

    _act_acc = (
        actuals[actuals["account_id"] == _sel_acc_id].sort_values("period_id")
        if not actuals.empty and "account_id" in actuals.columns
        else pd.DataFrame()
    )
    _act_series = (
        _act_acc["ytd_rpt_amount"].reset_index(drop=True)
        if not _act_acc.empty and "ytd_rpt_amount" in _act_acc.columns
        else pd.Series(dtype=float)
    )

    _expl_parts = _explain_account(_sel_fc_ytd, _sel_ref_ytd, _act_series)

    _delta_color = "var(--fp-pos-text)" if _sel_delta >= 0 else "var(--fp-neg-text)"
    _delta_icon  = "▲" if _sel_delta >= 0 else "▼"

    st.markdown(
        f"**{_sel_cont_name}** &nbsp; "
        f"<span style='color:{_delta_color};font-weight:700'>"
        f"{_delta_icon} {fmt_fin(_sel_delta, unit='M', decimals=1)} ({_sel_delta_pct:+.1f}%)</span>",
        unsafe_allow_html=True,
    )
    for part in _expl_parts:
        st.markdown(f"- {part}")

    if not _act_acc.empty and "period_id" in _act_acc.columns:
        _plot_act = _act_acc[["period_id", "ytd_rpt_amount"]].copy()
        _plot_act["label"] = _plot_act["period_id"].apply(
            lambda p: MONTH_NAMES_RO.get(int(p) % 100 or int(p), f"P{p}")
        )

        fig_trend = go.Figure()
        fig_trend.add_trace(go.Bar(
            name="ACT (istoric)",
            x=_plot_act["label"], y=_plot_act["ytd_rpt_amount"] / 1e6,
            marker_color=C_NAVY_MID, opacity=0.75,
        ))

        _last_period_label = _plot_act["label"].iloc[-1] if not _plot_act.empty else "Prognoză"
        fig_trend.add_trace(go.Scatter(
            name=f"Prognoză ({active_scenario})",
            x=[_last_period_label], y=[_sel_fc_ytd / 1e6],
            mode="markers", marker=dict(color=C_GOLD, size=12, symbol="diamond"),
        ))
        if not ref_df.empty:
            fig_trend.add_trace(go.Scatter(
                name=f"Referință ({ref_scenario})",
                x=[_last_period_label], y=[_sel_ref_ytd / 1e6],
                mode="markers", marker=dict(color=CHART_REF, size=10, symbol="circle"),
            ))

        apply_chart_layout(
            fig_trend,
            title=f"Trend YTD — {_sel_cont_name}",
            height=320,
        )
        fig_trend.update_layout(
            yaxis_title="Valoare YTD (M)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig_trend, use_container_width=True)
else:
    st.info("Nu există date pentru analiza mișcărilor.")

st.markdown("---")

section_header("Ce factori conduc modelul ML?")
st.caption(
    "Importanța factorilor este calculată din modelul antrenat — reflectă ce variabile "
    "au influențat cel mai mult predicțiile la ultimul antrenament."
)

available_models: list[str] = []
model_map: dict = {}
_load_errors: list[str] = []

for mn in ["random_forest", "gradient_boosting", "linear_regression"]:
    path = os.path.join(MODEL_FOLDER, f"{mn}.pkl")
    if os.path.exists(path):
        available_models.append(mn)
        try:
            model_map[mn] = joblib.load(path)
        except Exception as _e:
            _load_errors.append(f"**{mn}**: {_e}")

if _load_errors:
    st.warning(
        "Unul sau mai multe modele nu au putut fi încărcate:\n\n"
        + "\n".join(f"- {e}" for e in _load_errors)
        + "\n\nReantrenează din pagina **Sistem Operațional Prognoză**."
    )

if available_models:
    _MODEL_LABELS = {
        "random_forest":      "Random Forest",
        "gradient_boosting":  "Gradient Boosting",
        "linear_regression":  "Regresie Liniară",
    }
    model_sel = st.selectbox(
        "Model antrenat",
        available_models,
        key="expl_model_sel",
        format_func=lambda x: _MODEL_LABELS.get(x, x),
    )
    model = model_map.get(model_sel)
    if model:
        training_cols = load_training_columns(model_sel)
        try:
            importance_df = get_model_feature_importance(model, training_cols, model_sel)

            _FEAT_RO = {
                "lag_12":                    "Același pattern ca anul trecut",
                "rolling_mean_6":            "Trendul din ultimele 6 luni",
                "rolling_mean_3":            "Trendul din ultimele 3 luni",
                "is_quarter_end":            "Efect final de trimestru",
                "actual_vs_previous_year_pct": "Creștere față de acum 1 an",
                "currency_effect_pct":       "Efect variație valutară",
                "volatility_ratio":          "Impredictibilitatea seriei",
                "lag_3":                     "Valoarea acum 3 luni",
                "lag_1":                     "Valoarea lunii anterioare",
                "lag_6":                     "Valoarea acum 6 luni",
                "is_year_end":               "Efect final de an",
                "mom_change":                "Variația față de luna anterioară",
                "rolling_std_6":             "Volatilitate pe 6 luni",
                "rolling_std_3":             "Volatilitate pe 3 luni",
                "ytd_previous":              "YTD luna anterioară",
                "prev_rf_amount":            "Valoarea din RF anterior",
                "actual_vs_prev_rf_pct":     "Devianță față de RF anterior",
            }
            _CAT_MAP = {
                "lag_12": "Sezonalitate", "rolling_mean_6": "Trend",
                "rolling_mean_3": "Trend", "is_quarter_end": "Sezonalitate",
                "is_year_end": "Sezonalitate", "actual_vs_previous_year_pct": "YoY",
                "currency_effect_pct": "FX", "volatility_ratio": "Risc",
                "prev_rf_amount": "RF anterior", "actual_vs_prev_rf_pct": "RF anterior",
            }
            _CAT_COLORS = {
                "Sezonalitate": C_POS, "Trend": C_NAVY_MID,
                "YoY": "#9C27B0", "FX": "#FF9800",
                "Risc": C_NEG, "RF anterior": C_NEUTRAL,
            }

            section_header("Factori cu cea mai mare influență")
            top_feat = importance_df.head(10)
            for _, row in top_feat.iterrows():
                feat     = row["feature_name"]
                label    = _FEAT_RO.get(feat, feat.replace("_", " ").title())
                cat      = _CAT_MAP.get(feat, "General")
                score    = float(row["importance_score"])
                color    = _CAT_COLORS.get(cat, C_NEUTRAL)
                bar_w    = max(int(score * 200), 2)

                c1, c2, c3, c4 = st.columns([4, 1, 1, 1])
                with c1:
                    st.markdown(
                        f'<span style="color:var(--fp-text-secondary);font-size:0.85rem">'
                        f'<span style="display:inline-block;width:{bar_w}px;height:8px;'
                        f'background:{color};border-radius:4px;margin-right:8px;vertical-align:middle">'
                        f'</span>{label}</span>',
                        unsafe_allow_html=True,
                    )
                with c2:
                    st.markdown(
                        f'<span style="background:{color};color:white;border-radius:4px;'
                        f'padding:2px 6px;font-size:0.72rem">{cat}</span>',
                        unsafe_allow_html=True,
                    )
                with c3:
                    st.markdown(f"**{score:.0%}**")

            with st.expander("Grafic și detaliu tehnic", expanded=False):
                fig_imp = feature_importance_bar(importance_df)
                st.plotly_chart(fig_imp, use_container_width=True)
                st.dataframe(
                    importance_df.rename(columns={
                        "feature_name":    "Factor",
                        "importance_score": "Importanță",
                    }),
                    use_container_width=True, hide_index=True,
                )
        except Exception as e:
            st.error(f"Nu s-a putut calcula importanța factorilor: {e}")
else:
    st.info(
        "Nu există modele antrenate. Mergi la pagina **Sistem Operațional Prognoză** "
        "→ tab **Antrenare Model** pentru a antrena un model."
    )

st.markdown("---")

section_header("Atenționări de business")
st.caption(
    "Conturi la care prognoza depășește pragurile de business definite în configurare "
    "(ex. volatilitate ridicată, scădere sub prag minim etc.)."
)

warnings_df = get_business_warnings(active_scenario)
if not warnings_df.empty:
    for _, w in warnings_df.head(10).iterrows():
        account  = acc_lkp.get(w.get("account_id"), "N/A")
        level    = w.get("confidence_level", "Medium")
        warn_txt = w.get("business_warning_text", "")
        expl_txt = w.get("explanation_text", "")
        badge    = confidence_badge(level)
        feat1    = w.get("top_feature_1", "")
        feat2    = w.get("top_feature_2", "")
        feat3    = w.get("top_feature_3", "")

        with st.expander(f"{badge} — {account}", expanded=False):
            if warn_txt:
                st.markdown(f"**Atenționare:** {warn_txt}")
            if expl_txt:
                st.markdown(f"**Explicație:** {expl_txt}")
            feats = [f for f in [feat1, feat2, feat3] if f]
            if feats:
                st.markdown(f"**Factori principali:** {', '.join(feats)}")
else:
    st.success(
        "Nu există atenționări de business pentru scenariul selectat.",
    )
