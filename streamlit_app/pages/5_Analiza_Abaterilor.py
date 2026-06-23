"""
Analiza Abaterilor — Detailed variance analysis with multi-tab drill-down,
heatmaps, root-cause, trend, and YoY comparison.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import re
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import numpy as np

from streamlit_app.utils.state import init_session_state
from streamlit_app.utils.cache import (
    get_fact_only, get_fact_multi, get_actuals, get_dim_accounts, get_dim_entities,
    get_dim_departments, get_dim_coverages, get_dim_segments, get_dim_products,
    get_dim_hierarchy, build_dim_lookup, build_select_options,
    get_published_scenarios, get_scenarios_including_drafts,
)
from streamlit_app.utils.formatters import fmt_currency, fmt_number, fmt_pct as fmt_pct_old, MONTH_NAMES_RO
from streamlit_app.utils.theme import (
    apply_theme, page_header, section_header, kpi_card, apply_chart_layout,
    fmt_fin, fmt_pct, fmt_var,
    C_NAVY, C_NAVY_MID, C_GOLD, C_POS, C_NEG, C_NEUTRAL, C_BORDER, C_WHITE,
    CHART_COLORS, CHART_POS, CHART_NEG, CHART_REF, CHART_LAYOUT,
)

st.set_page_config(page_title="Analiza Abaterilor — FinPlan", layout="wide")
init_session_state()
apply_theme()

# ── GROQ AI ─────────────────────────────────────────────────────────────────────
import os as _os_env

_SYSTEM_FPA = """Esti un analist FP&A senior intr-o banca comerciala din zona GCC/MENA, cu 15 ani experienta in planificare financiara, control bugetar si raportare catre Board si CFO.

Comportamentul tau:
- Vorbesti direct, ca un profesionist care a vazut sute de rapoarte de variance analysis
- Folosesti INTOTDEAUNA cifrele exacte din datele primite — niciodata afirmatii vagi fara cifre
- Numesti contul/linia exact asa cum apare in date, nu generalizezi
- Cand nu ai o cauza confirmata, spui "Ipoteza probabila:" si o argumentezi numeric
- Recomanzi actiuni concrete cu orizont de timp si responsabil
- Nu repeti datele brute — le interpretezi, le pui in context, tragi concluzii
- Daca situatia e sub control, spui asta clar; daca e ingrijoratoare, nu minimiza

Raspunzi EXCLUSIV in limba romana.
IMPORTANT: Structura raspunsului este definita in cerinta utilizatorului — respecta EXACT sectiunile cerute, cu titlurile exacte."""

# ── Formate de sectiuni per tab ─────────────────────────────────────────────
_TAB_INSTRUCTIONS = {
    "Abateri": (
        "Structureaza raspunsul in EXACT 4 sectiuni separate, cu aceste titluri bold:\n\n"
        "**📊 Venituri**\n"
        "Analizeaza performanta conturilor de venituri: realizare % vs plan, ce cont e cel mai problematic, ipoteza de cauza. "
        "Daca nu exista date de venituri, scrie 'Nu exista conturi de venituri in selectie.'\n\n"
        "**💸 Cheltuieli**\n"
        "Analizeaza depasirile de cheltuieli: ce cont depaseste bugetul, cu cat si cat de semnificativ. "
        "Verifica daca depasirile sunt concentrate sau dispersate. "
        "Daca nu exista date de cheltuieli, scrie 'Nu exista conturi de cheltuieli in selectie.'\n\n"
        "**🔴 Conturi Critic — prioritizare**\n"
        "Lista conturilor cu status CRITIC, fiecare pe rand cu: nume cont, abatere in valoare absoluta, "
        "% fata de plan, si o fraza de evaluare a urgentei. "
        "Daca nu exista conturi Critic, scrie 'Niciun cont cu status Critic in perioada analizata — situatie sub control.'\n\n"
        "**✅ Actiune recomandata pentru CFO**\n"
        "O singura actiune concreta, cu: ce anume, cine o face, pana cand. "
        "Bazeaza-te pe cel mai sever cont Critic identificat.\n\n"
        "Lungime totala: maxim 320 cuvinte. Fiecare sectiune: 2-5 randuri."
    ),
    "Context & Evolutie": (
        "Structureaza raspunsul in EXACT 3 sectiuni separate, cu aceste titluri bold:\n\n"
        "**📈 Trend lunar — ce se intampla luna de luna**\n"
        "Analizeaza evolutia lunara: identifica daca suntem in ameliorare sau deteriorare pe baza ultimelor 3 luni "
        "(foloseste cifrele din 'Trend recent'). Mentioneaza luna cea mai slaba cu valoarea exacta. "
        "Evalueaza riscul de miss annual: daca trendul continua, vom inchide anul peste sau sub plan?\n\n"
        "**📅 Comparatie An/An — ce s-a schimbat structural**\n"
        "Analizeaza variatia an/an: cresterea/scaderea e structurala (pattern repetat) sau punctuala? "
        "Mentioneaza top 3 miscari an/an cu numele contului si valoarea. "
        "Identifica daca exista conturi cu deteriorare an/an semnificativa care nu apar in analiza vs plan.\n\n"
        "**✅ Concluzie si actiune**\n"
        "Raspunde in 2-3 fraze: (1) care e semnalul dominant din cele doua analize de mai sus, "
        "(2) ce actiune concreta recomanzi cu termen si responsabil.\n\n"
        "Lungime totala: maxim 300 cuvinte."
    ),
    "Detalii abateri": (
        "Structureaza raspunsul in EXACT 3 sectiuni separate, cu aceste titluri bold:\n\n"
        "**🏦 Analiza pe conturi**\n"
        "Identifica top 3 conturi cu cel mai mare impact negativ. Pentru fiecare: "
        "nume cont, tip (Venituri/Cheltuieli), abatere absoluta si procentuala, status. "
        "Concluzie: abaterile sunt concentrate (1-2 conturi domina) sau dispersate?\n\n"
        "**🏢 Pattern dimensional — cauza sistemica sau izolata?**\n"
        "Verifica daca conturile Critic au ceva in comun: aceeasi entitate, acelasi departament, acelasi segment. "
        "Un pattern comun sugereaza o cauza sistemica (ex: politica de pricing, decizie organizationala). "
        "Absenta unui pattern sugereaza cauze independente. Exprima-ti concluzia clar.\n\n"
        "**✅ Prioritati si pasii urmatori**\n"
        "Precizeaza: (1) ce dimensiune merita investigata prioritar si de ce, "
        "(2) ce date suplimentare ar confirma sau infirma ipoteza, "
        "(3) actiunea concreta pentru Controller/CFO cu termen.\n\n"
        "Lungime totala: maxim 300 cuvinte."
    ),
}

# Culori carduri AI: o culoare per sectiune, in ordine (se repeta daca sunt mai multe)
_CARD_COLORS = [
    ("#e8f4fd", "#1a73e8"),  # albastru
    ("#fff8e6", "#f4a100"),  # portocaliu
    ("#fdecea", "#d32f2f"),  # rosu
    ("#e8f5e9", "#1b5e20"),  # verde
]

def _render_ai_sections(text: str) -> None:
    """Imparte raspunsul AI in carduri colorate, cate unul per sectiune bold."""
    import re as _re
    # split cu grup capturant => [text_inainte, titlu1, corp1, titlu2, corp2, ...]
    parts = _re.split(r'\*\*([^*]+)\*\*', text)
    titles = parts[1::2]   # pozitii impare = titluri
    bodies = parts[2::2]   # pozitii pare incepand de la 2 = corpuri
    if not titles:
        st.markdown(text)
        return
    for idx, (title, body) in enumerate(zip(titles, bodies)):
        bg, border = _CARD_COLORS[idx % len(_CARD_COLORS)]
        st.markdown(
            f"<div style='background:{bg};border-left:4px solid {border};"
            f"border-radius:6px;padding:12px 16px;margin-bottom:8px'>"
            f"<p style='margin:0 0 6px;font-weight:700;color:{border}'>{title}</p>"
            f"<span style='font-size:0.9rem;white-space:pre-wrap'>{body}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )


@st.cache_data(ttl=300, show_spinner=False)
def _groq_interpret(context: str, tab_name: str) -> str:
    """Apeleaza Groq API pentru interpretare financiara FP&A."""
    try:
        import requests as _req
        _key   = _os_env.getenv("GROQ_API_KEY", "")
        _model = _os_env.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        if not _key:
            return "GROQ_API_KEY nu este configurat in .env."
        _tab_instr = _TAB_INSTRUCTIONS.get(tab_name, "Ofera o interpretare detaliata si actionabila.")
        _user = (
            f"=== DATE FINANCIARE ===\n{context}\n\n"
            f"=== SARCINA TA ===\n{_tab_instr}"
        )
        _r = _req.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {_key}",
                "Content-Type":  "application/json",
            },
            json={
                "model":       _model,
                "messages":    [
                    {"role": "system", "content": _SYSTEM_FPA},
                    {"role": "user",   "content": _user},
                ],
                "max_tokens":  650,
                "temperature": 0.25,
            },
            timeout=30,
        )
        _r.raise_for_status()
        return _r.json()["choices"][0]["message"]["content"].strip()
    except Exception as _exc:
        return f"Interpretare AI indisponibila momentan: {_exc}"


def _ai_expander(context: str, tab_name: str) -> None:
    """Interpretare Groq — generată LA CERERE (buton), nu automat.

    Lazy pe buton: pagina se încarcă instant, apelul AI se face doar la click,
    iar rezultatul e cache-uit în session_state. Cache-ul se invalidează automat
    când se schimbă contextul (alt scenariu / alte filtre), prin hash-ul lui.
    """
    import hashlib
    st.divider()
    st.markdown(
        "<p style='font-size:0.8rem;color:#6c757d;margin-bottom:6px;'>🤖 Interpretare AI — analist FP&A</p>",
        unsafe_allow_html=True,
    )
    _ctx_hash = hashlib.md5((context or "").encode("utf-8")).hexdigest()[:8]
    _rkey = f"_ai_result_{tab_name}"
    _hkey = f"_ai_hash_{tab_name}"
    if st.session_state.get(_hkey) != _ctx_hash:
        st.session_state.pop(_rkey, None)  # context schimbat → invalidează
    if st.button("Generează interpretare AI", key=f"_ai_btn_{tab_name}"):
        with st.spinner("Se genereaza analiza AI..."):
            st.session_state[_rkey] = _groq_interpret(context, tab_name)
            st.session_state[_hkey] = _ctx_hash
    if st.session_state.get(_rkey):
        _render_ai_sections(st.session_state[_rkey])
    else:
        st.caption("Apasă butonul pentru o interpretare AI a datelor de mai sus.")


# ── Scenario helpers ───────────────────────────────────────────────────────────
def _stype(code: str) -> str:
    code = str(code).upper().strip()
    if code.startswith("RF"):
        return "RF"
    for t in ["RF", "BDG", "ACT", "SP"]:
        if code.startswith(t + "_"):
            return t
    return "OTHER"

def _rf_key(code: str) -> tuple[int, int] | None:
    code = str(code).upper().strip()
    patterns = [
        r"^RF(\d{1,2})_(\d{4})$",
        r"^RF_(\d{1,2})_(\d{4})$",
        r"^RF_(\d{2})(\d{4})$",
        r"^RF(\d{2})(\d{4})$",
    ]
    for pattern in patterns:
        match = re.match(pattern, code)
        if match:
            month = int(match.group(1))
            year = int(match.group(2))
            if 1 <= month <= 12:
                return (year, month)
    return None

def _year_from_code(code: str) -> str | None:
    for part in reversed(code.split("_")):
        if len(part) == 4 and part.isdigit():
            return part
        if len(part) == 6 and part.isdigit():
            return part[2:]
    return None

def _get_references(active_code: str, all_codes: set) -> dict:
    stype = _stype(active_code)
    year  = _year_from_code(active_code)
    budget_ref = None
    prev_rf_ref = None
    if year:
        candidate = f"BDG_{year}"
        if candidate in all_codes and candidate != active_code:
            budget_ref = candidate
    rf_codes = [c for c in all_codes if _rf_key(c) and c != active_code]
    if rf_codes:
        active_rf_key = _rf_key(active_code)
        if stype == "RF" and active_rf_key:
            previous = [c for c in rf_codes if _rf_key(c) < active_rf_key]
            prev_rf_ref = max(previous, key=_rf_key) if previous else None
        elif stype == "BDG" and year:
            year_matched = [c for c in rf_codes if _rf_key(c)[0] == int(year)]
            prev_rf_ref = max(year_matched or rf_codes, key=_rf_key)
        else:
            prev_rf_ref = max(rf_codes, key=_rf_key)
    return {"budget_ref": budget_ref, "prev_rf_ref": prev_rf_ref, "stype": stype, "year": year}

def _traffic_light(
    var_pct: float | None,
    warn: float,
    bad: float,
    var_abs: float = 0.0,
    warn_abs: float = 0.0,
    bad_abs: float = 0.0,
) -> str:
    """Traffic light cu materialitate combinata.
    Semnalizeaza doar cand AMBELE praguri (% si valoare absoluta) sunt depasite.
    Daca bad_abs == 0, functioneaza in modul clasic (doar %).
    """
    abs_v   = abs(var_abs)
    use_mat = bad_abs > 0

    if var_pct is None or pd.isna(var_pct):
        if abs_v == 0:
            return "N/A"
        if use_mat:
            if abs_v >= bad_abs:  return "Critic"
            if abs_v >= warn_abs: return "Atentie"
            return "N/A"
        return "Critic"

    abs_p = abs(var_pct)

    def _exceeds(pct_thr: float, abs_thr: float) -> bool:
        return abs_p >= pct_thr and (not use_mat or abs_v >= abs_thr)

    if var_pct < 0:  # directie nefavorabila
        if _exceeds(bad, bad_abs):   return "Critic"
        if _exceeds(warn, warn_abs): return "Atentie"
        return "OK"
    else:  # favorabil — abatere pozitiva foarte mare tot merita atentie
        if _exceeds(bad, bad_abs):   return "Atentie"
        return "OK"


def _safe_pct(num: float, denom: float) -> float | None:
    if denom == 0 or pd.isna(denom):
        return None
    return num / abs(denom) * 100

# ── TITLU ───────────────────────────────────────────────────────────────────────
page_header(
    "Analiza Abaterilor",
    scenario=st.session_state.get("active_scenario") or "---",
)

# ── TOGGLE PREVIZUALIZARE DRAFT ──────────────────────────────────────────────────
_preview_draft = st.toggle(
    "Previzualizare draft (include scenarii nepublicate)",
    value=False,
    key="ab_preview_draft",
)

# ── SELECTIE SCENARIU ────────────────────────────────────────────────────────────
if _preview_draft:
    scenarios_df = get_scenarios_including_drafts()
    # Construim labeluri cu sufixul [DRAFT] pentru scenariile nepublicate
    _draft_codes = set()
    if "is_draft_only" in scenarios_df.columns:
        _draft_codes = set(
            scenarios_df.loc[scenarios_df["is_draft_only"] == 1, "scenario_code"].tolist()
        )
    _all_sc_codes = sorted(scenarios_df["scenario_code"].dropna().tolist()) if not scenarios_df.empty else []
    # Label-uri afisate in selectbox (cod + sufixul [DRAFT] daca e cazul)
    _sc_labels = [f"{c} [DRAFT]" if c in _draft_codes else c for c in _all_sc_codes]
    _label_to_code = dict(zip(_sc_labels, _all_sc_codes))
else:
    scenarios_df  = get_published_scenarios()
    _all_sc_codes = sorted(scenarios_df["scenario_code"].dropna().tolist()) if not scenarios_df.empty else []
    _sc_labels    = _all_sc_codes
    _draft_codes  = set()
    _label_to_code = dict(zip(_all_sc_codes, _all_sc_codes))

if not _all_sc_codes:
    st.warning("Nu exista scenarii disponibile in baza de date.")
    st.stop()

_ss_sc = (
    st.session_state.get("active_rf")
    or st.session_state.get("active_bdg")
    or st.session_state.get("active_scenario")
    or ""
)
# Cautam indexul in lista de labeluri (poate contine sufixul [DRAFT])
_sc_default_label = next(
    (lbl for lbl, code in _label_to_code.items() if code == _ss_sc),
    _sc_labels[0] if _sc_labels else "",
)
_sc_default_idx = _sc_labels.index(_sc_default_label) if _sc_default_label in _sc_labels else 0

_active_label = st.selectbox(
    "Scenariu",
    _sc_labels,
    index=_sc_default_idx,
    key="ab_active_scenario",
)
active_scenario = _label_to_code.get(_active_label, _active_label)
st.session_state["active_scenario"] = active_scenario

# Banner informativ cand suntem in modul draft
if _preview_draft and active_scenario in _draft_codes:
    st.info(
        f"**{active_scenario} — DRAFT nepublicat.** "
        "Datele provin din ForecastDraft (prognoza generata, neaprobata inca). "
        "Mergi la **Workflow Aprobare** pentru a publica.",
        icon="ℹ️",
    )

# ── AUTO-REZOLVARE REFERINTE ─────────────────────────────────────────────────────
all_codes         = set(_all_sc_codes)
refs              = _get_references(active_scenario, all_codes)
_auto_budget_ref  = refs["budget_ref"]
_auto_prev_rf_ref = refs["prev_rf_ref"]
stype             = refs["stype"]
year_str          = refs["year"]

def _find_act_scenario(codes: set) -> str | None:
    act_codes = sorted([c for c in codes if _stype(c) == "ACT"])
    return act_codes[-1] if act_codes else None

def _find_prior_year_bdg(codes: set, yr_str: str | None) -> str | None:
    if not yr_str:
        return None
    try:
        prev_yr = int(yr_str) - 1
    except ValueError:
        return None
    cands = [c for c in codes if _stype(c) == "BDG" and _year_from_code(c) == str(prev_yr)]
    return cands[-1] if cands else None

def _find_prior_act_scenario(codes: set, active: str) -> str | None:
    active_yr = _year_from_code(active)
    act_codes = sorted([c for c in codes if _stype(c) == "ACT" and c != active])
    if active_yr:
        yr_match = [c for c in act_codes if _year_from_code(c) == str(int(active_yr) - 1)]
        if yr_match:
            return yr_match[-1]
    return act_codes[-1] if act_codes else None

_act_scenario = _find_act_scenario(all_codes)
_prior_bdg    = _find_prior_year_bdg(all_codes, year_str)
_prior_act    = _find_prior_act_scenario(all_codes, active_scenario)

# ── TIP COMPARATIE — dinamic dupa tipul scenariului ──────────────────────────────
def _cmp_options_for(st_type: str) -> list[str]:
    if st_type == "ACT":
        return ["Actuale vs Buget", "Actuale vs Actuale An Anterior", "Personalizat"]
    elif st_type == "RF":
        return ["RF vs Buget", "RF vs RF Anterior", "RF vs Actuale", "Personalizat"]
    elif st_type == "BDG":
        return ["Buget vs Actuale", "Buget vs An Anterior", "Personalizat"]
    else:
        return ["Personalizat"]

_cmp_opts = _cmp_options_for(stype)
if st.session_state.get("_ab_cmp_opts_last") != _cmp_opts:
    st.session_state["var_cmp_type"] = _cmp_opts[0]
    st.session_state["_ab_cmp_opts_last"] = _cmp_opts

cmp_type = st.radio("Tip comparatie", _cmp_opts, horizontal=True, key="var_cmp_type")

if cmp_type in ("RF vs Buget", "Actuale vs Buget"):
    scenario_a = active_scenario
    scenario_b = _auto_budget_ref
elif cmp_type == "RF vs RF Anterior":
    scenario_a = active_scenario
    scenario_b = _auto_prev_rf_ref
elif cmp_type in ("RF vs Actuale", "Buget vs Actuale"):
    scenario_a = active_scenario
    scenario_b = _act_scenario
elif cmp_type == "Buget vs An Anterior":
    scenario_a = active_scenario
    scenario_b = _prior_bdg
elif cmp_type == "Actuale vs Actuale An Anterior":
    scenario_a = active_scenario
    scenario_b = _prior_act
else:  # Personalizat
    _cc = st.columns(2)
    with _cc[0]:
        scenario_a = st.selectbox(
            "Scenariu A", _all_sc_codes,
            index=_all_sc_codes.index(active_scenario) if active_scenario in _all_sc_codes else 0,
            key="var_cmp_a",
        )
    with _cc[1]:
        _b_def = _auto_budget_ref or (_all_sc_codes[0] if _all_sc_codes else None)
        _b_idx = _all_sc_codes.index(_b_def) if _b_def and _b_def in _all_sc_codes else 0
        scenario_b = st.selectbox("Scenariu B (referinta)", _all_sc_codes, index=_b_idx, key="var_cmp_b")

_ref_label = scenario_b or "---"
budget_ref  = scenario_b if cmp_type in ("RF vs Buget", "Actuale vs Buget", "Buget vs An Anterior", "Personalizat") else _auto_budget_ref
prev_rf_ref = scenario_b if cmp_type == "RF vs RF Anterior" else _auto_prev_rf_ref

# ── INCARCARE DATE ───────────────────────────────────────────────────────────────
_load_codes: set = {c for c in [scenario_a, scenario_b] if c}

# Actuale: necesare doar pentru tipurile de comparatie cu actuale sau tab An/An
_need_actuals = cmp_type in ("RF vs Actuale", "Buget vs Actuale", "Actuale vs Actuale An Anterior")
with st.spinner(f"Se incarca {scenario_a} vs {_ref_label} ..."):
    # In modul draft folosim get_fact_multi care include overlay-ul ForecastDraft
    # (fallback automat pentru scenariile fara FinanceFact rows)
    _load_fn = get_fact_multi if _preview_draft else get_fact_only
    fact_df    = _load_fn(tuple(sorted(_load_codes))) if _load_codes else pd.DataFrame()
    actuals_df = get_actuals() if _need_actuals else pd.DataFrame()
    accounts_df    = get_dim_accounts()
    entities_df    = get_dim_entities()
    departments_df = get_dim_departments()
    coverages_df   = get_dim_coverages()
    segments_df    = get_dim_segments()
    products_df    = get_dim_products()
    account_lookup      = build_dim_lookup(accounts_df, "account_id", "account_name")
    account_type_lookup = (
        build_dim_lookup(accounts_df, "account_id", "account_type")
        if "account_type" in accounts_df.columns else {}
    )
    entity_lookup       = build_dim_lookup(entities_df, "entity_id", "entity_name")
    dept_lookup    = build_dim_lookup(departments_df, "department_id", "department_name")
    cov_lookup     = build_dim_lookup(coverages_df, "coverage_id", "coverage_name")
    seg_lookup     = build_dim_lookup(segments_df, "segment_id", "segment_name")
    prod_lookup    = build_dim_lookup(products_df, "product_id", "product_name")

def _is_expense(acc_id) -> bool:
    """True for expense/cost accounts — positive var = overspend = unfavorable."""
    atype = str(account_type_lookup.get(acc_id, "")).upper()
    return any(t in atype for t in ("EXP", "COST", "OPEX", "CHARGE"))


def _favorable_var(var: float, acc_id) -> bool:
    """True if the variance is favorable, applying account-type sign convention."""
    return var <= 0 if _is_expense(acc_id) else var >= 0


# ── IERARHIE CONTURI ─────────────────────────────────────────────────────────────
def _build_hier_opts(hier_df, acc_lookup: dict) -> list[dict]:
    if hier_df.empty:
        return []
    needed = {"node_id", "parent_id", "node_name", "level_number", "is_leaf"}
    if not needed.issubset(hier_df.columns):
        return []
    children: dict = {}
    for _, row in hier_df.iterrows():
        children.setdefault(row["parent_id"], []).append(row["node_id"])
    nodes = {row["node_id"]: row for _, row in hier_df.iterrows()}
    name_to_id = {v: k for k, v in acc_lookup.items()}
    def leaf_accounts(nid) -> list:
        row = nodes.get(nid)
        if row is None:
            return []
        if bool(row["is_leaf"]):
            if nid in acc_lookup:
                return [nid]
            matched = name_to_id.get(str(row["node_name"]))
            return [matched] if matched else []
        result = []
        for cid in children.get(nid, []):
            result.extend(leaf_accounts(cid))
        return result
    all_ids = set(nodes.keys())
    roots = [nid for nid, row in nodes.items()
             if row["parent_id"] not in all_ids or pd.isna(row["parent_id"])]
    result = []
    def walk(nid, depth=0):
        row = nodes.get(nid)
        if row is None:
            return
        ids = leaf_accounts(nid)
        result.append({"label": f"{'  ' * depth}{row['node_name']}", "ids": ids})
        for cid in children.get(nid, []):
            walk(cid, depth + 1)
    for r in roots:
        walk(r)
    return result

_hier_raw      = get_dim_hierarchy("account")
_acc_hier_opts: list[dict] = []
try:
    _acc_hier_opts = _build_hier_opts(_hier_raw, account_lookup)
except Exception:
    _acc_hier_opts = []

# ── ANI FISCALI ───────────────────────────────────────────────────────────────────
def _available_years(df: pd.DataFrame, code: str) -> list[int]:
    if df.empty or "fiscal_year" not in df.columns:
        return []
    sc_df = df[df["scenario_code"] == code]
    return sorted(sc_df["fiscal_year"].dropna().unique().astype(int).tolist()) if not sc_df.empty else []

available_years = _available_years(fact_df, active_scenario)
if not available_years:
    try:
        available_years = [int(year_str)] if year_str else [2025]
    except Exception:
        available_years = [2025]

_rf_vs_rf_mode = (cmp_type == "RF vs RF Anterior")
def _derive_fy(sc_b, sc_a) -> int | None:
    yr = _year_from_code(sc_b) if sc_b else None
    if not yr:
        yr = _year_from_code(sc_a) if sc_a else None
    try:
        return int(yr) if yr else None
    except (ValueError, TypeError):
        return None

_derived_fy = None if _rf_vs_rf_mode else _derive_fy(scenario_b, scenario_a)
if st.session_state.get("_ab_prev_sc_b") != scenario_b:
    if _derived_fy and _derived_fy in available_years:
        st.session_state["ab_year"] = _derived_fy
    st.session_state["_ab_prev_sc_b"] = scenario_b

# ── FILTRE ────────────────────────────────────────────────────────────────────────
from database.hierarchy import (
    build_hierarchy_options, normalize_hierarchy_df,
    build_hierarchy_options_from_raw, build_hierarchy_options_from_names,
)
try: _hier_ent_raw_flt = get_dim_hierarchy("entity")
except Exception: _hier_ent_raw_flt = pd.DataFrame()
try: _hier_acc_norm  = normalize_hierarchy_df(get_dim_hierarchy("account"))
except Exception: _hier_acc_norm = pd.DataFrame()
try: _hier_cov_norm  = normalize_hierarchy_df(get_dim_hierarchy("coverage"))
except Exception: _hier_cov_norm = pd.DataFrame()
try: _hier_dept_norm = normalize_hierarchy_df(get_dim_hierarchy("department"))
except Exception: _hier_dept_norm = pd.DataFrame()
try: _hier_prod_norm = normalize_hierarchy_df(get_dim_hierarchy("product"))
except Exception: _hier_prod_norm = pd.DataFrame()
try: _hier_seg_norm  = normalize_hierarchy_df(get_dim_hierarchy("segment"))
except Exception: _hier_seg_norm  = pd.DataFrame()

def _hier_opts_safe(hdf, dim_df, id_col, name_col):
    opts = build_hierarchy_options(hdf, dim_df, id_col, name_col, add_all=True)
    if len(opts) <= 1 and not dim_df.empty:
        opts = build_hierarchy_options_from_names(dim_df, id_col, name_col, add_all=True)
    return opts

def _sel(opts, label, key):
    labels = [o["label"] for o in opts]
    chosen = st.selectbox(label, labels, key=key)
    return next((o for o in opts if o["label"] == chosen), opts[0])

_ent_hier_opts_flt = build_hierarchy_options_from_raw(
    _hier_ent_raw_flt, entities_df, "entity_id", "entity_name", group_level=4, add_all=True,
)
if len(_ent_hier_opts_flt) <= 1 and not entities_df.empty:
    _ent_hier_opts_flt = build_hierarchy_options_from_names(entities_df, "entity_id", "entity_name", add_all=True)

with st.expander("Filtre dimensionale si temporale", expanded=False):
    _flt_c1, _flt_c2, _flt_c3 = st.columns(3)
    _flt_c4, _flt_c5, _flt_c6 = st.columns(3)
    with _flt_c1:
        _ent_sel = _sel(_ent_hier_opts_flt, "Entitate", "ab_entity"); ent_ids = _ent_sel["ids"]
    with _flt_c2:
        _cov_sel = _sel(_hier_opts_safe(_hier_cov_norm, coverages_df, "coverage_id", "coverage_name"), "Acoperire", "ab_cov"); cov_ids = _cov_sel["ids"]
    with _flt_c3:
        _dept_sel = _sel(_hier_opts_safe(_hier_dept_norm, departments_df, "department_id", "department_name"), "Departament", "ab_dept"); dept_ids = _dept_sel["ids"]
    with _flt_c4:
        _seg_opts_f = _hier_opts_safe(_hier_seg_norm, segments_df, "segment_id", "segment_name") if not segments_df.empty else [{"label": "Toate", "ids": None}]
        _seg_sel = _sel(_seg_opts_f, "Segment", "ab_seg"); seg_ids = _seg_sel["ids"]
    with _flt_c5:
        _prod_opts_f = _hier_opts_safe(_hier_prod_norm, products_df, "product_id", "product_name") if not products_df.empty else [{"label": "Toate", "ids": None}]
        _prod_sel = _sel(_prod_opts_f, "Produs", "ab_prod"); prod_ids = _prod_sel["ids"]
    with _flt_c6:
        _acc_sel = _sel(_hier_opts_safe(_hier_acc_norm, accounts_df, "account_id", "account_name"), "Cont", "ab_acc_flt"); acc_ids = _acc_sel["ids"]
    st.divider()
    _flt_t1, _flt_t2 = st.columns(2)
    with _flt_t1:
        _avail_p = sorted(fact_df["period_id"].dropna().unique().astype(int).tolist()) if not fact_df.empty and "period_id" in fact_df.columns else list(range(1, 13))
        if len(_avail_p) >= 2:
            period_cutoff = st.select_slider("Pana la luna", options=_avail_p, value=max(_avail_p),
                                             format_func=lambda p: MONTH_NAMES_RO.get(int(p), f"Luna {p}"), key="ab_period_cutoff")
        else:
            period_cutoff = _avail_p[0] if _avail_p else None
    with _flt_t2:
        if _rf_vs_rf_mode:
            _fy_str = st.selectbox("An fiscal", ["Toti"] + [str(y) for y in available_years], index=0, key="ab_year_rf")
            fiscal_year = None if _fy_str == "Toti" else int(_fy_str)
        else:
            _fy_idx = available_years.index(_derived_fy) if _derived_fy and _derived_fy in available_years else len(available_years) - 1
            fiscal_year = st.selectbox("An fiscal", available_years, index=_fy_idx, key="ab_year",
                                       help=f"Derivat din {scenario_b or scenario_a}")

_MATERIALITY_PROFILES: dict[str, dict | None] = {
    "Strict — Prezentare Board":  {"warn_pct": 3,  "bad_pct": 8,  "warn_abs": 50_000,    "bad_abs": 200_000},
    "Standard — Analiza curenta": {"warn_pct": 5,  "bad_pct": 15, "warn_abs": 100_000,   "bad_abs": 500_000},
    "Relaxat — Monitorizare":     {"warn_pct": 10, "bad_pct": 25, "warn_abs": 250_000,   "bad_abs": 1_000_000},
    "Personalizat":               None,
}
_prof_names = list(_MATERIALITY_PROFILES.keys())
_prof_sel = st.selectbox(
    "Profil materialitate",
    _prof_names,
    index=1,
    key="ab_materiality_profile",
    help=(
        "Semnalele (Atentie/Critic) apar DOAR daca sunt depasite simultan "
        "pragul procentual SI cel de valoare absoluta. "
        "Elimina zgomotul de la conturi mici."
    ),
)
if _prof_sel == "Personalizat":
    _tc = st.columns(4)
    with _tc[0]:
        warn_threshold     = st.number_input("Atentie %",       1,  50,    5, key="ab_warn")
    with _tc[1]:
        bad_threshold      = st.number_input("Critic %",        1,  50,   15, key="ab_bad")
    with _tc[2]:
        warn_abs_threshold = st.number_input("Atentie val.min", 0, 10_000_000, 100_000,
                                             step=10_000, key="ab_warn_abs")
    with _tc[3]:
        bad_abs_threshold  = st.number_input("Critic val.min",  0, 10_000_000, 500_000,
                                             step=10_000, key="ab_bad_abs")
else:
    _prof              = _MATERIALITY_PROFILES[_prof_sel]
    warn_threshold     = _prof["warn_pct"]
    bad_threshold      = _prof["bad_pct"]
    warn_abs_threshold = _prof["warn_abs"]
    bad_abs_threshold  = _prof["bad_abs"]
    st.caption(
        f"**{_prof_sel}** — "
        f"Atentie: >{warn_threshold}% **SI** >{warn_abs_threshold:,.0f} | "
        f"Critic: >{bad_threshold}% **SI** >{bad_abs_threshold:,.0f}"
    )

st.divider()
_fy_label = f"AF{fiscal_year}" if fiscal_year else "Toti anii"
st.caption(f"**{scenario_a}** vs **{_ref_label}**   |   {_fy_label}" + (
    f"   |   pana la {MONTH_NAMES_RO.get(int(period_cutoff), f'Luna {period_cutoff}')}" if period_cutoff is not None else ""
))

# ── HELPERS ───────────────────────────────────────────────────────────────────────
def _filter_dim(df: pd.DataFrame, col: str, ids) -> pd.DataFrame:
    if ids is None or df.empty or col not in df.columns:
        return df
    return df[df[col].isin(ids)]

def _apply_filters(df: pd.DataFrame, yr: int | None = None) -> pd.DataFrame:
    if df.empty:
        return df
    df = _filter_dim(df, "entity_id",     ent_ids)
    df = _filter_dim(df, "coverage_id",   cov_ids)
    df = _filter_dim(df, "department_id", dept_ids)
    df = _filter_dim(df, "segment_id",    seg_ids)
    df = _filter_dim(df, "product_id",    prod_ids)
    df = _filter_dim(df, "account_id",    acc_ids)
    _fy = yr if yr is not None else fiscal_year
    if _fy is not None and "fiscal_year" in df.columns:
        df = df[df["fiscal_year"] == _fy]
    return df.copy()

def _sum_by_account(df: pd.DataFrame, out_col: str) -> pd.DataFrame:
    _col = "mtd_rpt_amount" if "mtd_rpt_amount" in df.columns else "ytd_rpt_amount"
    if df.empty or "account_id" not in df.columns or _col not in df.columns:
        return pd.DataFrame(columns=["account_id", out_col])
    return df.groupby("account_id", dropna=False)[_col].sum().reset_index().rename(columns={_col: out_col})

_ALL_DIM_COLS = ["entity_id", "department_id", "coverage_id", "account_id", "segment_id", "product_id"]

def _sum_by_dims(df: pd.DataFrame, out_col: str) -> pd.DataFrame:
    _col = "mtd_rpt_amount" if "mtd_rpt_amount" in df.columns else "ytd_rpt_amount"
    grp = [c for c in _ALL_DIM_COLS if c in df.columns]
    if df.empty or not grp or _col not in df.columns:
        return pd.DataFrame(columns=grp + [out_col])
    return df.groupby(grp, dropna=False)[_col].sum().reset_index().rename(columns={_col: out_col})

def _sum_by_period(df: pd.DataFrame, out_col: str) -> pd.DataFrame:
    if df.empty or "period_id" not in df.columns or "ytd_rpt_amount" not in df.columns:
        return pd.DataFrame(columns=["period_id", out_col])
    return df.groupby("period_id", dropna=False)["ytd_rpt_amount"].sum().reset_index().rename(columns={"ytd_rpt_amount": out_col})

# ── DATE FILTRATE ─────────────────────────────────────────────────────────────────
act_sc = _apply_filters(fact_df[fact_df["scenario_code"] == scenario_a]) if scenario_a and not fact_df.empty else pd.DataFrame()

# Referința (scenario_b): dacă anul selectat NU există în datele ei (ex. ACT_2026 vs
# ACT_2025), filtrăm pe ANUL EI propriu → comparație an-peste-an, nu referință goală.
_b_raw = fact_df[fact_df["scenario_code"] == scenario_b] if scenario_b and not fact_df.empty else pd.DataFrame()
_b_fy = fiscal_year
_ab_is_yoy = False
if fiscal_year is not None and not _b_raw.empty and "fiscal_year" in _b_raw.columns:
    _b_years = set(_b_raw["fiscal_year"].dropna().astype(int).tolist())
    if fiscal_year not in _b_years and _b_years:
        try:
            _bc = _year_from_code(scenario_b)
            _bc = int(_bc) if _bc else None
        except (ValueError, TypeError):
            _bc = None
        _b_fy = _bc if (_bc in _b_years) else max(_b_years)
        _ab_is_yoy = True
bdg_sc = _apply_filters(_b_raw, yr=_b_fy) if not _b_raw.empty else pd.DataFrame()
act_df = _apply_filters(actuals_df) if not actuals_df.empty else pd.DataFrame()

if _ab_is_yoy:
    st.caption(
        f"ℹ️ Comparație an-peste-an: **{scenario_a}** (AF{fiscal_year}) "
        f"vs **{scenario_b}** (AF{_b_fy}) — fiecare scenariu pe anul său."
    )

_mtd_col = "mtd_rpt_amount" if "mtd_rpt_amount" in (act_sc.columns if not act_sc.empty else []) else "ytd_rpt_amount"

if period_cutoff is not None:
    if not act_sc.empty and "period_id" in act_sc.columns:
        act_sc = act_sc[act_sc["period_id"] <= period_cutoff].copy()
    if not bdg_sc.empty and "period_id" in bdg_sc.columns:
        bdg_sc = bdg_sc[bdg_sc["period_id"] <= period_cutoff].copy()

# ── HELPERS IERARHIE ─────────────────────────────────────────────────────────────
def _opt_depth(label: str) -> int:
    return (len(label) - len(label.lstrip(" "))) // 2

def _pick_two_levels(opts: list[dict]) -> list[dict]:
    return _pick_n_levels(opts, n=2)


def _pick_n_levels(opts: list[dict], n: int = 3) -> list[dict]:
    """Returneaza n niveluri din ierarhie, incepand de la primul nivel cu grupuri."""
    from collections import defaultdict as _dd
    valid = [o for o in opts if o.get("ids") is not None]
    by_depth: dict[int, list] = _dd(list)
    for o in valid:
        by_depth[_opt_depth(o["label"])].append(o)
    depths = sorted(by_depth.keys())
    parent_depth = None
    for d in depths:
        if sum(1 for o in by_depth[d] if len(o["ids"]) > 1) >= 2:
            parent_depth = d
            break
    if parent_depth is None:
        return []
    parent_idx = depths.index(parent_depth)
    selected_depths = depths[parent_idx: parent_idx + n]
    result = []
    for o in valid:
        d = _opt_depth(o["label"])
        if d in selected_depths:
            lvl = selected_depths.index(d)
            result.append({**o, "_depth": lvl, "_is_parent": (lvl == 0)})
    return result

# ── TABS ──────────────────────────────────────────────────────────────────────────
tab_abatere, tab_context, tab_detalii = st.tabs([
    "Abateri",
    "Context & Evolutie",
    "Detalii",
])

with tab_abatere:
    if bdg_sc.empty:
        st.warning(f"Nu exista date pentru scenariul referinta ({_ref_label}).")
    else:
        fc_acc = _sum_by_account(act_sc, "fc_ytd")
        bg_acc = _sum_by_account(bdg_sc, "bdg_ytd")

        merged = fc_acc.merge(bg_acc, on="account_id", how="outer").fillna(0)
        merged["var"]     = merged["fc_ytd"] - merged["bdg_ytd"]
        merged["var_pct"] = merged.apply(lambda r: _safe_pct(r["var"], r["bdg_ytd"]), axis=1)
        merged["label"]   = merged["account_id"].map(account_lookup).fillna(merged["account_id"].astype(str))
        merged["tl"]      = merged.apply(
            lambda r: _traffic_light(
                -r["var_pct"] if _is_expense(r["account_id"]) and r["var_pct"] is not None else r["var_pct"],
                warn_threshold, bad_threshold, r["var"],
                warn_abs_threshold, bad_abs_threshold,
            ), axis=1
        )

        # ── KPIs ──────────────────────────────────────────────────────────────
        tot_fc  = float(merged["fc_ytd"].sum())
        tot_bdg = float(merged["bdg_ytd"].sum())
        tot_var = tot_fc - tot_bdg
        tot_var_pct = _safe_pct(tot_var, tot_bdg) or 0
        # Achievement split: venituri vs cheltuieli
        _inc_mask  = ~merged["account_id"].map(_is_expense)
        _exp_mask  =  merged["account_id"].map(_is_expense)
        _inc_fc  = float(merged.loc[_inc_mask, "fc_ytd"].sum())
        _inc_bdg = float(merged.loc[_inc_mask, "bdg_ytd"].sum())
        _exp_fc  = float(merged.loc[_exp_mask, "fc_ytd"].sum())
        _exp_bdg = float(merged.loc[_exp_mask, "bdg_ytd"].sum())
        _ach_inc = (_inc_fc / _inc_bdg * 100) if _inc_bdg != 0 else None
        _ach_exp = (_exp_fc / _exp_bdg * 100) if _exp_bdg != 0 else None
        # account_type-aware favorable/adverse counts
        n_fav     = int(merged.apply(
            lambda r: _favorable_var(r["var"], r["account_id"]) and r["var"] != 0, axis=1
        ).sum())
        n_adverse = int(merged.apply(
            lambda r: not _favorable_var(r["var"], r["account_id"]) and r["var"] != 0, axis=1
        ).sum())

        # Rand 1: valori absolute YTD + abatere
        kc1 = st.columns(3)
        with kc1[0]:
            kpi_card(
                "Prognoza cumulata",
                fmt_fin(tot_fc, unit="M"),
                help_text=f"{scenario_a or active_scenario}",
            )
        with kc1[1]:
            kpi_card(
                f"Plan cumulat ({_ref_label})",
                fmt_fin(tot_bdg, unit="M"),
                accent="gold",
            )
        with kc1[2]:
            kpi_card(
                "Abatere neta cumulata",
                fmt_fin(tot_var, unit="M"),
                delta=fmt_pct(tot_var_pct),
                delta_positive=(tot_var >= 0),
                accent="pos" if tot_var >= 0 else "neg",
            )

        # Rand 2: realizare venituri | absorbtie cheltuieli | linii fav/nefav
        kc2 = st.columns(3)
        with kc2[0]:
            _inc_delta = (
                f"{_ach_inc - 100:+.1f} pp vs tinta"
                if _ach_inc is not None else ""
            )
            kpi_card(
                "Realizare Venituri",
                f"{_ach_inc:.1f}%" if _ach_inc is not None else "—",
                delta=_inc_delta,
                delta_positive=(_ach_inc >= 100) if _ach_inc is not None else None,
                accent="pos" if _ach_inc and _ach_inc >= 100 else "neg",
                help_text="Venituri prognoza / plan. Tinta: >= 100%",
            )
        with kc2[1]:
            _exp_delta = (
                f"{_ach_exp - 100:+.1f} pp vs tinta"
                if _ach_exp is not None else ""
            )
            kpi_card(
                "Absorbtie Cheltuieli",
                f"{_ach_exp:.1f}%" if _ach_exp is not None else "—",
                delta=_exp_delta,
                delta_positive=(_ach_exp <= 100) if _ach_exp is not None else None,
                accent="pos" if _ach_exp and _ach_exp <= 100 else "neg",
                help_text="Cheltuieli prognoza / plan. Tinta: <= 100% (sub-absorbtie = bine)",
            )
        with kc2[2]:
            kpi_card(
                "Linii favorabile",
                f"{n_fav} / {n_fav + n_adverse}",
                delta=f"{n_adverse} nefavorabile",
                delta_positive=(n_fav >= n_adverse),
                accent="pos" if n_fav >= n_adverse else "neg",
                help_text="Nr. conturi cu abatere favorabila vs total (logica tip cont aplicata)",
            )

        st.markdown("---")

        # Waterfall/bridge chart: Plan -> driveri -> Forecast
        _WF_N = 5  # nr driveri per directie
        merged["var_fav_signed"] = merged.apply(
            lambda r: r["var"] if not _is_expense(r["account_id"]) else -r["var"], axis=1
        )
        _wf_fav_df   = merged[merged["var_fav_signed"] > 0].nlargest(_WF_N, "var_fav_signed")
        _wf_unf_df   = merged[merged["var_fav_signed"] < 0].nsmallest(_WF_N, "var_fav_signed")
        _wf_fav_rest = merged[
            (merged["var_fav_signed"] > 0) & (~merged.index.isin(_wf_fav_df.index))
        ]["var"].sum()
        _wf_unf_rest = merged[
            (merged["var_fav_signed"] < 0) & (~merged.index.isin(_wf_unf_df.index))
        ]["var"].sum()
        _n_fav_rest  = int((merged["var_fav_signed"] > 0).sum()) - len(_wf_fav_df)
        _n_unf_rest  = int((merged["var_fav_signed"] < 0).sum()) - len(_wf_unf_df)
        # Construct waterfall items (actual var values so bridge adds up)
        _wf_labels   = [f"{_ref_label}"]
        _wf_y        = [tot_bdg]
        _wf_measures = ["absolute"]
        _wf_colors   = [C_NAVY]
        for _, _r in _wf_fav_df.iterrows():
            _wf_labels.append(_r["label"])
            _wf_y.append(_r["var"])
            _wf_measures.append("relative")
            _wf_colors.append(CHART_POS if _r["var"] > 0 else CHART_NEG)
        if _n_fav_rest > 0:
            _wf_labels.append(f"Alte favorabile ({_n_fav_rest})")
            _wf_y.append(_wf_fav_rest)
            _wf_measures.append("relative")
            _wf_colors.append(CHART_POS if _wf_fav_rest > 0 else CHART_NEG)
        for _, _r in _wf_unf_df.iterrows():
            _wf_labels.append(_r["label"])
            _wf_y.append(_r["var"])
            _wf_measures.append("relative")
            _wf_colors.append(CHART_POS if _r["var"] > 0 else CHART_NEG)
        if _n_unf_rest > 0:
            _wf_labels.append(f"Alte nefavorabile ({_n_unf_rest})")
            _wf_y.append(_wf_unf_rest)
            _wf_measures.append("relative")
            _wf_colors.append(CHART_POS if _wf_unf_rest > 0 else CHART_NEG)
        _wf_labels.append(scenario_a or active_scenario)
        _wf_y.append(tot_fc)
        _wf_measures.append("total")
        _wf_colors.append(C_NAVY_MID)
        fig_wf = go.Figure(go.Waterfall(
            measure   = _wf_measures,
            x         = _wf_labels,
            y         = _wf_y,
            increasing  = {"marker": {"color": CHART_POS}},
            decreasing  = {"marker": {"color": CHART_NEG}},
            totals      = {"marker": {"color": C_NAVY}},
            connector   = {"line": {"color": "#adb5bd", "width": 1, "dash": "dot"}},
            text        = [f"{v:+,.0f}" if m == "relative" else "" for v, m in zip(_wf_y, _wf_measures)],
            textposition = "outside",
            hovertemplate = "%{x}<br>Valoare: %{y:+,.0f}<extra></extra>",
        ))
        apply_chart_layout(
            fig_wf,
            title=f"Descompunere Plan → Prognoza: {_ref_label} → {scenario_a or active_scenario}",
            height=420,
        )
        fig_wf.update_layout(showlegend=False)
        st.plotly_chart(fig_wf, use_container_width=True)

        # Top 15 abateri — grafic bare orizontale
        if not merged.empty:
            _top15 = merged.reindex(merged["var"].abs().nlargest(15).index).sort_values("var")
            _bar_colors15 = [
                CHART_POS if _favorable_var(v, aid) else CHART_NEG
                for v, aid in zip(_top15["var"], _top15["account_id"])
            ]
            _fig_top15 = go.Figure(go.Bar(
                x=_top15["var"],
                y=_top15["label"],
                orientation="h",
                marker_color=_bar_colors15,
                hovertemplate="%{y}<br>Abatere: %{x:+,.0f}<extra></extra>",
            ))
            _fig_top15.add_vline(x=0, line_color="#adb5bd", line_width=1)
            apply_chart_layout(
                _fig_top15,
                title=f"Top 15 abateri — {scenario_a or active_scenario} vs {_ref_label}",
                height=max(320, len(_top15) * 32 + 80),
            )
            st.plotly_chart(_fig_top15, use_container_width=True)

        # ── Overview: linii favorabile vs nefavorabile ──────────────────────
        _TOP_N = 8
        _n_fav_total = int((merged["var"] > 0).sum())
        _n_unf_total = int((merged["var"] < 0).sum())

        _ov_fav = merged[merged["var"] > 0].nlargest(_TOP_N, "var")
        _ov_unf = merged[merged["var"] < 0].nsmallest(_TOP_N, "var")
        _ov_all = pd.concat([_ov_fav, _ov_unf], ignore_index=True)

        _n_fav_shown = min(_TOP_N, _n_fav_total)
        _n_unf_shown = min(_TOP_N, _n_unf_total)

        if not _ov_all.empty:
            _sc_a_ov = scenario_a or active_scenario
            _sc_b_ov = _ref_label
            _ov_disp = _ov_all[["label", "fc_ytd", "bdg_ytd", "var", "var_pct", "tl"]].copy()
            _ov_disp["fc_ytd"]  = _ov_disp["fc_ytd"].apply(fmt_number)
            _ov_disp["bdg_ytd"] = _ov_disp["bdg_ytd"].apply(fmt_number)
            _ov_disp["var"]     = _ov_disp["var"].apply(fmt_number)
            _ov_disp["var_pct"] = _ov_disp["var_pct"].apply(
                lambda x: fmt_pct_old(x) if x is not None else "--"
            )
            _ov_disp = _ov_disp.rename(columns={
                "tl":      "Status",
                "label":   "Cont",
                "fc_ytd":  _sc_a_ov,
                "bdg_ytd": _sc_b_ov,
                "var":     "Abatere",
                "var_pct": "%",
            })

            def _style_overview(df):
                def row_color(row):
                    var_str = str(row.get("Abatere", "")).replace(",", "").strip()
                    try:
                        is_neg = float(var_str) < 0
                    except ValueError:
                        is_neg = False
                    base = "background-color:#fff5f5" if is_neg else "background-color:#f0fff4"
                    return [base] * len(row)

                def color_var(val):
                    s = str(val).replace(",", "").strip()
                    try:
                        num = float(s)
                        if num < 0: return "color:#721c24; font-weight:bold"
                        if num > 0: return "color:#155724; font-weight:bold"
                    except ValueError:
                        pass
                    return ""

                return (
                    df.style
                    .apply(row_color, axis=1)
                    .map(color_var, subset=["Abatere", "%"])
                )

            _ov_height = min(len(_ov_disp) * 35 + 42, 420)
            st.dataframe(_style_overview(_ov_disp), use_container_width=True, hide_index=True, height=_ov_height)


        # ── Concentrare Pareto inline ─────────────────────────────────────────
        _n80 = 0
        if not merged.empty and merged["var"].abs().sum() > 0:
            _par = merged[["var"]].copy()
            _par["_abs"] = _par["var"].abs()
            _par = _par.sort_values("_abs", ascending=False)
            _par["_cum_pct"] = _par["_abs"].cumsum() / _par["_abs"].sum() * 100
            _n80 = int((_par["_cum_pct"] < 80).sum()) + 1
            st.caption(
                f"Concentrare: primele **{_n80}** conturi explica 80% din abaterea totala (valoare absoluta). Detaliu complet in tab **Detalii**."
            )

        # ── AI interpretation ─────────────────────────────────────────────────
        # Top 3 Critic accounts (by absolute variance)
        _top3_critic = (
            merged[merged["tl"] == "Critic"]
            .reindex(merged[merged["tl"] == "Critic"]["var"].abs().nlargest(3).index)
        )
        _top3_critic_txt = (
            "\n".join(
                f"  - [{r['tl']}] {r['label']}: abatere {r['var']:+,.0f} ({r['var_pct']:+.1f}% vs plan)"
                if r['var_pct'] is not None else
                f"  - [{r['tl']}] {r['label']}: abatere {r['var']:+,.0f}"
                for _, r in _top3_critic.iterrows()
            )
            if not _top3_critic.empty else
            "  (nicio linie cu status Critic)"
        )
        # Top 3 overall by absolute variance (regardless of status)
        _top3_all = merged.reindex(merged["var"].abs().nlargest(3).index)
        _top3_all_txt = "\n".join(
            f"  - {r['label']} [{r['tl']}]: {r['var']:+,.0f} ({r['var_pct']:+.1f}% vs plan)"
            if r['var_pct'] is not None else
            f"  - {r['label']} [{r['tl']}]: {r['var']:+,.0f}"
            for _, r in _top3_all.iterrows()
        )
        _ai_ctx_ab = (
            f"Scenariu: {scenario_a or active_scenario} vs {_ref_label} | An fiscal: {fiscal_year}\n"
            f"Total prognoza cumulata: {fmt_fin(tot_fc, unit='M')} | Plan cumulat: {fmt_fin(tot_bdg, unit='M')}\n"
            f"Abatere neta YTD: {fmt_fin(tot_var, unit='M')} ({fmt_pct(tot_var_pct)}%)\n"
            f"Realizare Venituri: {f'{_ach_inc:.1f}%' if _ach_inc is not None else 'N/A'} din plan"
            f" | Absorbtie Cheltuieli: {f'{_ach_exp:.1f}%' if _ach_exp is not None else 'N/A'} din plan\n"
            f"Linii favorabile: {n_fav} | Nefavorabile: {n_adverse} | Total: {len(merged)}\n"
            f"Concentrare: {_n80} conturi genereaza 80% din abaterea totala\n"
            f"\nCele mai mari 3 abateri (indiferent de status):\n{_top3_all_txt}\n"
            f"\nConturi cu status CRITIC (primele 3 ca magnitudine):\n{_top3_critic_txt}\n"
        )
        _ai_expander(_ai_ctx_ab, "Abateri")

with tab_context:
    # ── SECTIUNEA 1: Trend abatere cumulativa ─────────────────────────────
    ref_for_trend = scenario_b or budget_ref or prev_rf_ref
    ref_sc_trend  = bdg_sc

    # defaults pentru AI (in caz ca datele lipsesc)
    trend       = pd.DataFrame()
    _cum_ytd    = 0.0
    _avg_ach    = None
    _worst_m    = "—"
    _momentum   = 0.0
    _neg_months = 0

    if act_sc.empty or ref_sc_trend.empty:
        st.info("Date insuficiente pentru analiza de trend.")
    else:
        _mtd_tr = "mtd_rpt_amount" if "mtd_rpt_amount" in act_sc.columns else "ytd_rpt_amount"
        _fc_m  = act_sc.groupby("period_id")[_mtd_tr].sum().reset_index().rename(columns={_mtd_tr: "fc_mtd"})
        _ref_m = ref_sc_trend.groupby("period_id")[_mtd_tr].sum().reset_index().rename(columns={_mtd_tr: "ref_mtd"})
        trend  = _fc_m.merge(_ref_m, on="period_id", how="outer").fillna(0)
        trend["var"]        = trend["fc_mtd"] - trend["ref_mtd"]
        trend["achiev_pct"] = trend.apply(
            lambda r: (r["fc_mtd"] / r["ref_mtd"] * 100) if r["ref_mtd"] != 0 else None, axis=1
        )
        trend["label"]   = trend["period_id"].map(MONTH_NAMES_RO).fillna(trend["period_id"].astype(str))
        trend["var_cum"] = trend["var"].cumsum()
        trend = trend.sort_values("period_id")

        _cum_ytd    = float(trend["var_cum"].iloc[-1])
        _avg_ach    = trend["achiev_pct"].dropna().mean() if "achiev_pct" in trend.columns else None
        _worst_m    = trend.loc[trend["var"].idxmin(), "label"]
        _momentum   = trend["var"].diff().mean() if len(trend) > 1 else 0.0
        _neg_months = int((trend["var"] < 0).sum())

        _mc1, _mc2, _mc3 = st.columns(3)
        with _mc1:
            kpi_card("Abatere cumulata", fmt_fin(_cum_ytd, unit="M"),
                     accent="pos" if _cum_ytd >= 0 else "neg")
        with _mc2:
            kpi_card("Realizare medie lunara",
                     f"{_avg_ach:.1f}%" if _avg_ach is not None else "—",
                     accent="pos" if _avg_ach and _avg_ach >= 100 else "neg")
        with _mc3:
            kpi_card("Luna cea mai slaba", _worst_m, accent="neg")

        # Grafic: bare grupate Actual MTD vs Plan MTD + linie realizare %
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Bar(
            x=trend["label"], y=trend["fc_mtd"],
            name=scenario_a or active_scenario,
            marker_color=C_NAVY,
            hovertemplate="%{x}<br>Actuale luna: %{y:,.0f}<extra></extra>",
        ))
        fig_trend.add_trace(go.Bar(
            x=trend["label"], y=trend["ref_mtd"],
            name=str(ref_for_trend or _ref_label),
            marker_color=C_GOLD,
            opacity=0.7,
            hovertemplate="%{x}<br>Plan luna: %{y:,.0f}<extra></extra>",
        ))
        fig_trend.add_trace(go.Scatter(
            x=trend["label"], y=trend["achiev_pct"],
            name="Realizare %",
            mode="lines+markers",
            line=dict(color=C_NEG, width=2, dash="dot"),
            marker=dict(size=6),
            yaxis="y2",
            hovertemplate="%{x}<br>Realizare: %{y:.1f}%<extra></extra>",
        ))
        fig_trend.add_trace(go.Scatter(
            x=trend["label"], y=[100] * len(trend),
            name="Tinta 100%",
            mode="lines",
            line=dict(color="#adb5bd", width=1, dash="dash"),
            yaxis="y2",
            hoverinfo="skip",
            showlegend=False,
        ))
        _ach_max = (
            float(trend["achiev_pct"].dropna().max())
            if not trend["achiev_pct"].dropna().empty else 120.0
        )
        fig_trend.update_layout(
            barmode="group",
            yaxis2=dict(
                title="Realizare %",
                overlaying="y",
                side="right",
                showgrid=False,
                ticksuffix="%",
                range=[0, max(150.0, _ach_max * 1.15)],
            ),
        )
        apply_chart_layout(
            fig_trend,
            title=f"Actuale lunar vs Plan lunar — {scenario_a or active_scenario} vs {ref_for_trend}",
            height=380,
        )
        st.plotly_chart(fig_trend, use_container_width=True)

        # Tabel lunar: Actual MTD | Plan MTD | Abatere | Realizare %
        if not trend.empty:
            _mt_disp = trend[["label", "fc_mtd", "ref_mtd", "var", "achiev_pct"]].copy()
            _mt_disp["fc_mtd"]     = _mt_disp["fc_mtd"].apply(fmt_number)
            _mt_disp["ref_mtd"]    = _mt_disp["ref_mtd"].apply(fmt_number)
            _mt_disp["var"]        = _mt_disp["var"].apply(fmt_number)
            _mt_disp["achiev_pct"] = _mt_disp["achiev_pct"].apply(
                lambda x: f"{x:.1f}%" if x is not None and not pd.isna(x) else "—"
            )
            _col_fc  = str(scenario_a or active_scenario or "Scenariu")
            _col_ref = str(ref_for_trend or _ref_label or "Referință")
            if _col_ref == _col_fc:           # evită coloane duplicate (Styler crapă)
                _col_ref = f"{_col_ref} (ref)"
            _mt_disp = _mt_disp.rename(columns={
                "label":      "Luna",
                "fc_mtd":     _col_fc,
                "ref_mtd":    _col_ref,
                "var":        "Abatere",
                "achiev_pct": "Realizare %",
            })
            def _style_trend_tbl(df):
                def color_var(val):
                    s = str(val).replace(",", "").strip()
                    try:
                        num = float(s)
                        if num < 0: return "color:#721c24; font-weight:bold"
                        if num > 0: return "color:#155724; font-weight:bold"
                    except ValueError:
                        pass
                    return ""
                return df.style.map(color_var, subset=["Abatere"])
            st.dataframe(
                _style_trend_tbl(_mt_disp),
                use_container_width=True,
                hide_index=True,
                height=min(len(_mt_disp) * 35 + 42, 380),
            )

    st.divider()

    # ── SECTIUNEA 2: YoY ─────────────────────────────────────────────────
    # Comparația an-la-an cere un an specific. Dacă utilizatorul a ales "Toți
    # anii" (fiscal_year None), folosim cel mai recent an disponibil ca an curent.
    if fiscal_year is None:
        fiscal_year = max(available_years) if available_years else 0
    prev_year = fiscal_year - 1

    _all_yr_codes = set()
    for _c in all_codes:
        _yr = _year_from_code(_c)
        try:
            if _yr and int(_yr) == prev_year:
                _all_yr_codes.add(_c)
        except Exception:
            pass
    _prev_yr_codes = [_c for _c in _all_yr_codes if _stype(_c) == stype]
    _prev_yr_code  = _prev_yr_codes[-1] if _prev_yr_codes else None

    _yoy_actuals = actuals_df if not actuals_df.empty else get_actuals()
    act_prev_df  = (
        _yoy_actuals[_yoy_actuals["fiscal_year"] == prev_year]
        if not _yoy_actuals.empty and "fiscal_year" in _yoy_actuals.columns
        else pd.DataFrame()
    )
    if not act_prev_df.empty:
        act_prev_df = _filter_dim(act_prev_df, "entity_id",     ent_ids)
        act_prev_df = _filter_dim(act_prev_df, "department_id", dept_ids)
        act_prev_df = _filter_dim(act_prev_df, "coverage_id",   cov_ids)
        act_prev_df = _filter_dim(act_prev_df, "account_id",    acc_ids)
        act_prev_df = _filter_dim(act_prev_df, "segment_id",    seg_ids)
        act_prev_df = _filter_dim(act_prev_df, "product_id",    prod_ids)

    curr_by_acc_yoy = _sum_by_account(act_sc, "curr_ytd")
    yoy_merged = pd.DataFrame()
    prev_src   = str(prev_year)
    tot_yoy    = 0.0
    tot_yoy_pct = 0.0

    if not act_prev_df.empty:
        _prev_by_acc = _sum_by_account(act_prev_df, "prev_ytd")
        yoy_merged   = curr_by_acc_yoy.merge(_prev_by_acc, on="account_id", how="outer").fillna(0)
        prev_src     = f"Realizat {prev_year}"
    elif _prev_yr_code and not fact_df.empty and _prev_yr_code in fact_df["scenario_code"].values:
        _py_df     = _apply_filters(fact_df[fact_df["scenario_code"] == _prev_yr_code])
        if not _py_df.empty:
            _prev_by_acc = _sum_by_account(_py_df, "prev_ytd")
            yoy_merged   = curr_by_acc_yoy.merge(_prev_by_acc, on="account_id", how="outer").fillna(0)
            prev_src     = _prev_yr_code

    if yoy_merged.empty:
        st.info(
            f"Nu exista date pentru {prev_year}. "
            "Verifica daca exista scenarii sau realizate pentru anul anterior."
        )
    else:
        yoy_merged["var_yoy"]     = yoy_merged["curr_ytd"] - yoy_merged["prev_ytd"]
        yoy_merged["var_yoy_pct"] = yoy_merged.apply(lambda r: _safe_pct(r["var_yoy"], r["prev_ytd"]), axis=1)
        yoy_merged["label"]       = yoy_merged["account_id"].map(account_lookup).fillna(
            yoy_merged["account_id"].astype(str)
        )
        tot_yoy     = float(yoy_merged["var_yoy"].sum())
        tot_yoy_pct = _safe_pct(tot_yoy, float(yoy_merged["prev_ytd"].sum())) or 0

        # Traffic-light per cont YoY — foloseste pragurile utilizatorului
        _TL_CLR = {"OK": "#28a745", "Atentie": "#fd7e14", "Critic": "#dc3545", "N/A": "#adb5bd"}
        def _tl_yoy(row):
            pct = row["var_yoy_pct"]
            var = row["var_yoy"]
            aid = row["account_id"]
            # Cont de cheltuieli: crestere = nefavorabil => inversam semnul pt traffic light
            eff_pct = (-pct if _is_expense(aid) else pct) if pct is not None else None
            return _traffic_light(eff_pct, warn_threshold, bad_threshold, var,
                                   warn_abs_threshold, bad_abs_threshold)
        yoy_merged["tl_yoy"] = yoy_merged.apply(_tl_yoy, axis=1)

        n_critic_yoy = int((yoy_merged["tl_yoy"] == "Critic").sum())
        n_atentie_yoy = int((yoy_merged["tl_yoy"] == "Atentie").sum())

        _kc_yoy = st.columns(4)
        with _kc_yoy[0]:
            kpi_card(f"{fiscal_year} cumulat", fmt_fin(float(yoy_merged["curr_ytd"].sum()), unit="M"))
        with _kc_yoy[1]:
            kpi_card(f"{prev_year} ({prev_src})",
                     fmt_fin(float(yoy_merged["prev_ytd"].sum()), unit="M"), accent="gold")
        with _kc_yoy[2]:
            kpi_card("Variatie An/An", fmt_fin(tot_yoy, unit="M"),
                     delta=fmt_pct(tot_yoy_pct),
                     delta_positive=(tot_yoy >= 0),
                     accent="pos" if tot_yoy >= 0 else "neg")
        with _kc_yoy[3]:
            kpi_card("Conturi Critic An/An", str(n_critic_yoy),
                     accent="neg" if n_critic_yoy > 0 else "pos")

        # Grafic: % variatie YoY colorat dupa status (verde/portocaliu/rosu)
        # Sortat dupa |pct| descrescator, top 20
        _yoy_nonan = yoy_merged.dropna(subset=["var_yoy_pct"])
        _yoy_top = _yoy_nonan.reindex(
            _yoy_nonan["var_yoy_pct"].abs().nlargest(20).index
        ).sort_values("var_yoy_pct")
        _yoy_tl_colors = [_TL_CLR.get(tl, "#adb5bd") for tl in _yoy_top["tl_yoy"]]
        fig_yoy_var = go.Figure(go.Bar(
            x=_yoy_top["var_yoy_pct"],
            y=_yoy_top["label"],
            orientation="h",
            marker_color=_yoy_tl_colors,
            customdata=_yoy_top[["var_yoy", "tl_yoy"]].values,
            hovertemplate=(
                "%{y}<br>"
                "Variatie An/An: %{x:+.1f}%<br>"
                "Valoare: %{customdata[0]:+,.0f}<br>"
                "Status: %{customdata[1]}<extra></extra>"
            ),
        ))
        fig_yoy_var.add_vline(x=0, line_color="#adb5bd", line_width=1)
        fig_yoy_var.add_vline(x=warn_threshold, line_color="#fd7e14",
                              line_dash="dot", line_width=1,
                              annotation_text=f"Atentie +{warn_threshold}%",
                              annotation_position="top right",
                              annotation_font_color="#fd7e14")
        fig_yoy_var.add_vline(x=-warn_threshold, line_color="#fd7e14",
                              line_dash="dot", line_width=1)
        fig_yoy_var.add_vline(x=bad_threshold, line_color="#dc3545",
                              line_dash="dot", line_width=1,
                              annotation_text=f"Critic +{bad_threshold}%",
                              annotation_position="top right",
                              annotation_font_color="#dc3545")
        fig_yoy_var.add_vline(x=-bad_threshold, line_color="#dc3545",
                              line_dash="dot", line_width=1)
        apply_chart_layout(
            fig_yoy_var,
            title=f"Variatie % An/An per cont — {fiscal_year} vs {prev_year} (top 20 dupa amplitudine)",
            height=max(320, len(_yoy_top) * 28 + 80),
        )
        st.plotly_chart(fig_yoy_var, use_container_width=True)

    # ── AI interpretation — specific trend + YoY ─────────────────────────
    if not trend.empty:
        # Top 3 worst months (lowest var)
        _trend_worst3 = trend.nsmallest(3, "var")[["label", "var", "achiev_pct"]]
        _worst3_txt = "\n".join(
            f"  - {r['label']}: abatere {r['var']:+,.0f}"
            f" (realizare {r['achiev_pct']:.1f}%)" if r['achiev_pct'] is not None else
            f"  - {r['label']}: abatere {r['var']:+,.0f}"
            for _, r in _trend_worst3.iterrows()
        )
        # Last 3 months momentum
        _last3_vars = trend.tail(3)["var"].tolist()
        _last3_labels = trend.tail(3)["label"].tolist()
        _last3_txt = " → ".join(
            f"{l}: {v:+,.0f}" for l, v in zip(_last3_labels, _last3_vars)
        )
        _trend_ai = (
            f"  Abatere cumulata YTD vs {ref_for_trend}: {fmt_fin(_cum_ytd, unit='M')}\n"
            f"  Realizare medie lunara: {f'{_avg_ach:.1f}%' if _avg_ach is not None else 'N/A'} din plan\n"
            f"  Trend recent (ultimele 3 luni): {_last3_txt}\n"
            f"  Directie: {'ameliorare' if _momentum > 0 else 'deteriorare'} | Luni sub plan: {_neg_months}/{len(trend)}\n"
            f"  Luna cea mai slaba: {_worst_m}\n"
            f"  Top 3 luni cu deficit maxim:\n{_worst3_txt}\n"
        )
    else:
        _trend_ai = "  Date trend indisponibile\n"
    if not yoy_merged.empty:
        # Top 3 YoY movers (absolute change)
        _yoy_top3 = yoy_merged.reindex(yoy_merged["var_yoy"].abs().nlargest(3).index)
        _yoy_top3_txt = "\n".join(
            f"  - {r['label']}: {r['var_yoy']:+,.0f}"
            f" ({r['var_yoy_pct']:+.1f}% An/An) [{r['tl_yoy']}]"
            if r['var_yoy_pct'] is not None else
            f"  - {r['label']}: {r['var_yoy']:+,.0f} [{r['tl_yoy']}]"
            for _, r in _yoy_top3.iterrows()
        )
        _n_critic_yoy_ai = int((yoy_merged["tl_yoy"] == "Critic").sum())
        _yoy_ai = (
            f"  Total {fiscal_year} YTD: {fmt_fin(float(yoy_merged['curr_ytd'].sum()), unit='M')}\n"
            f"  Total {prev_year} YTD: {fmt_fin(float(yoy_merged['prev_ytd'].sum()), unit='M')}\n"
            f"  Abatere An/An: {fmt_fin(tot_yoy, unit='M')} ({fmt_pct(tot_yoy_pct)}%)\n"
            f"  Linii Critic An/An: {_n_critic_yoy_ai} | Linii in crestere: {int((yoy_merged['var_yoy'] > 0).sum())}/{len(yoy_merged)}\n"
            f"  Top 3 miscari An/An (magnitudine):\n{_yoy_top3_txt}\n"
        )
    else:
        _yoy_ai = f"  Date An/An indisponibile pentru {prev_year}\n"
    _ai_ctx_ctx = (
        f"TREND LUNAR ({scenario_a or active_scenario} vs {ref_for_trend}) — An {fiscal_year}:\n"
        + _trend_ai
        + f"\nCOMPARATIE AN/AN ({fiscal_year} vs {prev_year}):\n"
        + _yoy_ai
    )
    _ai_expander(_ai_ctx_ctx, "Context & Evolutie")


with tab_detalii:
    if bdg_sc.empty:
        st.warning(f"Nu exista date pentru scenariul referinta ({_ref_label}).")
    else:
        # ── Rezumat ierarhic conturi ──────────────────────────────────────────
        _pnl_lvls = _pick_n_levels(_acc_hier_opts, n=3)

        if _pnl_lvls:
            _sc_a_lbl = scenario_a or active_scenario
            _sc_b_lbl = _ref_label

            _hide_zero = st.checkbox("Ascunde randurile fara date (0 in ambele scenarii)", value=True, key="hier_hide_zero")

            _pnl_rows = []
            for _opt in _pnl_lvls:
                _ids  = set(_opt["ids"])
                _fc_g = (act_sc[act_sc["account_id"].isin(_ids)][_mtd_col].sum()
                         if not act_sc.empty and _mtd_col in act_sc.columns else 0.0)
                _bd_g = (bdg_sc[bdg_sc["account_id"].isin(_ids)][_mtd_col].sum()
                         if not bdg_sc.empty and _mtd_col in bdg_sc.columns else 0.0)
                if _hide_zero and _fc_g == 0.0 and _bd_g == 0.0:
                    continue
                _vr_g  = _fc_g - _bd_g
                _pct_g = _safe_pct(_vr_g, _bd_g)
                _name  = _opt["label"].strip()
                _lvl   = _opt.get("_depth", 0)
                if _lvl == 0:
                    _display_name = _name.upper()
                elif _lvl == 1:
                    _display_name = f"  |- {_name}"
                else:
                    _display_name = f"    |-- {_name}"
                _pnl_rows.append({
                    "Grup conturi": _display_name,
                    "Status":       _traffic_light(_pct_g, warn_threshold, bad_threshold, _vr_g,
                                                   warn_abs_threshold, bad_abs_threshold),
                    _sc_a_lbl:      fmt_number(_fc_g),
                    _sc_b_lbl:      fmt_number(_bd_g),
                    "Abatere":      fmt_number(_vr_g),
                    "Abatere %":    fmt_pct_old(_pct_g) if _pct_g is not None else "--",
                })
            _tot_fc_h = act_sc[_mtd_col].sum() if not act_sc.empty and _mtd_col in act_sc.columns else 0.0
            _tot_bd_h = bdg_sc[_mtd_col].sum() if not bdg_sc.empty and _mtd_col in bdg_sc.columns else 0.0
            _tot_vr_h = _tot_fc_h - _tot_bd_h
            _tot_pct_h = _safe_pct(_tot_vr_h, _tot_bd_h)
            _pnl_rows.append({
                "Grup conturi": "TOTAL",
                "Status":       _traffic_light(_tot_pct_h, warn_threshold, bad_threshold, _tot_vr_h,
                                               warn_abs_threshold, bad_abs_threshold),
                _sc_a_lbl:      fmt_number(_tot_fc_h),
                _sc_b_lbl:      fmt_number(_tot_bd_h),
                "Abatere":      fmt_number(_tot_vr_h),
                "Abatere %":    fmt_pct_old(_tot_pct_h) if _tot_pct_h is not None else "--",
            })
            _pnl_df = pd.DataFrame(_pnl_rows)

            def _style_hier(df):
                def row_style(row):
                    name = str(row["Grup conturi"])
                    if name == "TOTAL":
                        return ["font-weight:bold; border-top:2px solid #adb5bd"] * len(row)
                    elif not name.startswith(" "):
                        return ["font-weight:bold; background-color:#eef2f7"] * len(row)
                    elif name.startswith("  |-") and not name.startswith("    |--"):
                        return [""] * len(row)
                    else:
                        return ["color:#555; font-size:0.88em"] * len(row)

                def color_abatere(val):
                    s = str(val).replace(",", "").replace(" ", "").strip()
                    try:
                        num = float(s)
                        if num < 0: return "color:#721c24; font-weight:bold"
                        if num > 0: return "color:#155724; font-weight:bold"
                    except ValueError:
                        pass
                    return ""

                return (
                    df.style
                    .apply(row_style, axis=1)
                    .map(color_abatere, subset=["Abatere"])
                )

            _hier_height = len(_pnl_rows) * 35 + 42
            st.dataframe(_style_hier(_pnl_df), use_container_width=True, hide_index=True, height=_hier_height)
        else:
            st.caption(
                "Ierarhia de conturi nu este configurata. "
                "Configureaza grupuri in Configurare > Ierarhii pentru a activa rezumatul ierarhic."
            )


        st.markdown("---")

        # ── Detaliu varianta — toate dimensiunile ─────────────────────────────
        _fc_dims  = _sum_by_dims(act_sc, "fc_ytd")
        _bg_dims  = _sum_by_dims(bdg_sc, "bdg_ytd")
        _merge_on = [c for c in _ALL_DIM_COLS if c in _fc_dims.columns and c in _bg_dims.columns]

        if _merge_on:
            _md = _fc_dims.merge(_bg_dims, on=_merge_on, how="outer").fillna(0)
            _md["var"]     = _md["fc_ytd"] - _md["bdg_ytd"]
            _md["var_pct"] = _md.apply(lambda r: _safe_pct(r["var"], r["bdg_ytd"]), axis=1)
            _md["tl"]      = _md.apply(
                lambda r: _traffic_light(r["var_pct"], warn_threshold, bad_threshold, r["var"],
                                          warn_abs_threshold, bad_abs_threshold), axis=1
            )
            # Human-readable dimension labels
            _dim_label_map = {
                "entity_id":     ("Entitate",      entity_lookup),
                "department_id": ("Centru cost",   dept_lookup),
                "coverage_id":   ("Acoperire",     cov_lookup),
                "account_id":    ("Cont",          account_lookup),
                "segment_id":    ("Segment",       seg_lookup),
                "product_id":    ("Produs",        prod_lookup),
            }
            _disp_cols = ["tl"]
            _rename    = {"tl": "Status"}
            for _id_col, (_lbl, _lkp) in _dim_label_map.items():
                if _id_col in _md.columns and _lkp:
                    _nm = f"_nm_{_id_col}"
                    _md[_nm] = _md[_id_col].map(_lkp).fillna(_md[_id_col].astype(str))
                    _disp_cols.append(_nm)
                    _rename[_nm] = _lbl
            _disp_cols += ["fc_ytd", "bdg_ytd", "var", "var_pct"]
            _rename.update({
                "fc_ytd":  scenario_a or active_scenario,
                "bdg_ytd": _ref_label,
                "var":     "Abatere",
                "var_pct": "Abatere %",
            })
            _detail_disp = _md[_disp_cols].copy()
            _detail_disp["fc_ytd"]  = _detail_disp["fc_ytd"].apply(fmt_number)
            _detail_disp["bdg_ytd"] = _detail_disp["bdg_ytd"].apply(fmt_number)
            _detail_disp["var"]     = _detail_disp["var"].apply(fmt_number)
            _detail_disp["var_pct"] = _detail_disp["var_pct"].apply(
                lambda x: fmt_pct_old(x) if x is not None else "—"
            )
            _detail_disp = _detail_disp.rename(columns=_rename)
            st.dataframe(_detail_disp, use_container_width=True, hide_index=True, height=500)

            # CSV export — coduri + denumiri + valori
            _nm_cols   = [c for c in _md.columns if c.startswith("_nm_")]
            _export_df = _md.copy()
            # Rename ID cols to "Cod X"
            _cod_rename = {
                _id_col: f"Cod {_lbl}"
                for _id_col, (_lbl, _) in _dim_label_map.items()
                if _id_col in _export_df.columns
            }
            _exp_rename = {
                **_cod_rename,
                **{nc: _rename[nc] for nc in _nm_cols if nc in _rename},
                "tl":      "Status",
                "fc_ytd":  scenario_a or active_scenario,
                "bdg_ytd": _ref_label,
                "var":     "Abatere",
                "var_pct": "Abatere %",
            }
            _export_df = _export_df.rename(columns=_exp_rename)
            _csv = _export_df.to_csv(index=False).encode("utf-8")
        else:
            # Fallback: account-only
            _exp_fb = merged[["account_id", "label", "fc_ytd", "bdg_ytd", "var", "var_pct"]].copy()
            _exp_fb = _exp_fb.rename(columns={
                "account_id": "Cod cont",
                "label":      "Cont",
                "fc_ytd":     scenario_a or active_scenario,
                "bdg_ytd":    _ref_label,
                "var":        "Abatere",
                "var_pct":    "Abatere %",
            })
            st.dataframe(
                merged[["tl", "label", "fc_ytd", "bdg_ytd", "var", "var_pct"]].rename(
                    columns={"tl": "Status", "label": "Cont",
                             "fc_ytd": scenario_a or active_scenario,
                             "bdg_ytd": _ref_label,
                             "var": "Abatere", "var_pct": "Abatere %"}
                ),
                use_container_width=True, hide_index=True, height=500,
            )
            _csv = _exp_fb.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Descarca CSV",
            _csv,
            f"abatere_{scenario_a}_vs_{_ref_label}.csv",
            "text/csv",
        )

        # ── AI interpretation ─────────────────────────────────────────────────
        _det_tot_var = merged["var"].sum() if "var" in merged.columns else 0.0
        _det_tot_bdg = merged["bdg_ytd"].sum() if "bdg_ytd" in merged.columns else 0.0
        _det_tot_pct = _safe_pct(_det_tot_var, _det_tot_bdg)
        # Top 5 Critic accounts by absolute variance
        _det_critic = (
            merged[merged["tl"] == "Critic"]
            .reindex(merged[merged["tl"] == "Critic"]["var"].abs().nlargest(5).index)
        )
        _det_critic_txt = (
            "\n".join(
                f"  - {r['label']} ({'Chelt' if _is_expense(r['account_id']) else 'Ven'}): "
                f"abatere {r['var']:+,.0f} ({r['var_pct']:+.1f}% vs plan) [Critic]"
                if r['var_pct'] is not None else
                f"  - {r['label']}: abatere {r['var']:+,.0f} [Critic]"
                for _, r in _det_critic.iterrows()
            )
            if not _det_critic.empty else "  (nicio linie Critic in aceasta dimensiune)"
        )
        # Top 5 overall
        _det_top5 = merged.reindex(merged["var"].abs().nlargest(5).index)
        _det_top5_txt = "\n".join(
            f"  - {r['label']} ({'Chelt' if _is_expense(r['account_id']) else 'Ven'}) [{r['tl']}]: "
            f"{r['var']:+,.0f} ({r['var_pct']:+.1f}%)"
            if r['var_pct'] is not None else
            f"  - {r['label']} [{r['tl']}]: {r['var']:+,.0f}"
            for _, r in _det_top5.iterrows()
        )
        _ai_ctx_det = (
            f"Scenariu: {scenario_a or active_scenario} vs {_ref_label} | An: {fiscal_year}\n"
            f"Abatere totala: {_det_tot_var:+,.0f}"
            f" ({f'{_det_tot_pct:+.1f}%' if _det_tot_pct is not None else 'N/A'} vs plan)\n"
            f"Linii favorabile: {n_fav} | Nefavorabile: {n_adverse} | Total: {len(merged)}\n"
            f"Realizare Venituri: {f'{_ach_inc:.1f}%' if _ach_inc is not None else 'N/A'}"
            f" | Absorbtie Cheltuieli: {f'{_ach_exp:.1f}%' if _ach_exp is not None else 'N/A'}\n"
            f"\nTop 5 abateri (toate dimensiunile):\n{_det_top5_txt}\n"
            f"\nConturi CRITIC (top 5 ca magnitudine):\n{_det_critic_txt}\n"
        )
        _ai_expander(_ai_ctx_det, "Detalii abateri")

