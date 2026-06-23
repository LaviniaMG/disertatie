"""
Raport Executiv CFO — FinPlan

Tabs:
  1. Executive       — 6 KPI-uri + bridge EBITDA + trend lunar + P&L rezumat
  2. Entități & Dept — breakdown dimensional cu ierarhie (entitate / centru de cost)
  3. Narativă AI     — executive briefing auto-generat, @st.fragment
  4. Export          — TXT + Excel, @st.fragment
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import re
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from io import BytesIO

from streamlit_app.utils.state import init_session_state
from streamlit_app.utils.cache import (
    get_fact_only, get_fact_multi, get_fact_for_scenario,
    get_dim_accounts, get_dim_entities,
    get_dim_departments, get_published_scenarios, get_scenarios_including_drafts,
    get_dim_hierarchy,
    get_dim_segments, get_dim_products, get_dim_coverages,
    get_forecast_runs, get_assumptions,
    build_dim_lookup,
)
from streamlit_app.utils.formatters import MONTH_NAMES_RO
from database.hierarchy import build_ancestor_map_by_id, normalize_hierarchy_df
import streamlit_app.utils.fp_analytics as fp
from streamlit_app.utils.theme import (
    apply_theme, page_header, kpi_card, apply_chart_layout,
    fmt_fin, _is_dark,
    C_NAVY, C_NAVY_MID, C_GOLD, C_POS, C_NEG, C_NEUTRAL, C_BORDER,
    CHART_POS, CHART_NEG, CHART_COLORS,
)

try:
    st.set_page_config(page_title="Raport CFO — FinPlan", layout="wide")
except Exception:
    pass
init_session_state()
apply_theme()
_dark = _is_dark()

_HIER_LEVEL_ENT  = 4
_HIER_LEVEL_DEPT = 3


_SYSTEM_CFO = (
    "Ești CFO-ul adjunct al unei bănci comerciale din zona GCC/MENA, "
    "cu 15 ani experiență în raportare executivă și planificare financiară strategică.\n\n"
    "Stilul tău:\n"
    "- Concis, precis, orientat pe decizii — fiecare propoziție aduce valoare\n"
    "- Cifrele exacte sunt obligatorii — nu generalizezi fără numere\n"
    "- Identifici riscuri și oportunități cu recomandări acționabile\n"
    "- Tonul este profesional executive, fără jargon inutil\n"
    "- Nu repeți datele brute — le interpretezi și tragi concluzii\n\n"
    "Răspunzi EXCLUSIV în limba română.\n"
    "Respectă EXACT structura de secțiuni cerută, cu titlurile bold specificate."
)

_CFO_INSTR = (
    "Scrie un executive briefing pentru CFO cu EXACT 4 secțiuni:\n\n"
    "**📊 Performanță P&L — situație curentă**\n"
    "2-3 propoziții. Numește valorile exacte de venituri, cheltuieli, EBITDA și marjă vs referință.\n\n"
    "**⚡ Abateri critice — ce necesită atenție**\n"
    "2-3 propoziții. Identifică top 2-3 linii cu deviații semnificative, cu cifre și sens economic.\n\n"
    "**🔴 Riscuri & semnale de alarmă**\n"
    "2-3 propoziții. Trend negativ, concentrare de risc, zone de supra-cheltuire.\n\n"
    "**✅ Recomandări pentru CFO — acțiuni imediate**\n"
    "2-3 acțiuni concrete cu orizont de timp (săptămâna aceasta / luna viitoare).\n\n"
    "Lungime totală: maxim 280 cuvinte."
)

_CARD_COLORS = [
    ("#e8f4fd", "#1a73e8"),
    ("#fff8e6", "#f4a100"),
    ("#fdecea", "#d32f2f"),
    ("#e8f5e9", "#2e7d32"),
]


def _render_sections(text: str) -> None:
    """Narativă simplă: titluri de secțiune evidențiate prin bold + culoare accent,
    corpul ca text normal. Fără chenare/fundal colorat — doar evidențiere discretă."""
    import re as _re
    parts  = _re.split(r'\*\*([^*]+)\*\*', text)
    titles = parts[1::2]
    bodies = parts[2::2]
    if not titles:
        st.markdown(text)
        return
    for title, body in zip(titles, bodies):
        st.markdown(
            f"<p style='margin:14px 0 2px;font-weight:700;color:var(--fp-accent)'>{title}</p>",
            unsafe_allow_html=True,
        )
        _body = body.strip()
        if _body:
            st.markdown(_body)


@st.cache_data(ttl=300, show_spinner=False)
def _cfo_groq(context: str) -> str:
    try:
        import requests as _req
        _key   = os.getenv("GROQ_API_KEY", "")
        _model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        if not _key:
            return "GROQ_API_KEY nu este configurat în .env."
        _r = _req.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {_key}", "Content-Type": "application/json"},
            json={
                "model":       _model,
                "messages":    [
                    {"role": "system", "content": _SYSTEM_CFO},
                    {"role": "user",   "content": f"=== DATE FINANCIARE ===\n{context}\n\n=== SARCINA ===\n{_CFO_INSTR}"},
                ],
                "max_tokens":  700,
                "temperature": 0.2,
            },
            timeout=35,
        )
        _r.raise_for_status()
        return _r.json()["choices"][0]["message"]["content"].strip()
    except Exception as _exc:
        return f"Interpretare AI indisponibilă: {_exc}"


_STREAM_STYLE = (
    "border:1px solid var(--fp-border,#dee2e6);"
    "border-left:4px solid var(--fp-accent);"
    "border-radius:4px;padding:16px;"
    "background:var(--fp-bg-card);white-space:pre-wrap"
)

_CTX_INIT_ROLE = "user"
_CTX_INIT_ACK  = (
    "Am procesat integral datele financiare furnizate. "
    "Sunt pregătit să răspund la orice întrebare despre scenariul activ, "
    "conturi, entități, perioade, abateri sau ipoteze."
)

def _cfo_groq_stream(context: str, instructiune: str, placeholder) -> str:
    """Groq SSE streaming cu feedback imediat si batching pentru DOM rapid."""
    import requests as _req, json as _json

    _key   = os.getenv("GROQ_API_KEY", "")
    _model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    placeholder.markdown(
        f'<div style="{_STREAM_STYLE};color:var(--fp-text-muted,#666)">'
        f'<span style="animation:pulse 1s infinite">⏳</span> '
        f'<em>AI analizează datele financiare...</em></div>',
        unsafe_allow_html=True,
    )

    if not _key:
        placeholder.error("⚠️ GROQ_API_KEY nu este configurat în .env.")
        return ""

    _full    = ""
    _pending = 0
    _BATCH   = 35

    try:
        with _req.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {_key}", "Content-Type": "application/json"},
            json={
                "model":       _model,
                "messages":    [
                    {"role": "system", "content": _SYSTEM_CFO},
                    {"role": "user",   "content": (
                        f"=== DATE FINANCIARE ===\n{context}\n\n"
                        f"=== SARCINA SPECIFICA ===\n{instructiune}\n\n"
                        "Răspunde profesional, concis, cu cifre exacte din datele de mai sus."
                    )},
                ],
                "max_tokens":  800,
                "temperature": 0.3,
                "stream":      True,
            },
            stream=True,
            timeout=60,
        ) as _resp:
            if _resp.status_code != 200:
                placeholder.error(f"⚠️ Groq a returnat {_resp.status_code}: {_resp.text[:200]}")
                return ""

            for _line in _resp.iter_lines():
                if not _line or not _line.startswith(b"data: "):
                    continue
                _chunk = _line[6:]
                if _chunk == b"[DONE]":
                    break
                try:
                    _delta = _json.loads(_chunk)["choices"][0]["delta"].get("content", "")
                except Exception:
                    continue
                if not _delta:
                    continue

                _full    += _delta
                _pending += len(_delta)

                if _pending >= _BATCH:
                    placeholder.markdown(
                        f'<div style="{_STREAM_STYLE}">{_full}▌</div>',
                        unsafe_allow_html=True,
                    )
                    _pending = 0

        if _full:
            placeholder.markdown(
                f'<div style="{_STREAM_STYLE}">{_full}</div>',
                unsafe_allow_html=True,
            )

    except _req.exceptions.Timeout:
        placeholder.error("⚠️ Timeout — Groq nu a răspuns în 60s. Încearcă din nou.")
    except Exception as _exc:
        placeholder.error(f"⚠️ Eroare: {_exc}")

    return _full


_GROQ_PRIMARY   = os.getenv("GROQ_MODEL",          "llama-3.3-70b-versatile")
_GROQ_FALLBACK  = os.getenv("GROQ_MODEL_FALLBACK", "gemma2-9b-it")
_GEMINI_MODEL   = os.getenv("GEMINI_MODEL",        "gemini-2.0-flash")
_SSL_VERIFY     = os.getenv("SSL_VERIFY", "true").lower() not in ("false", "0", "no")


def _groq_generator(messages: list, model: str):
    """Generator pentru st.write_stream — yield text chunks din Groq SSE.

    Yield-uieste None ca sentinel daca primeste 429 (rate-limit),
    astfel incat caller-ul poate reincerca cu modelul fallback.
    """
    import requests as _rq, json as _js

    _key = os.getenv("GROQ_API_KEY", "")
    if not _key:
        yield "⚠️ GROQ_API_KEY nu este configurat în .env."
        return
    try:
        with _rq.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {_key}", "Content-Type": "application/json"},
            json={"model": model, "messages": messages,
                  "max_tokens": 1200, "temperature": 0.7, "stream": True},
            stream=True, timeout=60, verify=_SSL_VERIFY,
        ) as _r:
            if _r.status_code == 429:
                yield None
                return
            if _r.status_code != 200:
                yield f"⚠️ Groq {_r.status_code}: {_r.text[:200]}"
                return
            for _line in _r.iter_lines():
                if not _line or not _line.startswith(b"data: "):
                    continue
                _c = _line[6:]
                if _c == b"[DONE]":
                    break
                try:
                    _d = _js.loads(_c)["choices"][0]["delta"].get("content", "")
                    if _d:
                        yield _d
                except Exception:
                    pass
    except _rq.exceptions.Timeout:
        yield "⚠️ Timeout 60s — Groq nu răspunde."
    except Exception as _e:
        yield f"⚠️ Eroare conexiune: {_e}"


def _gemini_generator(messages: list):
    """Generator pentru st.write_stream — yield text chunks din Gemini SSE.

    Apeleaza Gemini REST API direct cu requests (fara SDK).
    Yield-uieste None ca sentinel daca primeste 429/RESOURCE_EXHAUSTED.
    Reincerca automat de 3 ori la erori de retea tranzitorii (10053 etc.).
    """
    import requests as _rq, json as _js, time as _time

    _key = os.getenv("GOOGLE_API_KEY", "")
    if not _key:
        yield "⚠️ GOOGLE_API_KEY nu este configurat în .env."
        return

    _system = next((m["content"] for m in messages if m["role"] == "system"), "")
    _user   = "\n\n".join(m["content"] for m in messages if m["role"] == "user")

    _ctx_kb = len(_user.encode("utf-8")) / 1024
    if _ctx_kb > 800:
        yield (
            f"⚠️ Contextul trimis este mare ({_ctx_kb:.0f} KB). "
            "Dacă conexiunea eșuează, un firewall/antivirus poate bloca request-ul.\n\n"
        )

    _body: dict = {
        "contents": [{"role": "user", "parts": [{"text": _user}]}],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 2048},
    }
    if _system:
        _body["systemInstruction"] = {"parts": [{"text": _system}]}

    _url_stream = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{_GEMINI_MODEL}:streamGenerateContent?alt=sse&key={_key}"
    )
    _url_batch = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{_GEMINI_MODEL}:generateContent?key={_key}"
    )

    _last_err = None
    for _attempt in range(3):
        if _attempt > 0:
            _time.sleep(2 * _attempt)
        _use_stream = (_attempt < 2)
        _url = _url_stream if _use_stream else _url_batch
        try:
            with _rq.post(
                _url,
                headers={"Content-Type": "application/json"},
                json=_body,
                stream=_use_stream,
                timeout=30,
                verify=_SSL_VERIFY,
            ) as _r:
                if _r.status_code == 429:
                    yield None
                    return
                if _r.status_code != 200:
                    _err = _r.text[:300]
                    if "RESOURCE_EXHAUSTED" in _err:
                        yield None
                    else:
                        yield f"⚠️ Gemini {_r.status_code}: {_err}"
                    return
                if _use_stream:
                    for _line in _r.iter_lines():
                        if not _line or not _line.startswith(b"data: "):
                            continue
                        _raw = _line[6:]
                        if _raw == b"[DONE]":
                            break
                        try:
                            _text = (
                                _js.loads(_raw)
                                ["candidates"][0]["content"]["parts"][0].get("text", "")
                            )
                            if _text:
                                yield _text
                        except Exception:
                            pass
                else:
                    try:
                        _parts = _r.json()["candidates"][0]["content"]["parts"]
                        yield "".join(p.get("text", "") for p in _parts)
                    except Exception as _pe:
                        yield f"⚠️ Eroare parsare răspuns Gemini: {_pe}"
            return
        except _rq.exceptions.Timeout:
            yield "⚠️ Timeout 120s — Gemini nu răspunde."
            return
        except (ConnectionError, OSError) as _e:
            _last_err = _e
            continue
        except Exception as _e:
            yield f"⚠️ Eroare Gemini: {_e}"
            return

    yield (
        f"⚠️ Conexiunea către Gemini a fost întreruptă după 3 încercări "
        f"({type(_last_err).__name__}). "
        "Posibil firewall/antivirus blochează request-ul. "
        "Încearcă să adaugi python.exe în excepțiile firewall-ului."
    )



def _stype(code: str) -> str:
    code = str(code).upper().strip()
    if code.startswith("RF"):
        return "RF"
    for t in ["BDG", "ACT", "SP"]:
        if code.startswith(t + "_"):
            return t
    return "OTHER"


def _rf_key(code: str):
    code = str(code).upper().strip()
    for pat in [r"^RF(\d{1,2})_(\d{4})$", r"^RF_(\d{1,2})_(\d{4})$",
                r"^RF_(\d{2})(\d{4})$",   r"^RF(\d{2})(\d{4})$"]:
        m = re.match(pat, code)
        if m:
            mo, yr = int(m.group(1)), int(m.group(2))
            if 1 <= mo <= 12:
                return (yr, mo)
    return None


def _year_from_code(code: str):
    for part in reversed(str(code).split("_")):
        if len(part) == 4 and part.isdigit():   return part
        if len(part) == 6 and part.isdigit():   return part[2:]
    return None


def _get_references(active_code: str, all_codes: set) -> dict:
    stype = _stype(active_code)
    year  = _year_from_code(active_code)
    budget_ref, prev_rf_ref, act_ref = None, None, None
    if year:
        c = f"BDG_{year}"
        if c in all_codes and c != active_code:
            budget_ref = c
        a = f"ACT_{year}"
        if a in all_codes and a != active_code:
            act_ref = a
    rf_codes = [c for c in all_codes if _rf_key(c) and c != active_code]
    if rf_codes:
        active_rf_key = _rf_key(active_code)
        if stype == "RF" and active_rf_key:
            previous    = [c for c in rf_codes if _rf_key(c) < active_rf_key]
            prev_rf_ref = max(previous, key=_rf_key) if previous else None
        elif stype == "BDG" and year:
            matched     = [c for c in rf_codes if _rf_key(c) and _rf_key(c)[0] == int(year)]
            prev_rf_ref = max(matched, key=_rf_key) if matched else None
        else:
            prev_rf_ref = max(rf_codes, key=_rf_key)
    return {"budget_ref": budget_ref, "prev_rf_ref": prev_rf_ref,
            "act_ref": act_ref, "stype": stype, "year": year}


def _safe_pct(a: float, b: float) -> float:
    return (a - b) / abs(b) * 100 if b != 0 else 0.


@st.cache_data(ttl=900, show_spinner=False)
def _cfo_measure_ids() -> dict:
    """measure_ids din ierarhia de conturi — ACEEAȘI bază ca Dashboard / Analiza."""
    try:
        return fp.build_measure_ids(normalize_hierarchy_df(get_dim_hierarchy("account")),
                                    get_dim_accounts())
    except Exception:
        return {}


def _pl_kpis(df: pd.DataFrame) -> dict:
    empty = dict(revenue=0., costs=0., nii=0., net=0.,
                 ebitda=0., ebitda_margin_pct=0., cir=0.)
    if df is None or df.empty:
        return empty
    k = fp.pl_kpis(df, _cfo_measure_ids(), get_dim_accounts())
    rev, cst, nii, net = (k.get("revenue", 0.), k.get("costs", 0.),
                          k.get("nii", 0.), k.get("net", 0.))
    ebitda = rev + cst
    return dict(
        revenue=rev, costs=cst, nii=nii, net=net, ebitda=ebitda,
        ebitda_margin_pct=ebitda / rev * 100 if rev != 0 else 0.,
        cir=abs(cst) / rev * 100 if rev != 0 else 0.,
    )


_MAT_TOL = 2.5


def _traffic_light(val: float, warn: float = -5., bad: float = -15.,
                   tol: float = _MAT_TOL, html: bool = False) -> str:
    if val >= tol:     label, color = "Favorabil", C_POS
    elif val >= -tol:  label, color = "Target",    C_POS
    elif val >= warn:  label, color = "Atenție",   "#E65100"
    elif val >= bad:   label, color = "Sub plan",  "#E65100"
    else:              label, color = "Critic",    C_NEG
    if html:
        icon = "●" if label in ("Favorabil", "Target", "Critic") else "◑"
        return f'<span style="color:{color};font-weight:700">{icon} {label}</span>'
    return label



page_header("Raport Executiv CFO")

_cfo_draft_tog_col, _ = st.columns([2, 5])
with _cfo_draft_tog_col:
    _cfo_preview_draft = st.toggle(
        "Include scenarii nepublicate (Draft)",
        value=False,
        key="cfo_preview_draft",
    )

_cfo_sc_key = f"cfo7_sc_list_{'draft' if _cfo_preview_draft else 'pub'}"
if _cfo_sc_key not in st.session_state:
    _sc_df = get_scenarios_including_drafts() if _cfo_preview_draft else get_published_scenarios()
    st.session_state[_cfo_sc_key] = sorted(
        _sc_df["scenario_code"].dropna().tolist()
    ) if not _sc_df.empty else []
    st.session_state["cfo7_draft_codes"] = set(
        _sc_df.loc[_sc_df["is_draft_only"] == 1, "scenario_code"].tolist()
        if _cfo_preview_draft and "is_draft_only" in _sc_df.columns else []
    )
_sc_all = st.session_state[_cfo_sc_key]
_cfo_draft_codes = st.session_state.get("cfo7_draft_codes", set())
_cfo_sc_fmt = lambda c: f"{c} [DRAFT]" if c in _cfo_draft_codes else c

_sc_col, _ = st.columns([2, 5])
with _sc_col:
    _sc_sel = st.selectbox(
        "Scenariu",
        options=["— selectează —"] + _sc_all,
        key="cfo7_scenario",
        label_visibility="collapsed",
        format_func=lambda c: c if c == "— selectează —" else _cfo_sc_fmt(c),
    )
    active_scenario = None if _sc_sel == "— selectează —" else _sc_sel

if not active_scenario:
    st.info("Selectează un scenariu RF sau BDG pentru a genera raportul.")
    st.stop()

_dims_key = "cfo7_dims"
if _dims_key in st.session_state and "seg_lookup" not in st.session_state[_dims_key]:
    del st.session_state[_dims_key]
if _dims_key not in st.session_state:
    with st.spinner("Se încarcă dimensiunile..."):
        _accounts_df = get_dim_accounts()
        _entities_df = get_dim_entities()
        _depts_df    = get_dim_departments()
        _segs_df     = get_dim_segments()
        _prods_df    = get_dim_products()
        _covs_df     = get_dim_coverages()
        st.session_state[_dims_key] = {
            "acc_lookup":    build_dim_lookup(_accounts_df, "account_id",    "account_name"),
            "entity_lookup": build_dim_lookup(_entities_df, "entity_id",     "entity_name"),
            "dept_lookup":   build_dim_lookup(_depts_df,    "department_id", "department_name"),
            "seg_lookup":    build_dim_lookup(_segs_df,     "segment_id",    "segment_name")  if not _segs_df.empty  else {},
            "prod_lookup":   build_dim_lookup(_prods_df,    "product_id",    "product_name")  if not _prods_df.empty else {},
            "cov_lookup":    build_dim_lookup(_covs_df,     "coverage_id",   "coverage_name") if not _covs_df.empty  else {},
            "entities_df":   _entities_df,
            "depts_df":      _depts_df,
        }
acc_lookup    = st.session_state[_dims_key]["acc_lookup"]
entity_lookup = st.session_state[_dims_key]["entity_lookup"]
dept_lookup   = st.session_state[_dims_key]["dept_lookup"]
seg_lookup    = st.session_state[_dims_key]["seg_lookup"]
prod_lookup   = st.session_state[_dims_key]["prod_lookup"]
cov_lookup    = st.session_state[_dims_key]["cov_lookup"]
entities_df   = st.session_state[_dims_key]["entities_df"]
depts_df      = st.session_state[_dims_key]["depts_df"]

all_codes   = set(_sc_all)
refs        = _get_references(active_scenario, all_codes)
budget_ref  = refs["budget_ref"]
prev_rf_ref = refs["prev_rf_ref"]
act_ref     = refs["act_ref"]
year        = refs["year"]
load_codes  = tuple(sorted(
    {active_scenario}
    | ({budget_ref}  if budget_ref  else set())
    | ({prev_rf_ref} if prev_rf_ref else set())
    | ({act_ref}     if act_ref     else set())
))

_fact_key = f"cfo7_fact_{active_scenario}{'_d' if _cfo_preview_draft else ''}"
if _fact_key not in st.session_state:
    with st.spinner("Se încarcă datele scenariului..."):
        _cfo_load_fn = get_fact_multi if _cfo_preview_draft else get_fact_only
        _loaded = _cfo_load_fn(load_codes)
        st.session_state[_fact_key] = _loaded.drop(columns=["_data_source"], errors="ignore")
fact_df = st.session_state[_fact_key]

if _cfo_preview_draft and active_scenario in _cfo_draft_codes:
    st.info(
        f"**{active_scenario} — DRAFT nepublicat.** "
        "Datele provin din ForecastDraft (prognoză generată, neaprobată încă). "
        "Mergi la **Workflow Aprobare** pentru a publica.",
        icon="ℹ️",
    )

fc_df  = fact_df[fact_df["scenario_code"] == active_scenario].copy() if not fact_df.empty else pd.DataFrame()
bdg_df = fact_df[fact_df["scenario_code"] == budget_ref].copy()  if budget_ref  and not fact_df.empty else pd.DataFrame()
prf_df = fact_df[fact_df["scenario_code"] == prev_rf_ref].copy() if prev_rf_ref and not fact_df.empty else pd.DataFrame()
arf_df = fact_df[fact_df["scenario_code"] == act_ref].copy()     if act_ref     and not fact_df.empty else pd.DataFrame()

_filter_year = (
    _year_from_code(budget_ref) if (budget_ref and not bdg_df.empty)
    else (int(year) if year else None)
)
if _filter_year is not None and "fiscal_year" in fact_df.columns:
    _yr = int(_filter_year)

    def _filt_yr(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty or "fiscal_year" not in df.columns:
            return df
        return df[df["fiscal_year"] == _yr].copy()

    fc_df  = _filt_yr(fc_df)
    bdg_df = _filt_yr(bdg_df)
    prf_df = _filt_yr(prf_df)
    arf_df = _filt_yr(arf_df)

ref_df    = bdg_df if not bdg_df.empty else (prf_df if not prf_df.empty else arf_df)
ref_label = budget_ref or prev_rf_ref or act_ref or "—"

fc_kpi  = _pl_kpis(fc_df)
ref_kpi = _pl_kpis(ref_df)


rev_dp    = _safe_pct(fc_kpi["revenue"],  ref_kpi["revenue"])
costs_dp  = _safe_pct(abs(fc_kpi["costs"]), abs(ref_kpi["costs"]))
ebitda_dp = _safe_pct(fc_kpi["ebitda"],   ref_kpi["ebitda"])
margin_dp = fc_kpi["ebitda_margin_pct"] - ref_kpi["ebitda_margin_pct"]
cir_dp    = fc_kpi["cir"] - ref_kpi["cir"]

ref_parts = []
if budget_ref:   ref_parts.append(f"Plan → <strong>{budget_ref}</strong>")
if prev_rf_ref:  ref_parts.append(f"RF anterior → <strong>{prev_rf_ref}</strong>")
if act_ref and not budget_ref and not prev_rf_ref:
    ref_parts.append(f"Realizat → <strong>{act_ref}</strong>")
if ref_parts:
    st.markdown(
        f'<div style="font-size:0.78rem;color:{C_NEUTRAL};margin-bottom:12px">'
        f'Referință: {", ".join(ref_parts)}</div>',
        unsafe_allow_html=True,
    )

tab_exec, tab_ent, tab_ai, tab_export = st.tabs([
    "Executive",
    "Entități & Departamente",
    "Narativă AI",
    "Export",
])


with tab_exec:

    if ebitda_dp >= -_MAT_TOL and rev_dp >= -_MAT_TOL:
        _bg, _bd, _icon = "#e8f5e9", "#2e7d32", "●"
        _verdict = "Performanță conform planului"
    elif ebitda_dp >= -5 or rev_dp >= -5:
        _bg, _bd, _icon = "#fff8e6", "#f4a100", "◑"
        _verdict = "Atenție — monitorizare necesară"
    else:
        _bg, _bd, _icon = "#fdecea", "#d32f2f", "●"
        _verdict = "Situație critică — intervenție necesară"

    _ebitda_label = (
        f"EBITDA {fmt_fin(fc_kpi['ebitda'], unit='M')} "
        f"({ebitda_dp:+.1f}% vs {ref_label})"
    )
    _rev_label = (
        f"Venituri {fmt_fin(fc_kpi['revenue'], unit='M')} "
        f"({rev_dp:+.1f}%)"
    )
    _margin_label = (
        f"Marjă {fc_kpi['ebitda_margin_pct']:.1f}% "
        f"({margin_dp:+.1f}pp)"
    )
    st.markdown(
        f"<div style='background:{_bg};border-left:6px solid {_bd};"
        f"border-radius:8px;padding:14px 20px;margin-bottom:16px'>"
        f"<span style='font-size:1.1rem;font-weight:700;color:{_bd}'>"
        f"{_icon}&nbsp; {_verdict}</span>"
        f"<span style='color:#555;font-size:0.87rem;margin-left:20px'>"
        f"{_ebitda_label}&nbsp;&nbsp;·&nbsp;&nbsp;"
        f"{_rev_label}&nbsp;&nbsp;·&nbsp;&nbsp;"
        f"{_margin_label}"
        f"</span></div>",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _ach = (fc_kpi["revenue"] / ref_kpi["revenue"] * 100) if ref_kpi["revenue"] != 0 else None
        kpi_card(
            "Venituri cumulate",
            fmt_fin(fc_kpi["revenue"], unit="M", decimals=1),
            delta=f"Realizare {_ach:.1f}% din plan" if _ach else f"{rev_dp:+.1f}% vs {ref_label}",
            delta_positive=(rev_dp >= -_MAT_TOL),
            accent="pos" if rev_dp >= -_MAT_TOL else "neg",
            icon="↗",
        )
    with k2:
        kpi_card(
            "EBITDA",
            fmt_fin(fc_kpi["ebitda"], unit="M", decimals=1),
            delta=f"{ebitda_dp:+.1f}% vs {ref_label}",
            delta_positive=(ebitda_dp >= -_MAT_TOL),
            accent="pos" if ebitda_dp >= -_MAT_TOL else "neg",
            icon="◆",
        )
    with k3:
        kpi_card(
            "Marjă EBITDA",
            f"{fc_kpi['ebitda_margin_pct']:.1f}%",
            delta=f"{margin_dp:+.1f}pp vs {ref_label}",
            delta_positive=(margin_dp >= 0),
            accent="gold",
            icon="⊕",
        )
    with k4:
        kpi_card(
            "CIR (Cost/Venit)",
            f"{fc_kpi['cir']:.1f}%",
            delta=f"{cir_dp:+.1f}pp vs {ref_label}",
            delta_positive=(cir_dp <= _MAT_TOL),
            accent="pos" if cir_dp <= _MAT_TOL else "neg",
            icon="◈",
        )

    st.divider()

    col_wf, col_tr = st.columns(2)

    with col_wf:
        st.markdown(
            "<p style='font-size:0.78rem;color:var(--fp-text-muted);margin-bottom:4px'>"
            "Ce a generat diferența față de plan?</p>",
            unsafe_allow_html=True,
        )
        if not ref_df.empty:
            _drev   = fc_kpi["revenue"] - ref_kpi["revenue"]
            _dcosts = fc_kpi["costs"]   - ref_kpi["costs"]
            fig_wf  = go.Figure(go.Waterfall(
                x=[ref_label, "Δ Venituri", "Δ Cheltuieli", active_scenario],
                y=[ref_kpi["ebitda"], _drev, _dcosts, fc_kpi["ebitda"]],
                measure=["absolute", "relative", "relative", "total"],
                connector={"line": {"color": C_NEUTRAL, "width": 1, "dash": "dot"}},
                increasing={"marker": {"color": CHART_POS}},
                decreasing={"marker": {"color": CHART_NEG}},
                totals={"marker":    {"color": C_NAVY_MID}},
                text=[fmt_fin(ref_kpi["ebitda"], unit="M"),
                      f"{_drev:+,.0f}", f"{_dcosts:+,.0f}",
                      fmt_fin(fc_kpi["ebitda"], unit="M")],
                textposition="outside",
                hovertemplate="%{x}<br>%{y:+,.1f}<extra></extra>",
            ))
            apply_chart_layout(
                fig_wf,
                title=f"Descompunere EBITDA — {ref_label} → {active_scenario}",
                height=320,
            )
            st.plotly_chart(fig_wf, use_container_width=True)
        else:
            st.info("Nu există date de referință pentru descompunere EBITDA.")

    with col_tr:
        st.markdown(
            "<p style='font-size:0.78rem;color:var(--fp-text-muted);margin-bottom:4px'>"
            "Tendință — ne îmbunătățim sau ne deteriorăm?</p>",
            unsafe_allow_html=True,
        )
        def _pl_only(_df):
            if _df.empty or "statement_type" not in _df.columns:
                return _df
            return _df[_df["statement_type"].astype(str).str.upper() == "PL"]
        _fc_pl  = _pl_only(fc_df)
        _ref_pl = _pl_only(ref_df)
        if not _fc_pl.empty and "period_id" in _fc_pl.columns:
            _fc_m = (_fc_pl.groupby("period_id")["mtd_rpt_amount"].sum()
                     .reset_index().rename(columns={"mtd_rpt_amount": "fc_mtd"}))
            if not _ref_pl.empty and "period_id" in _ref_pl.columns:
                _ref_m = (_ref_pl.groupby("period_id")["mtd_rpt_amount"].sum()
                          .reset_index().rename(columns={"mtd_rpt_amount": "ref_mtd"}))
                _trend = (_fc_m.merge(_ref_m, on="period_id", how="outer")
                          .fillna(0).sort_values("period_id"))
            else:
                _trend = _fc_m.copy()
                _trend["ref_mtd"] = 0.
                _trend = _trend.sort_values("period_id")
            _trend["achiev_pct"] = _trend.apply(
                lambda r: r["fc_mtd"] / r["ref_mtd"] * 100 if r["ref_mtd"] != 0 else None,
                axis=1,
            )
            _trend["label"] = (
                _trend["period_id"].map(MONTH_NAMES_RO)
                .fillna(_trend["period_id"].astype(str))
            )
            fig_tr = go.Figure()
            fig_tr.add_trace(go.Bar(
                x=_trend["label"], y=_trend["fc_mtd"],
                name=active_scenario, marker_color=C_NAVY,
                hovertemplate="%{x}<br>Actuale: %{y:,.0f}<extra></extra>",
            ))
            fig_tr.add_trace(go.Bar(
                x=_trend["label"], y=_trend["ref_mtd"],
                name=ref_label, marker_color=C_GOLD, opacity=0.7,
                hovertemplate="%{x}<br>Plan: %{y:,.0f}<extra></extra>",
            ))
            if _trend["achiev_pct"].notna().any():
                _ach_max = float(_trend["achiev_pct"].dropna().max())
                fig_tr.add_trace(go.Scatter(
                    x=_trend["label"], y=_trend["achiev_pct"],
                    name="Realizare %", mode="lines+markers",
                    line=dict(color="#d32f2f", width=2, dash="dot"),
                    marker=dict(size=5), yaxis="y2",
                    hovertemplate="%{x}<br>Realizare: %{y:.1f}%<extra></extra>",
                ))
                fig_tr.add_trace(go.Scatter(
                    x=_trend["label"], y=[100] * len(_trend),
                    mode="lines", line=dict(color="#adb5bd", width=1, dash="dash"),
                    yaxis="y2", hoverinfo="skip", showlegend=False,
                ))
                fig_tr.update_layout(
                    barmode="group",
                    yaxis2=dict(
                        title="Realizare %", overlaying="y", side="right",
                        showgrid=False, ticksuffix="%",
                        range=[0, max(150., _ach_max * 1.15)],
                    ),
                )
            else:
                fig_tr.update_layout(barmode="group")
            apply_chart_layout(
                fig_tr,
                title=f"Evoluție lunară — {active_scenario} vs {ref_label}",
                height=320,
            )
            st.plotly_chart(fig_tr, use_container_width=True)
        else:
            st.info("Date insuficiente pentru trend lunar.")

    st.divider()

    col_g, col_tl = st.columns(2)

    with col_g:
        st.markdown(
            "<p style='font-size:0.78rem;color:var(--fp-text-muted);margin-bottom:4px'>"
            "Marjă EBITDA față de target</p>",
            unsafe_allow_html=True,
        )
        _ebitda_target = 55
        _bar_col = C_POS if fc_kpi["ebitda_margin_pct"] >= _ebitda_target else C_GOLD
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=fc_kpi["ebitda_margin_pct"],
            delta={"reference": ref_kpi["ebitda_margin_pct"], "valueformat": ".1f"},
            gauge={
                "axis": {"range": [-20, 80]},
                "bar":  {"color": _bar_col},
                "steps": [
                    {"range": [-20, 0],             "color": "#FFCDD2"},
                    {"range": [0, _ebitda_target],  "color": "#FFF9C4"},
                    {"range": [_ebitda_target, 80], "color": "#C8E6C9"},
                ],
                "threshold": {
                    "line": {"color": C_GOLD, "width": 3},
                    "thickness": 0.75, "value": _ebitda_target,
                },
            },
            number={"suffix": "%", "valueformat": ".1f"},
            title={
                "text": f"Marjă EBITDA  (target {_ebitda_target}%)",
                "font": {"color": "#F8FAFC" if _dark else "#0F172A", "size": 13},
            },
        ))
        fig_gauge.update_layout(
            height=260,
            margin=dict(l=20, r=20, t=50, b=10),
            paper_bgcolor="#020617" if _dark else "#FFFFFF",
            font=dict(family="Inter, Segoe UI, Arial",
                      color="#F8FAFC" if _dark else "#0F172A"),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.caption(
            "🟢 peste target (eficient) · 🟡 sub target · 🔴 marjă negativă."
        )

    with col_tl:
        st.markdown(
            "<p style='font-size:0.78rem;color:var(--fp-text-muted);margin-bottom:8px'>"
            "Status KPI-uri față de referință</p>",
            unsafe_allow_html=True,
        )
        _kpi_sema = [
            ("Venituri",      rev_dp,    "%",  "mai mari față de plan înseamnă creștere"),
            ("Cheltuieli",   -costs_dp,  "%",  "negative = supracheltuire față de plan"),
            ("EBITDA",        ebitda_dp, "%",  "profitabilitate operațională"),
            ("Marjă EBITDA",  margin_dp, "pp", "eficiență structurală"),
            ("CIR",          -cir_dp,    "pp", "eficiență costuri; mai mic = mai bine"),
        ]
        for _kn, _kv, _ksuf, _hint in _kpi_sema:
            _tl  = _traffic_light(_kv, html=True)
            _bw  = min(max(int(abs(_kv) * 2), 1), 40)
            _kc  = C_POS if _kv >= -_MAT_TOL else ("#E65100" if _kv >= -5 else C_NEG)
            _bar = "█" * _bw + "░" * max(0, 40 - _bw)
            st.markdown(
                f'{_tl}&nbsp;&nbsp;'
                f'<span style="font-weight:600;color:var(--fp-text-primary)">{_kn}</span>'
                f'&nbsp;&nbsp;<code style="font-size:0.68rem">{_bar[:18]}</code>'
                f'&nbsp;&nbsp;<span style="color:{_kc};font-weight:700">'
                f'{_kv:+.1f}{_ksuf}</span>'
                f'&nbsp;<span style="font-size:0.72rem;color:var(--fp-text-muted)">— {_hint}</span>',
                unsafe_allow_html=True,
            )
        st.markdown(
            f"<p style='font-size:0.72rem;color:var(--fp-text-muted);margin-top:10px'>"
            f"Praguri: Verde = pe plan (±{_MAT_TOL:.1f}) · Portocaliu = −{_MAT_TOL:.1f}…−15 · Roșu &lt; −15</p>",
            unsafe_allow_html=True,
        )


with tab_ent:
    st.markdown(
        f"<p style='font-size:0.85rem;font-weight:700;text-transform:uppercase;"
        f"letter-spacing:0.06em;color:var(--fp-accent);margin-bottom:8px'>"
        f"Breakdown dimensional — {active_scenario}</p>",
        unsafe_allow_html=True,
    )

    dim_sel = st.radio("Dimensiune", ["Entitate", "Centru de cost"],
                       horizontal=True, key="cfo_ent_dim")

    if "cfo7_hier_ent" not in st.session_state:
        with st.spinner("Se încarcă ierarhia dimensională..."):
            st.session_state["cfo7_hier_ent"]  = get_dim_hierarchy("entity")
            st.session_state["cfo7_hier_dept"] = get_dim_hierarchy("department")
    _hier_ent_raw  = st.session_state["cfo7_hier_ent"]
    _hier_dept_raw = st.session_state["cfo7_hier_dept"]

    dim_col    = "entity_id"    if dim_sel == "Entitate" else "department_id"
    dim_lkp    = entity_lookup  if dim_sel == "Entitate" else dept_lookup
    _hier_raw  = _hier_ent_raw  if dim_sel == "Entitate" else _hier_dept_raw
    _fix_level = _HIER_LEVEL_ENT if dim_sel == "Entitate" else _HIER_LEVEL_DEPT

    def _pl_only_ent(_df):
        if _df.empty or "statement_type" not in _df.columns:
            return _df
        return _df[_df["statement_type"].astype(str).str.upper() == "PL"]
    _fc_ent_src  = _pl_only_ent(fc_df)
    _ref_ent_src = _pl_only_ent(ref_df)

    if not _fc_ent_src.empty and dim_col in _fc_ent_src.columns:
        ent_fc = _fc_ent_src.groupby(dim_col).agg(
            revenue=("mtd_rpt_amount", lambda x: float(x[x > 0].sum())),
            costs  =("mtd_rpt_amount", lambda x: float(x[x <= 0].sum())),
            total  =("mtd_rpt_amount", "sum"),
        ).reset_index()
        ent_fc["ebitda"] = ent_fc["revenue"] + ent_fc["costs"]
        ent_fc["name"]   = ent_fc[dim_col].map(dim_lkp).fillna(ent_fc[dim_col].astype(str))

        if not _ref_ent_src.empty and dim_col in _ref_ent_src.columns:
            _ref_g = (_ref_ent_src.groupby(dim_col)["mtd_rpt_amount"].sum()
                      .reset_index().rename(columns={"mtd_rpt_amount": "ref_ytd"}))
            ent_fc = ent_fc.merge(_ref_g, on=dim_col, how="left")
            ent_fc["ref_ytd"] = ent_fc["ref_ytd"].fillna(0)
        else:
            ent_fc["ref_ytd"] = 0.

        _anc_by_id: dict = {}
        if _hier_raw is not None and _fix_level is not None:
            _dim_df       = entities_df if dim_sel == "Entitate" else depts_df
            _dim_name_col = "entity_name" if dim_sel == "Entitate" else "department_name"
            _anc_by_id = build_ancestor_map_by_id(
                _hier_raw, _dim_df, dim_col, _dim_name_col,
                target_level=_fix_level, fallback_label="Unassigned",
            )
            if _anc_by_id:
                ent_fc["group"] = ent_fc[dim_col].map(_anc_by_id).fillna("Unassigned")
                ent_fc = ent_fc.groupby("group").agg(
                    revenue=("revenue", "sum"), costs=("costs", "sum"),
                    total=("total", "sum"),     ebitda=("ebitda", "sum"),
                    ref_ytd=("ref_ytd", "sum"),
                ).reset_index().rename(columns={"group": "name"})

        ent_fc["variance"] = ent_fc["total"] - ent_fc["ref_ytd"]
        ent_fc["var_pct"]  = ent_fc.apply(lambda r: _safe_pct(r["total"], r["ref_ytd"]), axis=1)
        ent_fc["traffic"]  = ent_fc["var_pct"].apply(_traffic_light)
        ent_fc["margin"]   = (ent_fc["ebitda"] / ent_fc["revenue"] * 100).where(ent_fc["revenue"] != 0)
        ent_fc = ent_fc.sort_values("total", key=abs, ascending=False).reset_index(drop=True)

        chart_left, chart_right = st.columns(2)
        with chart_left:
            fig_ent = go.Figure()
            fig_ent.add_trace(go.Bar(name="Venituri",   x=ent_fc["name"], y=ent_fc["revenue"],      marker_color=CHART_POS))
            fig_ent.add_trace(go.Bar(name="Cheltuieli", x=ent_fc["name"], y=ent_fc["costs"].abs(),  marker_color=CHART_NEG))
            fig_ent.add_trace(go.Bar(name="EBITDA",     x=ent_fc["name"], y=ent_fc["ebitda"],       marker_color=C_NAVY_MID))
            apply_chart_layout(fig_ent, title=f"{dim_sel} — Venituri / Cheltuieli / EBITDA", height=420)
            fig_ent.update_layout(barmode="group", margin=dict(l=10, r=10, t=45, b=110),
                                  xaxis_tickangle=-45,
                                  legend=dict(orientation="h", yanchor="bottom", y=1.02))
            st.plotly_chart(fig_ent, use_container_width=True)

        with chart_right:
            _pie = ent_fc[ent_fc["total"].abs() > 0].copy()
            _pie["total_abs"] = _pie["total"].abs()
            fig_pie = px.pie(_pie, values="total_abs", names="name",
                             title=f"Pondere P&L — {dim_sel}",
                             color_discrete_sequence=CHART_COLORS)
            fig_pie.update_traces(textposition="inside", textinfo="percent+label")
            fig_pie.update_layout(
                height=420, showlegend=False,
                margin=dict(l=10, r=10, t=45, b=10),
                paper_bgcolor="#020617" if _dark else "#FFFFFF",
                font=dict(family="Inter, Segoe UI, Arial",
                          color="#F8FAFC" if _dark else "#0F172A"),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        st.dataframe(
            ent_fc[["traffic", "name", "revenue", "costs", "ebitda", "margin", "variance", "var_pct"]]
            .rename(columns={
                "traffic": "Status", "name": dim_sel,
                "revenue": "Venituri", "costs": "Cheltuieli",
                "ebitda": "EBITDA", "margin": "Marjă %",
                "variance": f"Δ vs {ref_label}", "var_pct": "Δ %",
            }),
            use_container_width=True, hide_index=True,
            column_config={
                "Venituri":         st.column_config.NumberColumn(format="%.1f M"),
                "Cheltuieli":       st.column_config.NumberColumn(format="%.1f M"),
                "EBITDA":           st.column_config.NumberColumn(format="%.1f M"),
                f"Δ vs {ref_label}": st.column_config.NumberColumn(format="%.1f M"),
                "Δ %":              st.column_config.NumberColumn(format="%+.1f%%"),
                "Marjă %":          st.column_config.NumberColumn(format="%.1f%%"),
            },
        )

        st.divider()
        st.markdown(
            f"<p style='font-size:0.85rem;font-weight:700;text-transform:uppercase;"
            f"letter-spacing:0.06em;color:var(--fp-accent);margin-bottom:8px'>"
            f"Detaliu conturi — per {dim_sel.lower()}</p>",
            unsafe_allow_html=True,
        )
        _dim_options = ["— toate —"] + sorted(ent_fc["name"].dropna().tolist())
        _sel_dim = st.selectbox(f"Filtrare {dim_sel.lower()}", options=_dim_options,
                                key="cfo_dim_acc_detail")

        if _sel_dim != "— toate —":
            if _anc_by_id:
                _keep_ids = {k for k, v in _anc_by_id.items() if v == _sel_dim}
            else:
                _keep_ids = {k for k, v in dim_lkp.items() if v == _sel_dim}
            _acc_src = fc_df[fc_df[dim_col].isin(_keep_ids)] if dim_col in fc_df.columns else fc_df
            _ref_src = (ref_df[ref_df[dim_col].isin(_keep_ids)]
                        if not ref_df.empty and dim_col in ref_df.columns else ref_df)
        else:
            _acc_src, _ref_src = fc_df, ref_df

        if not _acc_src.empty:
            _ag = (_acc_src.groupby("account_id")["ytd_rpt_amount"].sum()
                   .reset_index().rename(columns={"ytd_rpt_amount": "fc_ytd"}))
            _ag["Cont"] = _ag["account_id"].map(acc_lookup).fillna("N/A")
            _ag["Tip"]  = _ag["fc_ytd"].apply(lambda x: "Venit" if x > 0 else "Cheltuială")
            if not _ref_src.empty:
                _rg = (_ref_src.groupby("account_id")["ytd_rpt_amount"].sum()
                       .reset_index().rename(columns={"ytd_rpt_amount": "ref_ytd"}))
                _ag = _ag.merge(_rg, on="account_id", how="left")
                _ag["ref_ytd"] = _ag["ref_ytd"].fillna(0.)
            else:
                _ag["ref_ytd"] = 0.
            _ag["abatere"]  = _ag["fc_ytd"] - _ag["ref_ytd"]
            _ag["abat_pct"] = _ag.apply(lambda r: _safe_pct(r["fc_ytd"], r["ref_ytd"]), axis=1)
            _ag["Status"]   = _ag["abat_pct"].apply(_traffic_light)
            _ag = _ag.sort_values("fc_ytd", key=abs, ascending=False)
            st.dataframe(
                _ag[["Status", "Cont", "Tip", "fc_ytd", "ref_ytd", "abatere", "abat_pct"]]
                .rename(columns={
                    "fc_ytd":   f"{active_scenario}",
                    "ref_ytd":  f"{ref_label}",
                    "abatere":  "Abatere",
                    "abat_pct": "Abatere %",
                }),
                use_container_width=True, hide_index=True,
                column_config={
                    f"{active_scenario}": st.column_config.NumberColumn(format="%.1f M"),
                    f"{ref_label}":       st.column_config.NumberColumn(format="%.1f M"),
                    "Abatere":            st.column_config.NumberColumn(format="%.1f M"),
                    "Abatere %":          st.column_config.NumberColumn(format="%+.1f%%"),
                },
            )
        else:
            st.info("Nu există date pentru selecția curentă.")
    else:
        st.info("Date insuficiente pentru breakdown dimensional.")



def _build_cfo_context() -> str:
    """Context financiar complet pentru Groq (128k tokens disponibili).

    Structura:
    1. KPI agregat total + vs referinta
    2. KPI pe an (toate anele din scenariu)
    3. Venituri lunare per an si per luna (toate perioadele din DB)
    4. Cheltuieli lunare per an si per luna
    5. Toate conturile cu total per an (nu doar top 10)
    6. Toate conturile vs referinta (abatere completa)
    7. Daca exista coloane entitate/departament: breakdown per entitate per an
    """
    lines = [
        f"CONTEXT FINANCIAR COMPLET — {active_scenario}",
        f"Referință de comparație: {ref_label}",
        f"Moneda: RON (sau unitatea de raportare din sistem)",
        "",
    ]

    lines += [
        "=== 1. KPI TOTAL (toate perioadele cumulate) ===",
        f"  Venituri totale:   {fc_kpi['revenue']:,.2f}",
        f"  Cheltuieli totale: {fc_kpi['costs']:,.2f}",
        f"  EBITDA:            {fc_kpi['ebitda']:,.2f}",
        f"  Marjă EBITDA:      {fc_kpi['ebitda_margin_pct']:.2f}%",
        f"  CIR:               {fc_kpi['cir']:.2f}%",
        f"  --- vs referință ({ref_label}) ---",
        f"  Venituri ref:      {ref_kpi['revenue']:,.2f}  (Δ {rev_dp:+.2f}%)",
        f"  Cheltuieli ref:    {ref_kpi['costs']:,.2f}  (Δ {costs_dp:+.2f}%)",
        f"  EBITDA ref:        {ref_kpi['ebitda']:,.2f}  (Δ {ebitda_dp:+.2f}%)",
        f"  Marjă EBITDA ref:  {ref_kpi['ebitda_margin_pct']:.2f}%  (Δ {margin_dp:+.2f}pp)",
        "",
    ]

    if fc_df.empty or "period_id" not in fc_df.columns or "ytd_rpt_amount" not in fc_df.columns:
        lines.append("(Nu există date detaliate disponibile.)")
        return "\n".join(lines)

    _pid_max = int(fc_df["period_id"].dropna().max())
    _yyyymm  = _pid_max > 100

    _by_acc_total = fc_df.groupby("account_id")["ytd_rpt_amount"].sum()
    _rev_ids  = set(_by_acc_total[_by_acc_total > 0].index)
    _cost_ids = set(_by_acc_total[_by_acc_total <= 0].index)

    if _yyyymm:
        _fc = fc_df.copy()
        _fc["_year"]  = (_fc["period_id"] // 100).astype(int)
        _fc["_month"] = (_fc["period_id"] % 100).astype(int)

        _all_years = sorted(_fc["_year"].unique())

        lines.append("=== 2. KPI PE AN ===")
        for _yr in _all_years:
            _fy = _fc[_fc["_year"] == _yr]
            _rv = float(_fy[_fy["account_id"].isin(_rev_ids)]["ytd_rpt_amount"].sum())
            _cs = float(_fy[_fy["account_id"].isin(_cost_ids)]["ytd_rpt_amount"].sum())
            _eb = _rv + _cs
            _mg = (_eb / _rv * 100) if _rv != 0 else 0.
            lines.append(f"  {_yr}: Venituri={_rv:,.2f}  Cheltuieli={_cs:,.2f}  EBITDA={_eb:,.2f}  Marjă={_mg:.1f}%")
        lines.append("")

        lines.append("=== 3. VENITURI LUNARE (MTD) — per an și lună ===")
        _rev_monthly = (
            _fc[_fc["account_id"].isin(_rev_ids)]
            .groupby(["_year", "_month"])["ytd_rpt_amount"].sum()
            .sort_index()
        )
        _cur_yr = None
        for (yr, mo), val in _rev_monthly.items():
            if yr != _cur_yr:
                lines.append(f"  Anul {yr}:")
                _cur_yr = yr
            mo_name = MONTH_NAMES_RO[mo] if 1 <= mo <= 12 else str(mo)
            lines.append(f"    {mo_name} ({yr}-{mo:02d}): {val:,.2f}")
        lines.append("")

        lines.append("=== 4. CHELTUIELI LUNARE — per an și lună ===")
        _cost_monthly = (
            _fc[_fc["account_id"].isin(_cost_ids)]
            .groupby(["_year", "_month"])["ytd_rpt_amount"].sum()
            .sort_index()
        )
        _cur_yr = None
        for (yr, mo), val in _cost_monthly.items():
            if yr != _cur_yr:
                lines.append(f"  Anul {yr}:")
                _cur_yr = yr
            mo_name = MONTH_NAMES_RO[mo] if 1 <= mo <= 12 else str(mo)
            lines.append(f"    {mo_name} ({yr}-{mo:02d}): {val:,.2f}")
        lines.append("")

        _ACC_LIMIT = int(os.getenv("GROQ_CTX_ACC_LIMIT", "60"))
        lines.append(f"=== 5. TOP {_ACC_LIMIT} CONTURI — total per an (sortate dupa valoare absoluta) ===")
        _acc_yr = _fc.groupby(["account_id", "_year"])["ytd_rpt_amount"].sum().reset_index()
        _acc_total = _fc.groupby("account_id")["ytd_rpt_amount"].sum().abs().sort_values(ascending=False)
        for aid in _acc_total.index[:_ACC_LIMIT]:
            _aname = acc_lookup.get(aid, str(aid))
            _tip   = "Venit" if aid in _rev_ids else "Cheltuială"
            _parts = []
            for _yr in _all_years:
                _v = float(_acc_yr[(_acc_yr["account_id"] == aid) & (_acc_yr["_year"] == _yr)]["ytd_rpt_amount"].sum())
                _parts.append(f"{_yr}={_v:,.2f}")
            lines.append(f"  [{_tip}] {_aname}: {' | '.join(_parts)}")
        lines.append("")

    else:
        _all_months = sorted(fc_df["period_id"].dropna().unique().astype(int))

        lines.append("=== 2. KPI PE LUNĂ (scenariu single-year) ===")
        for mo in _all_months:
            _fm = fc_df[fc_df["period_id"] == mo]
            _rv = float(_fm[_fm["account_id"].isin(_rev_ids)]["ytd_rpt_amount"].sum())
            _cs = float(_fm[_fm["account_id"].isin(_cost_ids)]["ytd_rpt_amount"].sum())
            mo_name = MONTH_NAMES_RO[mo] if 1 <= mo <= 12 else str(mo)
            lines.append(f"  {mo_name}: Venituri={_rv:,.2f}  Cheltuieli={_cs:,.2f}  EBITDA={_rv+_cs:,.2f}")
        lines.append("")

        _ACC_LIMIT_SY = int(os.getenv("GROQ_CTX_ACC_LIMIT", "60"))
        lines.append(f"=== 3. TOP {_ACC_LIMIT_SY} CONTURI — total ===")
        _acc_total = fc_df.groupby("account_id")["ytd_rpt_amount"].sum().sort_values(key=abs, ascending=False)
        for aid, val in list(_acc_total.items())[:_ACC_LIMIT_SY]:
            _aname = acc_lookup.get(aid, str(aid))
            _tip   = "Venit" if aid in _rev_ids else "Cheltuială"
            lines.append(f"  [{_tip}] {_aname}: {val:,.2f}")
        lines.append("")

    if not ref_df.empty:
        _ACC_LIMIT_REF = int(os.getenv("GROQ_CTX_ACC_LIMIT", "60"))
        lines.append(f"=== 6. TOP {_ACC_LIMIT_REF} CONTURI vs REFERINȚĂ ({ref_label}) — sortate după abatere ===")
        _agg_fc  = fc_df.groupby("account_id")["ytd_rpt_amount"].sum()
        _agg_ref = ref_df.groupby("account_id")["ytd_rpt_amount"].sum()
        _all_aids = sorted(
            set(_agg_fc.index) | set(_agg_ref.index),
            key=lambda a: abs(float(_agg_fc.get(a, 0)) - float(_agg_ref.get(a, 0))),
            reverse=True,
        )
        for aid in _all_aids[:_ACC_LIMIT_REF]:
            _fc_v  = float(_agg_fc.get(aid, 0))
            _ref_v = float(_agg_ref.get(aid, 0))
            _diff  = _fc_v - _ref_v
            _pct   = _safe_pct(_fc_v, _ref_v)
            _aname = acc_lookup.get(aid, str(aid))
            _tip   = "Venit" if aid in _rev_ids else "Cheltuială"
            lines.append(
                f"  [{_tip}] {_aname}: actual={_fc_v:,.2f}  ref={_ref_v:,.2f}  Δ={_diff:+,.2f} ({_pct:+.1f}%)"
            )
        lines.append("")

    if not fc_df.empty and "entity_id" in fc_df.columns:
        if _yyyymm:
            _ent_yr = (
                _fc[_fc["account_id"].isin(_rev_ids)]
                .groupby(["entity_id", "_year"])["ytd_rpt_amount"].sum()
                .reset_index()
            )
            _ent_total = _ent_yr.groupby("entity_id")["ytd_rpt_amount"].sum().sort_values(ascending=False)
            _sec7_years = _all_years
        else:
            _ent_yr = (
                fc_df[fc_df["account_id"].isin(_rev_ids)]
                .groupby(["entity_id", "period_id"])["ytd_rpt_amount"].sum()
                .reset_index()
            )
            _ent_total = _ent_yr.groupby("entity_id")["ytd_rpt_amount"].sum().sort_values(ascending=False)
            _sec7_years = sorted(fc_df["period_id"].dropna().unique().astype(int))

        lines.append("=== 7. VENITURI PE ENTITATE ===")
        _yr_col = "_year" if _yyyymm else "period_id"
        for eid in _ent_total.index:
            _ename = entity_lookup.get(eid, str(eid))
            _parts = []
            for _yr in _sec7_years:
                _mask = (_ent_yr["entity_id"] == eid) & (_ent_yr[_yr_col] == _yr)
                _v = float(_ent_yr[_mask]["ytd_rpt_amount"].sum())
                _parts.append(f"{_yr}={_v:,.2f}")
            lines.append(f"  {_ename}: {' | '.join(_parts)}")
        lines.append("")

    _hier_raw = st.session_state.get("cfo7_hier_ent", pd.DataFrame())
    if not _hier_raw.empty:
        lines.append("=== 8. IERARHIE ENTITĂȚI (structura organizațională) ===")
        _nodes = {}
        for _, row in _hier_raw.iterrows():
            nid   = row.get("node_id")
            pid   = row.get("parent_id")
            name  = row.get("node_name", str(nid))
            level = int(row.get("level_number", 0))
            _nodes[nid] = {"name": name, "parent": pid, "level": level, "children": []}
        for nid, node in _nodes.items():
            if node["parent"] and node["parent"] in _nodes:
                _nodes[node["parent"]]["children"].append(nid)
        _roots = [nid for nid, n in _nodes.items() if not n["parent"] or n["parent"] not in _nodes]
        def _print_tree(nid, depth=0):
            node = _nodes[nid]
            indent = "  " * depth
            lines.append(f"{indent}{'└─' if depth else '●'} {node['name']} (nivel {node['level']})")
            for child in sorted(node["children"], key=lambda c: _nodes[c]["name"]):
                _print_tree(child, depth + 1)
        for root in sorted(_roots, key=lambda r: _nodes[r]["name"]):
            _print_tree(root)
        lines.append("")

    _fr_df = st.session_state.get(f"cfo7_fr_{active_scenario}", pd.DataFrame())
    if not _fr_df.empty:
        lines.append("=== 9. FORECAST RUNS (rulări model pentru acest scenariu) ===")
        _fr_cols = [c for c in ["forecast_run_id", "write_mode", "status", "scenario_type", "created_at"] if c in _fr_df.columns]
        for _, row in _fr_df[_fr_cols].head(20).iterrows():
            _parts = [f"{c}={row[c]}" for c in _fr_cols]
            lines.append("  " + "  |  ".join(_parts))
        lines.append("")

    _assum_df = st.session_state.get(f"cfo7_assum_{active_scenario}", pd.DataFrame())
    if not _assum_df.empty:
        lines.append("=== 10. IPOTEZE (ForecastAssumption) ===")
        for _, row in _assum_df.iterrows():
            _eid   = row.get("entity_id")
            _aid   = row.get("account_id")
            _yr    = row.get("fiscal_year", "")
            _pf    = row.get("period_from", "")
            _pt    = row.get("period_to", "")
            _atype = row.get("assumption_type", "")
            _aval  = row.get("assumption_value", "")
            _atxt  = row.get("assumption_text", "")
            _src   = row.get("input_source", "")
            _ename = entity_lookup.get(_eid, str(_eid)) if _eid else "toate entitățile"
            _aname = acc_lookup.get(_aid, str(_aid)) if _aid else "toate conturile"
            lines.append(
                f"  [{_yr}] [{_atype}] Entitate: {_ename} | Cont: {_aname} | "
                f"Perioadă: {_pf}-{_pt} | Valoare: {_aval} | Sursă: {_src}"
            )
            if _atxt:
                lines.append(f"    Text: {_atxt}")
        lines.append("")

    return "\n".join(lines)


def _build_full_context() -> str:
    """Context AI — UN SINGUR tabel cu toate dimensiunile la nivel ierarhic.

    GROUP BY (fiscal_year, period_id, account, entity, dept, segment, product, coverage)
    unde fiecare dimensiune este mapată la ancestorul ierarhic optim (nu leaf).

    Ierarhiile TREBUIE să fie deja în st.session_state (pre-încărcate la init fragment).
    Zero apeluri DB în această funcție — doar pandas pe date deja în memorie.
    """
    _lvl_ent  = int(os.getenv("GEMINI_HIER_LEVEL_ENTITY",   "4"))
    _lvl_dept = int(os.getenv("GEMINI_HIER_LEVEL_DEPT",     "3"))
    _lvl_acc  = int(os.getenv("GEMINI_HIER_LEVEL_ACCOUNT",  "3"))
    _lvl_seg  = int(os.getenv("GEMINI_HIER_LEVEL_SEGMENT",  "2"))
    _lvl_prod = int(os.getenv("GEMINI_HIER_LEVEL_PRODUCT",  "2"))
    _lvl_cov  = int(os.getenv("GEMINI_HIER_LEVEL_COVERAGE", "2"))

    _hier_ent  = st.session_state.get("cfo7_hier_ent",  pd.DataFrame())
    _hier_dept = st.session_state.get("cfo7_hier_dept", pd.DataFrame())
    _hier_acc  = st.session_state.get("cfo7_hier_acc",  pd.DataFrame())
    _hier_seg  = st.session_state.get("cfo7_hier_seg",  pd.DataFrame())
    _hier_prod = st.session_state.get("cfo7_hier_prod", pd.DataFrame())
    _hier_cov  = st.session_state.get("cfo7_hier_cov",  pd.DataFrame())

    _accounts_df = get_dim_accounts()
    _segs_df     = get_dim_segments()
    _prods_df    = get_dim_products()
    _covs_df     = get_dim_coverages()

    def _anc(hier, dim_df, id_col, name_col, level) -> dict:
        if hier is None or (isinstance(hier, pd.DataFrame) and hier.empty):
            return {}
        try:
            return build_ancestor_map_by_id(
                hier, dim_df, id_col, name_col,
                target_level=level, fallback_label="Alte",
            )
        except Exception:
            return {}

    _anc_acc  = _anc(_hier_acc,  _accounts_df, "account_id",    "account_name",    _lvl_acc)
    _anc_ent  = _anc(_hier_ent,  entities_df,  "entity_id",     "entity_name",     _lvl_ent)
    _anc_dept = _anc(_hier_dept, depts_df,     "department_id", "department_name", _lvl_dept)
    _anc_seg  = _anc(_hier_seg,  _segs_df,     "segment_id",    "segment_name",    _lvl_seg)
    _anc_prod = _anc(_hier_prod, _prods_df,    "product_id",    "product_name",    _lvl_prod)
    _anc_cov  = _anc(_hier_cov,  _covs_df,     "coverage_id",   "coverage_name",   _lvl_cov)

    def _prepare(src: pd.DataFrame) -> str:
        """Context AI prin AGREGĂRI MARGINALE — fiecare dimensiune agregată
        SEPARAT (nu produsul cartezian, care ar exploda la mii de rânduri).
        Astfel AI-ul vede toate dimensiunile (cont, entitate, departament,
        segment, produs, coverage + trend lunar) dar contextul rămâne compact.
        Folosește mtd_rpt_amount (total anual corect, nu ytd cumulat)."""
        _d = src.copy()
        if _d.empty:
            return "(fără date)"
        _amt = "mtd_rpt_amount" if "mtd_rpt_amount" in _d.columns else "ytd_rpt_amount"

        for _id_col, _name_col, _anc_map, _lkp in [
            ("account_id",    "account_name",    _anc_acc,  acc_lookup),
            ("entity_id",     "entity_name",     _anc_ent,  entity_lookup),
            ("department_id", "department_name", _anc_dept, dept_lookup),
            ("segment_id",    "segment_name",    _anc_seg,  seg_lookup),
            ("product_id",    "product_name",    _anc_prod, prod_lookup),
            ("coverage_id",   "coverage_name",   _anc_cov,  cov_lookup),
        ]:
            if _id_col not in _d.columns:
                continue
            if _anc_map:
                _d[_name_col] = (_d[_id_col].map(_anc_map)
                                 .fillna(_d[_id_col].map(_lkp)).fillna("Alte"))
            else:
                _d[_name_col] = _d[_id_col].map(_lkp).fillna("Alte")

        def _marg(dim_col: str, top_n: int) -> str:
            """Agregare marginală pe o dimensiune, top_n după |valoare|."""
            if dim_col not in _d.columns:
                return ""
            g = (_d.groupby(dim_col, dropna=False)[_amt].sum()
                 .round(2).reset_index().rename(columns={_amt: "total_an"}))
            g = g.reindex(g["total_an"].abs().sort_values(ascending=False).index).head(top_n)
            return g.to_csv(index=False)

        _blocks = []
        for _label, _col, _n in [
            ("PE CONT",        "account_name",    40),
            ("PE ENTITATE",    "entity_name",     20),
            ("PE DEPARTAMENT", "department_name", 20),
            ("PE SEGMENT",     "segment_name",    15),
            ("PE PRODUS",      "product_name",    15),
            ("PE COVERAGE",    "coverage_name",   15),
        ]:
            _csv = _marg(_col, _n)
            if _csv:
                _blocks.append(f"# {_label}\n{_csv}")

        if "period_id" in _d.columns:
            _tr = (_d.groupby("period_id", dropna=False)[_amt].sum()
                   .round(2).reset_index().rename(columns={_amt: "total_luna"}))
            _blocks.append(f"# TREND LUNAR\n{_tr.to_csv(index=False)}")

        if "account_name" in _d.columns and "entity_name" in _d.columns:
            _cx = (_d.groupby(["account_name", "entity_name"], dropna=False)[_amt]
                   .sum().round(2).reset_index().rename(columns={_amt: "total_an"}))
            _cx = _cx.reindex(_cx["total_an"].abs().sort_values(ascending=False).index).head(60)
            _blocks.append(f"# CONT × ENTITATE (top 60 interacțiuni)\n{_cx.to_csv(index=False)}")

        return "\n".join(_blocks)

    _df_act: pd.DataFrame = (
        fact_df[fact_df["scenario_code"] == active_scenario].copy()
        if not fact_df.empty else pd.DataFrame()
    )

    _hier_info = (
        f"account→nivel{_lvl_acc}({'OK' if _anc_acc else 'leaf'}), "
        f"entity→nivel{_lvl_ent}({'OK' if _anc_ent else 'leaf'}), "
        f"dept→nivel{_lvl_dept}({'OK' if _anc_dept else 'leaf'}), "
        f"segment→nivel{_lvl_seg}({'OK' if _anc_seg else 'leaf'}), "
        f"product→nivel{_lvl_prod}({'OK' if _anc_prod else 'leaf'}), "
        f"coverage→nivel{_lvl_cov}({'OK' if _anc_cov else 'leaf'})"
    )

    _header = "\n".join([
        f"SCENARIU: {active_scenario}",
        f"REFERINȚĂ: {ref_label}",
        f"AN BUGETAR: {year or 'N/A'}",
        f"NIVEL AGREGARE: {_hier_info}",
        "",
    ])

    if _df_act.empty:
        return _header + "(Nu există date.)"

    _out_act = _prepare(_df_act)
    _header += "Sume agregate marginal pe fiecare dimensiune (total anual, M AED).\n\n"

    _parts = [_header, f"=== {active_scenario} ===", _out_act]

    if not ref_df.empty:
        _out_ref = _prepare(ref_df)
        _parts += [f"=== REFERINȚĂ: {ref_label} ===", _out_ref]

    _ctx = "\n".join(_parts)
    _MAX_CTX = 60_000
    if len(_ctx) > _MAX_CTX:
        _ctx = _ctx[:_MAX_CTX] + "\n[... context trunchiat pentru limita LLM ...]"
    return _ctx


with tab_ai:

    @st.fragment
    def _section_ai_fragment() -> None:  # noqa: C901
        import itertools as _it

        _ctx_key = f"cfo7_ctx_v8_{active_scenario}_{ref_label}"
        _qa_key  = f"cfo7_qa_{active_scenario}_{ref_label}"

        _hier_to_load = {
            "cfo7_hier_ent":  "entity",
            "cfo7_hier_dept": "department",
            "cfo7_hier_acc":  "account",
            "cfo7_hier_seg":  "segment",
            "cfo7_hier_prod": "product",
            "cfo7_hier_cov":  "coverage",
        }
        _missing_hier = [k for k in _hier_to_load if k not in st.session_state]
        if _missing_hier:
            with st.spinner(f"Se încarcă ierarhiile dimensionale ({len(_missing_hier)}/6)..."):
                for _hk in _missing_hier:
                    try:
                        st.session_state[_hk] = get_dim_hierarchy(_hier_to_load[_hk])
                    except Exception:
                        st.session_state[_hk] = pd.DataFrame()

        _gemini_key = os.getenv("GOOGLE_API_KEY", "")
        _groq_key   = os.getenv("GROQ_API_KEY", "")
        if not _gemini_key and not _groq_key:
            st.error(
                "⚠️ **GOOGLE_API_KEY** lipsește. "
                "Adaugă cheia în `.env` și repornește aplicația."
            )
            return
        if not _gemini_key:
            st.warning(
                "⚠️ GOOGLE_API_KEY lipsește — se va folosi Groq ca fallback "
                "(context limitat la câteva mii de tokens)."
            )

        def _gemini_with_fallback(msgs: list):
            for _chunk in _gemini_generator(msgs):
                if _chunk is None:
                    yield "\n\n*⏩ Limită Gemini atinsă → comut pe Groq...*\n\n"
                    for _c2 in _groq_generator(msgs, _GROQ_FALLBACK):
                        if _c2 is not None:
                            yield _c2
                    return
                yield _chunk

        def _ensure_context() -> str | None:
            if _ctx_key not in st.session_state:
                try:
                    st.session_state[_ctx_key] = _build_full_context()
                except Exception as _e:
                    st.session_state[f"{_ctx_key}_err"] = str(_e)
                    return None
            return st.session_state.get(_ctx_key)

        st.markdown("**Narativă executivă**")
        _col_ton, _col_focus, _col_btn = st.columns([1, 2, 1])
        with _col_ton:
            st.selectbox(
                "Ton", ["Executive (concis)", "Detaliat", "Prezentare Consiliu"],
                key="cfo_tone",
            )
        with _col_focus:
            st.multiselect(
                "Focus",
                ["EBITDA", "Venituri", "Cheltuieli", "Abateri", "Riscuri", "Outlook"],
                default=["EBITDA", "Abateri"], key="cfo_focus",
            )
        with _col_btn:
            st.markdown("&nbsp;", unsafe_allow_html=True)
            _gen_clicked = st.button("Generează narativă", type="primary",
                                     key="cfo_gen_narr", use_container_width=True)

        _narr_flag = f"cfo_pending_narr_{active_scenario}"

        if _gen_clicked:
            st.session_state[_narr_flag] = {
                "tone":  st.session_state.get("cfo_tone", "Executive (concis)"),
                "focus": st.session_state.get("cfo_focus", ["EBITDA", "Abateri"]),
            }
            st.markdown("---")
            st.markdown("⏳ *Se pregătește narativa AI... vă rugăm așteptați.*")
            st.rerun(scope="fragment")

        if st.session_state.get(_narr_flag):
            _params    = st.session_state.pop(_narr_flag)
            _focus_txt = ", ".join(_params["focus"])
            _tone_txt  = _params["tone"]
            st.markdown("---")

            _instr = (
                _CFO_INSTR
                + f"\n\nTon dorit: {_tone_txt}. Focus pe: {_focus_txt}."
                + "\nNu repeta textul anterior. Scrie o narativă nouă, proaspătă."
            )

            def _narr_gen():
                yield "⏳ *Se pregătește contextul AI...*\n\n"
                _ctx = _ensure_context()
                if not _ctx:
                    _err = st.session_state.get(f"{_ctx_key}_err", "eroare necunoscută")
                    yield f"❌ Eroare context: {_err}"
                    return
                yield "⏳ *AI generează narativa...*\n\n"
                _msgs = [
                    {"role": "system", "content": _SYSTEM_CFO},
                    {"role": "user",   "content": f"{_ctx}\n\n{_instr}"},
                ]
                for _chunk in _gemini_with_fallback(_msgs):
                    yield _chunk

            _result = st.write_stream(_narr_gen()) or ""
            _clean  = _result
            for _lbl in ["⏳ *Se pregătește contextul AI...*\n\n",
                         "⏳ *AI generează narativa...*\n\n"]:
                _clean = _clean.replace(_lbl, "")
            if _clean.strip():
                st.session_state["cfo_exec_summary"] = _clean.strip()
                st.rerun()

        elif st.session_state.get("cfo_exec_summary"):
            st.markdown("---")
            _render_sections(st.session_state["cfo_exec_summary"])

        st.divider()

        st.markdown("**💬 Întreabă AI despre date**")

        if _qa_key not in st.session_state:
            st.session_state[_qa_key] = []
        _qa_list: list = st.session_state[_qa_key]

        for _turn in _qa_list:
            with st.chat_message("user", avatar="🧑‍💼"):
                st.markdown(f"**{_turn['q']}**")
            if _turn.get("a"):
                with st.chat_message("assistant", avatar="🤖"):
                    st.markdown(_turn["a"])

        with st.form("cfo_qa_form", clear_on_submit=True):
            _q   = st.text_input("Întrebare", label_visibility="collapsed",
                                 placeholder="Ex: Care e EBITDA pe 2026?")
            _ask = st.form_submit_button("Trimite ▶", use_container_width=True)

        if _ask and _q.strip():
            _qa_list.append({"q": _q.strip(), "a": None})
            st.info("⏳ *AI procesează întrebarea...*")
            st.rerun(scope="fragment")

        if _qa_list and _qa_list[-1]["a"] is None:
            _question = _qa_list[-1]["q"]
            with st.chat_message("assistant", avatar="🤖"):

                def _qa_gen():
                    yield "⏳ *Se pregătește contextul AI...*\n\n"
                    _ctx = _ensure_context()
                    if not _ctx:
                        _err = st.session_state.get(f"{_ctx_key}_err", "eroare necunoscută")
                        yield f"❌ Eroare context: {_err}"
                        return
                    yield "⏳ *AI răspunde...*\n\n"
                    _msgs = [
                        {"role": "system", "content": _SYSTEM_CFO},
                        {"role": "user",   "content": (
                            f"{_ctx}\n\n"
                            f"Întrebare: {_question}\n\n"
                            "Răspunde concis și precis pe baza datelor de mai sus."
                        )},
                    ]
                    for _chunk in _gemini_with_fallback(_msgs):
                        yield _chunk

                _qa_result = st.write_stream(_qa_gen()) or ""
                _qa_clean = _qa_result
                for _lbl in ["⏳ *Se pregătește contextul AI...*\n\n",
                             "⏳ *AI răspunde...*\n\n"]:
                    _qa_clean = _qa_clean.replace(_lbl, "")

                if _qa_clean.strip():
                    _qa_list[-1]["a"] = _qa_clean.strip()
                    st.session_state["cfo_custom_text"] = (
                        st.session_state.get("cfo_custom_text", "")
                        + f"\n\n**{_question}**\n{_qa_clean.strip()}"
                    )
                    st.rerun()
                else:
                    _qa_list[-1]["a"] = "⚠️ Nu s-a primit răspuns. Încearcă din nou."

        if _qa_list and st.button(f"🗑️ Șterge istoricul ({len(_qa_list)} întrebări)",
                                  key="cfo_qa_clear"):
            st.session_state.pop(_qa_key, None)
            st.rerun(scope="fragment")

    _section_ai_fragment()


with tab_export:

    @st.fragment
    def _section_export() -> None:
        _exec_text   = st.session_state.get(
            "cfo_exec_summary",
            "(Narativă negenerată — genereaz-o din tab-ul Narativă AI.)",
        )
        _custom_text = st.session_state.get("cfo_custom_text", "")
        _kpi_txt = (
            f"Venituri cumulate:   {fmt_fin(fc_kpi['revenue'],  unit='K')}\n"
            f"Cheltuieli cumulate: {fmt_fin(abs(fc_kpi['costs']), unit='K')}\n"
            f"EBITDA:              {fmt_fin(fc_kpi['ebitda'],   unit='K')}\n"
            f"Marjă EBITDA:        {fc_kpi['ebitda_margin_pct']:.1f}%\n"
            f"CIR:                 {fc_kpi['cir']:.1f}%\n"
        )
        _report = (
            f"RAPORT EXECUTIV CFO — {active_scenario}\n"
            f"Perioadă cumulată: {year or 'N/A'} | Referință: {ref_label}\n"
            f"Autor: {st.session_state.get('cfo_author', 'Finance Team')}\n"
            f"Generat: {pd.Timestamp.now().strftime('%d.%m.%Y %H:%M')}\n"
            f"{'=' * 60}\n\n"
            f"KPI-URI CHEIE\n{_kpi_txt}\n"
            f"{'=' * 60}\n\n"
            f"EXECUTIVE SUMMARY\n{_exec_text}\n"
            + (f"\n{'=' * 60}\n\nÎNTREBĂRI & RĂSPUNSURI AI\n{_custom_text.strip()}\n"
               if _custom_text.strip() else "")
        )
        st.text_area("Preview raport", value=_report, height=180, disabled=True)
        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "📄 Export TXT", _report.encode("utf-8"),
                file_name=f"raport_cfo_{active_scenario}.txt",
                mime="text/plain", use_container_width=True,
            )
        with c2:
            if not fc_df.empty:
                _buf = BytesIO()
                with pd.ExcelWriter(_buf, engine="openpyxl") as _w:
                    fc_df.to_excel(_w, sheet_name=active_scenario[:31], index=False)
                    if not bdg_df.empty:
                        bdg_df.to_excel(_w, sheet_name=(budget_ref or "Plan")[:31], index=False)
                    if not prf_df.empty:
                        prf_df.to_excel(_w, sheet_name=(prev_rf_ref or "RF_prev")[:31], index=False)
                    pd.DataFrame({"KPI": list(fc_kpi.keys()),
                                  "Valoare": list(fc_kpi.values())}).to_excel(_w, sheet_name="KPI", index=False)
                    pd.DataFrame({"Raport": [_report]}).to_excel(_w, sheet_name="Narativa", index=False)
                st.download_button(
                    "📊 Export Excel", _buf.getvalue(),
                    file_name=f"raport_cfo_{active_scenario}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )

    _section_export()
