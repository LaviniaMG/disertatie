"""
AI-powered FP&A interpretations via Groq API (llama-3.3-70b-versatile).

Usage:
    from streamlit_app.utils.ai_interpret import render_ai_box, build_variance_prompt, ...

Interpretations are cached in st.session_state keyed by the comparison parameters,
so the API is called only once per unique (scenario_a, scenario_b, fiscal_year, tab)
combination — not on every Streamlit rerender.
"""
import streamlit as st
import requests

def _settings():
    from config.settings import GROQ_API_KEY, GROQ_MODEL
    return GROQ_API_KEY, GROQ_MODEL


_SYSTEM_PROMPT = (
    "Ești un Senior FP&A analyst care pregătește comentariul lunar pentru CFO. "
    "Răspunde EXCLUSIV în limba română. "
    "Tonul este profesional și concis — stilul unui pack de management, nu al unui raport academic. "
    "Nu repeta cifrele mot-à-mot din input, ci sintetizează și interpretează. "
    "Dacă datele indică o problemă, formulează o recomandare acționabilă. "
    "Răspunde în maxim 3 propoziții scurte."
)


def _groq_call(prompt: str) -> str:
    api_key, model = _settings()
    if not api_key:
        return ""
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            "max_tokens": 280,
            "temperature": 0.35,
        },
        timeout=25,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def render_ai_box(prompt: str, cache_key: str) -> None:
    """
    Renders an AI interpretation box.
    - First access: calls Groq API (shows spinner while waiting).
    - Subsequent accesses: returns cached result from session_state instantly.
    - If GROQ_API_KEY is not configured, renders nothing silently.
    """
    api_key, _ = _settings()
    if not api_key:
        return

    _sk = f"_groq|{cache_key}"

    if _sk not in st.session_state:
        with st.spinner("🤖 Analiză AI …"):
            try:
                st.session_state[_sk] = _groq_call(prompt)
            except Exception as exc:
                st.session_state[_sk] = f"_(eroare AI: {exc})_"

    text = st.session_state.get(_sk, "")
    if text:
        st.info(f"🤖 **Interpretare:** {text}")


def build_variance_prompt(
    *,
    scenario_a: str,
    scenario_b: str,
    fiscal_year: int,
    cmp_type: str,
    tot_var_m: float,
    tot_pct: float | None,
    n_fav: int,
    n_adverse: int,
    n_critic: int,
    bad_threshold: float,
    top_adverse: list[dict],
    top_fav: list[dict],
) -> str:
    _adv = "; ".join(
        f"{d['name'][:30]} ({d['val_m']:+.1f}M AED, {d['pct']:+.1f}%)"
        for d in top_adverse[:3]
    ) or "—"
    _fav = "; ".join(
        f"{d['name'][:30]} ({d['val_m']:+.1f}M AED, {d['pct']:+.1f}%)"
        for d in top_fav[:2]
    ) or "—"
    _pct_str = f"{tot_pct:+.1f}%" if tot_pct is not None else "N/A"
    _conc = (
        "abaterea este concentrată pe un singur driver principal"
        if top_adverse and abs(top_adverse[0].get("pct", 0)) > 50
        else "abaterea este distribuită pe mai mulți factori"
    )

    return (
        f"Analiză abateri: {scenario_a} față de {scenario_b}, an fiscal {fiscal_year} ({cmp_type}).\n"
        f"Abatere totală YTD: {tot_var_m:+.1f} M AED ({_pct_str}).\n"
        f"{n_fav} linii favorabile, {n_adverse} nefavorabile, {n_critic} critice (>{bad_threshold:.0f}%).\n"
        f"Principalii factori adversi: {_adv}.\n"
        f"Principalii factori favorabili: {_fav}.\n"
        f"Observație: {_conc}.\n\n"
        f"Interpretează rezultatul: este o problemă sistemică sau izolată? "
        f"Ce necesită atenție imediată?"
    )


def build_trend_prompt(
    *,
    scenario_a: str,
    scenario_b: str,
    fiscal_year: int,
    n_months: int,
    pos_months: int,
    neg_months: int,
    best_month: str,
    best_val_m: float,
    worst_month: str,
    worst_val_m: float,
    last_3_deltas: list[float],
) -> str:
    _trend = ""
    if len(last_3_deltas) >= 2:
        if last_3_deltas[-1] > last_3_deltas[-2]:
            _trend = "ultimele luni arată o îmbunătățire a abaterii"
        elif last_3_deltas[-1] < last_3_deltas[-2]:
            _trend = "ultimele luni arată o deteriorare a abaterii"
        else:
            _trend = "abaterea e stabilă în ultimele luni"
    _last3_str = ", ".join(f"{v:+.1f}M" for v in last_3_deltas[-3:])

    return (
        f"Trend lunar abateri: {scenario_a} vs {scenario_b}, an {fiscal_year}.\n"
        f"Din {n_months} luni: {pos_months} favorabile, {neg_months} nefavorabile.\n"
        f"Luna cea mai bună: {best_month} ({best_val_m:+.1f}M AED). "
        f"Luna cea mai slabă: {worst_month} ({worst_val_m:+.1f}M AED).\n"
        f"Ultimele {len(last_3_deltas)} luni: {_last3_str} M AED — {_trend}.\n\n"
        f"Evaluează dacă abaterea lunară reflectă un efect de timing/sezonalitate "
        f"sau o tendință structurală. Spune dacă traiectoria recentă e îngrijorătoare."
    )


def build_pareto_prompt(
    *,
    scenario_a: str,
    scenario_b: str,
    fiscal_year: int,
    n_80: int,
    total_lines: int,
    top5: list[dict],
    fav_cnt: int,
    adv_cnt: int,
) -> str:
    _top5_str = "; ".join(
        f"{d['name'][:28]} ({d['val_m']:+.1f}M, {d['contrib_pct']:.1f}%, {d['dir']})"
        for d in top5[:5]
    ) or "—"
    _conc = (
        "abaterea e puternic concentrată"
        if n_80 <= 3
        else f"impactul e distribuit pe {n_80} linii"
    )

    return (
        f"Analiză Pareto abateri: {scenario_a} vs {scenario_b}, an {fiscal_year}.\n"
        f"{n_80} din {total_lines} linii bugetare explică 80% din abaterea totală — {_conc}.\n"
        f"Top 5 influențe (descrescător după impact): {_top5_str}.\n"
        f"În top 20: {fav_cnt} favorabile, {adv_cnt} nefavorabile.\n\n"
        f"Explică ce spune această concentrare despre natura problemei. "
        f"Care linii merită prioritizate în analiza detaliată?"
    )


def build_yoy_prompt(
    *,
    fiscal_year: int,
    prev_year: int,
    scenario_a: str,
    prev_src: str,
    tot_growth_pct: float,
    tot_yoy_m: float,
    n_growing: int,
    n_shrink: int,
    total_lines: int,
    top_grower: str,
    top_grower_pct: float,
    top_decliner: str,
    top_decliner_pct: float,
) -> str:
    _direction = "expansiune" if tot_growth_pct > 0 else "contracție"
    _breadth = (
        "creșterea e largă (majoritatea liniilor cresc)"
        if n_growing > total_lines * 0.6
        else "creșterea e îngustă (concentrată pe câteva linii)"
        if tot_growth_pct > 0
        else "scăderea e largă (majoritatea liniilor scad)"
        if n_shrink > total_lines * 0.6
        else "scăderea e concentrată pe câteva linii"
    )

    return (
        f"Comparație YoY: {fiscal_year} ({scenario_a}) vs {prev_year} ({prev_src}).\n"
        f"Creștere totală: {tot_growth_pct:+.1f}% ({tot_yoy_m:+.1f}M AED) — {_direction}.\n"
        f"{n_growing} linii în creștere, {n_shrink} în scădere din {total_lines} — {_breadth}.\n"
        f"Cea mai mare creștere: {top_grower} ({top_grower_pct:+.1f}%). "
        f"Cel mai mare declin: {top_decliner} ({top_decliner_pct:+.1f}%).\n\n"
        f"Interpretează dacă această evoluție YoY reflectă o schimbare structurală "
        f"sau factori punctuali. Este tendința sustenabilă?"
    )
