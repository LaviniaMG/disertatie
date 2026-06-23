"""
Parses free-text user input into structured ForecastAssumption rows via Claude.
"""
import re
import json
from ai.claude_client import call_claude_json


def parse_rf_start_month(scenario_code: str) -> int | None:
    """
    Extrage luna de start a unui scenariu RF din codul scenariului.
    Exemple: RF_2025_M09 → 9, RF_2025_09 → 9, RF2025M9 → 9, BDG_2025 → None
    """
    if not scenario_code or not scenario_code.upper().startswith("RF"):
        return None
    m = re.search(r'\d{4}[_\-]?M?0?(\d{1,2})(?:[^0-9]|$)', scenario_code.upper())
    if m:
        month = int(m.group(1))
        if 1 <= month <= 12:
            return month
    return None


_SYSTEM_PROMPT = """
Ești un AI specializat în planificare financiară pentru o bancă/companie.
Rolul tău este să transformi textul liber al utilizatorului în ipoteze structurate de forecast.

Returnezi EXCLUSIV un array JSON valid (fără explicații, fără markdown extra).

Fiecare ipoteză din array are structura:
{
  "description": "titlu scurt pentru ipoteză",
  "assumption_type": unul din: growth_pct | inflation_pct | fixed_value | delta_value | fx_adjustment_pct | headcount_growth_pct | ytd_target | yoy_pct,
  "assumption_value": număr (procente ca 0.03 pentru 3%, valori fixe în unitatea monetară),
  "account_category": EXACT numele nodului din ierarhia de conturi furnizată (vezi lista de mai jos), sau null dacă nu se specifică niciun cont,
  "account_code": codul sau numele contului dacă e specificat explicit ca un leaf (cont individual), altfel null,
  "entity_scope": "all" | cod entitate (null = all),
  "department_scope": "all" | cod departament (null = all),
  "coverage_code": numele sau codul de coverage dacă e specificat, altfel null,
  "segment_code": numele sau codul de segment dacă e specificat, altfel null,
  "product_code": numele sau codul de produs dacă e specificat, altfel null,
  "fiscal_year": an fiscal (întreg), null dacă nu e specificat,
  "period_from": 1-12 (luna de start), null dacă se aplică tot anul,
  "period_to": 1-12 (luna de final), null dacă se aplică tot anul,
  "input_source": "AI",
  "needs_review": true dacă există ambiguitate dimensională (entitate/departament nespecificat sau neclar)
}

Reguli pentru account_category:
- PRIORITATE MAXIMĂ: Dacă în mesajul utilizatorului există o secțiune "Noduri ierarhie conturi disponibile:", alege account_category cu EXACT același text din acea listă — nu inventa variante, nu trunchia, nu traduce.
- Caută SEMANTIC în lista furnizată: utilizatorul poate folosi termeni colocviali care nu corespund exact unui nod. Aplică mapările de mai jos:
  • "opex", "operating expenses", "cheltuieli operationale", "costuri operationale", "overhead" → caută nodul "Expenses" (sau nodul agregat echivalent din listă care acoperă cheltuielile operaționale)
  • "marketing", "publicitate", "advertising", "branding" → caută nodul care conține "Marketing" (ex: "Marketing & Communications")
  • "salarii", "salary", "salaries", "personal", "HR", "headcount", "wages" → caută nodul "Personnel Costs" (sau echivalentul din listă)
  • "venituri", "revenue", "income", "cifra de afaceri" → caută nodul "Income" sau echivalentul agregat
  • "dobânzi", "interest income", "venituri din dobânzi" → caută "Interest Income"
  • "cheltuieli cu dobânzile", "interest expense" → caută "Interest Income" (parent) sau "Interest Expense"
  • "fee", "comisioane", "fee & commission" → caută "Net Fee & Commission Income" sau echivalentul
  • "technologie", "IT", "sisteme", "software", "infrastructure" → caută "Technology & IT" sau echivalentul
  • "chirii", "sedii", "office", "premises", "facilities" → caută "Premises & Facilities"
  • "depreciere", "amortizare", "depreciation", "amortisation" → caută "Depreciation & Amortisation"
  • "ECL", "provizii", "provizioane", "expected credit loss", "credit loss" → caută "Expected Credit Loss (ECL)"
  • "OPEX total", "total cheltuieli" → caută "Expenses"
  • "total venituri", "total income" → caută "Income"
  • "NII", "net interest", "dobânzi nete" → caută "Net Interest Income"
  • "capex", "investitii", "active fixe", "fixed assets" → caută "Fixed Assets" sau "Assets"
  • "trading", "fx", "FX income" → caută "FX & Trading Income"
  • "regulatory", "compliance", "reglementare" → caută "Regulatory & Compliance"
- Dacă nu există ierarhie furnizată, folosește categorii generice: "OpEx" | "Revenue" | "Salary" | "Marketing" | "CapEx" | null
- Dacă utilizatorul menționează un cont individual specific (cod sau nume exact de leaf), pune-l în account_code (nu account_category).
- Dacă nici account_category nici account_code nu pot fi determinate cu certitudine → ambele null, needs_review: true

Alte reguli de interpretare:
- "H1" = period_from: 1, period_to: 6
- "H2" = period_from: 7, period_to: 12
- "Q1"=1-3, "Q2"=4-6, "Q3"=7-9, "Q4"=10-12
- "Ianuarie"=1, "Februarie"=2, "Martie"=3, "Aprilie"=4, "Mai"=5, "Iunie"=6
  "Iulie"=7, "August"=8, "Septembrie"=9, "Octombrie"=10, "Noiembrie"=11, "Decembrie"=12
- "Jan"=1, "Feb"=2, "Mar"=3, "Apr"=4, "May/Mai"=5, "Jun"=6, "Jul"=7, "Aug"=8, "Sep"=9, "Oct"=10, "Nov"=11, "Dec"=12
- Dacă utilizatorul specifică un cost fix (ex: "200k") → assumption_type: fixed_value, assumption_value: 200000
- Procente se normalizează: "3%" → 0.03, "2.5%" → 0.025
- Dacă utilizatorul nu specifică entitate sau departament → entity_scope: "all", department_scope: "all", needs_review: true
- Dacă utilizatorul nu specifică coverage → coverage_code: null
- Dacă utilizatorul nu specifică segment → segment_code: null
- Dacă utilizatorul nu specifică produs → product_code: null
- Dacă textul este ambiguu → needs_review: true

Returnează DOAR array JSON, fără alt text.
"""


def parse_assumptions_from_text(
    text: str,
    scenario_code: str,
    active_year: int,
    rf_start_month: int | None = None,
    account_hierarchy_nodes: list[str] | None = None,
) -> list[dict]:
    """
    Parses free-text into structured assumption dicts.
    Returns a list ready for display and confirmation before saving.
    rf_start_month: prima lună RF dacă scenariul este Rolling Forecast (altfel None).
    account_hierarchy_nodes: lista completă de noduri din DimHierarchy (account),
        injectată în prompt ca să Claude poată alege exact numele nod corect.
    """
    if rf_start_month:
        horizon_note = (
            f"\nOrizont RF: Scenariul {scenario_code} este un Rolling Forecast. "
            f"Luna curentă de forecast este {rf_start_month} (anul {active_year}). "
            f"IMPORTANT: Dacă utilizatorul NU specifică explicit o perioadă, "
            f"setează period_from: {rf_start_month} și period_to: {rf_start_month} "
            f"(doar luna curentă RF, NU period_to: 12). "
            f"Folosește period_to: 12 NUMAI dacă utilizatorul spune explicit 'restul anului', "
            f"'toate lunile rămase', 'H2', 'Q3-Q4' sau echivalent. "
            f"Dacă menționează un an viitor (>{active_year}), period_from implicit este 1."
        )
    else:
        horizon_note = ""

    if account_hierarchy_nodes:
        _nodes_sample = account_hierarchy_nodes[:200]
        hier_note = (
            "\n\nNoduri ierarhie conturi disponibile (alege account_category EXACT din această listă):\n"
            + "\n".join(f"- {n}" for n in _nodes_sample)
        )
    else:
        hier_note = ""

    user_message = f"""
Scenariul activ: {scenario_code}
Anul fiscal: {active_year}{horizon_note}{hier_note}

Textul utilizatorului:
{text}

Parsează ipotezele din text și returnează array JSON.
"""
    try:
        parsed = call_claude_json(_SYSTEM_PROMPT, user_message, temperature=0.1)
        if not isinstance(parsed, list):
            parsed = [parsed]

        _PCT_TYPES = {"growth_pct", "inflation_pct", "fx_adjustment_pct",
                      "headcount_growth_pct", "yoy_pct"}
        for item in parsed:
            item["scenario_code"] = scenario_code
            if item.get("assumption_type") in _PCT_TYPES:
                try:
                    _v = float(item.get("assumption_value"))
                    if abs(_v) >= 1.0:
                        item["assumption_value"] = _v / 100.0
                except (TypeError, ValueError):
                    pass
            if "fiscal_year" not in item or item.get("fiscal_year") is None:
                item["fiscal_year"] = active_year
            if "input_source" not in item:
                item["input_source"] = "AI"
            if "needs_review" not in item:
                item["needs_review"] = False
            for field in ("coverage_code", "segment_code", "product_code"):
                if field not in item:
                    item[field] = None
            if (
                rf_start_month
                and item.get("fiscal_year") == active_year
                and item.get("period_from") is None
                and item.get("period_to") is None
            ):
                item["period_from"] = rf_start_month
                item["period_to"] = rf_start_month

        return parsed

    except (json.JSONDecodeError, Exception) as e:
        return [{
            "description": "Eroare de parsare",
            "error": str(e),
            "raw_text": text,
            "needs_review": True,
        }]


def estimate_assumption_impact(
    assumption: dict,
    current_value: float,
) -> float | None:
    """
    Simple client-side impact estimate (no Claude call needed for this).
    Returns estimated delta in absolute monetary terms.
    """
    atype = assumption.get("assumption_type")
    value = float(assumption.get("assumption_value", 0))

    if atype in ("growth_pct", "inflation_pct", "headcount_growth_pct"):
        return current_value * value
    if atype in ("fixed_value",):
        return value - current_value
    if atype in ("delta_value",):
        return value
    if atype == "fx_adjustment_pct":
        return current_value * value
    if atype == "ytd_target":
        return value - current_value
    if atype == "yoy_pct":
        return current_value * value
    return None
