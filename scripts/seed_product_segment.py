"""
Seed product_id and segment_id for all FinanceFact rows.

v3 — balanced multi-segment distribution
-----------------------------------------
Target allocation across segment families (realistic diversified MENA bank):
  Wholesale Banking / CIB          ~35%
  Personal & Wealth (Retail)       ~30%
  Business Banking / SME           ~15%
  Financial Institutions           ~12%
  Government & Public Sector       ~ 8%

Strategy
--------
* product_id : account_code/name keywords -> product family (unchanged)
* segment_id : driven by account TYPE first; entity type refines within family.
  For generic P&L lines (overhead, OpEx, ECL) a BALANCED cross-family pool is
  used so that every entity contributes rows to all five segment families.

Run:
    python scripts/seed_product_segment.py           # full update
    python scripts/seed_product_segment.py --preview # show per-entity distribution + exit
    python scripts/seed_product_segment.py --dry-run # count rows, no write
"""
import sys, os, argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from database.connection import get_connection

# ── Product families (account_code/name keywords -> list of product_ids) ─────
PRODUCT_RULES: list[tuple[list[str], list[int]]] = [
    (["ISLAMIC", "MURAB", "IJARA", "MUSHAR", "WAKALA", "ISTISNA", "SUKUK", "MUDARABA_"],
     [115101, 115102, 115103, 115104, 115105, 115106, 115107]),
    (["TRADE_FIN", "TRADE FIN", "_LC_", " LC ", "LC_IMP", "LC_EXP",
      "GUARANT", "STANDBY", "DOC_COLL", "SUPPLY_CHAIN", "RECEIVABLE", "INVOICE_DISC"],
     [120101, 120102, 120103, 120104, 120105, 120106, 120107, 120108, 120109, 120110]),
    (["FX_SPOT", "FX_FWD", "FX_OPT", "CCY_SWAP", " IRS", "_IRS",
      "BOND_TRAD", "SUKUK_TRAD", "REPO", "REVERSE_REPO",
      "CREDIT_DERIV", "COMMODITY_DERIV", "EQUITY_DERIV", "STRUCT_NOTE",
      "FX_TRADING", "TRADING_INC", "TRADING_REV", "DERIV_FAIR",
      "INVESTMENT_SEC", "TRADING_BOOK", "AFS_", "HTM_", "FVTPL"],
     [140101, 140102, 140103, 140104, 140105, 140106, 140107,
      140108, 140109, 140110, 140111, 140112, 140113, 140114]),
    (["DEPOSIT", "CASA", "CURRENT_ACC", "SAVINGS", "NOTICE_DEP",
      "TIME_DEP", "TD_", "DEMAND_DEP", "INT_EXP_DEP", "COST_OF_FUND",
      "INTERBANK_DEP", "WAKALA_DEP", "MUDARABA_DEP"],
     [130101, 130102, 130103, 130104, 130105, 130106, 130107, 130108, 130109, 130110,
      130111, 130112]),
    (["FEE_INC", "COMM_INC", "SERVICE_CHG", "CASH_MGMT", "PAYMENT",
      "REMITTANCE", "ATM_FEE", "POS_FEE", "INTERCHANGE", "CARD_ANN",
      "CUSTODY", "SETTLEMENT", "FUND_SERV", "WEALTH_ADV", "AUM_FEE",
      "BANCASSUR", "INSURANCE_DIST", "CORP_ADVISORY", "MNA_ADV",
      "ECM_ADV", "DCM_ADV", "ADVISORY_FEE", "NON_INT_INC"],
     [150101, 150102, 150103, 150104, 150105, 150106, 150107, 150108, 150109, 150110,
      150111, 150112, 150113, 150114, 150115, 150116, 150117, 150118, 150119]),
    (["SME_", "SME ", "SMALL_BUSINESS", "MICRO_"],
     [110115, 110116]),
    (["PERSONAL_LOAN", "INSTALMENT", "PIL_", "AUTO_LOAN", "VEHICLE",
      "MORTGAGE", "MORT_", "CREDIT_CARD", "CARD_REC", "HOME_FIN"],
     [100101, 100102, 100103, 100104, 100105, 100106, 100107,
      100108, 100109, 100110, 100111, 100112]),
    (["CORP_LOAN", "SYNDIC", "PROJECT_FIN", "INFRA_FIN", "REAL_ESTATE_LOAN",
      "WORKING_CAP", "BRIDGE_LOAN", "ASSET_FIN", "ACQUIS", "LEVER_FIN",
      "REVOLVING", "OVERDRAFT", "CORP_TERM", "INTERBANK_LOAN",
      "LOAN_CORP", "LOAN_INST", "INT_INC_CORP"],
     [110101, 110102, 110103, 110104, 110105, 110106, 110107,
      110108, 110109, 110110, 110111, 110112, 110113, 110114]),
]
DEFAULT_PRODUCTS = [110101, 110102, 110103, 110112]


# ── Segment pools by family ───────────────────────────────────────────────────
_SEG_WHOLESALE  = [320101, 320102, 320103, 320104, 320105,
                   320106, 320107, 320108, 320109, 320110]
_SEG_RETAIL     = [330104, 330105, 330106, 330107, 330108, 330109]
_SEG_WEALTH     = [330101, 330102, 330103]
_SEG_SME        = [340101, 340102, 340103, 340104, 340105, 340106, 340107]
_SEG_FI         = [310101, 310102, 310103, 310104, 310105,
                   310106, 310107, 310108, 310109, 310110]
_SEG_GOV        = [300101, 300102, 300103, 300104, 300105, 300106, 300107, 300108]

# Balanced cross-family pool — reflects a diversified international bank P&L
# Weights: Wholesale 35%, Retail 30%, SME 15%, FI 12%, Gov 8%
# Pool size = 100 slots for easy mental math
_BALANCED_POOL: list[int] = (
    _SEG_WHOLESALE * 4    +   # 40 slots -> 40%  (10 segs x 4)
    _SEG_RETAIL    * 4    +   # 24 slots -> 24%  (6 segs x 4)
    _SEG_SME       * 2    +   # 14 slots -> 14%  (7 segs x 2)
    _SEG_FI        * 1    +   # 10 slots -> 10%  (10 segs x 1)
    _SEG_GOV       * 1        #  8 slots ->  8%  (8 segs x 1)
)  # total = 96 slots

# Entity-type overrides: entity name keyword -> primary pool used for NII / revenue lines
# (entity's own client base drives interest income / fee income)
_ENTITY_POOLS: list[tuple[list[str], list[int]]] = [
    (["GOVERNMENT", "SOVEREIGN", "CENTRAL BANK", "MUNICIPALITY",
      "PUBLIC SECTOR", "STATE-OWNED", "FEDERAL", "MINISTRY"],
     _SEG_GOV),
    (["FINANCIAL INSTITUTION", "INSURANCE", "ASSET MANAGER",
      "LEASING", "NBFI", "BROKER"],
     _SEG_FI),
    (["WEALTH", "PRIVATE BANK", "UHNW", "HIGH NET WORTH", "AFFLUENT"],
     _SEG_WEALTH),
    (["RETAIL", "PERSONAL", "CONSUMER", "INDIVIDUAL",
      "MASS", "SALARY", "EXPAT", "NATIONAL"],
     _SEG_RETAIL),
    (["SME", "SMALL BUSINESS", "BUSINESS BANK", "MICRO",
      "MERCHANT", "STARTUP", "PROFESSIONAL"],
     _SEG_SME),
    (["CORPORATE", "WHOLESALE", "CIB", "INSTITUTIONAL",
      "INVESTMENT BANK", "GLOBAL BANK", "TRANSACTION"],
     _SEG_WHOLESALE),
    (["ISLAMIC"],
     _SEG_WHOLESALE[:5] + _SEG_RETAIL[:3] + _SEG_SME[:2]),
]


def _entity_pool(ent_text: str) -> list[int]:
    for keywords, pool in _ENTITY_POOLS:
        if any(k.upper() in ent_text for k in keywords):
            return pool
    return _SEG_WHOLESALE           # default entity type: generic wholesale


def _assign_product(account_id: int, account_code: str, account_name: str) -> int:
    text = (account_code + " " + (account_name or "")).upper()
    for keywords, products in PRODUCT_RULES:
        if any(kw.upper() in text for kw in keywords):
            return products[account_id % len(products)]
    return DEFAULT_PRODUCTS[account_id % len(DEFAULT_PRODUCTS)]


def _assign_segment(entity_id: int, entity_name: str,
                    account_id: int, account_code: str, account_name: str) -> int:
    """
    Segment assignment — account type drives primary routing; entity type refines.

    Priority order:
    1. Hard-coded product-line overrides (retail, SME, treasury, govt, corporate)
    2. Soft overrides (trade finance, Islamic, deposits, fees) blended with entity
    3. BALANCED cross-family pool for all remaining P&L lines
    """
    acct = (account_code + " " + (account_name or "")).upper()
    ent  = (entity_name or "").upper()
    mix  = account_id + entity_id          # deterministic spread key

    ep = _entity_pool(ent)                  # entity's primary pool

    # ── 1. Hard overrides: product type unambiguously maps to segment ──────────

    # Retail / consumer products
    if any(k in acct for k in ["PERSONAL_LOAN", "INSTALMENT", "PIL_", "AUTO_LOAN",
                                "VEHICLE_", "MORTGAGE", "MORT_", "CREDIT_CARD",
                                "CARD_REC", "HOME_FIN", "RETAIL_DEP", "SALARY_ACC"]):
        return _SEG_RETAIL[mix % len(_SEG_RETAIL)]

    # Wealth / private banking
    if any(k in acct for k in ["WEALTH_ADV", "AUM_FEE", "FUND_SERV",
                                "PRIVATE_BK", "UHNW_", "HNW_", "AFFLUENT_"]):
        return _SEG_WEALTH[mix % len(_SEG_WEALTH)]

    # SME-labelled products
    if any(k in acct for k in ["SME_", "SME ", "SMALL_BUS", "MICRO_", "MERCHANT_"]):
        return _SEG_SME[mix % len(_SEG_SME)]

    # Interbank / treasury / market instruments -> FI
    if any(k in acct for k in ["INTERBANK_LOAN", "INTERBANK_DEP",
                                "REPO", "REVERSE_REPO",
                                "FX_SPOT", "FX_FWD", "FX_OPT", "CCY_SWAP",
                                " IRS", "_IRS", "BOND_TRAD", "SUKUK_TRAD",
                                "CREDIT_DERIV", "EQUITY_DERIV", "COMMODITY_DERIV",
                                "AFS_", "HTM_", "FVTPL", "TRADING_BOOK",
                                "INVESTMENT_SEC", "STRUCT_NOTE",
                                "CUSTODY", "SETTLEMENT"]):
        return _SEG_FI[mix % len(_SEG_FI)]

    # Sovereign / government instruments
    if any(k in acct for k in ["GOV_", "SOVEREIGN_", "T_BILL",
                                "TREASURY_BILL", "SUKUK_SOV", "MUNICIPAL_"]):
        return _SEG_GOV[mix % len(_SEG_GOV)]

    # Corporate / wholesale lending
    if any(k in acct for k in ["CORP_LOAN", "SYNDIC", "PROJECT_FIN", "INFRA_FIN",
                                "REAL_ESTATE_LOAN", "WORKING_CAP", "BRIDGE_LOAN",
                                "ASSET_FIN", "ACQUIS", "LEVER_FIN", "REVOLVING",
                                "OVERDRAFT", "CORP_TERM",
                                "LOAN_CORP", "LOAN_INST", "INT_INC_CORP"]):
        return _SEG_WHOLESALE[mix % len(_SEG_WHOLESALE)]

    # ── 2. Soft overrides: account type + entity context ──────────────────────

    # Trade finance -> Corporate (large entity) or SME (small entity)
    if any(k in acct for k in ["TRADE_FIN", "TRADE FIN", "_LC_", " LC ",
                                "LC_IMP", "LC_EXP", "GUARANT", "STANDBY",
                                "DOC_COLL", "SUPPLY_CHAIN", "RECEIVABLE",
                                "INVOICE_DISC"]):
        if any(k in ent for k in ["SME", "SMALL BUSINESS", "BUSINESS BANK", "MICRO"]):
            pool = _SEG_SME
        else:
            # 70% wholesale, 30% SME  -> build weighted sub-pool
            pool = _SEG_WHOLESALE[:7] + _SEG_SME[:3]
        return pool[mix % len(pool)]

    # Islamic products: split by entity type
    if any(k in acct for k in ["ISLAMIC", "MURAB", "IJARA", "MUSHAR",
                                "WAKALA", "ISTISNA", "SUKUK", "MUDARABA_"]):
        if any(k in ent for k in ["RETAIL", "PERSONAL", "CONSUMER", "INDIVIDUAL"]):
            pool = _SEG_RETAIL
        elif any(k in ent for k in ["SME", "SMALL BUSINESS", "MICRO"]):
            pool = _SEG_SME
        else:
            pool = _SEG_WHOLESALE[:5] + _SEG_RETAIL[:3] + _SEG_SME[:2]
        return pool[mix % len(pool)]

    # Deposits / CASA: entity type determines retail vs corporate deposit base
    if any(k in acct for k in ["DEPOSIT", "CASA", "CURRENT_ACC", "SAVINGS",
                                "NOTICE_DEP", "TIME_DEP", "TD_", "DEMAND_DEP",
                                "INT_EXP_DEP", "COST_OF_FUND",
                                "WAKALA_DEP", "MUDARABA_DEP"]):
        if any(k in ent for k in ["RETAIL", "PERSONAL", "CONSUMER",
                                   "INDIVIDUAL", "MASS", "SALARY", "EXPAT"]):
            pool = _SEG_RETAIL
        elif any(k in ent for k in ["SME", "SMALL BUSINESS", "BUSINESS BANK"]):
            pool = _SEG_SME
        elif any(k in ent for k in ["WEALTH", "PRIVATE BANK", "UHNW", "HNW"]):
            pool = _SEG_WEALTH
        elif any(k in ent for k in ["FINANCIAL INSTITUTION", "INSURANCE",
                                     "LEASING", "NBFI", "BROKER"]):
            pool = _SEG_FI
        else:
            # Corporate entity: blend corporate deposits + retail savings
            pool = _SEG_WHOLESALE[:5] + _SEG_RETAIL[:3] + _SEG_FI[:2]
        return pool[mix % len(pool)]

    # Fee / transactional income (cash mgmt, payments, advisory, bancassurance)
    if any(k in acct for k in ["FEE_INC", "COMM_INC", "SERVICE_CHG",
                                "CASH_MGMT", "PAYMENT", "REMITTANCE",
                                "ATM_FEE", "POS_FEE", "INTERCHANGE", "CARD_ANN",
                                "BANCASSUR", "INSURANCE_DIST",
                                "CORP_ADVISORY", "MNA_ADV", "ECM_ADV",
                                "DCM_ADV", "ADVISORY_FEE", "NON_INT_INC"]):
        # Fees come from ALL client types — use entity's primary family
        # but blend with balanced pool so distribution stays rich
        blended = ep * 2 + _BALANCED_POOL
        return blended[mix % len(blended)]

    # ── 3. Default: P&L overhead, OpEx, ECL, provisions, tax, minority int. ───
    # These lines belong to no single client type — use balanced cross-family pool.
    # Entity's own pool is blended in (2x weight) to keep some entity character.
    blended = ep * 2 + _BALANCED_POOL
    return blended[mix % len(blended)]


# ─────────────────────────────────────────────────────────────────────────────
# Build mappings
# ─────────────────────────────────────────────────────────────────────────────

def build_mappings(conn) -> tuple[dict, dict]:
    accounts = pd.read_sql(
        "SELECT account_id, account_code, account_name FROM dbo.DimAccount", conn
    )
    entities = pd.read_sql(
        "SELECT entity_id, entity_name FROM dbo.DimEntity", conn
    )

    product_map: dict[int, int] = {
        int(r.account_id): _assign_product(
            int(r.account_id), str(r.account_code or ""), str(r.account_name or "")
        )
        for r in accounts.itertuples()
    }

    segment_map: dict[tuple, int] = {}
    for er in entities.itertuples():
        eid   = int(er.entity_id)
        ename = str(er.entity_name or "")
        for ar in accounts.itertuples():
            aid = int(ar.account_id)
            segment_map[(eid, aid)] = _assign_segment(
                eid, ename,
                aid, str(ar.account_code or ""), str(ar.account_name or ""),
            )

    return product_map, segment_map


# ─────────────────────────────────────────────────────────────────────────────
# Preview
# ─────────────────────────────────────────────────────────────────────────────

def preview_mappings(product_map, segment_map, conn) -> None:
    accounts = pd.read_sql(
        "SELECT account_id, account_code, account_name, statement_type "
        "FROM dbo.DimAccount ORDER BY statement_type, account_code", conn
    )
    entities = pd.read_sql(
        "SELECT entity_id, entity_name FROM dbo.DimEntity ORDER BY entity_id", conn
    )
    segments = pd.read_sql(
        "SELECT segment_id, segment_code, segment_family FROM dbo.DimSegment", conn
    )
    s_label = dict(zip(segments["segment_id"],
                       segments["segment_family"] + " / " + segments["segment_code"]))
    s_family = dict(zip(segments["segment_id"], segments["segment_family"]))
    eid_to_name = dict(zip(entities["entity_id"], entities["entity_name"]))

    from collections import Counter, defaultdict

    # Per-entity breakdown by segment FAMILY
    ent_fam: dict[int, Counter] = defaultdict(Counter)
    ent_seg: dict[int, Counter] = defaultdict(Counter)
    for (eid, _aid), sid in segment_map.items():
        ent_fam[eid][s_family.get(sid, "?")] += 1
        ent_seg[eid][s_label.get(sid, str(sid))] += 1

    print("\n" + "=" * 100)
    print("PER-ENTITY SEGMENT FAMILY DISTRIBUTION  (v3)")
    print("=" * 100)
    for eid, fam_cnt in sorted(ent_fam.items()):
        total = sum(fam_cnt.values())
        parts = ", ".join(
            f"{fam}: {cnt} ({cnt*100//total}%)"
            for fam, cnt in fam_cnt.most_common()
        )
        print(f"  {eid_to_name.get(eid, eid):<52} | {parts}")

    # Overall family totals
    all_fam: Counter = Counter()
    for cnt in ent_fam.values():
        all_fam.update(cnt)
    total_all = sum(all_fam.values())
    print("\n" + "=" * 70)
    print("OVERALL distribution by segment family:")
    for fam, cnt in all_fam.most_common():
        print(f"  {cnt:6d}  ({cnt*100//total_all:2d}%)  {fam}")

    all_seg: Counter = Counter(s_label.get(v, v) for v in segment_map.values())
    print("\n" + "=" * 70)
    print("TOP-20 individual segments by (entity,account) pair count:")
    for seg, cnt in all_seg.most_common(20):
        print(f"  {cnt:5d}  {seg}")


# ─────────────────────────────────────────────────────────────────────────────
# Update
# ─────────────────────────────────────────────────────────────────────────────

def run_update(conn, product_map, segment_map, dry_run=False) -> int:
    cur = conn.cursor()

    cur.execute("IF OBJECT_ID('tempdb..#product_map') IS NOT NULL DROP TABLE #product_map")
    cur.execute("""
        CREATE TABLE #product_map (
            account_id INT NOT NULL PRIMARY KEY,
            product_id INT NOT NULL
        )
    """)
    print(f"\nInserting {len(product_map)} account->product mappings ...")
    cur.executemany(
        "INSERT INTO #product_map (account_id, product_id) VALUES (?, ?)",
        list(product_map.items()),
    )

    cur.execute("IF OBJECT_ID('tempdb..#segment_map') IS NOT NULL DROP TABLE #segment_map")
    cur.execute("""
        CREATE TABLE #segment_map (
            entity_id  INT NOT NULL,
            account_id INT NOT NULL,
            segment_id INT NOT NULL,
            PRIMARY KEY (entity_id, account_id)
        )
    """)
    print(f"Inserting {len(segment_map)} (entity,account)->segment mappings ...")
    rows = [(eid, aid, sid) for (eid, aid), sid in segment_map.items()]
    BATCH = 5000
    for i in range(0, len(rows), BATCH):
        cur.executemany(
            "INSERT INTO #segment_map (entity_id, account_id, segment_id) VALUES (?, ?, ?)",
            rows[i : i + BATCH],
        )

    cur.execute("""
        SELECT COUNT(*)
        FROM dbo.FinanceFact ff
        JOIN #product_map pm ON ff.account_id = pm.account_id
        JOIN #segment_map sm ON ff.entity_id  = sm.entity_id
                             AND ff.account_id = sm.account_id
        WHERE ff.product_id IS NULL OR ff.segment_id IS NULL
    """)
    affected = cur.fetchone()[0]
    print(f"\nRows to update: {affected:,}")

    if dry_run:
        print("[DRY RUN] No changes written.")
        conn.rollback()
        return 0

    print("Running UPDATE ...")
    cur.execute("""
        UPDATE ff
        SET
            ff.product_id = pm.product_id,
            ff.segment_id = sm.segment_id
        FROM dbo.FinanceFact ff
        JOIN #product_map pm ON ff.account_id = pm.account_id
        JOIN #segment_map sm ON ff.entity_id  = sm.entity_id
                             AND ff.account_id = sm.account_id
        WHERE ff.product_id IS NULL OR ff.segment_id IS NULL
    """)
    rows_updated = cur.rowcount
    print(f"Updated {rows_updated:,} rows.")
    conn.commit()
    print("Committed.")
    return rows_updated


def verify(conn) -> None:
    df = pd.read_sql("""
        SELECT
            scenario_code,
            COUNT(*)                                              AS total_rows,
            SUM(CASE WHEN product_id IS NULL THEN 1 ELSE 0 END)  AS still_null_product,
            SUM(CASE WHEN segment_id IS NULL THEN 1 ELSE 0 END)  AS still_null_segment,
            COUNT(DISTINCT product_id)                            AS distinct_products,
            COUNT(DISTINCT segment_id)                            AS distinct_segments
        FROM dbo.FinanceFact
        GROUP BY scenario_code
        ORDER BY scenario_code
    """, conn)
    print("\n" + "=" * 80)
    print("POST-UPDATE VERIFICATION")
    print("=" * 80)
    print(df.to_string(index=False))

    df2 = pd.read_sql("""
        SELECT
            ds.segment_family,
            COUNT(DISTINCT ff.entity_id)   AS entities,
            COUNT(*)                        AS fact_rows,
            CAST(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER() AS DECIMAL(5,1)) AS pct
        FROM dbo.FinanceFact ff
        JOIN dbo.DimSegment ds ON ff.segment_id = ds.segment_id
        GROUP BY ds.segment_family
        ORDER BY fact_rows DESC
    """, conn)
    print("\nSEGMENT FAMILY SPREAD:")
    print(df2.to_string(index=False))

    df3 = pd.read_sql("""
        SELECT
            ds.segment_family,
            ds.segment_code,
            COUNT(DISTINCT ff.entity_id)   AS entities,
            COUNT(*)                        AS fact_rows,
            CAST(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER() AS DECIMAL(5,1)) AS pct
        FROM dbo.FinanceFact ff
        JOIN dbo.DimSegment ds ON ff.segment_id = ds.segment_id
        GROUP BY ds.segment_family, ds.segment_code
        ORDER BY fact_rows DESC
    """, conn)
    print("\nTOP SEGMENTS (all):")
    print(df3.to_string(index=False))


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run",  action="store_true")
    parser.add_argument("--preview",  action="store_true",
                        help="Print per-entity distribution and exit")
    args = parser.parse_args()

    print("Connecting ...")
    conn = get_connection()
    conn.autocommit = False

    try:
        print("Building v3 mappings (balanced cross-family distribution) ...")
        product_map, segment_map = build_mappings(conn)
        print(f"  {len(product_map)} account->product pairs")
        print(f"  {len(segment_map)} (entity,account)->segment pairs")

        if args.preview or args.dry_run:
            preview_mappings(product_map, segment_map, conn)

        if args.preview:
            return

        # Reset first so WHERE clause matches all rows
        print("\nResetting existing values to NULL ...")
        cur = conn.cursor()
        cur.execute("UPDATE dbo.FinanceFact SET product_id = NULL, segment_id = NULL")
        print(f"  {cur.rowcount:,} rows reset.")

        updated = run_update(conn, product_map, segment_map, dry_run=args.dry_run)

        if updated > 0:
            verify(conn)

    except Exception as exc:
        conn.rollback()
        print(f"\nERROR - rolled back: {exc}")
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()
