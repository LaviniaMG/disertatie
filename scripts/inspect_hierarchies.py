"""
Inspectează structura ierarhiilor din DimHierarchy și arată:
  - câte niveluri are fiecare dimensiune
  - ce noduri (nume) există pe fiecare nivel
  - câte valori leaf se agregă în fiecare grup

Rulare din directorul worktree-ului:
    python scripts/inspect_hierarchies.py

Opțional — filtrează la o singură dimensiune:
    python scripts/inspect_hierarchies.py entity
    python scripts/inspect_hierarchies.py account
    python scripts/inspect_hierarchies.py department
"""

import sys, os

# Adaugă root-ul proiectului în path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from database.load_data import (
    load_dim_hierarchy,
    load_dim_entities, load_dim_accounts, load_dim_departments,
    load_dim_segments, load_dim_products, load_dim_coverages,
)

# ── Filtrare opțională ────────────────────────────────────────────────────────
_only = sys.argv[1].lower() if len(sys.argv) > 1 else None


def hr(char="─", width=70):
    print(char * width)


def inspect_dim(dim_name: str, dim_df: pd.DataFrame, id_col: str, name_col: str):
    """Afișează structura ierarhică pentru o dimensiune."""
    if _only and _only != dim_name.lower():
        return

    hr("═")
    print(f"  DIMENSIUNE: {dim_name.upper()}")
    hr("═")

    hier = load_dim_hierarchy(dim_name)

    if hier.empty:
        print(f"  ⚠️  Nu există rânduri în DimHierarchy pentru dimension_name='{dim_name}'")
        print()
        # Afișăm totuși valorile din tabelul de dimensiune
        if not dim_df.empty and name_col in dim_df.columns:
            vals = dim_df[name_col].dropna().unique()
            print(f"  Valori în dim table ({len(vals)} total):")
            for v in sorted(vals)[:20]:
                print(f"    • {v}")
            if len(vals) > 20:
                print(f"    ... și alte {len(vals)-20}")
        print()
        return

    # ── Coloane disponibile ───────────────────────────────────────────────────
    print(f"  Coloane DimHierarchy: {list(hier.columns)}")
    print(f"  Total rânduri ierarhie: {len(hier)}")
    print()

    if "level_number" not in hier.columns:
        print("  ⚠️  Coloana 'level_number' lipsește — structura neașteptată")
        print(hier.head(10).to_string())
        print()
        return

    hier["level_number"] = hier["level_number"].fillna(0).astype(int)

    # ── Per nivel: noduri distincte + exemple ────────────────────────────────
    print(f"  {'Nivel':<8} {'Noduri distincte':<20} Exemple (max 5)")
    hr()
    for lvl in sorted(hier["level_number"].unique()):
        nodes = hier[hier["level_number"] == lvl]["node_name"].dropna().unique()
        examples = ", ".join(str(n) for n in sorted(nodes)[:5])
        suffix = f"  ... +{len(nodes)-5}" if len(nodes) > 5 else ""
        print(f"  {lvl:<8} {len(nodes):<20} {examples}{suffix}")
    print()

    # ── Câte leaf-uri se agregă la fiecare nivel ──────────────────────────────
    if not dim_df.empty and id_col in dim_df.columns and "node_id" in hier.columns:
        from database.hierarchy import build_ancestor_map_by_id

        print(f"  Agregare leaf-uri din '{dim_name}' per nivel:")
        hr()
        leaf_count = len(dim_df[id_col].dropna().unique())
        print(f"  Nivel leaf (fără agregare): {leaf_count} valori distincte")

        max_lvl = int(hier["level_number"].max())
        min_lvl = int(hier["level_number"].min())

        for test_lvl in range(min_lvl, max_lvl + 1):
            try:
                anc_map = build_ancestor_map_by_id(
                    hier, dim_df, id_col, name_col,
                    target_level=test_lvl, fallback_label="Alte",
                )
                if not anc_map:
                    continue
                groups = set(anc_map.values())
                n_mapped = len(anc_map)
                n_groups = len(groups)
                n_unmapped = leaf_count - n_mapped
                examples = ", ".join(sorted(groups)[:5])
                suffix = f"  ... +{n_groups-5}" if n_groups > 5 else ""
                unmapped_note = f"  [{n_unmapped} nemapate→'Alte']" if n_unmapped > 0 else ""
                print(
                    f"  Nivel {test_lvl:<5} → {n_groups:<5} grupuri{unmapped_note}"
                    f"\n           Exemple grupuri: {examples}{suffix}"
                )
            except Exception as e:
                print(f"  Nivel {test_lvl}: eroare — {e}")

    print()


# ── Dimensiuni de inspectat ───────────────────────────────────────────────────
DIMS = [
    ("entity",     load_dim_entities,    "entity_id",     "entity_name"),
    ("department", load_dim_departments, "department_id", "department_name"),
    ("account",    load_dim_accounts,    "account_id",    "account_name"),
    ("segment",    load_dim_segments,    "segment_id",    "segment_name"),
    ("product",    load_dim_products,    "product_id",    "product_name"),
    ("coverage",   load_dim_coverages,   "coverage_id",   "coverage_name"),
]

print()
print("  INSPECȚIE IERARHII DimHierarchy")
print(f"  Filtru dimensiune: {_only or 'toate'}")
print()

for dim_name, loader, id_col, name_col in DIMS:
    try:
        df = loader()
    except Exception as e:
        print(f"  ⚠️  Nu s-a putut încărca {dim_name}: {e}")
        df = pd.DataFrame()
    inspect_dim(dim_name, df, id_col, name_col)

hr("═")
print("""
  INTERPRETARE REZULTATE:
  ─────────────────────────────────────────────────────────────────────
  • Nivel cu UN singur nod = rădăcina (total, nu util pentru agregare)
  • Nivel cu 3-10 noduri = ideal pentru context AI (categorii majore)
  • Nivel cu mulți noduri ≈ leaf = prea granular

  SETARE RECOMANDATĂ în .env după ce verifici rezultatele:
      GEMINI_HIER_LEVEL_ENTITY=<nivel cu 3-10 grupuri>
      GEMINI_HIER_LEVEL_DEPT=<nivel cu 4-8 grupuri>
      GEMINI_HIER_LEVEL_ACCOUNT=<nivel cu 5-10 grupuri>
""")
