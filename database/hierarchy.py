"""Hierarchy tree utilities for DimHierarchy dimension navigation."""
import pandas as pd



def _tokenize(s: str) -> set[str]:
    """Split a lowercased string into a set of words for Dice-coefficient matching."""
    return set(s.replace(",", " ").replace("&", " ").split())



def normalize_hierarchy_df(hdf: pd.DataFrame) -> pd.DataFrame:
    """Convert ID-based hierarchy to name-based (parent_node, child_node) format.

    DimHierarchy may be stored with columns (node_id, parent_id, node_name, level_number, …)
    instead of the flat (parent_node, child_node) format expected by the tree functions.
    This function detects the schema and normalises accordingly.

    If already in (parent_node, child_node) format it is returned unchanged.
    """
    if hdf.empty:
        return hdf

    if "parent_node" in hdf.columns and "child_node" in hdf.columns:
        return hdf

    if {"node_id", "parent_id", "node_name"}.issubset(hdf.columns):
        id_to_name = dict(zip(hdf["node_id"].astype(str), hdf["node_name"].astype(str)))
        has_parent = hdf["parent_id"].notna()
        if not has_parent.any():
            return pd.DataFrame(columns=["parent_node", "child_node"])
        child_names  = hdf.loc[has_parent, "node_name"].astype(str)
        parent_names = (
            hdf.loc[has_parent, "parent_id"]
            .astype(float).astype(int).astype(str)
            .map(id_to_name)
        )
        valid = parent_names.notna()
        return pd.DataFrame({
            "parent_node": parent_names[valid].values,
            "child_node":  child_names[valid].values,
        })

    return pd.DataFrame(columns=["parent_node", "child_node"])


def _get_parent_set(hdf: pd.DataFrame) -> set[str]:
    """All nodes that appear as parent_node (aggregate nodes, not leaves)."""
    if hdf.empty or "parent_node" not in hdf.columns:
        return set()
    return set(hdf["parent_node"].dropna().astype(str).unique())


def _build_tree(hdf: pd.DataFrame) -> dict[str, list[str]]:
    """Build {parent_node: [child_node, ...]} adjacency map."""
    clean = hdf.dropna(subset=["parent_node", "child_node"])
    if clean.empty:
        return {}
    return (
        clean.astype({"parent_node": str, "child_node": str})
        .groupby("parent_node")["child_node"]
        .apply(list)
        .to_dict()
    )


def _get_roots(hdf: pd.DataFrame, tree: dict) -> list[str]:
    """Nodes that appear as parent but never as child (top-level roots)."""
    if hdf.empty or "child_node" not in hdf.columns:
        return list(tree.keys())
    all_children = set(hdf["child_node"].dropna().astype(str).unique())
    return [p for p in tree if p not in all_children]


def get_leaf_nodes(hdf: pd.DataFrame, node: str) -> list[str]:
    """Recursively find all leaf child_nodes under a given node.

    A leaf is a child_node that never appears as parent_node.
    Returns [node] itself if it has no children and is not an aggregate.
    """
    parents = _get_parent_set(hdf)
    tree = _build_tree(hdf)

    def _collect(n: str) -> list[str]:
        children = tree.get(n, [])
        if not children:
            return [n] if n not in parents else []
        result = []
        for c in children:
            result.extend(_collect(c))
        return result

    return _collect(node)


def resolve_to_leaf_ids(
    hdf: pd.DataFrame,
    dim_df: pd.DataFrame,
    node_name: str,
    id_col: str,
    name_col: str,
) -> list[int]:
    """Given a hierarchy node name, return leaf dimension IDs.

    - If node_name is a direct leaf (exists in dim_df and is not a parent),
      returns its single ID.
    - If node_name is an aggregate, finds all descendant leaves and maps to IDs.
    """
    if dim_df.empty or id_col not in dim_df.columns or name_col not in dim_df.columns:
        return []

    name_to_id: dict[str, int] = {
        str(k): int(v)
        for k, v in zip(dim_df[name_col].fillna(""), dim_df[id_col])
        if v is not None
    }
    parents = _get_parent_set(hdf)

    if node_name in name_to_id and node_name not in parents:
        return [name_to_id[node_name]]

    leaf_names = get_leaf_nodes(hdf, node_name)
    return [name_to_id[n] for n in leaf_names if n in name_to_id]


def _dim_name_to_id(dim_df: pd.DataFrame, id_col: str, name_col: str) -> dict[str, int]:
    """Build {name: int_id} from a dimension DataFrame, dropping nulls."""
    if dim_df.empty or id_col not in dim_df.columns or name_col not in dim_df.columns:
        return {}
    valid = dim_df[[name_col, id_col]].dropna(subset=[id_col])
    return {
        str(name): int(nid)
        for name, nid in zip(valid[name_col].fillna("?"), valid[id_col])
        if str(name)
    }


def _flat_options_from_df(dim_df: pd.DataFrame, id_col: str, name_col: str) -> list[dict]:
    """Build a flat list[dict] of hierarchy options from a dimension DataFrame."""
    valid = dim_df[[name_col, id_col]].dropna(subset=[id_col])
    return [
        {"label": str(name) or "?", "node_name": str(name) or "?",
         "ids": [int(nid)], "is_leaf": True, "depth": 0}
        for name, nid in zip(valid[name_col].fillna("?"), valid[id_col])
    ]


def build_hierarchy_options(
    hdf: pd.DataFrame,
    dim_df: pd.DataFrame,
    id_col: str,
    name_col: str,
    add_all: bool = True,
) -> list[dict]:
    """Build flat ordered option list for a hierarchy-aware selectbox.

    Each entry is a dict:
      label      — display string (with indentation prefix)
      node_name  — actual node name (None for 'Toate')
      ids        — list[int] of leaf IDs this node covers (None for 'Toate' = no filter)
      is_leaf    — True if this is a direct dimension item (not an aggregate)
      depth      — indentation depth
    """
    options: list[dict] = []
    if add_all:
        options.append({
            "label": "Toate", "node_name": None,
            "ids": None, "is_leaf": False, "depth": 0,
        })

    if hdf.empty:
        if not dim_df.empty and id_col in dim_df.columns and name_col in dim_df.columns:
            options.extend(_flat_options_from_df(dim_df, id_col, name_col))
        return options

    parents = _get_parent_set(hdf)
    tree = _build_tree(hdf)
    name_to_id = _dim_name_to_id(dim_df, id_col, name_col)

    def _subtree_ids(node: str) -> list[int]:
        """TOATE id-urile de membri din subarbore: frunze + noduri intermediare
        care sunt ȘI conturi reale cu date proprii (ex. 'Interest Income —
        Investment Securities' e nod-părinte dar are și postări directe). Fără
        asta, filtrul pe nodul-părinte ar exclude aceste conturi → totaluri mai
        mici decât realitatea. Pentru filtrare (isin) nu există dublă numărare:
        fiecare rând de fapt are un singur account_id."""
        out: list[int] = []
        seen: set = set()

        def _walk(n: str) -> None:
            if n in name_to_id and name_to_id[n] not in seen:
                seen.add(name_to_id[n])
                out.append(name_to_id[n])
            for c in tree.get(n, []):
                _walk(c)

        _walk(node)
        return out

    def _add_node(node: str, depth: int) -> None:
        is_leaf = node not in parents
        ids = _subtree_ids(node)
        prefix = "  " * depth + ("↳ " if depth > 0 else "")
        options.append({
            "label": prefix + node, "node_name": node,
            "ids": ids if ids else None, "is_leaf": is_leaf, "depth": depth,
        })
        for child in tree.get(node, []):
            _add_node(child, depth + 1)

    roots = _get_roots(hdf, tree)
    for root in roots:
        _add_node(root, 0)

    if not roots:
        for p in sorted(tree.keys()):
            _add_node(p, 0)

    if len(options) <= (1 if add_all else 0):
        if not dim_df.empty and id_col in dim_df.columns and name_col in dim_df.columns:
            options.extend(_flat_options_from_df(dim_df, id_col, name_col))

    if not dim_df.empty and id_col in dim_df.columns:
        _all_ids = {int(x) for x in dim_df[id_col].dropna()}
        _covered: set[int] = set()
        for _o in options:
            if _o.get("ids"):
                _covered |= {int(x) for x in _o["ids"]}
        _orphans = sorted(_all_ids - _covered)
        if _orphans:
            _roots = [o for o in options
                      if o["depth"] == 0 and not o["is_leaf"] and o.get("ids") is not None]
            if len(_roots) == 1:
                _roots[0]["ids"] = sorted(set(_roots[0]["ids"]) | set(_orphans))
                options.append({
                    "label": "  ↳ Alte (neîncadrate)", "node_name": "Alte (neîncadrate)",
                    "ids": _orphans, "is_leaf": False, "depth": 1,
                })
            else:
                options.append({
                    "label": "Alte (neîncadrate)", "node_name": "Alte (neîncadrate)",
                    "ids": _orphans, "is_leaf": False, "depth": 0,
                })

    return options


def build_hierarchy_options_from_names(
    dim_df: pd.DataFrame,
    id_col: str,
    name_col: str,
    separator: str | None = None,
    add_all: bool = True,
) -> list[dict]:
    """Build hierarchy options by grouping dimension items on a name prefix separator.

    separator=None (default): auto-detects the best separator from
        [' — ', ' - ', ' – ', ' | '] — picks the one producing the most distinct groups.
    separator=str: use that separator directly.

    Items named ``PREFIX{sep}SUFFIX`` (e.g. "GTB - Trade Finance") become leaves
    under a ``PREFIX`` aggregate header.  Items without the separator are flat leaves.
    Used as a fallback when DimHierarchy has no entries for a dimension.
    """
    options: list[dict] = []
    if add_all:
        options.append({"label": "Toate", "node_name": None,
                        "ids": None, "is_leaf": False, "depth": 0})

    if dim_df.empty or id_col not in dim_df.columns or name_col not in dim_df.columns:
        return options

    valid = dim_df[[name_col, id_col]].dropna(subset=[id_col])
    rows: list[tuple[str, int]] = list(zip(
        valid[name_col].fillna("?").astype(str),
        valid[id_col].astype(int),
    ))

    if separator is None:
        _candidates = [" — ", " - ", " – ", " | "]
        separator = " - "
        best = 1
        for cand in _candidates:
            n = len({name.split(cand, 1)[0].strip() for name, _ in rows if cand in name})
            if n > best:
                best, separator = n, cand

    groups: dict[str, list[tuple]] = {}
    ungrouped: list[tuple] = []
    for name, nid in rows:
        if separator in name:
            groups.setdefault(name.split(separator, 1)[0].strip(), []).append((name, nid))
        else:
            ungrouped.append((name, nid))

    if len(groups) >= 2:
        for prefix in sorted(groups):
            items = groups[prefix]
            options.append({"label": prefix, "node_name": prefix,
                            "ids": [nid for _, nid in items], "is_leaf": False, "depth": 0})
            for full_name, nid in sorted(items):
                options.append({"label": f"  ↳ {full_name}", "node_name": full_name,
                                "ids": [nid], "is_leaf": True, "depth": 1})
        for full_name, nid in sorted(ungrouped):
            options.append({"label": full_name, "node_name": full_name,
                            "ids": [nid], "is_leaf": True, "depth": 0})
    else:
        all_items = ungrouped + [item for items in groups.values() for item in items]
        for full_name, nid in sorted(all_items):
            options.append({"label": full_name, "node_name": full_name,
                            "ids": [nid], "is_leaf": True, "depth": 0})

    return options


def build_ancestor_map_from_names(
    dim_df: pd.DataFrame,
    name_col: str,
    separator: str = " - ",
) -> dict[str, str]:
    """Return {full_name -> prefix} for items that contain the separator.

    Used to aggregate dimension items by their group prefix (e.g. country/product line)
    when DimHierarchy has no entries for the dimension.
    Items without the separator map to themselves.
    """
    if dim_df.empty or name_col not in dim_df.columns:
        return {}
    names = dim_df[name_col].fillna("?").astype(str)
    has_sep = names.str.contains(separator, regex=False)
    prefixes = names.str.split(separator, n=1).str[0].str.strip()
    return dict(zip(names, names.where(~has_sep, prefixes)))


def get_max_depth(hdf: pd.DataFrame) -> int:
    """Return the maximum depth of the hierarchy tree (0 = flat / no hierarchy)."""
    if hdf.empty or "parent_node" not in hdf.columns or "child_node" not in hdf.columns:
        return 0
    tree = _build_tree(hdf)
    roots = _get_roots(hdf, tree)
    if not roots:
        return 0

    def _depth(node: str) -> int:
        children = tree.get(node, [])
        return 0 if not children else 1 + max(_depth(c) for c in children)

    return max(_depth(r) for r in roots)


def build_ancestor_map(hdf: pd.DataFrame, target_depth: int) -> dict[str, str]:
    """Return {leaf_node_name -> ancestor_name_at_target_depth}.

    target_depth=0  → all leaves map to their root (most aggregated)
    target_depth>=max_depth → each leaf maps to itself (no grouping)
    Leaves shallower than target_depth map to themselves.
    """
    if hdf.empty:
        return {}

    tree = _build_tree(hdf)
    roots = _get_roots(hdf, tree)
    result: dict[str, str] = {}

    def _traverse(node: str, path: list[str]) -> None:
        current_path = path + [node]
        children = tree.get(node, [])
        if not children:
            result[node] = current_path[target_depth] if target_depth < len(current_path) else node
        else:
            for child in children:
                _traverse(child, current_path)

    for root in roots:
        _traverse(root, [])

    return result



def _raw_maps(raw_hdf: pd.DataFrame) -> tuple[dict, dict, dict, set]:
    """Build {int_id: name}, {int_id: level}, {int_id: parent_int_id}, {leaf_int_ids}.

    Works with the ID-based DimHierarchy schema:
    node_id, parent_id, node_name, level_number[, is_leaf].
    """
    ids   = raw_hdf["node_id"].astype(int)
    names = raw_hdf["node_name"].fillna("").astype(str)
    levels = raw_hdf["level_number"].fillna(0).astype(int)

    id_to_name  = dict(zip(ids, names))
    id_to_level = dict(zip(ids, levels))

    mask = raw_hdf["parent_id"].notna()
    id_to_parent: dict[int, int] = dict(zip(
        ids[mask],
        raw_hdf.loc[mask, "parent_id"].astype(float).astype(int),
    ))

    if "is_leaf" in raw_hdf.columns:
        leaf_ids: set[int] = set(ids[raw_hdf["is_leaf"].fillna(False).astype(bool)])
    else:
        leaf_ids = set()

    if not leaf_ids:
        leaf_ids = set(id_to_parent.keys()) - set(id_to_parent.values())

    return id_to_name, id_to_level, id_to_parent, leaf_ids


def _is_raw_schema(hdf: pd.DataFrame) -> bool:
    """Return True if hdf uses the ID-based schema (node_id/parent_id/node_name)."""
    return {"node_id", "parent_id", "node_name", "level_number"}.issubset(hdf.columns)


def _find_ancestor_id_at_level(
    nid: int, target_level: int,
    id_to_level: dict[int, int], id_to_parent: dict[int, int],
) -> int:
    """Walk up the parent chain and return the ID of the first node at target_level.

    Returns nid itself as fallback if no ancestor at target_level is found.
    """
    current = nid
    while current in id_to_parent:
        pid = id_to_parent[current]
        if id_to_level.get(pid, 0) == target_level:
            return pid
        current = pid
    return nid


def _find_ancestor_name_at_level(
    nid: int, target_level: int,
    id_to_name: dict[int, str], id_to_level: dict[int, int], id_to_parent: dict[int, int],
    fallback: str,
) -> str:
    """Return the name of the ancestor at target_level (fallback if none found)."""
    ancestor_id = _find_ancestor_id_at_level(nid, target_level, id_to_level, id_to_parent)
    return id_to_name.get(ancestor_id, fallback)


def build_ancestor_map_from_raw(raw_hdf: pd.DataFrame, target_level: int) -> dict[str, str]:
    """Map every node_name → ancestor node_name at *target_level* (1-based level_number).

    Designed for ID-based DimHierarchy rows (node_id, parent_id, node_name, level_number, is_leaf).
    Handles DAG structures where the same name appears under multiple parents.

    Processes ALL nodes (not just is_leaf=True) so that DimEntity/DimDepartment rows that
    correspond to intermediate hierarchy nodes (e.g. countries at level 4, business-line
    sub-groups at level 5) are also correctly resolved.

    Rules:
    - node at target_level  → maps to itself
    - node above target_level (level < target_level) → maps to itself
    - node below target_level (level > target_level) → walk up parents to find target_level
      ancestor; if none found, maps to itself as fallback
    """
    if raw_hdf.empty or not _is_raw_schema(raw_hdf):
        return {}

    id_to_name, id_to_level, id_to_parent, _leaf_ids = _raw_maps(raw_hdf)

    result: dict[str, str] = {}
    for nid, node_name in id_to_name.items():
        if id_to_level.get(nid, 0) <= target_level:
            result[node_name] = node_name
        else:
            result[node_name] = _find_ancestor_name_at_level(
                nid, target_level, id_to_name, id_to_level, id_to_parent, fallback=node_name,
            )

    return result


def build_ancestor_map_by_id(
    raw_hdf: pd.DataFrame,
    dim_df: pd.DataFrame,
    id_col: str,
    name_col: str,
    target_level: int,
    fallback_label: str = "Unassigned",
) -> dict[int, str]:
    """Map dimension ID (e.g. entity_id) → ancestor node_name at *target_level*.

    Uses the identity DimEntity.entity_id == DimHierarchy.node_id for entities
    that exist in the hierarchy.  Bypasses name-matching problems (em-dash, etc.).

    dim_df   : DimEntity / DimDepartment — provides id_col and name_col
    id_col   : primary key column in dim_df (e.g. 'entity_id')
    name_col : display name column in dim_df (e.g. 'entity_name')
    target_level: level_number to aggregate at
    fallback_label: group label for IDs not found in hierarchy

    Returns  {int_id: ancestor_name_str}
    """
    if raw_hdf.empty or not _is_raw_schema(raw_hdf) or dim_df.empty:
        return {}

    id_to_name, id_to_level, id_to_parent, _leaf_ids = _raw_maps(raw_hdf)

    mask = dim_df[id_col].notna() if id_col in dim_df.columns else pd.Series([], dtype=bool)
    dim_id_to_name: dict[int, str] = (
        dict(zip(
            dim_df.loc[mask, id_col].astype(int),
            dim_df.loc[mask, name_col].fillna("").astype(str),
        ))
        if id_col in dim_df.columns and name_col in dim_df.columns
        else {}
    )

    name_to_group: dict[str, str] = {
        nname.lower(): (
            nname if id_to_level.get(nid, 0) <= target_level
            else _find_ancestor_name_at_level(
                nid, target_level, id_to_name, id_to_level, id_to_parent, fallback=nname,
            )
        )
        for nid, nname in id_to_name.items()
    }

    target_level_names: dict[str, str] = {
        id_to_name[nid].lower(): id_to_name[nid]
        for nid, lvl in id_to_level.items()
        if lvl == target_level
    }

    result: dict[int, str] = {}
    for dim_id, dim_name in dim_id_to_name.items():
        if dim_id in id_to_name:
            node_level = id_to_level.get(dim_id, 0)
            if node_level <= target_level:
                result[dim_id] = id_to_name[dim_id]
            else:
                result[dim_id] = _find_ancestor_name_at_level(
                    dim_id, target_level, id_to_name, id_to_level, id_to_parent,
                    fallback=id_to_name[dim_id],
                )
        else:
            dim_lower = dim_name.strip().lower()

            grp = name_to_group.get(dim_lower)
            if grp:
                result[dim_id] = grp
                continue

            if len(dim_lower) < 4:
                result[dim_id] = fallback_label
                continue

            matched = None
            for lvl3_lower, lvl3_name in target_level_names.items():
                if lvl3_lower.startswith(dim_lower) and (
                    len(lvl3_lower) == len(dim_lower)
                    or lvl3_lower[len(dim_lower)] in " ,&-"
                ):
                    matched = lvl3_name
                    break

            if matched:
                result[dim_id] = matched
                continue

            dim_words = _tokenize(dim_lower)
            best_score = 0.0
            for lvl3_lower, lvl3_name in target_level_names.items():
                lvl3_words = _tokenize(lvl3_lower)
                common = dim_words & lvl3_words
                if not common:
                    continue
                dice = 2 * len(common) / (len(dim_words) + len(lvl3_words))
                if dice > best_score:
                    best_score, matched = dice, lvl3_name

            result[dim_id] = matched if matched else fallback_label

    return result


def build_hierarchy_options_from_raw(
    raw_hdf: pd.DataFrame,
    dim_df: pd.DataFrame,
    id_col: str,
    name_col: str,
    group_level: int = 4,
    add_all: bool = True,
) -> list[dict]:
    """Build selectbox options from ID-based DimHierarchy, grouping at *group_level*.

    Returns list[dict] with keys: label, node_name, ids, is_leaf, depth.
    Leaf entities are listed under their ancestor at group_level.
    Works correctly even when the hierarchy is a DAG (same name, multiple parents).

    group_level : level_number (1-based) to use as group headers.
    """
    options: list[dict] = []
    if add_all:
        options.append({"label": "Toate", "node_name": None, "ids": None,
                        "is_leaf": False, "depth": 0})

    if raw_hdf.empty or not _is_raw_schema(raw_hdf) or dim_df.empty:
        return options

    id_to_name, id_to_level, id_to_parent, leaf_ids = _raw_maps(raw_hdf)

    name_to_dim_id: dict[str, int] = (
        {
            str(name): int(nid)
            for name, nid in zip(
                dim_df[name_col].fillna("").astype(str),
                dim_df[id_col],
            )
            if str(name) and pd.notna(nid)
        }
        if id_col in dim_df.columns and name_col in dim_df.columns
        else {}
    )

    leaf_to_group: dict[int, int] = {
        nid: (
            nid if id_to_level.get(nid, 0) <= group_level
            else _find_ancestor_id_at_level(nid, group_level, id_to_level, id_to_parent)
        )
        for nid in leaf_ids
    }

    group_to_leaves: dict[int, list[int]] = {}
    for leaf_id, grp_id in leaf_to_group.items():
        group_to_leaves.setdefault(grp_id, []).append(leaf_id)

    for grp_id, grp_leaf_ids in sorted(group_to_leaves.items(),
                                        key=lambda x: id_to_name.get(x[0], "")):
        grp_name = id_to_name.get(grp_id, str(grp_id))
        grp_dim_ids = [
            name_to_dim_id[id_to_name[lid]]
            for lid in grp_leaf_ids
            if id_to_name.get(lid, "") in name_to_dim_id
        ]
        options.append({
            "label": grp_name, "node_name": grp_name,
            "ids": grp_dim_ids if grp_dim_ids else None,
            "is_leaf": False, "depth": 0,
        })
        for lid in sorted(grp_leaf_ids, key=lambda x: id_to_name.get(x, "")):
            lname  = id_to_name.get(lid, str(lid))
            dim_id = name_to_dim_id.get(lname)
            options.append({
                "label": f"  ↳ {lname}", "node_name": lname,
                "ids": [dim_id] if dim_id is not None else [],
                "is_leaf": True, "depth": 1,
            })

    _all_ids = {int(x) for x in dim_df[id_col].dropna()} if id_col in dim_df.columns else set()
    _covered: set[int] = set()
    for _o in options:
        if _o.get("ids"):
            _covered |= {int(x) for x in _o["ids"]}
    _orphans = sorted(_all_ids - _covered)
    if _orphans:
        _dimid_to_name = {
            int(nid): str(nm)
            for nm, nid in zip(dim_df[name_col].astype(str), dim_df[id_col])
            if pd.notna(nid)
        }
        options.append({
            "label": "Alte (neîncadrate)", "node_name": "Alte (neîncadrate)",
            "ids": _orphans, "is_leaf": False, "depth": 0,
        })
        for _oid in _orphans:
            options.append({
                "label": f"  ↳ {_dimid_to_name.get(_oid, str(_oid))}",
                "node_name": _dimid_to_name.get(_oid, str(_oid)),
                "ids": [_oid], "is_leaf": True, "depth": 1,
            })

    return options
