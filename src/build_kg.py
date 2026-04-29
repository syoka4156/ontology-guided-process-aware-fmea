# -*- coding: utf-8 -*-
"""Build a knowledge graph from ontology-normalized FMEA slots and process relations."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from utils import OntologyNode, as_json, ensure_dir, load_ontology, read_csv_safe, stable_id


def add_node(
    nodes: Dict[str, Dict[str, Any]],
    node_id: str,
    label: str,
    node_type: str,
    subtype: Optional[str] = None,
    parent_id: Optional[str] = None,
    source: str = "system",
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    if node_id in nodes:
        return
    nodes[node_id] = {
        "node_id": node_id,
        "label": label,
        "type": node_type,
        "subtype": subtype,
        "parent_id": parent_id,
        "source": source,
        "meta_json": as_json(meta or {}),
    }


def add_edge(
    edges: List[Dict[str, Any]],
    source_id: str,
    target_id: str,
    relation: str,
    source: str = "system",
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    edges.append(
        {
            "source_id": source_id,
            "target_id": target_id,
            "relation": relation,
            "source": source,
            "meta_json": as_json(meta or {}),
        }
    )


def build_ontology_nodes_edges(
    onto: Dict[str, OntologyNode],
    node_type: str,
    nodes: Dict[str, Dict[str, Any]],
    edges: List[Dict[str, Any]],
) -> None:
    for nid, node in onto.items():
        add_node(nodes, nid, node.label, node_type, None, node.parent, "ontology", {"aliases": node.aliases})
    for nid, node in onto.items():
        if node.parent:
            add_edge(edges, nid, node.parent, "is_a", "ontology")


def ensure_temp_new_id(
    prefix: str,
    cache: Dict[Tuple[str, str], str],
    parent_id: str,
    label: str,
    nodes: Dict[str, Dict[str, Any]],
    node_type: str,
    edges: List[Dict[str, Any]],
) -> str:
    key = (parent_id, label)
    if key in cache:
        return cache[key]
    new_id = f"{prefix}-NEW-{len(cache) + 1:03d}"
    cache[key] = new_id
    add_node(nodes, new_id, label, node_type, None, parent_id, "new")
    add_edge(edges, new_id, parent_id, "is_a", "new")
    return new_id


def resolve_id_or_new(
    id_value: Any,
    new_parent: Any,
    new_label: Any,
    valid_ids: set[str],
    prefix: str,
    new_type: str,
    new_cache: Dict[Tuple[str, str], str],
    nodes: Dict[str, Dict[str, Any]],
    edges: List[Dict[str, Any]],
) -> Optional[str]:
    if pd.notna(id_value) and str(id_value) in valid_ids:
        return str(id_value)
    if isinstance(id_value, str) and id_value.upper() == "NEW" and pd.notna(new_parent) and pd.notna(new_label):
        return ensure_temp_new_id(prefix, new_cache, str(new_parent), str(new_label), nodes, new_type, edges)
    return None


def build_from_slots(
    slot: pd.DataFrame,
    action_onto: Dict[str, OntologyNode],
    state_onto: Dict[str, OntologyNode],
    object_onto: Dict[str, OntologyNode],
    nodes: Dict[str, Dict[str, Any]],
    edges: List[Dict[str, Any]],
) -> None:
    required = [
        "type", "text", "action_id", "action_new_parent", "action_new_label",
        "state_id", "state_new_parent", "state_new_label",
        "object_component_id", "object_component_new_parent", "object_component_new_label",
        "object_parameter_id", "object_parameter_new_parent", "object_parameter_new_label",
    ]
    missing = [c for c in required if c not in slot.columns]
    if missing:
        raise ValueError(f"slot file is missing columns: {missing}")

    valid_ids = set(action_onto) | set(state_onto) | set(object_onto)
    new_cache: Dict[Tuple[str, str], str] = {}
    slot = slot.dropna(subset=["text"]).copy()
    slot["text"] = slot["text"].astype(str)

    for _, row in slot.iterrows():
        text = str(row["text"])
        kind = str(row["type"])
        text_id = stable_id("TXT", f"{kind}::{text}")
        add_node(nodes, text_id, text, "fmea_text", kind, None, "fmea")

        action_id = resolve_id_or_new(row.get("action_id"), row.get("action_new_parent"), row.get("action_new_label"), valid_ids, "A", "action", new_cache, nodes, edges)
        state_id = resolve_id_or_new(row.get("state_id"), row.get("state_new_parent"), row.get("state_new_label"), valid_ids, "S", "state", new_cache, nodes, edges)
        comp_id = resolve_id_or_new(row.get("object_component_id"), row.get("object_component_new_parent"), row.get("object_component_new_label"), valid_ids, "O", "object", new_cache, nodes, edges)
        param_id = resolve_id_or_new(row.get("object_parameter_id"), row.get("object_parameter_new_parent"), row.get("object_parameter_new_label"), valid_ids, "O", "object", new_cache, nodes, edges)

        if action_id:
            add_edge(edges, text_id, action_id, "has_action", "fmea")
        if state_id:
            add_edge(edges, text_id, state_id, "has_state", "fmea")
        if comp_id:
            add_edge(edges, text_id, comp_id, "has_object_component", "fmea")
        if param_id:
            add_edge(edges, text_id, param_id, "has_object_parameter", "fmea")
        if action_id and comp_id:
            add_edge(edges, action_id, comp_id, "acts_on", "fmea_direct", {"from_text": text})
        if state_id and (param_id or comp_id):
            add_edge(edges, state_id, param_id or comp_id, "affects", "fmea_direct", {"from_text": text})


def load_raw_relations(input_dir: str | Path) -> Optional[pd.DataFrame]:
    input_dir = Path(input_dir)
    rel = read_csv_safe(input_dir / "raw_relation.csv")
    spl = read_csv_safe(input_dir / "splitted_entity.csv")
    if rel is None or spl is None:
        return None
    t = rel.merge(spl, left_on="source", right_on="raw_entity", how="left").rename(columns={"splitted_entity": "source_entity"}).drop(columns=["raw_entity"])
    t = t.merge(spl, left_on="target", right_on="raw_entity", how="left").rename(columns={"splitted_entity": "target_entity"}).drop(columns=["raw_entity"])
    return t.drop_duplicates(subset=["source", "target", "relation", "source_entity", "target_entity"])


def add_proc_and_cause_edges(relations: pd.DataFrame, nodes: Dict[str, Dict[str, Any]], edges: List[Dict[str, Any]]) -> None:
    if relations is None:
        return

    sub_at = relations[relations["relation"] == "happens_At"].dropna(subset=["source_entity", "target_entity"])
    for _, row in sub_at.iterrows():
        proc_label = str(row["source_entity"])
        func_text = str(row["target_entity"])
        proc_id = stable_id("PROC", proc_label)
        func_id = stable_id("TXT", "function::" + func_text)
        add_node(nodes, proc_id, proc_label, "proc_step", None, None, "raw")
        if func_id in nodes:
            add_edge(edges, func_id, proc_id, "happens_At", "raw_relation")

    sub_cause = relations[relations["relation"] == "has_Cause"].dropna(subset=["source_entity", "target_entity"])
    for _, row in sub_cause.iterrows():
        src_label = str(row["source_entity"])
        tgt_label = str(row["target_entity"])
        src_id = stable_id("FLR", src_label)
        tgt_id = stable_id("FLR", tgt_label)
        add_node(nodes, src_id, src_label, "failure", None, None, "raw")
        add_node(nodes, tgt_id, tgt_label, "failure", None, None, "raw")
        add_edge(edges, src_id, tgt_id, "has_Cause", "raw_relation")


def add_precedes_edges(input_dir: str | Path, nodes: Dict[str, Dict[str, Any]], edges: List[Dict[str, Any]]) -> None:
    input_dir = Path(input_dir)
    ent = read_csv_safe(input_dir / "raw_entity.csv")
    spl = read_csv_safe(input_dir / "splitted_entity.csv")
    if ent is None or spl is None:
        return
    if not {"class", "entity", "source_csv"}.issubset(ent.columns):
        return

    split_map: Dict[str, List[str]] = {}
    for raw, group in spl.groupby("raw_entity", sort=False):
        split_map[str(raw)] = [str(x) for x in group["splitted_entity"].tolist()]

    ent = ent.reset_index(drop=False).rename(columns={"index": "_row"})
    func_df = ent[ent["class"] == "function"]
    for source_csv, group in func_df.groupby("source_csv", sort=False):
        funcs = group.sort_values("_row")["entity"].astype(str).tolist()
        flattened: List[str] = []
        for f in funcs:
            flattened.extend(split_map.get(f, [f]))
        for i in range(len(flattened) - 1):
            src_id = stable_id("TXT", "function::" + flattened[i])
            tgt_id = stable_id("TXT", "function::" + flattened[i + 1])
            if src_id in nodes and tgt_id in nodes:
                add_edge(edges, src_id, tgt_id, "precedes", "order_in_file", {"source_csv": source_csv})


def build_kg(args: argparse.Namespace) -> None:
    action_onto = load_ontology(args.action_ontology)
    state_onto = load_ontology(args.state_ontology)
    object_onto = load_ontology(args.object_ontology)

    nodes: Dict[str, Dict[str, Any]] = {}
    edges: List[Dict[str, Any]] = []
    build_ontology_nodes_edges(action_onto, "action", nodes, edges)
    build_ontology_nodes_edges(state_onto, "state", nodes, edges)
    build_ontology_nodes_edges(object_onto, "object", nodes, edges)

    slot = pd.read_csv(args.slot, encoding="utf-8-sig")
    build_from_slots(slot, action_onto, state_onto, object_onto, nodes, edges)

    relations = load_raw_relations(args.input_dir)
    if relations is not None:
        add_proc_and_cause_edges(relations, nodes, edges)
    add_precedes_edges(args.input_dir, nodes, edges)

    out = Path(args.output_dir)
    ensure_dir(out)
    df_nodes = pd.DataFrame.from_records(list(nodes.values()))
    df_edges = pd.DataFrame.from_records(edges).drop_duplicates()
    df_nodes.to_csv(out / "kg_nodes.csv", index=False, encoding="utf-8-sig")
    df_edges.to_csv(out / "kg_edges.csv", index=False, encoding="utf-8-sig")
    df_edges[["source_id", "target_id", "relation"]].rename(columns={"source_id": "source", "target_id": "target"}).drop_duplicates().to_csv(out / "kg.csv", index=False, encoding="utf-8-sig")
    df_nodes[["node_id", "type"]].rename(columns={"node_id": "entity"}).drop_duplicates().to_csv(out / "entity_type.csv", index=False, encoding="utf-8-sig")
    print(f"Wrote KG files to {out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build KG CSV files from FMEA slots and raw relations.")
    parser.add_argument("--input-dir", default="data/sample")
    parser.add_argument("--slot", default="dataset/slot_extract_normalized.csv")
    parser.add_argument("--output-dir", default="dataset")
    parser.add_argument("--action-ontology", default="ontology/action.json")
    parser.add_argument("--state-ontology", default="ontology/state.json")
    parser.add_argument("--object-ontology", default="ontology/object.json")
    return parser.parse_args()


if __name__ == "__main__":
    build_kg(parse_args())
