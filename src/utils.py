# -*- coding: utf-8 -*-
"""Common utilities for the public FMEA graph-learning pipeline."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd


@dataclass
class OntologyNode:
    id: str
    label: str
    parent: Optional[str]
    children: List[str]
    aliases: List[str]


def stable_id(prefix: str, text: str, width: int = 6) -> str:
    """Create a deterministic compact ID from text."""
    h = hashlib.md5(text.encode("utf-8")).hexdigest()[:width]
    return f"{prefix}-{h}"


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def read_csv_safe(path: str | Path) -> Optional[pd.DataFrame]:
    path = Path(path)
    if not path.exists():
        return None
    return pd.read_csv(path, encoding="utf-8-sig")


def require_columns(df: pd.DataFrame, cols: Iterable[str], source_name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{source_name} is missing columns: {missing}")


def as_json(obj: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False)
    except Exception:
        return "{}"


def require_openai_api_key() -> str:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Please run: export OPENAI_API_KEY=your_api_key"
        )
    return key


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    if path.parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _build_children(onto: Dict[str, OntologyNode]) -> None:
    for node in onto.values():
        node.children = []
    for nid, node in onto.items():
        if node.parent and node.parent in onto:
            onto[node.parent].children.append(nid)


def load_ontology_json(path: str | Path) -> Dict[str, OntologyNode]:
    data = load_json(path)
    onto: Dict[str, OntologyNode] = {}
    for row in data.get("nodes", []):
        nid = str(row["id"])
        onto[nid] = OntologyNode(
            id=nid,
            label=str(row.get("label", "")),
            parent=row.get("parent") or None,
            children=[],
            aliases=list(row.get("aliases", []) or []),
        )
    _build_children(onto)
    return onto


def load_ontology_csv(path: str | Path) -> Dict[str, OntologyNode]:
    onto: Dict[str, OntologyNode] = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            nid = str(row["id"])
            aliases = row.get("aliases", "") or ""
            onto[nid] = OntologyNode(
                id=nid,
                label=str(row.get("label", "")),
                parent=row.get("parent") or None,
                children=[],
                aliases=[a for a in aliases.split("|") if a],
            )
    _build_children(onto)
    return onto


def load_ontology(path: str | Path) -> Dict[str, OntologyNode]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        return load_ontology_json(path)
    if path.suffix.lower() == ".csv":
        return load_ontology_csv(path)
    raise ValueError(f"Unsupported ontology file type: {path}")


def save_ontology_json(onto: Dict[str, OntologyNode], path: str | Path) -> None:
    save_json(
        {
            "nodes": [
                {
                    "id": n.id,
                    "label": n.label,
                    "parent": n.parent,
                    "aliases": n.aliases,
                }
                for n in onto.values()
            ]
        },
        path,
    )


def ontology_to_records(onto: Dict[str, OntologyNode], node_type: str) -> List[Dict[str, Any]]:
    return [
        {
            "node_id": n.id,
            "label": n.label,
            "type": node_type,
            "subtype": None,
            "parent_id": n.parent,
            "source": "ontology",
            "meta_json": as_json({"aliases": n.aliases}),
        }
        for n in onto.values()
    ]


def subtree_ids(onto: Dict[str, OntologyNode], root_id: str) -> List[str]:
    out: List[str] = []
    stack = [root_id]
    while stack:
        nid = stack.pop()
        out.append(nid)
        node = onto.get(nid)
        if node:
            stack.extend(node.children)
    return out


def find_root_by_label(onto: Dict[str, OntologyNode], label: str) -> Optional[str]:
    for nid, node in onto.items():
        if node.label == label and node.parent is None:
            return nid
    return None


def shortlist_by_string_match(
    text: str,
    onto: Dict[str, OntologyNode],
    top_n: int = 8,
) -> List[str]:
    def score(node: OntologyNode) -> int:
        s = 0
        s += int(node.label in text) * 3
        s += sum(int(alias in text) * 2 for alias in node.aliases)
        if node.label[:2] and node.label[:2] in text:
            s += 1
        return s

    return sorted(onto.keys(), key=lambda nid: (-score(onto[nid]), nid))[:top_n]
