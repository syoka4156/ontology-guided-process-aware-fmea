# -*- coding: utf-8 -*-
"""Build structured query JSON files for cause ranking."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from openai import OpenAI
from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from utils import require_openai_api_key, save_json


class SlotObject(BaseModel):
    text: Optional[str] = None


class SlotExtract(BaseModel):
    action: SlotObject = Field(default_factory=SlotObject)
    state: SlotObject = Field(default_factory=SlotObject)
    object: Dict[str, SlotObject] = Field(default_factory=lambda: {"component": SlotObject(), "parameter": SlotObject()})


class NormalizeResult(BaseModel):
    action_id: Optional[str] = None
    action_new_parent: Optional[str] = None
    action_new_label: Optional[str] = None
    state_id: Optional[str] = None
    state_new_parent: Optional[str] = None
    state_new_label: Optional[str] = None
    object_component_id: Optional[str] = None
    object_component_new_parent: Optional[str] = None
    object_component_new_label: Optional[str] = None
    object_parameter_id: Optional[str] = None
    object_parameter_new_parent: Optional[str] = None
    object_parameter_new_label: Optional[str] = None


SYSTEM_STEP12 = """
You are a slot extractor familiar with manufacturing terminology.
Extract Action / State / Object (= Component, Parameter) from a short Japanese FMEA description without normalising the extracted text.
Return JSON only. Use null if not applicable. Do not assign the same phrase to multiple slots.
""".strip()

USER_STEP12_TEMPLATE = """
Description: {text}
Return JSON using this schema:
{schema}
""".strip()

SYSTEM_STEP3 = """
You assign extracted phrases to ontology IDs.
Choose the most appropriate ID from each candidate list. If no candidate is appropriate, choose "NEW" and provide the closest parent ID and a new label.
Return JSON only using the required schema.
""".strip()

USER_STEP3_TEMPLATE = """
Extracted slots:
{slots_json}

Candidate IDs:
- Action: {action_cands}
- State: {state_cands}
- Component: {comp_cands}
- Parameter: {param_cands}

Return JSON only.
""".strip()


class QueryBuilder:
    def __init__(self, model: str = "gpt-4o-2024-11-20"):
        require_openai_api_key()
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model

    @staticmethod
    def load_nodes(path: str | Path) -> pd.DataFrame:
        df = pd.read_csv(path, encoding="utf-8-sig")
        for col in ["node_id", "label", "type", "parent_id", "meta_json"]:
            if col in df.columns:
                df[col] = df[col].fillna("").astype(str)
        return df

    @staticmethod
    def shortlist(label: str, df_nodes: pd.DataFrame, node_type: str, topn: int = 12) -> List[Tuple[str, str]]:
        if not label:
            return []
        sub = df_nodes[df_nodes["type"] == node_type]
        choices = list(zip(sub["label"].tolist(), sub["node_id"].tolist()))
        contains = [(lab, nid) for lab, nid in choices if label in lab or lab in label]
        base = contains if contains else choices
        scored = [((lab, nid), fuzz.token_set_ratio(label, lab)) for lab, nid in base]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [(nid, lab) for (lab, nid), _ in scored[:topn]]

    def _call_json(self, system: str, user: str, schema_class: Any, max_retries: int = 3) -> Any:
        for i in range(max_retries):
            try:
                res = self.client.chat.completions.create(
                    model=self.model,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                )
                return schema_class(**json.loads(res.choices[0].message.content or "{}"))
            except Exception:
                if i == max_retries - 1:
                    raise
                time.sleep(2.0 * (i + 1))

    def extract_slots(self, text: str) -> SlotExtract:
        schema = json.dumps(
            {"action": {"text": "string|null"}, "state": {"text": "string|null"}, "object": {"component": {"text": "string|null"}, "parameter": {"text": "string|null"}}},
            ensure_ascii=False,
            indent=2,
        )
        return self._call_json(SYSTEM_STEP12, USER_STEP12_TEMPLATE.format(text=text, schema=schema), SlotExtract)

    def normalize(self, slots: SlotExtract, df_nodes: pd.DataFrame) -> NormalizeResult:
        action_label = slots.action.text or ""
        state_label = slots.state.text or ""
        comp_label = getattr(slots.object.get("component"), "text", None) or ""
        param_label = getattr(slots.object.get("parameter"), "text", None) or ""

        def fmt(cands: List[Tuple[str, str]]) -> List[Dict[str, str]]:
            return [{"id": nid, "label": lab} for nid, lab in cands]

        user = USER_STEP3_TEMPLATE.format(
            slots_json=json.dumps(slots.model_dump(), ensure_ascii=False, indent=2),
            action_cands=json.dumps(fmt(self.shortlist(action_label, df_nodes, "action")), ensure_ascii=False),
            state_cands=json.dumps(fmt(self.shortlist(state_label, df_nodes, "state")), ensure_ascii=False),
            comp_cands=json.dumps(fmt(self.shortlist(comp_label, df_nodes, "object")), ensure_ascii=False),
            param_cands=json.dumps(fmt(self.shortlist(param_label, df_nodes, "object")), ensure_ascii=False),
        )
        return self._call_json(SYSTEM_STEP3, user, NormalizeResult)

    def build_failure_block(self, text: str, df_nodes: pd.DataFrame, proc: Optional[str] = None) -> Dict[str, Any]:
        norm = self.normalize(self.extract_slots(text), df_nodes)
        return {
            "text": text,
            "happens_at_proc": proc,
            "state_id": norm.state_id,
            "state_new_parent": norm.state_new_parent,
            "state_new_label": norm.state_new_label,
            "object_component_id": norm.object_component_id,
            "object_component_new_parent": norm.object_component_new_parent,
            "object_component_new_label": norm.object_component_new_label,
            "object_parameter_id": norm.object_parameter_id,
            "object_parameter_new_parent": norm.object_parameter_new_parent,
            "object_parameter_new_label": norm.object_parameter_new_label,
        }

    def build_function_block(self, text: str, df_nodes: pd.DataFrame, proc: Optional[str] = None) -> Dict[str, Any]:
        norm = self.normalize(self.extract_slots(text), df_nodes)
        return {
            "text": text,
            "happens_at_proc": proc,
            "action_id": norm.action_id,
            "action_new_parent": norm.action_new_parent,
            "action_new_label": norm.action_new_label,
            "object_component_id": norm.object_component_id,
            "object_component_new_parent": norm.object_component_new_parent,
            "object_component_new_label": norm.object_component_new_label,
            "object_parameter_id": norm.object_parameter_id,
            "object_parameter_new_parent": norm.object_parameter_new_parent,
            "object_parameter_new_label": norm.object_parameter_new_label,
        }

    def make_query_json(
        self,
        failure_text: str,
        function_texts: List[str],
        df_nodes: pd.DataFrame,
        failure_proc: Optional[str] = None,
        function_procs: Optional[List[Optional[str]]] = None,
    ) -> Dict[str, Any]:
        if function_procs and len(function_procs) != len(function_texts):
            raise ValueError("function_procs must have the same length as function_texts")
        return {
            "failure": self.build_failure_block(failure_text, df_nodes, failure_proc),
            "functions": [self.build_function_block(t, df_nodes, function_procs[i] if function_procs else None) for i, t in enumerate(function_texts)],
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a structured query JSON with LLM-assisted ontology normalization.")
    parser.add_argument("--nodes", default="dataset/kg_nodes.csv")
    parser.add_argument("--failure", required=True)
    parser.add_argument("--functions", nargs="+", required=True)
    parser.add_argument("--failure-proc", default=None)
    parser.add_argument("--function-procs", nargs="*", default=None)
    parser.add_argument("--output", default="query/query.json")
    parser.add_argument("--model", default="gpt-4o-2024-11-20")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    builder = QueryBuilder(args.model)
    df_nodes = builder.load_nodes(args.nodes)
    data = builder.make_query_json(args.failure, args.functions, df_nodes, args.failure_proc, args.function_procs)
    save_json(data, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
