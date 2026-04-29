# -*- coding: utf-8 -*-
"""LLM-assisted Action/State/Object extraction and ontology ID assignment."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from utils import (
    OntologyNode,
    find_root_by_label,
    load_ontology,
    require_openai_api_key,
    shortlist_by_string_match,
    subtree_ids,
)

logger = logging.getLogger(__name__)
ID_RE = re.compile(r"^[A-Z]+-\d{2,4}$")


class SlotText(BaseModel):
    text: Optional[str] = None


class ObjectTexts(BaseModel):
    component: SlotText = Field(default_factory=SlotText)
    parameter: SlotText = Field(default_factory=SlotText)


class SlotTextsSchema(BaseModel):
    action: SlotText = Field(default_factory=SlotText)
    state: SlotText = Field(default_factory=SlotText)
    object: ObjectTexts = Field(default_factory=ObjectTexts)


class CategoryChoice(BaseModel):
    element: str
    new_parent: Optional[str] = None
    new_label: Optional[str] = None

    def normalize(self) -> Tuple[str, Optional[str], Optional[str]]:
        e = (self.element or "").strip()
        if e.upper() == "NEW":
            return "NEW", self.new_parent, self.new_label
        return e, None, None


class SlotWithId(BaseModel):
    text: Optional[str] = None
    id: Optional[str] = None
    new_parent: Optional[str] = None
    new_label: Optional[str] = None


class ObjectWithIds(BaseModel):
    component: SlotWithId = Field(default_factory=SlotWithId)
    parameter: SlotWithId = Field(default_factory=SlotWithId)


class FullSlotsWithIds(BaseModel):
    action: SlotWithId = Field(default_factory=SlotWithId)
    state: SlotWithId = Field(default_factory=SlotWithId)
    object: ObjectWithIds = Field(default_factory=ObjectWithIds)


@dataclass
class OntoViews:
    action: Dict[str, OntologyNode]
    state: Dict[str, OntologyNode]
    obj: Dict[str, OntologyNode]
    obj_root_component_id: Optional[str]
    obj_root_parameter_id: Optional[str]


SYSTEM_STEP12 = """
You are a slot extractor familiar with manufacturing terminology.
Extract Action / State / Object (= Component, Parameter) from a short Japanese FMEA description without normalising the extracted text.
Return JSON only. Use null if not applicable. Do not assign the same phrase to multiple slots.
Rules:
- Terms such as function, performance, parameter, setting value, and characteristic should be assigned to Parameter.
- Equipment, jig, device, sensor, conveyor, chuck, cylinder, and workpiece names should be assigned to Component.
- Deterioration, breakage, misalignment, contamination, defect, missing, excessive, and insufficient states should be assigned to State.
- Operations such as transport, grasp, discharge, inspect, cut, assemble, and attach should be assigned to Action.
""".strip()

USER_TEMPLATE_STEP12 = """
Description: {sentence}
Return JSON using exactly this schema:
{{
  "action": {{"text": string|null}},
  "state": {{"text": string|null}},
  "object": {{
    "component": {{"text": string|null}},
    "parameter": {{"text": string|null}}
  }}
}}
""".strip()


def id_label_block(onto: Dict[str, OntologyNode], ids: List[str]) -> str:
    return "{ " + ", ".join([f'"{nid}": "{onto[nid].label}"' for nid in ids]) + " }"


def build_category_prompt(
    text: str,
    id_to_label_block: str,
    allow_new: bool = True,
    context: Optional[str] = None,
) -> List[Dict[str, str]]:
    system = [
        "You are a classifier for a manufacturing ontology.",
        'Return JSON only, e.g., {"element": "A-010"}.',
        "Select the single most appropriate ID from the candidates.",
    ]
    if allow_new:
        system += [
            'If none of the candidates is appropriate, return "NEW".',
            'For NEW, return {"element":"NEW","new_parent":"<parent ID>","new_label":"<proposed label>"}.',
            "new_parent must be selected from the candidate IDs.",
        ]
    if context:
        system.append(f"Hint: {context}")

    user = f"""
Input text:
{text}

Candidate IDs:
{id_to_label_block}

Return JSON only.
""".strip()
    return [{"role": "system", "content": "\n".join(system)}, {"role": "user", "content": user}]


class SlotExtractor:
    def __init__(self, model: str, temperature: float = 0.0, concurrency: int = 4):
        require_openai_api_key()
        self.client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.temperature = temperature
        self.sem = asyncio.Semaphore(concurrency)

    async def _call_parse(self, messages: List[Dict[str, str]], response_format, retries: int = 5):
        async with self.sem:
            for attempt in range(retries):
                try:
                    return await self.client.beta.chat.completions.parse(
                        model=self.model,
                        messages=messages,
                        response_format=response_format,
                        temperature=self.temperature,
                    )
                except Exception as exc:
                    if attempt == retries - 1:
                        raise
                    wait = (1.5**attempt) + random.uniform(0, 0.25)
                    logger.warning("OpenAI call failed: %s; retrying in %.2fs", exc, wait)
                    await asyncio.sleep(wait)

    async def extract_slots(self, text: str) -> SlotTextsSchema:
        messages = [
            {"role": "system", "content": SYSTEM_STEP12},
            {"role": "user", "content": USER_TEMPLATE_STEP12.format(sentence=text)},
        ]
        completion = await self._call_parse(messages, SlotTextsSchema)
        out: SlotTextsSchema = completion.choices[0].message.parsed
        self._remove_duplicate_assignments(out)
        return out

    @staticmethod
    def _remove_duplicate_assignments(out: SlotTextsSchema) -> None:
        priority = [
            ("state", out.state.text),
            ("parameter", out.object.parameter.text),
            ("component", out.object.component.text),
            ("action", out.action.text),
        ]
        seen = set()
        for name, value in priority:
            if not value:
                continue
            if value in seen:
                if name == "state":
                    out.state.text = None
                elif name == "parameter":
                    out.object.parameter.text = None
                elif name == "component":
                    out.object.component.text = None
                elif name == "action":
                    out.action.text = None
            else:
                seen.add(value)

    async def classify_with_ids(
        self,
        text: Optional[str],
        onto: Dict[str, OntologyNode],
        context: Optional[str] = None,
        top_n: int = 8,
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        if not text:
            return None, None, None
        shortlist = shortlist_by_string_match(text, onto, top_n=top_n)
        if not shortlist:
            return "NEW", None, text[:24]
        messages = build_category_prompt(text, id_label_block(onto, shortlist), True, context)
        completion = await self._call_parse(messages, CategoryChoice)
        cid, new_parent, new_label = completion.choices[0].message.parsed.normalize()
        if cid != "NEW":
            if not ID_RE.match(cid) or cid not in onto:
                return shortlist[0], None, None
            return cid, None, None
        new_parent = new_parent if new_parent in shortlist else shortlist[0]
        new_label = re.sub(r"\s+", "", (new_label or text).strip())[:24] or "new_label"
        return "NEW", new_parent, new_label

    async def assign_ids(self, text: str, slots: SlotTextsSchema, views: OntoViews) -> FullSlotsWithIds:
        a_id, a_np, a_nl = await self.classify_with_ids(slots.action.text, views.action)
        s_id, s_np, s_nl = await self.classify_with_ids(slots.state.text, views.state)

        comp_id = comp_np = comp_nl = None
        if slots.object.component.text and views.obj_root_component_id:
            ids = set(subtree_ids(views.obj, views.obj_root_component_id))
            comp_onto = {nid: views.obj[nid] for nid in ids}
            comp_id, comp_np, comp_nl = await self.classify_with_ids(
                slots.object.component.text, comp_onto, "Component: equipment, jig, part, or workpiece"
            )

        param_id = param_np = param_nl = None
        if slots.object.parameter.text and views.obj_root_parameter_id:
            ids = set(subtree_ids(views.obj, views.obj_root_parameter_id))
            param_onto = {nid: views.obj[nid] for nid in ids}
            param_id, param_np, param_nl = await self.classify_with_ids(
                slots.object.parameter.text, param_onto, "Parameter: condition, characteristic, setting, or value"
            )

        return FullSlotsWithIds(
            action=SlotWithId(text=slots.action.text, id=a_id, new_parent=a_np, new_label=a_nl),
            state=SlotWithId(text=slots.state.text, id=s_id, new_parent=s_np, new_label=s_nl),
            object=ObjectWithIds(
                component=SlotWithId(text=slots.object.component.text, id=comp_id, new_parent=comp_np, new_label=comp_nl),
                parameter=SlotWithId(text=slots.object.parameter.text, id=param_id, new_parent=param_np, new_label=param_nl),
            ),
        )


async def extract_from_relations(
    raw_relation: pd.DataFrame,
    extractor: SlotExtractor,
    views: OntoViews,
    chunk_size: int = 8,
) -> pd.DataFrame:
    require_cols = {"relation", "source_entity", "target_entity"}
    if not require_cols.issubset(raw_relation.columns):
        raise ValueError(f"raw_relation must include columns: {sorted(require_cols)}")

    func_list = raw_relation.loc[raw_relation["relation"] == "happens_At", "target_entity"].dropna().unique().tolist()
    fail_values = raw_relation.loc[raw_relation["relation"] == "has_Cause", ["source_entity", "target_entity"]].values.ravel()
    fail_list = pd.Series(fail_values).dropna().unique().tolist()
    items = [("function", str(x)) for x in func_list] + [("failure", str(x)) for x in fail_list]

    rows = []
    for i in range(0, len(items), chunk_size):
        chunk = items[i : i + chunk_size]
        slot_results = await asyncio.gather(
            *[extractor.extract_slots(text) for _, text in chunk],
            return_exceptions=True,
        )
        id_tasks = []
        for (kind, text), slots in zip(chunk, slot_results):
            if isinstance(slots, Exception):
                rows.append({"type": kind, "text": text, "status": "slot_error"})
            else:
                id_tasks.append((kind, text, slots))
        full_results = await asyncio.gather(
            *[extractor.assign_ids(text, slots, views) for _, text, slots in id_tasks],
            return_exceptions=True,
        )
        for (kind, text, slots), result in zip(id_tasks, full_results):
            if isinstance(result, Exception):
                rows.append({"type": kind, "text": text, "status": "id_error"})
                continue
            full: FullSlotsWithIds = result
            rows.append(
                {
                    "type": kind,
                    "text": text,
                    "action_text": full.action.text,
                    "action_id": full.action.id,
                    "action_new_parent": full.action.new_parent,
                    "action_new_label": full.action.new_label,
                    "state_text": full.state.text,
                    "state_id": full.state.id,
                    "state_new_parent": full.state.new_parent,
                    "state_new_label": full.state.new_label,
                    "object_component_text": full.object.component.text,
                    "object_component_id": full.object.component.id,
                    "object_component_new_parent": full.object.component.new_parent,
                    "object_component_new_label": full.object.component.new_label,
                    "object_parameter_text": full.object.parameter.text,
                    "object_parameter_id": full.object.parameter.id,
                    "object_parameter_new_parent": full.object.parameter.new_parent,
                    "object_parameter_new_label": full.object.parameter.new_label,
                    "status": "",
                }
            )
    return pd.DataFrame(rows)


def load_relation_with_split(input_dir: str | Path) -> pd.DataFrame:
    input_dir = Path(input_dir)
    rel = pd.read_csv(input_dir / "raw_relation.csv", encoding="utf-8-sig")
    spl = pd.read_csv(input_dir / "splitted_entity.csv", encoding="utf-8-sig")
    t = rel.merge(spl, left_on="source", right_on="raw_entity", how="left").rename(columns={"splitted_entity": "source_entity"}).drop(columns=["raw_entity"])
    t = t.merge(spl, left_on="target", right_on="raw_entity", how="left").rename(columns={"splitted_entity": "target_entity"}).drop(columns=["raw_entity"])
    return t.drop_duplicates(subset=["source", "target", "relation", "source_entity", "target_entity"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract ontology-normalized slots from FMEA text.")
    parser.add_argument("--input-dir", default="data/sample")
    parser.add_argument("--output", default="dataset/slot_extract_normalized.csv")
    parser.add_argument("--action-ontology", default="ontology/action.json")
    parser.add_argument("--state-ontology", default="ontology/state.json")
    parser.add_argument("--object-ontology", default="ontology/object.json")
    parser.add_argument("--model", default="gpt-4o-2024-11-20")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=8)
    return parser.parse_args()


async def main_async() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO)
    action = load_ontology(args.action_ontology)
    state = load_ontology(args.state_ontology)
    obj = load_ontology(args.object_ontology)
    views = OntoViews(action, state, obj, find_root_by_label(obj, "component"), find_root_by_label(obj, "parameter"))
    rel = load_relation_with_split(args.input_dir)
    extractor = SlotExtractor(args.model, args.temperature, args.concurrency)
    out = await extract_from_relations(rel, extractor, views, args.chunk_size)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    logger.info("Wrote %s", args.output)


if __name__ == "__main__":
    asyncio.run(main_async())
