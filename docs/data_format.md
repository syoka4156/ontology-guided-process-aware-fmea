# Data format

## `raw_entity.csv`

| Column | Description |
|---|---|
| `entity` | raw entity string |
| `class` | entity class, e.g. `function`, `failure`, `cause` |
| `source_csv` | source FMEA file identifier |

## `raw_relation.csv`

| Column | Description |
|---|---|
| `source` | source entity string |
| `target` | target entity string |
| `relation` | relation type, e.g. `happens_At`, `has_Cause` |

## `splitted_entity.csv`

| Column | Description |
|---|---|
| `raw_entity` | original entity string |
| `splitted_entity` | segmented or normalized entity string |

## `slot_extract_normalized.csv`

This file contains LLM-extracted slots and assigned ontology IDs. It can be generated with `src/extract_slots.py` or provided manually for reproducibility.
