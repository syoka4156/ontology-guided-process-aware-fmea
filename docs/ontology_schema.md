# Ontology schema

The ontology is a lightweight task-specific schema for FMEA knowledge reuse and graph-based diagnostic inference. It is not intended to replace upper-level engineering ontologies such as FBS, SBF, OPM, MALFO, or AIAG/VDA FMEA structures.

## Core views

- **Action**: process operation or transformation, such as holding, assembly, transport, or inspection.
- **Object / Component**: physical entity involved in the operation, including workpieces, devices, tools, and sensors.
- **Object / Parameter**: measurable or controllable property, such as position, appearance, force, or setting.
- **State**: abnormal, degraded, or undesired condition, such as misalignment, contamination, or function degradation.

## Operator and operand distinction

The schema separates process actions from affected objects. This allows both operator-centred descriptions, such as device or machinery failures, and operand-centred descriptions, such as workpiece misalignment, to be represented in the same graph.

## Main graph relations

| Relation | Meaning |
|---|---|
| `is_a` | taxonomy relation between ontology concepts |
| `has_action` | FMEA text mentions an action |
| `has_state` | FMEA text mentions an abnormal state |
| `has_object_component` | FMEA text mentions a component |
| `has_object_parameter` | FMEA text mentions a parameter |
| `acts_on` | action operates on a component |
| `affects` | state affects a component or parameter |
| `happens_At` | function or failure occurs at a process step |
| `precedes` | process sequence relation |
| `has_Cause` | failure-to-cause relation used for link prediction |
