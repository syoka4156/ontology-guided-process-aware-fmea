# Pipeline overview

The repository separates five stages:

1. **Ontology schema design**: lightweight Action, Object, and State ontologies are defined in `ontology/`.
2. **Ontology-guided LLM extraction**: FMEA descriptions are parsed into Action, State, Component, and Parameter slots.
3. **Ontology population**: extracted slots are mapped to ontology IDs; unseen concepts are marked as `NEW` with a proposed parent.
4. **KG construction**: FMEA text, ontology concepts, process steps, process order, and causal relations are converted into graph nodes and edges.
5. **Graph learning and inference**: an R-GCN link prediction model ranks candidate `has_Cause` links for new failures.
