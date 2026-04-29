# -*- coding: utf-8 -*-
"""Rank candidate causes for a structured failure query using a trained R-GCN model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from train_rgcn import (
    HashTextEmbedder,
    OpenAITextEmbedder,
    PCAWrapper,
    RGCNLinkPred,
    build_proc_maps,
    build_pyg_graph,
    dist_from_targets,
    load_csvs,
)
from utils import load_json, stable_id


def load_model_and_data(args: argparse.Namespace):
    df_nodes, df_edges = load_csvs(args.nodes, args.edges)
    config = load_json(args.config)
    data = build_pyg_graph(
        df_nodes=df_nodes,
        df_edges=df_edges,
        text_dim=int(config.get("text_dim", 128)),
        embed_provider=str(config.get("embed_provider", "hash")),
        runs_dir=str(Path(args.model).parent),
        openai_model=str(config.get("openai_model", "text-embedding-3-small")),
        fit_pca=False,
    )
    model = RGCNLinkPred(
        in_dim=data.x.size(1),
        hid_dim=int(config.get("hid", 128)),
        out_dim=int(config.get("out", 128)),
        num_rels=len(data.rel2id),
        num_types=len(data.ntype2id),
        num_layers=int(config.get("layers", 2)),
        dropout=float(config.get("dropout", 0.1)),
        scorer=str(config.get("scorer", "complex")),
        gamma=float(config.get("gamma", 12.0)),
    ).to(args.device)
    model.load_state_dict(torch.load(args.model, map_location=args.device))
    model.eval()
    return model, data, df_nodes, df_edges, config


def get_infer_embedder(data, runs_dir: str):
    meta = getattr(data, "text_embed_meta", None) or {}
    provider = meta.get("provider")
    dim = int(meta.get("dim", data.x.size(1)))
    if provider == "openai+pca":
        base = OpenAITextEmbedder(
            model=meta.get("model_name", "text-embedding-3-small"),
            cache_path=str(Path(runs_dir) / "emb_cache.jsonl"),
        )
        return PCAWrapper(base, out_dim=dim, pca_path=meta.get("pca_path", str(Path(runs_dir) / "pca_model.pkl")), fit=False)
    if provider == "hash":
        return HashTextEmbedder(dim)
    return HashTextEmbedder(dim)


def append_node(
    x: torch.Tensor,
    type_ids: torch.Tensor,
    nid2idx: Dict[str, int],
    idx2nid: Dict[int, str],
    ntype2id: Dict[str, int],
    node_id: str,
    label: str,
    node_type: str,
    embedder,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    if node_id in nid2idx:
        return x, type_ids, nid2idx[node_id]
    idx = x.size(0)
    nid2idx[node_id] = idx
    idx2nid[idx] = node_id
    vec = torch.tensor(embedder.encode([label])[0], dtype=torch.float32, device=device).unsqueeze(0)
    x = torch.cat([x, vec], dim=0)
    tid = torch.tensor([ntype2id.get(node_type, 0)], dtype=torch.long, device=device)
    type_ids = torch.cat([type_ids, tid], dim=0)
    return x, type_ids, idx


def add_edge_if_known(
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    src: int,
    dst: int,
    relation: str,
    rel2id: Dict[str, int],
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if relation not in rel2id or relation + "_rev" not in rel2id:
        return edge_index, edge_type
    e1 = torch.tensor([[src], [dst]], dtype=torch.long, device=device)
    e2 = torch.tensor([[dst], [src]], dtype=torch.long, device=device)
    edge_index = torch.cat([edge_index, e1, e2], dim=1)
    edge_type = torch.cat(
        [
            edge_type,
            torch.tensor([rel2id[relation], rel2id[relation + "_rev"]], dtype=torch.long, device=device),
        ],
        dim=0,
    )
    return edge_index, edge_type


def resolve_existing_or_new(
    id_value: Optional[str],
    new_parent: Optional[str],
    new_label: Optional[str],
    prefix: str,
    node_type: str,
    x: torch.Tensor,
    type_ids: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    data,
    nid2idx: Dict[str, int],
    idx2nid: Dict[int, str],
    embedder,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[int]]:
    if id_value and str(id_value).upper() != "NEW" and id_value in nid2idx:
        return x, type_ids, edge_index, edge_type, nid2idx[id_value]
    if id_value and str(id_value).upper() == "NEW" and new_parent and new_label:
        temp_id = stable_id(prefix + "NEW", f"{new_parent}::{new_label}")
        x, type_ids, idx = append_node(x, type_ids, nid2idx, idx2nid, data.ntype2id, temp_id, new_label, node_type, embedder, device)
        if new_parent in nid2idx:
            edge_index, edge_type = add_edge_if_known(edge_index, edge_type, idx, nid2idx[new_parent], "is_a", data.rel2id, device)
        return x, type_ids, edge_index, edge_type, idx
    return x, type_ids, edge_index, edge_type, None


@torch.no_grad()
def predict_with_structured_query(
    model: RGCNLinkPred,
    data,
    df_nodes: pd.DataFrame,
    query: Dict[str, Any],
    topk: int,
    device: str,
    order_lambda: float,
    order_alpha: float,
    order_beta: float,
) -> List[Dict[str, Any]]:
    model.eval()
    embedder = get_infer_embedder(data, str(Path("runs/rgcn_has_cause")))

    nid2idx = dict(data.nid2idx)
    idx2nid = dict(data.idx2nid)
    x = data.x.to(device)
    type_ids = data.type_ids.to(device)
    edge_index = data.edge_index.to(device)
    edge_type = data.edge_type.to(device)

    failure = query["failure"]
    f_text = str(failure.get("text", "")).strip()
    if not f_text:
        raise ValueError("query.failure.text is required")
    q_id = stable_id("FLR", "QUERY::" + f_text)
    x, type_ids, q_idx = append_node(x, type_ids, nid2idx, idx2nid, data.ntype2id, q_id, f_text, "failure", embedder, device)

    x, type_ids, edge_index, edge_type, state_idx = resolve_existing_or_new(
        failure.get("state_id"), failure.get("state_new_parent"), failure.get("state_new_label"), "S", "state",
        x, type_ids, edge_index, edge_type, data, nid2idx, idx2nid, embedder, device,
    )
    if state_idx is not None:
        edge_index, edge_type = add_edge_if_known(edge_index, edge_type, q_idx, state_idx, "has_state", data.rel2id, device)

    x, type_ids, edge_index, edge_type, comp_idx = resolve_existing_or_new(
        failure.get("object_component_id"), failure.get("object_component_new_parent"), failure.get("object_component_new_label"), "O", "object",
        x, type_ids, edge_index, edge_type, data, nid2idx, idx2nid, embedder, device,
    )
    if comp_idx is not None:
        edge_index, edge_type = add_edge_if_known(edge_index, edge_type, q_idx, comp_idx, "has_object_component", data.rel2id, device)

    x, type_ids, edge_index, edge_type, param_idx = resolve_existing_or_new(
        failure.get("object_parameter_id"), failure.get("object_parameter_new_parent"), failure.get("object_parameter_new_label"), "O", "object",
        x, type_ids, edge_index, edge_type, data, nid2idx, idx2nid, embedder, device,
    )
    if param_idx is not None:
        edge_index, edge_type = add_edge_if_known(edge_index, edge_type, q_idx, param_idx, "has_object_parameter", data.rel2id, device)
    if state_idx is not None and (param_idx is not None or comp_idx is not None):
        edge_index, edge_type = add_edge_if_known(edge_index, edge_type, state_idx, param_idx if param_idx is not None else comp_idx, "affects", data.rel2id, device)

    if failure.get("happens_at_proc"):
        proc_label = str(failure["happens_at_proc"])
        proc_id = stable_id("PROC", proc_label)
        x, type_ids, proc_idx = append_node(x, type_ids, nid2idx, idx2nid, data.ntype2id, proc_id, proc_label, "proc_step", embedder, device)
        edge_index, edge_type = add_edge_if_known(edge_index, edge_type, q_idx, proc_idx, "happens_At", data.rel2id, device)

    prev_func_idx: Optional[int] = None
    for item in query.get("functions", []):
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        fn_id = stable_id("TXT", "function::" + text)
        x, type_ids, fn_idx = append_node(x, type_ids, nid2idx, idx2nid, data.ntype2id, fn_id, text, "fmea_text", embedder, device)
        if item.get("happens_at_proc"):
            proc_label = str(item["happens_at_proc"])
            proc_id = stable_id("PROC", proc_label)
            x, type_ids, proc_idx = append_node(x, type_ids, nid2idx, idx2nid, data.ntype2id, proc_id, proc_label, "proc_step", embedder, device)
            edge_index, edge_type = add_edge_if_known(edge_index, edge_type, fn_idx, proc_idx, "happens_At", data.rel2id, device)
        x, type_ids, edge_index, edge_type, action_idx = resolve_existing_or_new(
            item.get("action_id"), item.get("action_new_parent"), item.get("action_new_label"), "A", "action",
            x, type_ids, edge_index, edge_type, data, nid2idx, idx2nid, embedder, device,
        )
        if action_idx is not None:
            edge_index, edge_type = add_edge_if_known(edge_index, edge_type, fn_idx, action_idx, "has_action", data.rel2id, device)
        x, type_ids, edge_index, edge_type, fcomp_idx = resolve_existing_or_new(
            item.get("object_component_id"), item.get("object_component_new_parent"), item.get("object_component_new_label"), "O", "object",
            x, type_ids, edge_index, edge_type, data, nid2idx, idx2nid, embedder, device,
        )
        if fcomp_idx is not None:
            edge_index, edge_type = add_edge_if_known(edge_index, edge_type, fn_idx, fcomp_idx, "has_object_component", data.rel2id, device)
        if action_idx is not None and fcomp_idx is not None:
            edge_index, edge_type = add_edge_if_known(edge_index, edge_type, action_idx, fcomp_idx, "acts_on", data.rel2id, device)
        if prev_func_idx is not None:
            edge_index, edge_type = add_edge_if_known(edge_index, edge_type, prev_func_idx, fn_idx, "precedes", data.rel2id, device)
        prev_func_idx = fn_idx

    z = model(x, type_ids, edge_index, edge_type)
    rel_id = data.rel2id["has_Cause"]
    failure_node_ids = df_nodes.loc[df_nodes["type"] == "failure", "node_id"].astype(str).tolist()
    fail_idxs = [data.nid2idx[nid] for nid in failure_node_ids if nid in data.nid2idx]
    heads = torch.full((len(fail_idxs),), q_idx, dtype=torch.long, device=device)
    tails = torch.tensor(fail_idxs, dtype=torch.long, device=device)
    scores = model.score(heads, tails, rel_id, z)

    rel_happ = data.rel2id.get("happens_At")
    rel_prec = data.rel2id.get("precedes")
    fail2procs, prevs = build_proc_maps(edge_index, edge_type, rel_happ, rel_prec)
    pf = fail2procs.get(int(q_idx), set())
    distmap = dist_from_targets(prevs, pf) if pf else {}
    bonuses: List[float] = []
    for t in fail_idxs:
        pt = fail2procs.get(int(t), set())
        if not pt:
            bonuses.append(order_beta)
            continue
        best = -1.0
        for p in pt:
            if p in distmap:
                d = distmap[p]
                best = max(best, 1.0 if d == 0 else order_alpha**d)
        bonuses.append(best)
    scores = scores + order_lambda * torch.tensor(bonuses, dtype=scores.dtype, device=device)

    top = torch.topk(scores, k=min(topk, scores.numel())).indices.tolist()
    results: List[Dict[str, Any]] = []
    for i in top:
        idx = fail_idxs[i]
        nid = data.idx2nid[idx]
        row = df_nodes[df_nodes["node_id"] == nid].iloc[0]
        results.append({"node_id": nid, "label": str(row["label"]), "score": float(scores[i].item())})
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank candidate causes for a structured query.")
    parser.add_argument("--nodes", default="dataset/kg_nodes.csv")
    parser.add_argument("--edges", default="dataset/kg_edges.csv")
    parser.add_argument("--model", default="runs/rgcn_has_cause/model.pt")
    parser.add_argument("--config", default="runs/rgcn_has_cause/model_config.json")
    parser.add_argument("--query", required=True)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--order-lambda", type=float, default=0.6)
    parser.add_argument("--order-alpha", type=float, default=0.7)
    parser.add_argument("--order-beta", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, data, df_nodes, df_edges, config = load_model_and_data(args)
    query = load_json(args.query)
    results = predict_with_structured_query(
        model, data, df_nodes, query, args.topk, args.device, args.order_lambda, args.order_alpha, args.order_beta
    )
    for r in results:
        print(f"{r['score']:+.4f}\t{r['node_id']}\t{r['label']}")


if __name__ == "__main__":
    main()
