# -*- coding: utf-8 -*-
"""Train the concept+flow R-GCN link prediction model for has_Cause relations."""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from openai import OpenAI
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

try:
    from torch_geometric.data import Data
    from torch_geometric.nn import RGCNConv
except Exception as exc:
    raise RuntimeError("torch-geometric is required for train_rgcn.py") from exc

from utils import ensure_dir, require_openai_api_key, stable_id

# Public release setting: concept_flow only.
USE_ORDER_BIAS = True
USE_FULL_RELATIONS = True


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_csvs(nodes_path: str, edges_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_nodes = pd.read_csv(nodes_path, encoding="utf-8-sig")
    df_edges = pd.read_csv(edges_path, encoding="utf-8-sig")
    df_nodes["node_id"] = df_nodes["node_id"].astype(str)
    df_nodes["label"] = df_nodes["label"].fillna("").astype(str)
    df_nodes["type"] = df_nodes["type"].fillna("").astype(str)
    df_edges["source_id"] = df_edges["source_id"].astype(str)
    df_edges["target_id"] = df_edges["target_id"].astype(str)
    df_edges["relation"] = df_edges["relation"].astype(str)
    return df_nodes, df_edges


class HashTextEmbedder:
    def __init__(self, dim: int = 128):
        self.dim = dim

    def encode(self, texts: List[str]) -> np.ndarray:
        out = []
        for text in texts:
            h = int(__import__("hashlib").md5(text.encode("utf-8")).hexdigest()[:8], 16)
            rng = np.random.RandomState(h ^ 0x9E3779B9)
            v = rng.normal(0, 1, self.dim)
            v = v / (np.linalg.norm(v) + 1e-6)
            out.append(v.astype(np.float32))
        return np.stack(out, axis=0)


class OpenAITextEmbedder:
    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        batch_size: int = 256,
        cache_path: Optional[str] = None,
    ):
        self.model = model
        self.client = OpenAI(api_key=api_key or require_openai_api_key(), base_url=base_url)
        self.batch_size = batch_size
        self.cache_path = cache_path or "runs/rgcn_has_cause/emb_cache.jsonl"
        self.cache: Dict[str, List[float]] = {}
        if os.path.exists(self.cache_path):
            with open(self.cache_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        item = json.loads(line)
                        self.cache[item["text"]] = item["vec"]
                    except Exception:
                        pass

    def _save_cache(self, pairs: List[Tuple[str, List[float]]]) -> None:
        Path(self.cache_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "a", encoding="utf-8") as f:
            for text, vec in pairs:
                f.write(json.dumps({"text": text, "vec": vec}, ensure_ascii=False) + "\n")

    def encode(self, texts: List[str]) -> np.ndarray:
        output: List[Optional[np.ndarray]] = []
        todo: List[str] = []
        for text in texts:
            if text in self.cache:
                output.append(np.array(self.cache[text], dtype=np.float32))
            else:
                output.append(None)
                todo.append(text)
        if todo:
            for i in range(0, len(todo), self.batch_size):
                chunk = todo[i : i + self.batch_size]
                resp = self.client.embeddings.create(model=self.model, input=chunk)
                for text, item in zip(chunk, resp.data):
                    self.cache[text] = item.embedding
            self._save_cache([(text, self.cache[text]) for text in todo])
        filled: List[np.ndarray] = []
        k = 0
        for vec in output:
            if vec is None:
                vec = np.array(self.cache[todo[k]], dtype=np.float32)
                k += 1
            filled.append(vec)
        return np.stack(filled, axis=0).astype(np.float32)


class PCAWrapper:
    def __init__(
        self,
        base_embedder: OpenAITextEmbedder,
        out_dim: int = 128,
        pca_path: str = "runs/rgcn_has_cause/pca_model.pkl",
        fit: bool = False,
        random_state: int = 42,
    ):
        self.base = base_embedder
        self.out_dim = out_dim
        self.pca_path = pca_path
        self.pca = PCA(n_components=out_dim, random_state=random_state) if fit else self._load()

    def _load(self):
        with open(self.pca_path, "rb") as f:
            return pickle.load(f)

    def fit_and_save(self, texts: List[str]) -> np.ndarray:
        x = self.base.encode(texts)
        n_components = min(self.out_dim, x.shape[0], x.shape[1])
        if n_components != self.out_dim:
            self.pca = PCA(n_components=n_components, random_state=42)
        x_red = self.pca.fit_transform(x)
        if x_red.shape[1] < self.out_dim:
            pad = np.zeros((x_red.shape[0], self.out_dim - x_red.shape[1]), dtype=np.float32)
            x_red = np.concatenate([x_red, pad], axis=1)
        Path(self.pca_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.pca_path, "wb") as f:
            pickle.dump(self.pca, f)
        return x_red.astype(np.float32)

    def encode(self, texts: List[str]) -> np.ndarray:
        x = self.base.encode(texts)
        x_red = self.pca.transform(x)
        if x_red.shape[1] < self.out_dim:
            pad = np.zeros((x_red.shape[0], self.out_dim - x_red.shape[1]), dtype=np.float32)
            x_red = np.concatenate([x_red, pad], axis=1)
        return x_red.astype(np.float32)


def node_texts(df_nodes: pd.DataFrame) -> List[str]:
    texts: List[str] = []
    for _, row in df_nodes.iterrows():
        label = str(row.get("label", ""))
        aliases = ""
        try:
            meta = json.loads(row.get("meta_json", "{}"))
            if isinstance(meta, dict) and isinstance(meta.get("aliases"), list):
                aliases = " ".join(str(x) for x in meta["aliases"])
        except Exception:
            pass
        texts.append((label + " " + aliases).strip() or label)
    return texts


def build_pyg_graph(
    df_nodes: pd.DataFrame,
    df_edges: pd.DataFrame,
    text_dim: int,
    embed_provider: str,
    runs_dir: str,
    openai_model: str,
    fit_pca: bool,
) -> Data:
    node_ids = df_nodes["node_id"].tolist()
    nid2idx = {nid: i for i, nid in enumerate(node_ids)}

    relations = sorted(df_edges["relation"].unique().tolist())
    rel2id: Dict[str, int] = {}
    rid = 0
    for rel in relations:
        rel2id[rel] = rid
        rel2id[rel + "_rev"] = rid + 1
        rid += 2

    node_types = sorted(df_nodes["type"].fillna("").unique().tolist())
    ntype2id = {t: i for i, t in enumerate(node_types)}
    type_ids = torch.tensor(df_nodes["type"].map(ntype2id).astype(np.int64).values, dtype=torch.long)

    texts = node_texts(df_nodes)
    if embed_provider == "openai":
        base = OpenAITextEmbedder(model=openai_model, cache_path=str(Path(runs_dir) / "emb_cache.jsonl"))
        pca_path = str(Path(runs_dir) / "pca_model.pkl")
        pca = PCAWrapper(base, out_dim=text_dim, pca_path=pca_path, fit=fit_pca)
        x_text = pca.fit_and_save(texts) if fit_pca else pca.encode(texts)
        text_meta = {"provider": "openai+pca", "model_name": openai_model, "dim": text_dim, "pca_path": pca_path}
    elif embed_provider == "hash":
        x_text = HashTextEmbedder(text_dim).encode(texts)
        text_meta = {"provider": "hash", "dim": text_dim}
    else:
        raise ValueError("embed_provider must be 'hash' or 'openai'")

    src_idx: List[int] = []
    dst_idx: List[int] = []
    etypes: List[int] = []
    for _, row in df_edges.iterrows():
        s = nid2idx.get(row["source_id"])
        t = nid2idx.get(row["target_id"])
        if s is None or t is None:
            continue
        rel = row["relation"]
        src_idx += [s, t]
        dst_idx += [t, s]
        etypes += [rel2id[rel], rel2id[rel + "_rev"]]

    data = Data(
        x=torch.tensor(x_text, dtype=torch.float32),
        edge_index=torch.tensor([src_idx, dst_idx], dtype=torch.long),
    )
    data.edge_type = torch.tensor(etypes, dtype=torch.long)
    data.type_ids = type_ids
    data.nid2idx = nid2idx
    data.idx2nid = {i: nid for nid, i in nid2idx.items()}
    data.rel2id = rel2id
    data.ntype2id = ntype2id
    data.node_types = node_types
    data.text_embed_meta = text_meta
    return data


def extract_has_cause_edges(df_edges: pd.DataFrame, nid2idx: Dict[str, int]) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    for _, row in df_edges[df_edges["relation"] == "has_Cause"].iterrows():
        s = nid2idx.get(row["source_id"])
        t = nid2idx.get(row["target_id"])
        if s is not None and t is not None:
            pairs.append((s, t))
    return pairs


def get_failure_indices(df_nodes: pd.DataFrame, nid2idx: Dict[str, int]) -> List[int]:
    return [nid2idx[row["node_id"]] for _, row in df_nodes.iterrows() if row["type"] == "failure"]


def mask_edges_for_training(data: Data, train_pos: List[Tuple[int, int]]) -> Data:
    rel_id = data.rel2id["has_Cause"]
    rel_rev_id = data.rel2id["has_Cause_rev"]
    train_set = set(train_pos)
    keep = torch.ones(data.edge_type.size(0), dtype=torch.bool)
    src, dst = data.edge_index[0], data.edge_index[1]
    for i in range(data.edge_type.size(0)):
        r = int(data.edge_type[i])
        if r == rel_id and (int(src[i]), int(dst[i])) not in train_set:
            keep[i] = False
        elif r == rel_rev_id and (int(dst[i]), int(src[i])) not in train_set:
            keep[i] = False
    out = Data(x=data.x, edge_index=data.edge_index[:, keep])
    out.edge_type = data.edge_type[keep]
    out.type_ids = data.type_ids
    out.nid2idx = data.nid2idx
    out.idx2nid = data.idx2nid
    out.rel2id = data.rel2id
    out.ntype2id = data.ntype2id
    out.node_types = data.node_types
    out.text_embed_meta = data.text_embed_meta
    return out


class RGCNLinkPred(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hid_dim: int,
        out_dim: int,
        num_rels: int,
        num_types: int,
        type_emb_dim: int = 16,
        num_layers: int = 2,
        dropout: float = 0.1,
        scorer: str = "complex",
        gamma: float = 12.0,
    ):
        super().__init__()
        self.scorer = scorer
        self.gamma = gamma
        self.type_emb = nn.Embedding(num_types, type_emb_dim)
        self.lin_in = nn.Linear(in_dim + type_emb_dim, hid_dim)
        self.convs = nn.ModuleList([RGCNConv(hid_dim, hid_dim, num_relations=num_rels) for _ in range(num_layers)])
        self.lin_out = nn.Linear(hid_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.ent_proj = nn.Linear(out_dim, 2 * out_dim, bias=False)
        if scorer == "distmult":
            self.rel_emb = nn.Embedding(num_rels, out_dim)
        elif scorer == "complex":
            self.rel_emb_re = nn.Embedding(num_rels, out_dim)
            self.rel_emb_im = nn.Embedding(num_rels, out_dim)
        elif scorer == "rotate":
            self.rel_phase = nn.Embedding(num_rels, out_dim)
        else:
            raise ValueError(f"unknown scorer: {scorer}")

    def forward(self, x, type_ids, edge_index, edge_type):
        h = torch.cat([x, self.type_emb(type_ids)], dim=-1)
        h = self.dropout(F.relu(self.lin_in(h)))
        for conv in self.convs:
            h = self.dropout(F.relu(conv(h, edge_index, edge_type)))
        return self.lin_out(h)

    def _entity_parts(self, z):
        return torch.chunk(self.ent_proj(z), 2, -1)

    def score(self, head_idx, tail_idx, rel_id, z):
        if self.scorer == "distmult":
            r = self.rel_emb.weight[rel_id]
            return (z[head_idx] * r * z[tail_idx]).sum(-1)
        e_re, e_im = self._entity_parts(z)
        eh_re, eh_im = e_re[head_idx], e_im[head_idx]
        et_re, et_im = e_re[tail_idx], e_im[tail_idx]
        if self.scorer == "complex":
            r_re = self.rel_emb_re.weight[rel_id]
            r_im = self.rel_emb_im.weight[rel_id]
            return (eh_re * r_re * et_re + eh_re * r_im * et_im + eh_im * r_re * et_im - eh_im * r_im * et_re).sum(-1)
        phase = self.rel_phase.weight[rel_id]
        r_re, r_im = torch.cos(phase), torch.sin(phase)
        rot_re = eh_re * r_re - eh_im * r_im
        rot_im = eh_re * r_im + eh_im * r_re
        dist = torch.sqrt((rot_re - et_re) ** 2 + (rot_im - et_im) ** 2 + 1e-9).sum(-1)
        return self.gamma - dist


def sample_negatives(pos_pairs: List[Tuple[int, int]], failure_idxs: List[int], num_neg_per_pos: int) -> List[Tuple[int, int]]:
    pos_set = set(pos_pairs)
    negs: List[Tuple[int, int]] = []
    for h, _ in pos_pairs:
        count = 0
        while count < num_neg_per_pos:
            t = random.choice(failure_idxs)
            if (h, t) not in pos_set:
                negs.append((h, t))
                count += 1
    return negs


def build_proc_maps(edge_index: torch.Tensor, edge_type: torch.Tensor, rel_happ: Optional[int], rel_prec: Optional[int]):
    fail2procs = defaultdict(set)
    prevs = defaultdict(list)
    if rel_happ is None or rel_prec is None:
        return fail2procs, prevs
    for s, d, r in zip(edge_index[0].tolist(), edge_index[1].tolist(), edge_type.tolist()):
        if r == rel_happ:
            fail2procs[s].add(d)
        elif r == rel_prec:
            prevs[d].append(s)
    return fail2procs, prevs


def dist_from_targets(prevs, targets: set) -> Dict[int, int]:
    dist: Dict[int, int] = {}
    q = deque()
    for p in targets:
        dist[p] = 0
        q.append(p)
    while q:
        cur = q.popleft()
        for pre in prevs.get(cur, []):
            if pre not in dist:
                dist[pre] = dist[cur] + 1
                q.append(pre)
    return dist


def order_bonus(h_list: List[int], t_list: List[int], fail2procs, prevs, alpha: float, beta: float, dtype, device) -> torch.Tensor:
    cache: Dict[Tuple[int, ...], Dict[int, int]] = {}
    out: List[float] = []
    for h, t in zip(h_list, t_list):
        pf = fail2procs.get(int(h), set())
        if not pf:
            out.append(beta)
            continue
        key = tuple(sorted(pf))
        distmap = cache.get(key)
        if distmap is None:
            distmap = dist_from_targets(prevs, pf)
            cache[key] = distmap
        pt = fail2procs.get(int(t), set())
        if not pt:
            out.append(beta)
            continue
        best = -1.0
        for p in pt:
            if p in distmap:
                d = distmap[p]
                best = max(best, 1.0 if d == 0 else alpha**d)
        out.append(best)
    return torch.tensor(out, dtype=dtype, device=device)


@torch.no_grad()
def evaluate_lp(model: RGCNLinkPred, data: Data, pairs: List[Tuple[int, int]], failure_idxs: List[int], rel_id: int, device: str) -> Dict[str, float]:
    model.eval()
    z = model(data.x, data.type_ids, data.edge_index, data.edge_type)
    ks = [1, 3, 10]
    hits = {k: 0 for k in ks}
    mrr = 0.0
    if not pairs:
        return {"MRR": 0.0, "Hit@1": 0.0, "Hit@3": 0.0, "Hit@10": 0.0}
    for h, t in pairs:
        heads = torch.full((len(failure_idxs),), h, dtype=torch.long, device=device)
        tails = torch.tensor(failure_idxs, dtype=torch.long, device=device)
        scores = model.score(heads, tails, rel_id, z)
        order = torch.argsort(scores, descending=True).tolist()
        target_pos = failure_idxs.index(t) if t in failure_idxs else len(failure_idxs) - 1
        rank = order.index(target_pos) + 1 if target_pos in order else len(failure_idxs)
        mrr += 1.0 / rank
        for k in ks:
            hits[k] += int(rank <= k)
    n = len(pairs)
    return {"MRR": mrr / n, **{f"Hit@{k}": hits[k] / n for k in ks}}




# =========================
# Prediction utilities
# =========================

def get_infer_embedder(data, runs_dir: str):
    meta = getattr(data, "text_embed_meta", None) or {}
    provider = meta.get("provider")
    dim = int(meta.get("dim", data.x.size(1)))
    if provider == "openai+pca":
        base = OpenAITextEmbedder(
            model=meta.get("model_name", "text-embedding-3-small"),
            cache_path=str(Path(runs_dir) / "emb_cache.jsonl"),
        )
        return PCAWrapper(
            base,
            out_dim=dim,
            pca_path=meta.get("pca_path", str(Path(runs_dir) / "pca_model.pkl")),
            fit=False,
        )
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
        [edge_type, torch.tensor([rel2id[relation], rel2id[relation + "_rev"]], dtype=torch.long, device=device)],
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
    runs_dir: str,
) -> List[Dict[str, Any]]:
    model.eval()
    embedder = get_infer_embedder(data, runs_dir)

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


# =========================
# Train / predict commands
# =========================

def train_command(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    ensure_dir(args.runs_dir)
    df_nodes, df_edges = load_csvs(args.nodes, args.edges)

    data_full = build_pyg_graph(df_nodes, df_edges, args.text_dim, args.embed_provider, args.runs_dir, args.openai_model, fit_pca=(args.embed_provider == "openai"))
    pos_all = extract_has_cause_edges(df_edges, data_full.nid2idx)
    if not pos_all:
        raise RuntimeError("No has_Cause edges found.")
    failure_idxs = get_failure_indices(df_nodes, data_full.nid2idx)
    if not failure_idxs:
        raise RuntimeError("No failure nodes found.")

    train_pos, test_pos = train_test_split(pos_all, test_size=0.1, random_state=args.seed)
    train_pos, val_pos = train_test_split(train_pos, test_size=0.1, random_state=args.seed)
    data_train = mask_edges_for_training(data_full, train_pos).to(args.device)

    model = RGCNLinkPred(
        in_dim=data_full.x.size(1),
        hid_dim=args.hid,
        out_dim=args.out,
        num_rels=len(data_full.rel2id),
        num_types=len(data_full.ntype2id),
        num_layers=args.layers,
        dropout=args.dropout,
        scorer=args.scorer,
        gamma=args.gamma,
    ).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    rel_id = data_full.rel2id["has_Cause"]

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        z = model(data_train.x, data_train.type_ids, data_train.edge_index, data_train.edge_type)
        batch_pos = random.sample(train_pos, k=min(2048, len(train_pos))) if len(train_pos) > 2048 else train_pos
        batch_neg = sample_negatives(batch_pos, failure_idxs, args.batch_neg)
        pos_h = torch.tensor([h for h, _ in batch_pos], dtype=torch.long, device=args.device)
        pos_t = torch.tensor([t for _, t in batch_pos], dtype=torch.long, device=args.device)
        neg_h = torch.tensor([h for h, _ in batch_neg], dtype=torch.long, device=args.device)
        neg_t = torch.tensor([t for _, t in batch_neg], dtype=torch.long, device=args.device)
        pos_score = model.score(pos_h, pos_t, rel_id, z)
        neg_score = model.score(neg_h, neg_t, rel_id, z)

        # Public release setting: concept_flow only.
        if USE_ORDER_BIAS and USE_FULL_RELATIONS:
            rel_happ = data_train.rel2id.get("happens_At")
            rel_prec = data_train.rel2id.get("precedes")
            fail2procs, prevs = build_proc_maps(data_train.edge_index, data_train.edge_type, rel_happ, rel_prec)
            pos_score = pos_score + args.order_lambda * order_bonus(pos_h.tolist(), pos_t.tolist(), fail2procs, prevs, args.order_alpha, args.order_beta, pos_score.dtype, args.device)
            neg_score = neg_score + args.order_lambda * order_bonus(neg_h.tolist(), neg_t.tolist(), fail2procs, prevs, args.order_alpha, args.order_beta, neg_score.dtype, args.device)

        y = torch.cat([torch.ones_like(pos_score), torch.zeros_like(neg_score)])
        loss = loss_fn(torch.cat([pos_score, neg_score]), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()

        if epoch % 5 == 0 or epoch == args.epochs:
            metrics = evaluate_lp(model, data_train, val_pos, failure_idxs, rel_id, args.device)
            print(f"[Epoch {epoch:03d}] loss={loss.item():.4f} " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    test_metrics = evaluate_lp(model, data_train, test_pos, failure_idxs, rel_id, args.device)
    print("== Test ==", test_metrics)

    runs_dir = Path(args.runs_dir)
    torch.save(model.state_dict(), runs_dir / "model.pt")
    # Store the graph object used by the trained model. This avoids train/predict mapping drift.
    torch.save(data_full.cpu(), runs_dir / "graph.pt")
    with open(runs_dir / "id_maps.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "nid2idx": data_full.nid2idx,
                "idx2nid": data_full.idx2nid,
                "rel2id": data_full.rel2id,
                "ntype2id": data_full.ntype2id,
                "node_types": data_full.node_types,
                "text_embed_meta": data_full.text_embed_meta,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    config = {
        k: v
        for k, v in vars(args).items()
        if k != "func"
    }

    config.update({
        "use_order_bias": USE_ORDER_BIAS,
        "use_full_relations": USE_FULL_RELATIONS,
    })

    with open(runs_dir / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    print(f"Saved model, graph, and metadata to {args.runs_dir}")


def load_trained_artifacts(args: argparse.Namespace):
    runs_dir = Path(args.runs_dir)
    config_path = runs_dir / "model_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing model_config.json: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    graph_path = runs_dir / "graph.pt"
    if graph_path.exists():
        try:
            data = torch.load(graph_path, map_location=args.device, weights_only=False)
        except TypeError:
            data = torch.load(graph_path, map_location=args.device)
        df_nodes, df_edges = load_csvs(args.nodes, args.edges)
    else:
        # Fallback for older checkpoints. New checkpoints should use graph.pt.
        df_nodes, df_edges = load_csvs(args.nodes, args.edges)
        data = build_pyg_graph(
            df_nodes=df_nodes,
            df_edges=df_edges,
            text_dim=int(config.get("text_dim", 128)),
            embed_provider=str(config.get("embed_provider", "hash")),
            runs_dir=str(runs_dir),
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
    model.load_state_dict(torch.load(runs_dir / "model.pt", map_location=args.device))
    model.eval()
    return model, data, df_nodes, df_edges, config


def predict_command(args: argparse.Namespace) -> None:
    model, data, df_nodes, _df_edges, config = load_trained_artifacts(args)
    with open(args.query, "r", encoding="utf-8") as f:
        query = json.load(f)
    results = predict_with_structured_query(
        model=model,
        data=data,
        df_nodes=df_nodes,
        query=query,
        topk=args.topk,
        device=args.device,
        order_lambda=args.order_lambda,
        order_alpha=args.order_alpha,
        order_beta=args.order_beta,
        runs_dir=args.runs_dir,
    )
    for row in results:
        print(f"{row['score']:+.4f}\t{row['node_id']}\t{row['label']}")


def add_common_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--nodes", default="dataset/kg_nodes.csv")
    parser.add_argument("--edges", default="dataset/kg_edges.csv")
    parser.add_argument("--runs-dir", default="runs/rgcn_has_cause")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--order-lambda", type=float, default=0.6)
    parser.add_argument("--order-alpha", type=float, default=0.7)
    parser.add_argument("--order-beta", type=float, default=0.1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and run the concept+flow R-GCN for has_Cause link prediction.")
    sub = parser.add_subparsers(dest="command", required=True)

    train_parser = sub.add_parser("train", help="Train the R-GCN model.")
    add_common_model_args(train_parser)
    train_parser.add_argument("--epochs", type=int, default=50)
    train_parser.add_argument("--batch-neg", type=int, default=5)
    train_parser.add_argument("--lr", type=float, default=1e-3)
    train_parser.add_argument("--hid", type=int, default=128)
    train_parser.add_argument("--out", type=int, default=128)
    train_parser.add_argument("--text-dim", type=int, default=128)
    train_parser.add_argument("--layers", type=int, default=2)
    train_parser.add_argument("--dropout", type=float, default=0.1)
    train_parser.add_argument("--embed-provider", choices=["hash", "openai"], default="hash")
    train_parser.add_argument("--openai-model", default="text-embedding-3-small")
    train_parser.add_argument("--scorer", choices=["complex", "distmult", "rotate"], default="complex")
    train_parser.add_argument("--gamma", type=float, default=12.0)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.set_defaults(func=train_command)

    predict_parser = sub.add_parser("predict", help="Rank candidate causes for a structured query.")
    add_common_model_args(predict_parser)
    predict_parser.add_argument("--query", required=True)
    predict_parser.add_argument("--topk", type=int, default=10)
    predict_parser.set_defaults(func=predict_command)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
