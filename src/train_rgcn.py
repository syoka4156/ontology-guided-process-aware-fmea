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

from utils import ensure_dir, require_openai_api_key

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train concept+flow R-GCN for has_Cause link prediction.")
    parser.add_argument("--nodes", default="dataset/kg_nodes.csv")
    parser.add_argument("--edges", default="dataset/kg_edges.csv")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-neg", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hid", type=int, default=128)
    parser.add_argument("--out", type=int, default=128)
    parser.add_argument("--text-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--embed-provider", choices=["hash", "openai"], default="hash")
    parser.add_argument("--openai-model", default="text-embedding-3-small")
    parser.add_argument("--scorer", choices=["complex", "distmult", "rotate"], default="complex")
    parser.add_argument("--gamma", type=float, default=12.0)
    parser.add_argument("--runs-dir", default="runs/rgcn_has_cause")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--order-lambda", type=float, default=0.6)
    parser.add_argument("--order-alpha", type=float, default=0.7)
    parser.add_argument("--order-beta", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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

    torch.save(model.state_dict(), Path(args.runs_dir) / "model.pt")
    with open(Path(args.runs_dir) / "id_maps.json", "w", encoding="utf-8") as f:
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
    with open(Path(args.runs_dir) / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args) | {"use_order_bias": USE_ORDER_BIAS, "use_full_relations": USE_FULL_RELATIONS}, f, ensure_ascii=False, indent=2)
    print(f"Saved model and metadata to {args.runs_dir}")


if __name__ == "__main__":
    main()
