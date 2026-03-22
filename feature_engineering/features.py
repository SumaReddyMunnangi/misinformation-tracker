"""
feature_engineering/features.py
=================================
Builds the full node feature matrix for Graph ML:

  text_embeddings   → Sentence-BERT (384-dim)
  structural        → degree, in-degree, out-degree, centrality
  temporal          → hours_since_start, posting_rate, hour_of_day
  content           → repost_count, like_count, char_len
  user_features     → follower_norm, bot_score, verified_flag
  label             → integer label for supervised tasks

Returns a unified DataFrame with one row per post-node, plus
PyTorch Geometric Data objects for GNN training.
"""

import os
import pickle
import warnings

import networkx as nx
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

warnings.filterwarnings("ignore")


def _load_cfg(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


# ── text embeddings ───────────────────────────────────────────────────────────

def get_text_embeddings(texts: list,
                        model_name: str = "all-MiniLM-L6-v2",
                        batch_size: int = 64) -> np.ndarray:
    """
    Generate sentence embeddings. Falls back to random if model unavailable.
    """
    try:
        from sentence_transformers import SentenceTransformer
        print(f"[Features] Loading sentence-transformer: {model_name} …")
        model = SentenceTransformer(model_name)
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        print(f"[Features] ✓  Embeddings shape: {embeddings.shape}")
        return embeddings
    except Exception as e:
        print(f"[Features] WARNING: SentenceTransformer failed ({e}). "
              "Using random embeddings (install sentence-transformers for real ones).")
        return np.random.randn(len(texts), 384).astype(np.float32)


# ── graph structural features ─────────────────────────────────────────────────

def get_graph_features(G: nx.MultiDiGraph, node_ids: list) -> pd.DataFrame:
    """Compute per-node structural features."""
    print("[Features] Computing graph centrality …")

    # Degree features
    in_deg  = dict(G.in_degree())
    out_deg = dict(G.out_degree())

    # PageRank on post-subgraph
    post_nodes = [n for n in G.nodes if G.nodes[n].get("node_type") == "post"]
    SG = G.subgraph(post_nodes).copy()
    try:
        pr = nx.pagerank(SG, alpha=0.85, max_iter=100)
    except Exception:
        pr = {n: 1 / max(len(post_nodes), 1) for n in post_nodes}

    rows = []
    for nid in node_ids:
        rows.append({
            "node_id": nid,
            "in_degree":  in_deg.get(nid, 0),
            "out_degree": out_deg.get(nid, 0),
            "total_degree": in_deg.get(nid, 0) + out_deg.get(nid, 0),
            "pagerank": pr.get(nid, 0.0),
        })
    df = pd.DataFrame(rows).set_index("node_id")

    # Normalise
    for col in ["in_degree", "out_degree", "total_degree"]:
        mx = df[col].max()
        df[col] = df[col] / (mx + 1e-9)
    return df


# ── build PyG Data object ─────────────────────────────────────────────────────

def build_pyg_data(posts: pd.DataFrame,
                   G: nx.MultiDiGraph,
                   text_embeddings: np.ndarray) -> Data:
    """
    Build a homogeneous post-subgraph PyG Data object
    (node classification on post nodes).

    Node features: [text_embedding | graph_features | temporal_features]
    Edge index: repost/reply edges between posts
    y: integer label (0=credible, 1=suspicious, 2=misinfo)
    """
    print("[Features] Building PyTorch Geometric Data …")

    # ── node ordering ─────────────────────────────────────────────────────────
    post_ids = [f"post_{pid}" for pid in posts["id"].tolist()]
    nid2idx  = {nid: i for i, nid in enumerate(post_ids)}
    n        = len(post_ids)

    # ── graph features ────────────────────────────────────────────────────────
    gf = get_graph_features(G, post_ids)

    # ── temporal + content features ───────────────────────────────────────────
    temporal_cols = ["hours_since_start", "hour_of_day", "day_of_week",
                     "repost_count", "like_count", "char_len"]
    for col in temporal_cols:
        if col not in posts.columns:
            posts[col] = 0.0

    tc = posts[temporal_cols].fillna(0).values.astype(np.float32)
    scaler = StandardScaler()
    tc = scaler.fit_transform(tc)

    # ── assemble node features ────────────────────────────────────────────────
    gf_arr = gf.reindex(post_ids).fillna(0).values.astype(np.float32)
    node_feats = np.concatenate([text_embeddings, gf_arr, tc], axis=1)

    x = torch.tensor(node_feats, dtype=torch.float)

    # ── edge index (post → post: repost_of) ───────────────────────────────────
    src_list, dst_list = [], []
    for u, v, d in G.edges(data=True):
        if d.get("edge_type") == "repost_of":
            if u in nid2idx and v in nid2idx:
                src_list.append(nid2idx[u])
                dst_list.append(nid2idx[v])

    # Add self-loops for isolated nodes
    for i in range(n):
        src_list.append(i)
        dst_list.append(i)

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)

    # ── labels ────────────────────────────────────────────────────────────────
    y = torch.tensor(posts["label_int"].fillna(1).values, dtype=torch.long)

    # ── train/val/test masks ──────────────────────────────────────────────────
    import yaml
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    np.random.seed(cfg["training"]["seed"])
    perm = np.random.permutation(n)
    n_test = int(n * cfg["training"]["test_split"])
    n_val  = int(n * cfg["training"]["val_split"])

    test_idx  = perm[:n_test]
    val_idx   = perm[n_test:n_test + n_val]
    train_idx = perm[n_test + n_val:]

    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask   = torch.zeros(n, dtype=torch.bool)
    test_mask  = torch.zeros(n, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx]     = True
    test_mask[test_idx]   = True

    data = Data(
        x=x, edge_index=edge_index, y=y,
        train_mask=train_mask, val_mask=val_mask, test_mask=test_mask,
        num_classes=3,
    )
    data.node_ids = post_ids  # store for reference

    print(f"[Features] ✓  PyG Data: {data}")
    return data, scaler


# ── persistence ───────────────────────────────────────────────────────────────

def save_data(data: Data, path: str = "data/graphs/pyg_data.pt"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(data, path)
    print(f"[Features] Saved PyG data → {path}")


def load_data_pyg(path: str = "data/graphs/pyg_data.pt") -> Data:
    return torch.load(path)


# ── main ──────────────────────────────────────────────────────────────────────

def build_features(posts: pd.DataFrame,
                   users: pd.DataFrame,
                   claims: pd.DataFrame,
                   G: nx.MultiDiGraph,
                   cfg_path: str = "config.yaml"):
    cfg = _load_cfg(cfg_path)
    model_name = cfg["features"]["text_model"]

    texts = posts["clean_text"].fillna("").tolist()
    embeddings = get_text_embeddings(texts, model_name)

    # Also embed claims for mutation edge building
    claim_texts = claims["text"].fillna("").tolist() if not claims.empty else []
    claim_embeddings = get_text_embeddings(claim_texts, model_name) if claim_texts else None

    data, scaler = build_pyg_data(posts, G, embeddings)
    save_data(data)
    return data, embeddings, claim_embeddings


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from data_ingestion.ingest import load_data
    from preprocessing.preprocess import preprocess
    from graph_builder.build_graph import build_graph
    posts, users, claims = load_data()
    posts, users, claims = preprocess(posts, users, claims)
    G = build_graph(posts, users, claims)
    data, embs, cembs = build_features(posts, users, claims, G)
