"""
graph_builder/build_graph.py
=============================
Constructs a heterogeneous temporal graph from preprocessed data.

Node types
----------
  post  — social-media post
  user  — account
  claim — underlying claim/narrative
  (hashtag / URL nodes can be added as extensions)

Edge types
----------
  post --authored_by--> user
  post --repost_of--> post        (parent_id link)
  post --expresses--> claim
  claim --mutation_of--> claim    (cosine similarity > threshold)
  user --co_posts--> user         (share same claim)

All edges carry a 'timestamp' and optional weight attribute.
The graph is stored as:
  1. NetworkX MultiDiGraph (for analysis / viz)
  2. edge-list CSVs          (for PyG loading)
"""

import os
import json

import networkx as nx
import numpy as np
import pandas as pd
import yaml


def _load_cfg(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


# ── node builders ─────────────────────────────────────────────────────────────

def _add_post_nodes(G: nx.MultiDiGraph, posts: pd.DataFrame):
    for _, row in posts.iterrows():
        G.add_node(
            f"post_{row['id']}",
            node_type="post",
            label=row.get("label", "unknown"),
            label_int=int(row.get("label_int", 1)),
            timestamp=str(row.get("timestamp", "")),
            hours=float(row.get("hours_since_start", 0)),
            repost_count=int(row.get("repost_count", 0)),
        )


def _add_user_nodes(G: nx.MultiDiGraph, users: pd.DataFrame):
    for _, row in users.iterrows():
        G.add_node(
            f"user_{row['user_id']}",
            node_type="user",
            follower_count=int(row.get("follower_count", 0)),
            verified=bool(row.get("verified", False)),
            bot_score=float(row.get("bot_score", 0.0)),
        )


def _add_claim_nodes(G: nx.MultiDiGraph, claims: pd.DataFrame):
    for _, row in claims.iterrows():
        G.add_node(
            f"claim_{row['claim_id']}",
            node_type="claim",
            label=row.get("label", "unknown"),
            spread_count=float(row.get("spread_count", 0)),
            unique_users=float(row.get("unique_users", 0)),
        )


# ── edge builders ─────────────────────────────────────────────────────────────

def _add_authored_edges(G: nx.MultiDiGraph, posts: pd.DataFrame):
    for _, row in posts.iterrows():
        G.add_edge(
            f"post_{row['id']}",
            f"user_{row['user_id']}",
            edge_type="authored_by",
            timestamp=str(row.get("timestamp", "")),
        )


def _add_repost_edges(G: nx.MultiDiGraph, posts: pd.DataFrame):
    post_ids = set(posts["id"].astype(str))
    for _, row in posts.iterrows():
        pid = str(row.get("parent_id", ""))
        if pid and pid != "nan" and pid in post_ids:
            G.add_edge(
                f"post_{row['id']}",
                f"post_{pid}",
                edge_type="repost_of",
                timestamp=str(row.get("timestamp", "")),
            )


def _add_expresses_edges(G: nx.MultiDiGraph, posts: pd.DataFrame):
    for _, row in posts.iterrows():
        cid = row.get("claim_id", None)
        if pd.notna(cid):
            G.add_edge(
                f"post_{row['id']}",
                f"claim_{cid}",
                edge_type="expresses",
                timestamp=str(row.get("timestamp", "")),
            )


def _add_mutation_edges(G: nx.MultiDiGraph,
                        claims: pd.DataFrame,
                        embeddings: np.ndarray,
                        threshold: float):
    """
    Add claim→claim edges where cosine similarity > threshold.
    Embeddings rows correspond to claims_df rows.
    """
    if embeddings is None or len(embeddings) == 0:
        return
    # Normalise
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9
    normed = embeddings / norms
    sim_matrix = normed @ normed.T

    cids = claims["claim_id"].tolist()
    n = len(cids)
    edge_count = 0
    for i in range(n):
        for j in range(i + 1, n):
            if sim_matrix[i, j] >= threshold:
                G.add_edge(
                    f"claim_{cids[i]}",
                    f"claim_{cids[j]}",
                    edge_type="mutation_of",
                    weight=float(sim_matrix[i, j]),
                )
                edge_count += 1
    print(f"[GraphBuilder] Added {edge_count} claim mutation edges "
          f"(threshold={threshold}).")


def _add_co_post_edges(G: nx.MultiDiGraph, posts: pd.DataFrame):
    """Users who posted the same claim are linked by co_posts edge."""
    if "claim_id" not in posts.columns:
        return
    grouped = posts.groupby("claim_id")["user_id"].apply(list)
    edge_count = 0
    for _, users_list in grouped.items():
        unique = list(set(users_list))
        for i in range(len(unique)):
            for j in range(i + 1, min(i + 5, len(unique))):  # cap fan-out
                G.add_edge(
                    f"user_{unique[i]}",
                    f"user_{unique[j]}",
                    edge_type="co_posts",
                )
                edge_count += 1
    print(f"[GraphBuilder] Added {edge_count} co_posts user edges.")


# ── export helpers ────────────────────────────────────────────────────────────

def export_edge_lists(G: nx.MultiDiGraph, out_dir: str):
    """Save per-relation edge lists as CSV for PyG loading."""
    os.makedirs(out_dir, exist_ok=True)
    edges_by_type: dict = {}
    for u, v, data in G.edges(data=True):
        et = data.get("edge_type", "unknown")
        edges_by_type.setdefault(et, []).append(
            {"src": u, "dst": v, "weight": data.get("weight", 1.0),
             "timestamp": data.get("timestamp", "")}
        )
    for et, rows in edges_by_type.items():
        pd.DataFrame(rows).to_csv(
            os.path.join(out_dir, f"edges_{et}.csv"), index=False
        )

    # Also save node table
    node_rows = [
        {"node_id": n, **G.nodes[n]} for n in G.nodes
    ]
    pd.DataFrame(node_rows).to_csv(
        os.path.join(out_dir, "nodes.csv"), index=False
    )
    print(f"[GraphBuilder] Edge lists saved to {out_dir}/")


def graph_summary(G: nx.MultiDiGraph) -> dict:
    node_types: dict = {}
    for _, d in G.nodes(data=True):
        nt = d.get("node_type", "?")
        node_types[nt] = node_types.get(nt, 0) + 1

    edge_types: dict = {}
    for _, _, d in G.edges(data=True):
        et = d.get("edge_type", "?")
        edge_types[et] = edge_types.get(et, 0) + 1

    return {
        "total_nodes": G.number_of_nodes(),
        "total_edges": G.number_of_edges(),
        "node_types": node_types,
        "edge_types": edge_types,
    }


# ── main builder ──────────────────────────────────────────────────────────────

def build_graph(posts: pd.DataFrame,
                users: pd.DataFrame,
                claims: pd.DataFrame,
                claim_embeddings: np.ndarray = None,
                cfg_path: str = "config.yaml") -> nx.MultiDiGraph:

    cfg = _load_cfg(cfg_path)
    sim_threshold = cfg["graph"]["min_edge_weight"]
    graph_dir = cfg["data"]["graph_dir"]

    G = nx.MultiDiGraph()
    G.graph["name"] = "MisinformationPropagationGraph"
    G.graph["version"] = "1.0"

    print("[GraphBuilder] Adding nodes …")
    _add_post_nodes(G, posts)
    _add_user_nodes(G, users)
    if not claims.empty:
        _add_claim_nodes(G, claims)

    print("[GraphBuilder] Adding edges …")
    _add_authored_edges(G, posts)
    _add_repost_edges(G, posts)
    _add_expresses_edges(G, posts)
    if not claims.empty and claim_embeddings is not None:
        _add_mutation_edges(G, claims, claim_embeddings, sim_threshold)
    _add_co_post_edges(G, posts)

    summary = graph_summary(G)
    print("[GraphBuilder] Graph summary:")
    for k, v in summary.items():
        print(f"               {k}: {v}")

    export_edge_lists(G, graph_dir)
    return G


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from data_ingestion.ingest import load_data
    from preprocessing.preprocess import preprocess
    posts, users, claims = load_data()
    posts, users, claims = preprocess(posts, users, claims)
    G = build_graph(posts, users, claims)
    print(nx.info(G))
