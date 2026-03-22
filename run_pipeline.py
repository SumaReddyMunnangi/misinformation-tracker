"""
run_pipeline.py
================
Master script — runs the full Misinformation Evolution Tracker pipeline.

Steps
-----
1. Data ingestion   (synthetic or real)
2. Preprocessing    (cleaning, dedup, temporal features)
3. Feature engineering — text embeddings
4. Graph construction  — heterogeneous temporal graph
5. PyG Data object
6. Model training   (GCN, GraphSAGE, GAT)
7. Evaluation plots

Usage
-----
    python run_pipeline.py
    python run_pipeline.py --config config.yaml
    python run_pipeline.py --skip-train   # skip training, only rebuild data/graph
"""

import argparse
import os
import sys
import time

import torch
import yaml

# ── path setup ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from data_ingestion.ingest       import load_data
from preprocessing.preprocess    import preprocess
from graph_builder.build_graph   import build_graph
from feature_engineering.features import get_text_embeddings, build_pyg_data, save_data
from training.train              import train_all
from evaluation.evaluate         import run_evaluation


# ── banner ────────────────────────────────────────────────────────────────────

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║   Misinformation Evolution Tracker — Graph ML Pipeline      ║
║   Tracks how misinfo spreads, mutates, and gains influence  ║
╚══════════════════════════════════════════════════════════════╝
"""


def banner():
    print(BANNER)


# ── pipeline ──────────────────────────────────────────────────────────────────

def run(cfg_path: str = "config.yaml", skip_train: bool = False):
    t_total = time.time()
    banner()

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    # ── 1. Data ingestion ─────────────────────────────────────────────────────
    print("\n▶ STEP 1 — Data Ingestion")
    posts, users, claims = load_data(cfg_path)

    # ── 2. Preprocessing ──────────────────────────────────────────────────────
    print("\n▶ STEP 2 — Preprocessing")
    posts, users, claims = preprocess(posts, users, claims)

    # ── 3. Text embeddings (claims first for mutation edges) ──────────────────
    print("\n▶ STEP 3 — Generating Text Embeddings")
    model_name = cfg["features"]["text_model"]

    claim_texts = claims["text"].fillna("").tolist() if not claims.empty else []
    claim_embeddings = get_text_embeddings(claim_texts, model_name) if claim_texts else None

    # ── 4. Graph construction ─────────────────────────────────────────────────
    print("\n▶ STEP 4 — Building Heterogeneous Temporal Graph")
    G = build_graph(posts, users, claims,
                    claim_embeddings=claim_embeddings,
                    cfg_path=cfg_path)

    # ── 5. Post embeddings + PyG Data ─────────────────────────────────────────
    print("\n▶ STEP 5 — Building Node Feature Matrix & PyG Data Object")
    post_texts   = posts["clean_text"].fillna("").tolist()
    post_embeds  = get_text_embeddings(post_texts, model_name)

    import numpy as np
    from feature_engineering.features import get_graph_features
    import pandas as pd
    from sklearn.preprocessing import StandardScaler

    # Graph features for post nodes
    post_ids = [f"post_{pid}" for pid in posts["id"].tolist()]
    gf = get_graph_features(G, post_ids)
    temporal_cols = ["hours_since_start", "hour_of_day", "day_of_week",
                     "repost_count", "like_count", "char_len"]
    for col in temporal_cols:
        if col not in posts.columns:
            posts[col] = 0.0
    tc = posts[temporal_cols].fillna(0).values.astype(np.float32)
    scaler = StandardScaler()
    tc = scaler.fit_transform(tc)
    gf_arr = gf.reindex(post_ids).fillna(0).values.astype(np.float32)
    node_feats = np.concatenate([post_embeds, gf_arr, tc], axis=1)

    data, _ = build_pyg_data(posts, G, post_embeds)
    save_data(data, cfg["data"]["graph_dir"] + "/pyg_data.pt")

    if skip_train:
        print("\n[Pipeline] Skipping training (--skip-train).")
        return

    # ── 6. Training ───────────────────────────────────────────────────────────
    print("\n▶ STEP 6 — Training GNN Models")
    results = train_all(data, cfg_path)

    # ── 7. Evaluation ─────────────────────────────────────────────────────────
    print("\n▶ STEP 7 — Evaluation & Visualizations")
    run_evaluation(results, G, posts, cfg_path)

    elapsed = time.time() - t_total
    print(f"\n{'='*60}")
    print(f"  ✅  Pipeline complete in {elapsed:.1f}s")
    print(f"  Plots     → {cfg['evaluation']['plots_dir']}/")
    print(f"  Models    → {cfg['evaluation']['models_dir']}/")
    print(f"\n  Launch dashboard:")
    print(f"      streamlit run dashboard/app.py")
    print(f"{'='*60}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Misinformation Tracker Pipeline")
    parser.add_argument("--config",     default="config.yaml")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip model training (data + graph only)")
    args = parser.parse_args()
    run(cfg_path=args.config, skip_train=args.skip_train)
