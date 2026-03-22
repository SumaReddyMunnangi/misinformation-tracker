"""
models/temporal_gnn.py
=======================
Temporal spread forecasting: will a claim spread widely in the next N hours?

Architecture
------------
  Temporal GNN = GRU over time-sorted node snapshots + GCN aggregation.
  Input:  sequence of node feature snapshots (binned by time window)
  Output: binary probability of "viral spread" in next window

This is a simplified TGNN — for production, use torch_geometric_temporal
or TGN (Temporal Graph Networks by Rossi et al.).

Usage
-----
    python models/temporal_gnn.py
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


# ── snapshot builder ──────────────────────────────────────────────────────────

def build_snapshots(posts: pd.DataFrame,
                    embeddings: np.ndarray,
                    window_hours: int = 6,
                    n_windows: int = 8) -> tuple:
    """
    Bin posts into time windows and compute mean embedding per window.
    Returns (X, y) where:
      X shape = [n_claims, n_windows, embed_dim]
      y shape = [n_claims]   (1 = went viral, 0 = didn't)
    """
    posts = posts.copy()
    posts["timestamp"] = pd.to_datetime(posts["timestamp"], errors="coerce")
    posts["hours"]     = posts.get("hours_since_start", 0)

    viral_threshold = posts["repost_count"].quantile(0.75)

    claim_ids = posts["claim_id"].dropna().unique() if "claim_id" in posts.columns else []
    if len(claim_ids) == 0:
        # Fall back: treat each post as its own "claim"
        claim_ids = posts["id"].unique()
        posts["claim_id"] = posts["id"]

    X, y = [], []
    embed_dim = embeddings.shape[1]

    for cid in claim_ids:
        mask  = posts["claim_id"] == cid
        c_df  = posts[mask].sort_values("hours")
        c_emb = embeddings[mask.values]

        # Build fixed-length snapshot sequence
        windows = []
        for w in range(n_windows):
            t_lo = w * window_hours
            t_hi = t_lo + window_hours
            win_mask = (c_df["hours"] >= t_lo) & (c_df["hours"] < t_hi)
            if win_mask.any():
                windows.append(c_emb[win_mask.values].mean(axis=0))
            else:
                windows.append(np.zeros(embed_dim))

        X.append(np.stack(windows))   # [n_windows, embed_dim]
        viral = int(c_df["repost_count"].max() >= viral_threshold)
        y.append(viral)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ── model ─────────────────────────────────────────────────────────────────────

class TemporalGNN(nn.Module):
    """
    GRU-based temporal model over claim snapshot sequences.
    """

    def __init__(self, input_dim: int, hidden: int = 64,
                 n_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_dim, hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        # x: [batch, seq_len, input_dim]
        _, h_n = self.gru(x)          # h_n: [n_layers, batch, hidden]
        h = h_n[-1]                   # last layer's hidden state
        return torch.sigmoid(self.classifier(h)).squeeze(-1)


# ── training ──────────────────────────────────────────────────────────────────

def train_temporal(posts: pd.DataFrame,
                   embeddings: np.ndarray,
                   epochs: int = 50) -> tuple:
    print("[TemporalGNN] Building snapshots …")
    X, y = build_snapshots(posts, embeddings)

    if len(X) < 10:
        print("[TemporalGNN] Not enough claims for temporal modelling. Skipping.")
        return None, 0.0

    # Train/test split
    n = len(X)
    idx = np.random.permutation(n)
    split = int(0.8 * n)
    X_tr, y_tr = X[idx[:split]], y[idx[:split]]
    X_te, y_te = X[idx[split:]], y[idx[split:]]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = TemporalGNN(X.shape[2]).to(device)
    optim  = torch.optim.Adam(model.parameters(), lr=0.001)

    X_tr_t = torch.tensor(X_tr).to(device)
    y_tr_t = torch.tensor(y_tr).to(device)

    print(f"[TemporalGNN] Training on {split} claims …")
    for epoch in range(1, epochs + 1):
        model.train(); optim.zero_grad()
        out  = model(X_tr_t)
        loss = F.binary_cross_entropy(out, y_tr_t)
        loss.backward(); optim.step()
        if epoch % 10 == 0:
            print(f"  Epoch {epoch:3d} | Loss {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_te).to(device)).cpu().numpy()
    auc = roc_auc_score(y_te, preds) if len(np.unique(y_te)) > 1 else 0.5
    print(f"[TemporalGNN] Test AUC: {auc:.4f}")
    return model, auc


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from data_ingestion.ingest       import load_data
    from preprocessing.preprocess    import preprocess
    from feature_engineering.features import get_text_embeddings

    posts, users, claims = load_data()
    posts, users, claims = preprocess(posts, users, claims)
    embeddings = get_text_embeddings(posts["clean_text"].tolist())
    train_temporal(posts, embeddings)
