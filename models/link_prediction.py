"""
models/link_prediction.py
==========================
Link prediction: are two posts part of the same misinformation lineage?

Uses a 3-layer GraphSAGE encoder with two decoder options:
  - dot    : dot-product (fast, parameter-free)
  - mlp    : learned MLP (more expressive, better for asymmetric relations)

Can be trained independently with:
    python models/link_prediction.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv, BatchNorm
from torch_geometric.utils import negative_sampling
from sklearn.metrics import roc_auc_score
import numpy as np


# ── encoder ───────────────────────────────────────────────────────────────────

class SAGEEncoder(nn.Module):
    """
    3-layer GraphSAGE encoder with batch norm and residual-style skip on the
    hidden layers. Produces node embeddings used by both decoder variants.
    """

    def __init__(self, in_channels: int, hidden: int = 128, out_dim: int = 64,
                 dropout: float = 0.3):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden)
        self.bn1   = BatchNorm(hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.bn2   = BatchNorm(hidden)
        self.conv3 = SAGEConv(hidden, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(F.relu(self.bn1(self.conv1(x, edge_index))),
                      p=self.dropout, training=self.training)
        x = F.dropout(F.relu(self.bn2(self.conv2(x, edge_index))),
                      p=self.dropout, training=self.training)
        return self.conv3(x, edge_index)


# ── decoders ──────────────────────────────────────────────────────────────────

class DotDecoder(nn.Module):
    """Parameter-free dot-product decoder."""

    def forward(self, z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        return (z[src] * z[dst]).sum(dim=1)


class MLPDecoder(nn.Module):
    """
    Learned MLP decoder.
    Concatenates source and destination embeddings then scores the pair.
    More expressive than dot-product and handles asymmetric link scores
    (e.g. A reposts B ≠ B reposts A) naturally.
    """

    def __init__(self, embed_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        return self.net(torch.cat([z[src], z[dst]], dim=-1)).squeeze(-1)


# ── full model ────────────────────────────────────────────────────────────────

class LinkPredModel(nn.Module):
    """
    3-layer GraphSAGE encoder + configurable decoder.
    decoder: 'dot' (default) | 'mlp'
    """

    def __init__(self, in_channels: int, hidden: int = 128,
                 embed_dim: int = 64, decoder: str = "mlp",
                 dropout: float = 0.3):
        super().__init__()
        self.encoder = SAGEEncoder(in_channels, hidden, embed_dim, dropout)
        if decoder == "mlp":
            self.decoder = MLPDecoder(embed_dim)
        else:
            self.decoder = DotDecoder()

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, edge_index)

    def decode(self, z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.decoder(z, edge_index)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                pred_edges: torch.Tensor) -> torch.Tensor:
        z = self.encode(x, edge_index)
        return torch.sigmoid(self.decode(z, pred_edges))


# ── data preparation ──────────────────────────────────────────────────────────

def prepare_link_data(data: Data):
    """
    Create positive (repost) and negative (random) edge pairs.
    Returns train/test splits.
    """
    pos_edges = data.edge_index
    neg_edges = negative_sampling(
        edge_index=pos_edges,
        num_nodes=data.x.shape[0],
        num_neg_samples=pos_edges.shape[1],
    )
    n_pos = pos_edges.shape[1]

    split     = int(0.8 * n_pos)
    train_pos = pos_edges[:, :split]
    test_pos  = pos_edges[:, split:]
    train_neg = neg_edges[:, :split]
    test_neg  = neg_edges[:, split:split + (n_pos - split)]

    return train_pos, test_pos, train_neg, test_neg


# ── training ──────────────────────────────────────────────────────────────────

def train_link_model(data: Data, epochs: int = 60, decoder: str = "mlp"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = LinkPredModel(data.x.shape[1], decoder=decoder).to(device)
    optim  = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim, mode="min", patience=5, factor=0.5
    )

    train_pos, test_pos, train_neg, test_neg = prepare_link_data(data)
    x  = data.x.to(device)
    ei = data.edge_index.to(device)

    print(f"[LinkPred] Training with {decoder.upper()} decoder …")
    for epoch in range(1, epochs + 1):
        model.train(); optim.zero_grad()
        pos_pred = model(x, ei, train_pos.to(device))
        neg_pred = model(x, ei, train_neg.to(device))
        labels = torch.cat([torch.ones(pos_pred.shape[0]),
                            torch.zeros(neg_pred.shape[0])]).to(device)
        preds  = torch.cat([pos_pred, neg_pred])
        loss   = F.binary_cross_entropy(preds, labels)
        loss.backward(); optim.step()
        scheduler.step(loss)
        if epoch % 20 == 0:
            print(f"  Epoch {epoch:3d} | Loss {loss.item():.4f}")

    # Test AUC
    model.eval()
    with torch.no_grad():
        pos_pred = model(x, ei, test_pos.to(device)).cpu().numpy()
        neg_pred = model(x, ei, test_neg.to(device)).cpu().numpy()
    y_true  = np.concatenate([np.ones(len(pos_pred)), np.zeros(len(neg_pred))])
    y_score = np.concatenate([pos_pred, neg_pred])
    auc = roc_auc_score(y_true, y_score)
    print(f"[LinkPred] Test ROC-AUC: {auc:.4f}")
    return model, auc


if __name__ == "__main__":
    data = torch.load("data/graphs/pyg_data.pt")
    train_link_model(data, decoder="mlp")
