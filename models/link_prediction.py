"""
models/link_prediction.py
==========================
Link prediction: are two posts part of the same misinformation lineage?

Uses GraphSAGE embeddings + dot-product decoder.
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
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import negative_sampling
from sklearn.metrics import roc_auc_score
import numpy as np


class LinkPredModel(nn.Module):
    """
    Two-layer GraphSAGE encoder + dot-product decoder.
    Outputs probability that two nodes share a misinformation lineage.
    """

    def __init__(self, in_channels: int, hidden: int = 64):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden)
        self.conv2 = SAGEConv(hidden, hidden)

    def encode(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.3, training=self.training)
        return self.conv2(x, edge_index)

    def decode(self, z, edge_index):
        src, dst = edge_index
        return (z[src] * z[dst]).sum(dim=1)

    def forward(self, x, edge_index, pred_edges):
        z = self.encode(x, edge_index)
        return torch.sigmoid(self.decode(z, pred_edges))


def prepare_link_data(data: Data):
    """
    Create positive (repost) and negative (random) edge pairs.
    Returns train/test splits.
    """
    pos_edges = data.edge_index          # existing repost edges
    neg_edges = negative_sampling(
        edge_index=pos_edges,
        num_nodes=data.x.shape[0],
        num_neg_samples=pos_edges.shape[1],
    )
    n_pos = pos_edges.shape[1]
    n_neg = neg_edges.shape[1]

    split = int(0.8 * n_pos)
    train_pos = pos_edges[:, :split]
    test_pos  = pos_edges[:, split:]
    train_neg = neg_edges[:, :split]
    test_neg  = neg_edges[:, split:split + (n_pos - split)]

    return train_pos, test_pos, train_neg, test_neg


def train_link_model(data: Data, epochs: int = 60):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = LinkPredModel(data.x.shape[1]).to(device)
    optim  = torch.optim.Adam(model.parameters(), lr=0.001)

    train_pos, test_pos, train_neg, test_neg = prepare_link_data(data)
    x  = data.x.to(device)
    ei = data.edge_index.to(device)

    print("[LinkPred] Training …")
    for epoch in range(1, epochs + 1):
        model.train(); optim.zero_grad()
        pos_pred = model(x, ei, train_pos.to(device))
        neg_pred = model(x, ei, train_neg.to(device))
        labels = torch.cat([torch.ones(pos_pred.shape[0]),
                            torch.zeros(neg_pred.shape[0])]).to(device)
        preds  = torch.cat([pos_pred, neg_pred])
        loss   = F.binary_cross_entropy(preds, labels)
        loss.backward(); optim.step()
        if epoch % 20 == 0:
            print(f"  Epoch {epoch:3d} | Loss {loss.item():.4f}")

    # Test AUC
    model.eval()
    with torch.no_grad():
        pos_pred = model(x, ei, test_pos.to(device)).cpu().numpy()
        neg_pred = model(x, ei, test_neg.to(device)).cpu().numpy()
    y_true = np.concatenate([np.ones(len(pos_pred)), np.zeros(len(neg_pred))])
    y_score = np.concatenate([pos_pred, neg_pred])
    auc = roc_auc_score(y_true, y_score)
    print(f"[LinkPred] Test ROC-AUC: {auc:.4f}")
    return model, auc


if __name__ == "__main__":
    data = torch.load("data/graphs/pyg_data.pt")
    train_link_model(data)
