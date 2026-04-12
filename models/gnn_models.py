"""
models/gnn_models.py
=====================
Five GNN architectures for misinformation node classification:

  GCNModel          – Graph Convolutional Network (baseline)
  GraphSAGEModel    – Inductive, scalable, works on unseen nodes
  GATModel          – Graph Attention Network (learns neighbour importance)
  GINModel          – Graph Isomorphism Network (maximally expressive)
  GraphTransformer  – Transformer-style multi-head attention over neighbours

All models output logits of shape [N, num_classes].
A factory function `build_model` returns the requested architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import (
    GCNConv,
    SAGEConv,
    GATConv,
    GINConv,
    TransformerConv,
    BatchNorm,
)


# ── GCN ───────────────────────────────────────────────────────────────────────

class GCNModel(nn.Module):
    """
    Vanilla GCN with residual connections and batch norm.
    Good baseline – symmetric normalisation A_hat = D^-0.5 A D^-0.5.
    """

    def __init__(self, in_channels: int, hidden: int, out_channels: int,
                 num_layers: int = 3, dropout: float = 0.3):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()

        dims = [in_channels] + [hidden] * (num_layers - 1) + [out_channels]
        for i in range(num_layers):
            self.convs.append(GCNConv(dims[i], dims[i + 1]))
            if i < num_layers - 1:
                self.bns.append(BatchNorm(dims[i + 1]))

        self.dropout = dropout

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
        return x


# ── GraphSAGE ─────────────────────────────────────────────────────────────────

class GraphSAGEModel(nn.Module):
    """
    GraphSAGE with mean aggregation.
    Inductive: can generalise to new nodes not seen during training.
    """

    def __init__(self, in_channels: int, hidden: int, out_channels: int,
                 num_layers: int = 3, dropout: float = 0.3):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()

        dims = [in_channels] + [hidden] * (num_layers - 1) + [out_channels]
        for i in range(num_layers):
            self.convs.append(
                SAGEConv(dims[i], dims[i + 1], aggr="mean")
            )
            if i < num_layers - 1:
                self.bns.append(BatchNorm(dims[i + 1]))

        self.dropout = dropout

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
        return x


# ── GAT ───────────────────────────────────────────────────────────────────────

class GATModel(nn.Module):
    """
    Graph Attention Network.
    Learns per-edge attention weights — useful when neighbour importance varies.
    Multi-head in intermediate layers, single-head final.
    """

    def __init__(self, in_channels: int, hidden: int, out_channels: int,
                 heads: int = 4, num_layers: int = 3, dropout: float = 0.3):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()
        self.dropout = dropout

        # First layer
        self.convs.append(GATConv(in_channels, hidden, heads=heads,
                                  dropout=dropout, concat=True))
        self.bns.append(BatchNorm(hidden * heads))

        # Middle layers
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden * heads, hidden, heads=heads,
                                      dropout=dropout, concat=True))
            self.bns.append(BatchNorm(hidden * heads))

        # Final layer — single head, no concat
        self.convs.append(GATConv(hidden * heads, out_channels, heads=1,
                                  dropout=dropout, concat=False))

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
        return x


# ── GIN ───────────────────────────────────────────────────────────────────────

class GINModel(nn.Module):
    """
    Graph Isomorphism Network (Xu et al., 2019).
    Theoretically as powerful as the Weisfeiler-Lehman graph isomorphism test —
    more expressive than GCN/GraphSAGE at distinguishing graph structures.
    Each layer applies a learned MLP after neighbour sum aggregation.
    """

    def __init__(self, in_channels: int, hidden: int, out_channels: int,
                 num_layers: int = 3, dropout: float = 0.3):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()
        self.dropout = dropout

        dims = [in_channels] + [hidden] * (num_layers - 1) + [out_channels]
        for i in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(dims[i], dims[i + 1]),
                nn.BatchNorm1d(dims[i + 1]),
                nn.ReLU(),
                nn.Linear(dims[i + 1], dims[i + 1]),
            )
            self.convs.append(GINConv(mlp, train_eps=True))
            if i < num_layers - 1:
                self.bns.append(BatchNorm(dims[i + 1]))

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
        return x


# ── GraphTransformer ──────────────────────────────────────────────────────────

class GraphTransformerModel(nn.Module):
    """
    Graph Transformer using TransformerConv (Shi et al., 2021).
    Applies scaled dot-product multi-head attention over the neighbourhood,
    similar to a Transformer but message-passing on a graph topology.
    Strong on heterogeneous graphs where different neighbours play very
    different roles — well-suited to misinformation propagation graphs.
    """

    def __init__(self, in_channels: int, hidden: int, out_channels: int,
                 heads: int = 4, num_layers: int = 3, dropout: float = 0.3,
                 beta: bool = True):
        super().__init__()
        self.convs   = nn.ModuleList()
        self.bns     = nn.ModuleList()
        self.dropout = dropout

        # First layer
        self.convs.append(
            TransformerConv(in_channels, hidden, heads=heads,
                            dropout=dropout, beta=beta, concat=True)
        )
        self.bns.append(BatchNorm(hidden * heads))

        # Middle layers
        for _ in range(num_layers - 2):
            self.convs.append(
                TransformerConv(hidden * heads, hidden, heads=heads,
                                dropout=dropout, beta=beta, concat=True)
            )
            self.bns.append(BatchNorm(hidden * heads))

        # Final layer — single head, no concat
        self.convs.append(
            TransformerConv(hidden * heads, out_channels, heads=1,
                            dropout=dropout, beta=beta, concat=False)
        )

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)
            x = F.gelu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
        return x


# ── factory ───────────────────────────────────────────────────────────────────

def build_model(name: str,
                in_channels: int,
                hidden: int,
                out_channels: int,
                num_layers: int = 3,
                dropout: float = 0.3,
                heads: int = 4) -> nn.Module:
    """
    name: 'gcn' | 'sage' | 'gat' | 'gin' | 'transformer'
    Returns the corresponding model.
    """
    name = name.lower()
    if name == "gcn":
        return GCNModel(in_channels, hidden, out_channels, num_layers, dropout)
    elif name in ("sage", "graphsage"):
        return GraphSAGEModel(in_channels, hidden, out_channels, num_layers, dropout)
    elif name == "gat":
        return GATModel(in_channels, hidden, out_channels, heads, num_layers, dropout)
    elif name == "gin":
        return GINModel(in_channels, hidden, out_channels, num_layers, dropout)
    elif name in ("transformer", "graphtransformer"):
        return GraphTransformerModel(in_channels, hidden, out_channels,
                                     heads, num_layers, dropout)
    else:
        raise ValueError(
            f"Unknown model: {name!r}. Choose gcn | sage | gat | gin | transformer."
        )


if __name__ == "__main__":
    # Quick smoke test
    from torch_geometric.data import Data
    import torch

    n, f = 100, 394   # 384 text + 4 graph + 6 temporal
    x = torch.randn(n, f)
    ei = torch.randint(0, n, (2, 300))

    for arch in ["gcn", "sage", "gat", "gin", "transformer"]:
        m = build_model(arch, f, 128, 3)
        out = m(x, ei)
        print(f"{arch.upper():15s} output: {out.shape}")
