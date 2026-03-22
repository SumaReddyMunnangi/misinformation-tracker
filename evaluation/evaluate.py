"""
evaluation/evaluate.py
=======================
Generates all evaluation plots and saves them to outputs/plots/:

  1. Training curves  (loss + val F1 per epoch, all models overlaid)
  2. Confusion matrices
  3. ROC curves
  4. Claim mutation / propagation tree (NetworkX → Matplotlib)
  5. Top-spreader bar chart
  6. Propagation timeline
  7. Community cluster map (spring layout, coloured by label)
"""

import os
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize


LABEL_NAMES   = ["credible", "suspicious", "misinfo"]
LABEL_COLOURS = {"credible": "#2ecc71", "suspicious": "#f39c12", "misinfo": "#e74c3c"}
ARCH_COLOURS  = {"gcn": "#3498db", "sage": "#9b59b6", "gat": "#e67e22"}


def _load_cfg(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def _save(fig, name, plots_dir):
    os.makedirs(plots_dir, exist_ok=True)
    path = os.path.join(plots_dir, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Eval] Saved → {path}")


# ── 1. Training curves ────────────────────────────────────────────────────────

def plot_training_curves(results: list, plots_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training Curves — All Models", fontsize=14, fontweight="bold")

    for r in results:
        arch = r["arch"]
        col  = ARCH_COLOURS.get(arch, "#555")
        h    = r["history"]
        ep   = range(1, len(h["train_loss"]) + 1)

        axes[0].plot(ep, h["train_loss"], "--", color=col, alpha=0.6, label=f"{arch.upper()} train")
        axes[0].plot(ep, h["val_loss"],   "-",  color=col, alpha=1.0, label=f"{arch.upper()} val")
        axes[1].plot(ep, h["val_f1"],     "-",  color=col, label=arch.upper())

    axes[0].set_title("Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    axes[1].set_title("Validation Macro-F1")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("F1")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    _save(fig, "training_curves.png", plots_dir)


# ── 2. Confusion matrices ─────────────────────────────────────────────────────

def plot_confusion_matrices(results: list, plots_dir: str):
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]
    fig.suptitle("Confusion Matrices", fontsize=14, fontweight="bold")

    import seaborn as sns
    for ax, r in zip(axes, results):
        cm = np.array(r["confusion_matrix"])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
            ax=ax, cbar=False,
        )
        acc = r["test_acc"]
        ax.set_title(f"{r['arch'].upper()}\nAcc={acc:.3f}")
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")

    _save(fig, "confusion_matrices.png", plots_dir)


# ── 3. ROC curves ─────────────────────────────────────────────────────────────

def plot_roc_curves(results: list, plots_dir: str):
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    if len(results) == 1:
        axes = [axes]
    fig.suptitle("ROC Curves (OvR)", fontsize=14, fontweight="bold")

    class_colours = ["#2ecc71", "#f39c12", "#e74c3c"]

    for ax, r in zip(axes, results):
        y_true_bin = label_binarize(r["y_true"], classes=[0, 1, 2])
        # Use y_pred as proxy scores (1-hot) — in a full system use raw logits
        y_score = label_binarize(r["y_pred"], classes=[0, 1, 2])

        for i, (lname, col) in enumerate(zip(LABEL_NAMES, class_colours)):
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_score[:, i])
            area = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=col, label=f"{lname} (AUC={area:.2f})")

        ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax.set_title(r["arch"].upper())
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

    _save(fig, "roc_curves.png", plots_dir)


# ── 4. Propagation / mutation tree ───────────────────────────────────────────

def plot_propagation_tree(G: nx.MultiDiGraph, plots_dir: str,
                          max_nodes: int = 80):
    """Draw the repost/reply subgraph coloured by label."""
    # Subgraph: only post nodes + repost_of edges
    post_nodes = [n for n in G.nodes
                  if G.nodes[n].get("node_type") == "post"][:max_nodes]
    edges = [(u, v) for u, v, d in G.edges(data=True)
             if d.get("edge_type") == "repost_of"
             and u in post_nodes and v in post_nodes]

    SG = nx.DiGraph()
    SG.add_nodes_from(post_nodes)
    SG.add_edges_from(edges)

    # Colour by label
    node_colours = []
    for n in SG.nodes:
        lbl = G.nodes[n].get("label", "suspicious")
        node_colours.append(LABEL_COLOURS.get(lbl, "#aaa"))

    fig, ax = plt.subplots(figsize=(14, 9))
    try:
        pos = nx.nx_agraph.graphviz_layout(SG, prog="dot")
    except Exception:
        pos = nx.spring_layout(SG, seed=42, k=0.5)

    nx.draw_networkx(
        SG, pos=pos, ax=ax,
        node_color=node_colours, node_size=80,
        edge_color="#aaa", arrows=True,
        with_labels=False, alpha=0.85,
        arrowsize=8,
    )

    patches = [mpatches.Patch(color=c, label=l)
               for l, c in LABEL_COLOURS.items()]
    ax.legend(handles=patches, loc="upper left", fontsize=10)
    ax.set_title("Misinformation Propagation Tree\n(post repost/reply network)",
                 fontsize=13, fontweight="bold")
    ax.axis("off")

    _save(fig, "propagation_tree.png", plots_dir)


# ── 5. Top spreaders ──────────────────────────────────────────────────────────

def plot_top_spreaders(G: nx.MultiDiGraph, posts: pd.DataFrame, plots_dir: str,
                       top_n: int = 15):
    """Bar chart of users by number of posts + avg repost count."""
    user_stats = (
        posts.groupby("user_id")
        .agg(post_count=("id", "count"),
             avg_reposts=("repost_count", "mean"),
             misinfo_frac=("label_int", lambda x: (x == 2).mean()))
        .reset_index()
        .sort_values("avg_reposts", ascending=False)
        .head(top_n)
    )

    fig, ax = plt.subplots(figsize=(12, 5))
    colours = [
        "#e74c3c" if mf > 0.5 else "#f39c12" if mf > 0.2 else "#2ecc71"
        for mf in user_stats["misinfo_frac"]
    ]
    bars = ax.barh(user_stats["user_id"], user_stats["avg_reposts"],
                   color=colours)
    ax.set_xlabel("Average Repost Count")
    ax.set_title(f"Top {top_n} Spreaders by Average Repost Count",
                 fontsize=13, fontweight="bold")
    ax.invert_yaxis()

    patches = [
        mpatches.Patch(color="#e74c3c", label=">50% misinfo posts"),
        mpatches.Patch(color="#f39c12", label=">20% misinfo posts"),
        mpatches.Patch(color="#2ecc71", label="mostly credible"),
    ]
    ax.legend(handles=patches, fontsize=9)
    ax.grid(axis="x", alpha=0.3)

    _save(fig, "top_spreaders.png", plots_dir)


# ── 6. Propagation timeline ───────────────────────────────────────────────────

def plot_propagation_timeline(posts: pd.DataFrame, plots_dir: str):
    posts = posts.copy()
    posts["timestamp"] = pd.to_datetime(posts["timestamp"], errors="coerce")
    posts = posts.dropna(subset=["timestamp"])
    posts["date"] = posts["timestamp"].dt.date

    daily = (
        posts.groupby(["date", "label"])
        .size().reset_index(name="count")
    )

    fig, ax = plt.subplots(figsize=(14, 5))
    for label, col in LABEL_COLOURS.items():
        sub = daily[daily["label"] == label]
        if not sub.empty:
            ax.fill_between(pd.to_datetime(sub["date"]), sub["count"],
                            alpha=0.4, color=col, label=label)
            ax.plot(pd.to_datetime(sub["date"]), sub["count"],
                    color=col, linewidth=1.5)

    ax.set_title("Daily Post Volume by Label — Propagation Timeline",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Date"); ax.set_ylabel("Post Count")
    ax.legend(); ax.grid(alpha=0.3)
    fig.autofmt_xdate()

    _save(fig, "propagation_timeline.png", plots_dir)


# ── 7. Community cluster map ─────────────────────────────────────────────────

def plot_community_clusters(G: nx.MultiDiGraph, plots_dir: str,
                             max_nodes: int = 200):
    """
    Detect communities on user subgraph via Louvain,
    draw spring layout coloured by community.
    """
    user_nodes = [n for n in G.nodes
                  if G.nodes[n].get("node_type") == "user"][:max_nodes]
    edges = [(u, v) for u, v, d in G.edges(data=True)
             if d.get("edge_type") == "co_posts"
             and u in user_nodes and v in user_nodes]

    UG = nx.Graph()
    UG.add_nodes_from(user_nodes)
    UG.add_edges_from(edges)

    try:
        import community as community_louvain
        partition = community_louvain.best_partition(UG)
    except ImportError:
        # Fall back to greedy modularity
        from networkx.algorithms.community import greedy_modularity_communities
        comms = list(greedy_modularity_communities(UG))
        partition = {}
        for i, comm in enumerate(comms):
            for n in comm:
                partition[n] = i

    n_comms = max(partition.values()) + 1 if partition else 1
    cmap = plt.cm.get_cmap("tab20", n_comms)
    node_colours = [cmap(partition.get(n, 0)) for n in UG.nodes]

    pos = nx.spring_layout(UG, seed=42, k=0.4)
    fig, ax = plt.subplots(figsize=(12, 10))
    nx.draw_networkx(
        UG, pos=pos, ax=ax,
        node_color=node_colours, node_size=60,
        edge_color="#ccc", with_labels=False, alpha=0.85,
    )
    ax.set_title(f"User Community Clusters ({n_comms} communities detected)\n"
                 "Nodes = users, edges = co-posting same claim",
                 fontsize=12, fontweight="bold")
    ax.axis("off")
    _save(fig, "community_clusters.png", plots_dir)


# ── master evaluation runner ──────────────────────────────────────────────────

def run_evaluation(results: list,
                   G: nx.MultiDiGraph,
                   posts: pd.DataFrame,
                   cfg_path: str = "config.yaml"):
    cfg = _load_cfg(cfg_path)
    if not cfg["evaluation"]["save_plots"]:
        return
    pd_dir = cfg["evaluation"]["plots_dir"]

    print("\n[Eval] Generating evaluation plots …")
    plot_training_curves(results, pd_dir)
    plot_confusion_matrices(results, pd_dir)
    plot_roc_curves(results, pd_dir)
    plot_propagation_tree(G, pd_dir)
    plot_top_spreaders(G, posts, pd_dir)
    plot_propagation_timeline(posts, pd_dir)
    plot_community_clusters(G, pd_dir)
    print(f"[Eval] ✓  All plots saved to {pd_dir}/")
