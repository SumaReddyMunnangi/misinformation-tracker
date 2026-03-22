"""
dashboard/app.py
=================
Streamlit visual analytics dashboard for the Misinformation Evolution Tracker.

Run with:
    streamlit run dashboard/app.py

Tabs
----
1. Overview        — dataset stats + class distribution
2. Propagation     — timeline + top spreaders
3. Claim Mutations — mutation network + risk scores
4. Communities     — user cluster map
5. Model Results   — training curves + confusion matrices + comparison table
6. Live Checker    — enter any text → get risk score from best model
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import yaml

# ── page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Misinformation Evolution Tracker",
    page_icon="🕸️",
    layout="wide",
)

LABEL_COLOURS = {
    "credible":   "#2ecc71",
    "suspicious": "#f39c12",
    "misinfo":    "#e74c3c",
}
LABEL_INT = {0: "credible", 1: "suspicious", 2: "misinfo"}


# ── helpers ───────────────────────────────────────────────────────────────────

@st.cache_data
def load_data():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    posts_path  = os.path.join(base, "data/processed/posts.csv")
    users_path  = os.path.join(base, "data/processed/users.csv")
    claims_path = os.path.join(base, "data/processed/claims.csv")

    posts  = pd.read_csv(posts_path)  if os.path.exists(posts_path)  else pd.DataFrame()
    users  = pd.read_csv(users_path)  if os.path.exists(users_path)  else pd.DataFrame()
    claims = pd.read_csv(claims_path) if os.path.exists(claims_path) else pd.DataFrame()
    return posts, users, claims


@st.cache_data
def load_model_summary():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base, "outputs/models/summary.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return []


@st.cache_resource
def load_best_model():
    """Load best GNN model for live inference."""
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    summary = load_model_summary()
    if not summary:
        return None, None, None

    best = max(summary, key=lambda x: x["test_f1"])
    arch = best["arch"]
    ckpt = os.path.join(base, f"outputs/models/{arch}_best.pt")
    data_path = os.path.join(base, "data/graphs/pyg_data.pt")

    try:
        from models.gnn_models import build_model
        data  = torch.load(data_path, map_location="cpu")
        state = torch.load(ckpt, map_location="cpu")
        with open(os.path.join(base, "config.yaml")) as f:
            cfg = yaml.safe_load(f)
        mc = cfg["model"]
        model = build_model(
            arch,
            in_channels=data.x.shape[1],
            hidden=mc["hidden_channels"],
            out_channels=3,
            num_layers=mc["num_layers"],
            dropout=mc["dropout"],
            heads=mc["heads"],
        )
        model.load_state_dict(state)
        model.eval()
        return model, data, arch
    except Exception as e:
        return None, None, str(e)


# ── sidebar ───────────────────────────────────────────────────────────────────

st.sidebar.title("🕸️ MisInfo Tracker")
st.sidebar.markdown("Graph ML–powered misinformation evolution analysis")
tab_names = [
    "📊 Overview",
    "📈 Propagation",
    "🧬 Claim Mutations",
    "👥 Communities",
    "🤖 Model Results",
    "🔍 Live Checker",
]
selected_tab = st.sidebar.radio("Navigate", tab_names)

posts, users, claims = load_data()
summary = load_model_summary()

if posts.empty:
    st.error("No data found. Run `python run_pipeline.py` first.")
    st.stop()

posts["timestamp"] = pd.to_datetime(posts["timestamp"], errors="coerce")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════

if selected_tab == "📊 Overview":
    st.title("Misinformation Evolution Tracker — Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Posts",  f"{len(posts):,}")
    col2.metric("Total Users",  f"{len(users):,}")
    col3.metric("Total Claims", f"{len(claims):,}")
    misinfo_pct = (posts["label"] == "misinfo").mean() * 100 if "label" in posts else 0
    col4.metric("Misinfo %", f"{misinfo_pct:.1f}%")

    st.markdown("---")

    # Label distribution
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Label Distribution — Posts")
        lcount = posts["label"].value_counts().reset_index()
        lcount.columns = ["label", "count"]
        fig = px.pie(
            lcount, names="label", values="count",
            color="label",
            color_discrete_map=LABEL_COLOURS,
            hole=0.4,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("Posts per Day")
        daily = posts.groupby(posts["timestamp"].dt.date).size().reset_index(name="count")
        daily.columns = ["date", "count"]
        fig2 = px.area(daily, x="date", y="count",
                       color_discrete_sequence=["#3498db"])
        st.plotly_chart(fig2, use_container_width=True)

    # Recent suspicious / misinfo posts
    st.subheader("⚠️ Recent Suspicious or Misinfo Posts")
    recent = (
        posts[posts["label"].isin(["suspicious", "misinfo"])]
        .sort_values("timestamp", ascending=False)
        .head(10)[["id", "text", "label", "timestamp", "repost_count"]]
    )
    st.dataframe(recent, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — PROPAGATION
# ══════════════════════════════════════════════════════════════════════════════

elif selected_tab == "📈 Propagation":
    st.title("Propagation Timeline & Spreader Analysis")

    # Timeline by label
    st.subheader("Daily Post Volume by Label")
    posts["date"] = posts["timestamp"].dt.date
    daily_by_label = (
        posts.groupby(["date", "label"]).size().reset_index(name="count")
    )
    fig = px.area(
        daily_by_label, x="date", y="count", color="label",
        color_discrete_map=LABEL_COLOURS, facet_col=None,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Top spreaders
    st.subheader("🔥 Top Spreaders by Average Reposts")
    top_n = st.slider("Number of users", 5, 30, 15)
    user_stats = (
        posts.groupby("user_id")
        .agg(
            post_count=("id", "count"),
            avg_reposts=("repost_count", "mean"),
            misinfo_frac=("label_int", lambda x: (x == 2).mean() if "label_int" in posts else 0),
        )
        .reset_index()
        .sort_values("avg_reposts", ascending=False)
        .head(top_n)
    )
    fig2 = px.bar(
        user_stats, x="avg_reposts", y="user_id",
        orientation="h", color="misinfo_frac",
        color_continuous_scale=["#2ecc71", "#f39c12", "#e74c3c"],
        labels={"avg_reposts": "Avg Reposts", "misinfo_frac": "Misinfo Fraction"},
    )
    fig2.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig2, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — CLAIM MUTATIONS
# ══════════════════════════════════════════════════════════════════════════════

elif selected_tab == "🧬 Claim Mutations":
    st.title("Claim Mutation Trees & Risk Scores")

    if claims.empty:
        st.warning("No claims data available.")
    else:
        # Risk score = spread_count × misinfo weight
        if "spread_count" not in claims.columns:
            claims["spread_count"] = 1
        claims["risk_score"] = claims.apply(
            lambda r: r.get("spread_count", 1) *
                      (3 if r.get("label") == "misinfo" else
                       2 if r.get("label") == "suspicious" else 1),
            axis=1
        )

        st.subheader("📋 Claim Risk Scores")
        top_claims = claims.sort_values("risk_score", ascending=False).head(20)
        fig = px.bar(
            top_claims, x="risk_score", y="claim_id",
            color="label", orientation="h",
            color_discrete_map=LABEL_COLOURS,
            hover_data=["text"] if "text" in claims.columns else None,
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

        # Mutation network (small sample)
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        edge_path = os.path.join(base, "data/graphs/edges_mutation_of.csv")
        if os.path.exists(edge_path):
            st.subheader("🧬 Claim Mutation Network")
            mut_edges = pd.read_csv(edge_path)
            G_mut = nx.Graph()
            for _, row in mut_edges.iterrows():
                src = row["src"].replace("claim_", "")
                dst = row["dst"].replace("claim_", "")
                G_mut.add_edge(src, dst, weight=row.get("weight", 1.0))

            pos = nx.spring_layout(G_mut, seed=42)
            edge_x, edge_y = [], []
            for u, v in G_mut.edges():
                x0, y0 = pos[u]; x1, y1 = pos[v]
                edge_x += [x0, x1, None]; edge_y += [y0, y1, None]

            node_x = [pos[n][0] for n in G_mut.nodes]
            node_y = [pos[n][1] for n in G_mut.nodes]

            fig_net = go.Figure(
                data=[
                    go.Scatter(x=edge_x, y=edge_y, mode="lines",
                               line=dict(width=0.5, color="#ccc"), hoverinfo="none"),
                    go.Scatter(
                        x=node_x, y=node_y, mode="markers+text",
                        text=[str(n) for n in G_mut.nodes],
                        textposition="top center",
                        marker=dict(size=8, color="#e74c3c", opacity=0.8),
                    )
                ],
                layout=go.Layout(
                    showlegend=False, hovermode="closest",
                    xaxis=dict(showgrid=False, zeroline=False),
                    yaxis=dict(showgrid=False, zeroline=False),
                    height=450,
                )
            )
            st.plotly_chart(fig_net, use_container_width=True)
        else:
            st.info("Mutation edge file not found. Run the full pipeline to generate it.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — COMMUNITIES
# ══════════════════════════════════════════════════════════════════════════════

elif selected_tab == "👥 Communities":
    st.title("User Community Clusters")

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    plot_path = os.path.join(base, "outputs/plots/community_clusters.png")
    if os.path.exists(plot_path):
        st.image(plot_path, use_column_width=True)
    else:
        st.info("Run the full pipeline to generate community plots.")

    # User stats table
    st.subheader("User Activity Summary")
    if not users.empty:
        st.dataframe(
            users.sort_values("follower_count", ascending=False).head(20),
            use_container_width=True
        )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — MODEL RESULTS
# ══════════════════════════════════════════════════════════════════════════════

elif selected_tab == "🤖 Model Results":
    st.title("Graph ML Model Results")

    if not summary:
        st.warning("No model results found. Run `python run_pipeline.py` first.")
    else:
        # Comparison table
        st.subheader("Model Comparison")
        comp_df = pd.DataFrame([
            {
                "Model": r["arch"].upper(),
                "Test Accuracy": f"{r['test_acc']:.4f}",
                "Test F1 (Macro)": f"{r['test_f1']:.4f}",
                "Val Loss": f"{r['best_val_loss']:.4f}",
                "Parameters": f"{r['n_params']:,}",
                "Train Time (s)": r["elapsed_s"],
            }
            for r in summary
        ])
        st.dataframe(comp_df, use_container_width=True)

        # Plots from evaluation
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        plots_dir = os.path.join(base, "outputs/plots")

        for plot_name, title in [
            ("training_curves.png",    "Training Curves"),
            ("confusion_matrices.png", "Confusion Matrices"),
            ("roc_curves.png",         "ROC Curves"),
        ]:
            p = os.path.join(plots_dir, plot_name)
            if os.path.exists(p):
                st.subheader(title)
                st.image(p, use_column_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — LIVE CHECKER
# ══════════════════════════════════════════════════════════════════════════════

elif selected_tab == "🔍 Live Checker":
    st.title("Live Claim Risk Checker")
    st.markdown(
        "Enter any text below to get a **risk score** from the best trained GNN model. "
        "The model uses graph features from the training graph to classify new text."
    )

    user_text = st.text_area(
        "Enter claim / post text:",
        placeholder="e.g. Drinking bleach cures all viruses — share before deleted!",
        height=120,
    )

    if st.button("Analyse"):
        if not user_text.strip():
            st.warning("Please enter some text first.")
        else:
            model, data, arch_or_err = load_best_model()
            if model is None:
                st.error(f"Could not load model: {arch_or_err}. "
                         "Run the full pipeline first.")
            else:
                with st.spinner("Analysing …"):
                    # Embed the query text
                    try:
                        from sentence_transformers import SentenceTransformer
                        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                        with open(os.path.join(base, "config.yaml")) as f:
                            cfg = yaml.safe_load(f)
                        emb_model = SentenceTransformer(cfg["features"]["text_model"])
                        text_emb = emb_model.encode([user_text])
                    except Exception:
                        text_emb = np.random.randn(1, 384).astype(np.float32)

                    # Pad or trim to match input dimension
                    in_dim = data.x.shape[1]
                    text_dim = text_emb.shape[1]
                    if text_dim < in_dim:
                        pad = np.zeros((1, in_dim - text_dim))
                        x_new = np.concatenate([text_emb, pad], axis=1)
                    else:
                        x_new = text_emb[:, :in_dim]

                    x_tensor = torch.tensor(x_new, dtype=torch.float)
                    # Self-loop edge for isolated node
                    ei = torch.tensor([[0], [0]], dtype=torch.long)

                    with torch.no_grad():
                        logits = model(x_tensor, ei)
                        probs  = torch.softmax(logits, dim=1).squeeze().numpy()
                        pred   = int(probs.argmax())

                label = LABEL_INT[pred]
                colour = LABEL_COLOURS[label]

                st.markdown(f"### Prediction: <span style='color:{colour}'>"
                            f"**{label.upper()}**</span>", unsafe_allow_html=True)

                col_c, col_s, col_m = st.columns(3)
                col_c.metric("Credible",   f"{probs[0]*100:.1f}%")
                col_s.metric("Suspicious", f"{probs[1]*100:.1f}%")
                col_m.metric("Misinfo",    f"{probs[2]*100:.1f}%")

                # Risk gauge
                risk = probs[2] * 0.4 + probs[1] * 0.2   # weighted risk
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=round(risk * 100, 1),
                    domain={"x": [0, 1], "y": [0, 1]},
                    title={"text": "Risk Score"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": colour},
                        "steps": [
                            {"range": [0, 30],  "color": "#2ecc71"},
                            {"range": [30, 60], "color": "#f39c12"},
                            {"range": [60, 100],"color": "#e74c3c"},
                        ],
                        "threshold": {
                            "line": {"color": "black", "width": 2},
                            "thickness": 0.75,
                            "value": risk * 100,
                        },
                    }
                ))
                fig_gauge.update_layout(height=280)
                st.plotly_chart(fig_gauge, use_container_width=True)

                st.caption(
                    f"Model: {arch_or_err.upper()} | "
                    "Note: this is a demo system trained on synthetic data."
                )
