# Misinformation Evolution Tracker — Graph ML System

A Graph Machine Learning system that tracks how misinformation spreads, mutates, and gains influence across users, posts, claims, and time.

---

## Project Structure

```
misinformation_tracker/
├── data_ingestion/         # Synthetic + real dataset loaders
├── preprocessing/          # Text cleaning, dedup, claim clustering
├── graph_builder/          # Heterogeneous temporal graph construction
├── feature_engineering/    # Node/edge feature extraction
├── models/                 # GCN, GraphSAGE, GAT, Temporal GNN
├── training/               # Training loops + evaluation
├── evaluation/             # Metrics, confusion matrices, ROC
├── dashboard/              # Streamlit visual analytics
├── data/                   # Raw, processed, graph-format data
├── outputs/                # Saved models and plots
├── requirements.txt
├── config.yaml
└── run_pipeline.py         # Master script — runs everything
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline
```bash
python run_pipeline.py
```

This will:
- Generate synthetic social media data (no API keys needed)
- Preprocess and clean all text
- Build the heterogeneous temporal graph
- Extract graph + text features
- Train GCN, GraphSAGE, and GAT models
- Evaluate and compare models
- Save plots and metrics

### 3. Launch the dashboard
```bash
streamlit run dashboard/app.py
```

---

## Using Real Datasets

Drop any of these CSV files into `data/raw/` and set `use_synthetic: false` in `config.yaml`:

| Dataset | URL |
|---------|-----|
| FakeNewsNet | https://github.com/KaiDMML/FakeNewsNet |
| LIAR | https://www.cs.ucsb.edu/~william/data/liar_dataset.zip |
| CoAID | https://github.com/cuilimeng/CoAID |

Expected columns: `id, text, label, user_id, timestamp, parent_id`

---

## ML Tasks

| Task | Model | Description |
|------|-------|-------------|
| Node Classification | GCN / GraphSAGE / GAT | Label each post: credible / suspicious / misinformation |
| Link Prediction | GraphSAGE | Are two posts in the same misinformation lineage? |
| Community Detection | Louvain | Find spreader clusters |
| Spread Forecasting | Temporal GNN | Will this claim go viral? |

---

## Dashboard Features

- Trending suspicious claims
- Claim mutation tree (evolution graph)
- Top spreader accounts (centrality)
- Community clusters
- Propagation timeline
- Per-claim risk score

---

## Tech Stack

- **Graph ML**: PyTorch Geometric
- **NLP**: Sentence-BERT (all-MiniLM-L6-v2)
- **Graph Analysis**: NetworkX
- **Visualization**: Plotly, Matplotlib
- **Dashboard**: Streamlit
- **Data**: Pandas, NumPy, Scikit-learn
