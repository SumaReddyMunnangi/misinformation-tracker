"""
data_ingestion/ingest.py
========================
Generates synthetic social-media data that mimics FakeNewsNet / LIAR structure,
or loads real datasets from data/raw/*.csv.

Synthetic schema
----------------
posts.csv   : id, text, label, user_id, timestamp, parent_id, claim_id
users.csv   : user_id, follower_count, verified, bot_score
claims.csv  : claim_id, text, label, first_seen
"""

import os
import random
import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yaml


# ── helpers ──────────────────────────────────────────────────────────────────

def _load_cfg(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


REAL_CLAIMS = {
    "misinfo": [
        "Vaccines contain microchips for government surveillance.",
        "Drinking bleach cures viral infections.",
        "5G towers spread disease through electromagnetic waves.",
        "The moon landing was staged in a Hollywood studio.",
        "Climate change is a hoax invented by scientists for funding.",
        "Eating garlic prevents all forms of cancer.",
        "Chemtrails are chemical weapons sprayed by governments.",
        "Fluoride in water causes brain damage intentionally.",
        "COVID was created in a lab and patented years ago.",
        "Windmills cause cancer in nearby residents.",
    ],
    "suspicious": [
        "New study links social media to severe depression in teens.",
        "Scientists find surprising link between coffee and longevity.",
        "Local politician caught in financial misconduct, sources say.",
        "Secret meeting between tech giants to control information flow.",
        "Whistleblower reveals hidden side effects of popular medication.",
    ],
    "credible": [
        "Scientists publish peer-reviewed study on renewable energy efficiency.",
        "Government releases annual budget report for public review.",
        "University researchers develop new treatment for rare disease.",
        "Central bank adjusts interest rates following economic data.",
        "International climate summit reaches agreement on emissions targets.",
    ],
}

MUTATION_TEMPLATES = [
    "{} — SHARE BEFORE DELETED!",
    "They don't want you to know: {}",
    "BREAKING: {}",
    "{} (confirmed by multiple sources)",
    "My doctor told me: {}",
    "{} — mainstream media won't cover this.",
    "URGENT: {}",
]

LABEL_MAP = {"credible": 0, "suspicious": 1, "misinfo": 2}


# ── synthetic generator ───────────────────────────────────────────────────────

class SyntheticDataGenerator:
    """
    Produces a self-consistent synthetic dataset that captures:
    - claim mutation chains
    - repost / reply trees
    - user influence heterogeneity
    - temporal spread dynamics
    """

    def __init__(self, cfg):
        d = cfg["data"]
        self.n_posts = d["synthetic_posts"]
        self.n_users = d["synthetic_users"]
        self.n_claims = d["synthetic_claims"]
        random.seed(cfg["training"]["seed"])
        np.random.seed(cfg["training"]["seed"])

    # ── users ────────────────────────────────────────────────────────────────

    def _make_users(self):
        rows = []
        for i in range(self.n_users):
            uid = f"u_{i:04d}"
            # Power-law follower counts
            followers = int(np.random.pareto(1.5) * 500 + 10)
            verified = followers > 5000 and random.random() < 0.3
            bot_score = round(random.betavariate(1.2, 5.0), 3)   # mostly low
            rows.append(
                dict(user_id=uid, follower_count=followers,
                     verified=verified, bot_score=bot_score)
            )
        return pd.DataFrame(rows)

    # ── claims ───────────────────────────────────────────────────────────────

    def _make_claims(self):
        rows = []
        base_time = datetime(2024, 1, 1)
        used = set()

        # Draw from real claim templates first
        pool = []
        for label, texts in REAL_CLAIMS.items():
            for t in texts:
                pool.append((label, t))

        for i in range(self.n_claims):
            cid = f"c_{i:04d}"
            label, base_text = pool[i % len(pool)]
            # Random mutation level
            mutated = (random.random() < 0.6 and label == "misinfo")
            text = (random.choice(MUTATION_TEMPLATES).format(base_text)
                    if mutated else base_text)
            first_seen = base_time + timedelta(
                days=random.randint(0, 60),
                hours=random.randint(0, 23)
            )
            rows.append(
                dict(claim_id=cid, text=text, label=label,
                     first_seen=first_seen.isoformat(),
                     is_mutation=mutated)
            )
        return pd.DataFrame(rows)

    # ── posts ────────────────────────────────────────────────────────────────

    def _make_posts(self, users_df, claims_df):
        rows = []
        base_time = datetime(2024, 1, 1)
        user_ids = users_df["user_id"].tolist()
        # High-follower users spread more
        weights = (users_df["follower_count"].values + 1).astype(float)
        weights /= weights.sum()

        post_id_pool = [f"p_{i:05d}" for i in range(self.n_posts)]

        for idx, pid in enumerate(post_id_pool):
            claim_row = claims_df.iloc[idx % len(claims_df)]
            uid = np.random.choice(user_ids, p=weights)
            label = claim_row["label"]

            # Temporal offset from claim first seen
            claim_ts = datetime.fromisoformat(claim_row["first_seen"])
            offset_h = int(np.random.exponential(scale=12))  # repost decay
            ts = claim_ts + timedelta(hours=offset_h, minutes=random.randint(0, 59))

            # ~40% of posts are replies/reposts
            parent_id = None
            if idx > 20 and random.random() < 0.4:
                parent_id = post_id_pool[random.randint(0, idx - 1)]

            # Mutate text slightly for reposts
            text = claim_row["text"]
            if parent_id and random.random() < 0.3:
                text = random.choice(MUTATION_TEMPLATES).format(
                    text[:80] + "..."
                )

            rows.append(
                dict(
                    id=pid,
                    text=text,
                    label=label,
                    label_int=LABEL_MAP[label],
                    user_id=uid,
                    timestamp=ts.isoformat(),
                    parent_id=parent_id,
                    claim_id=claim_row["claim_id"],
                    repost_count=random.randint(0, 500),
                    like_count=random.randint(0, 2000),
                )
            )
        return pd.DataFrame(rows)

    # ── public API ───────────────────────────────────────────────────────────

    def generate(self, out_dir="data/processed"):
        os.makedirs(out_dir, exist_ok=True)
        print("[DataGen] Generating users …")
        users = self._make_users()
        print("[DataGen] Generating claims …")
        claims = self._make_claims()
        print("[DataGen] Generating posts …")
        posts = self._make_posts(users, claims)

        users.to_csv(f"{out_dir}/users.csv", index=False)
        claims.to_csv(f"{out_dir}/claims.csv", index=False)
        posts.to_csv(f"{out_dir}/posts.csv", index=False)

        print(
            f"[DataGen] ✓  {len(users)} users | "
            f"{len(claims)} claims | {len(posts)} posts"
        )
        return posts, users, claims


# ── real dataset loader ───────────────────────────────────────────────────────

class RealDataLoader:
    """
    Loads CSV files from data/raw/ that conform to the expected schema.
    Required columns: id, text, label, user_id, timestamp
    Optional:         parent_id, claim_id, repost_count, like_count
    """

    REQUIRED = ["id", "text", "label", "user_id", "timestamp"]

    def __init__(self, raw_dir="data/raw"):
        self.raw_dir = raw_dir

    def load(self, out_dir="data/processed"):
        os.makedirs(out_dir, exist_ok=True)
        csvs = [f for f in os.listdir(self.raw_dir) if f.endswith(".csv")]
        if not csvs:
            raise FileNotFoundError(
                f"No CSV files found in {self.raw_dir}. "
                "Set use_synthetic: true in config.yaml to use generated data."
            )

        frames = []
        for fn in csvs:
            df = pd.read_csv(os.path.join(self.raw_dir, fn))
            missing = [c for c in self.REQUIRED if c not in df.columns]
            if missing:
                print(f"[RealLoader] WARNING: {fn} missing columns {missing}, skipping.")
                continue
            frames.append(df)

        posts = pd.concat(frames, ignore_index=True)
        # Normalise label column
        posts["label"] = posts["label"].str.lower().str.strip()
        posts["label_int"] = posts["label"].map(LABEL_MAP).fillna(1).astype(int)
        # Minimal user / claim tables
        users = (
            posts[["user_id"]]
            .drop_duplicates()
            .assign(follower_count=500, verified=False, bot_score=0.1)
        )
        claims = (
            posts[["claim_id", "text", "label"]]
            .drop_duplicates(subset="claim_id")
            .rename(columns={"text": "text"})
            .assign(first_seen=posts["timestamp"].min(), is_mutation=False)
        ) if "claim_id" in posts.columns else pd.DataFrame()

        posts.to_csv(f"{out_dir}/posts.csv", index=False)
        users.to_csv(f"{out_dir}/users.csv", index=False)
        claims.to_csv(f"{out_dir}/claims.csv", index=False)
        print(f"[RealLoader] ✓  Loaded {len(posts)} posts from {len(csvs)} file(s).")
        return posts, users, claims


# ── entry point ───────────────────────────────────────────────────────────────

def load_data(cfg_path="config.yaml"):
    cfg = _load_cfg(cfg_path)
    out_dir = cfg["data"]["processed_dir"]
    if cfg["data"]["use_synthetic"]:
        return SyntheticDataGenerator(cfg).generate(out_dir)
    else:
        return RealDataLoader(cfg["data"]["raw_dir"]).load(out_dir)


if __name__ == "__main__":
    posts, users, claims = load_data()
    print(posts.head())
