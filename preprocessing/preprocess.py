"""
preprocessing/preprocess.py
============================
- Text cleaning  (URLs, mentions, hashtags, lowercasing)
- Deduplication  (near-duplicate posts via MinHash / simple hash)
- Claim clustering (group posts by claim_id + semantic similarity)
- Feature columns added: clean_text, tokens, char_len
"""

import re
import hashlib

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


# ── text cleaner ──────────────────────────────────────────────────────────────

_URL_RE   = re.compile(r"http\S+|www\.\S+")
_MENTION  = re.compile(r"@\w+")
_HASHTAG  = re.compile(r"#(\w+)")
_MULTI_SP = re.compile(r"\s{2,}")
_NON_ASCII = re.compile(r"[^\x00-\x7F]+")


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = _URL_RE.sub(" URL ", text)
    text = _MENTION.sub(" USER ", text)
    text = _HASHTAG.sub(r"\1 ", text)          # keep word, drop #
    text = _NON_ASCII.sub(" ", text)
    text = text.lower()
    text = _MULTI_SP.sub(" ", text).strip()
    return text


# ── deduplication ─────────────────────────────────────────────────────────────

def _text_hash(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def deduplicate(df: pd.DataFrame, text_col="clean_text") -> pd.DataFrame:
    """Remove exact-duplicate clean texts, keep first occurrence."""
    before = len(df)
    df["_hash"] = df[text_col].apply(_text_hash)
    df = df.drop_duplicates(subset="_hash").drop(columns="_hash")
    dropped = before - len(df)
    if dropped:
        print(f"[Preprocess] Dedup: removed {dropped} duplicate posts.")
    return df.reset_index(drop=True)


# ── temporal feature ──────────────────────────────────────────────────────────

def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    t_min = df["timestamp"].min()
    df["hours_since_start"] = (
        (df["timestamp"] - t_min).dt.total_seconds() / 3600
    ).fillna(0).astype(float)
    df["day_of_week"] = df["timestamp"].dt.dayofweek.fillna(0).astype(int)
    df["hour_of_day"] = df["timestamp"].dt.hour.fillna(0).astype(int)
    return df


# ── claim-level stats ─────────────────────────────────────────────────────────

def claim_spread_stats(posts: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-claim: spread_count, unique_users, avg_reposts."""
    if "claim_id" not in posts.columns:
        return pd.DataFrame()
    stats = (
        posts.groupby("claim_id")
        .agg(
            spread_count=("id", "count"),
            unique_users=("user_id", "nunique"),
            avg_reposts=("repost_count", "mean"),
            first_post=("timestamp", "min"),
            last_post=("timestamp", "max"),
            label=("label", lambda x: x.mode()[0]),
        )
        .reset_index()
    )
    stats["spread_hours"] = (
        pd.to_datetime(stats["last_post"]) - pd.to_datetime(stats["first_post"])
    ).dt.total_seconds() / 3600
    return stats


# ── main preprocessing pipeline ───────────────────────────────────────────────

def preprocess(posts: pd.DataFrame,
               users: pd.DataFrame,
               claims: pd.DataFrame) -> tuple:
    print("[Preprocess] Cleaning text …")
    posts["clean_text"] = posts["text"].apply(clean_text)
    posts["char_len"]   = posts["clean_text"].str.len()

    print("[Preprocess] Deduplicating …")
    posts = deduplicate(posts)

    print("[Preprocess] Adding temporal features …")
    posts = add_temporal_features(posts)

    print("[Preprocess] Computing claim spread stats …")
    spread = claim_spread_stats(posts)
    if not spread.empty and not claims.empty:
        claims = claims.merge(
            spread[["claim_id", "spread_count", "unique_users",
                     "avg_reposts", "spread_hours"]],
            on="claim_id", how="left"
        ).fillna(0)

    # Encode users
    users["follower_norm"] = (
        np.log1p(users["follower_count"]) /
        np.log1p(users["follower_count"].max())
    )

    print(f"[Preprocess] ✓  {len(posts)} posts | {len(claims)} claims | "
          f"{len(users)} users after preprocessing.")
    return posts, users, claims


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from data_ingestion.ingest import load_data
    posts, users, claims = load_data()
    posts, users, claims = preprocess(posts, users, claims)
    print(posts[["id", "clean_text", "label", "hours_since_start"]].head())
