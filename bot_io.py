#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bot_io.py - dependency-light helpers shared by option_c_extra.py and train_final_detector.py.

Turns almost any "Twitter-like profile table" (CSV / TSV / JSON / JSONL, flat or nested such as
TwiBot-20 / TwiBot-22 style) into the six-feature schema used in the paper:

    description, statuses_count, followers_count, friends_count, favourites_count,
    listed_count, reputation_ratio, [_label], [id]
"""
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

COUNT_COLS = ["statuses_count", "followers_count", "friends_count",
              "favourites_count", "listed_count"]
BASE_NUMERIC_FEATURES = COUNT_COLS + ["reputation_ratio"]

ALIASES = {
    "description": ["description", "bio", "biography", "profile_description", "user_description"],
    "statuses_count": ["statuses_count", "tweet_count", "statuses", "status_count"],
    "followers_count": ["followers_count", "followers", "follower_count"],
    "friends_count": ["friends_count", "following_count", "following", "friends"],
    "favourites_count": ["favourites_count", "favorites_count", "favourite_count",
                         "favorite_count", "like_count", "likes"],
    "listed_count": ["listed_count", "listed"],
}
ID_NAMES = ["id", "id_str", "user_id", "userid"]
LABEL_NAMES = ["label", "is_bot", "bot", "class", "target", "y", "account_type"]
_PREFIXES = ("", "profile_", "user_", "data_", "public_metrics_", "user_profile_", "entities_")
_DROP_KEYS = {"tweet", "tweets", "neighbor", "neighbors", "domain", "status", "pinned_tweet"}


def norm_col(x):
    return re.sub(r"[^a-z0-9]+", "_", str(x).strip().lower()).strip("_")


def read_any(path):
    """Read CSV/TSV/JSON/JSONL into a flat DataFrame (nested dicts flattened with '_')."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".csv":
        return pd.read_csv(p, low_memory=False, encoding_errors="replace")
    if suf in (".tsv", ".txt"):
        return pd.read_csv(p, sep="\t", low_memory=False, encoding_errors="replace")
    if suf in (".jsonl", ".ndjson"):
        with open(p, encoding="utf-8", errors="replace") as fh:
            recs = [json.loads(line) for line in fh if line.strip()]
    elif suf == ".json":
        with open(p, encoding="utf-8", errors="replace") as fh:
            obj = json.load(fh)
        if isinstance(obj, dict):
            for k in ("users", "data", "profiles", "accounts"):
                if k in obj and isinstance(obj[k], list):
                    obj = obj[k]
                    break
            else:
                obj = list(obj.values())
        recs = obj
    else:
        raise ValueError(f"Unsupported file type: {p.suffix}")
    slim = []
    for r in recs:
        if isinstance(r, dict):          # drop heavy nested lists (tweets, neighbours)
            slim.append({k: v for k, v in r.items()
                         if k.lower() not in _DROP_KEYS and not isinstance(v, list)})
    return pd.json_normalize(slim, sep="_")


def norm_id(x):
    s = str(x).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s.lstrip("uU")


def _bot_human_sets():
    bot = {"1", "bot", "bots", "spam", "spambot", "spammer", "fake", "true", "yes", "automated"}
    human = {"0", "human", "humans", "genuine", "real", "legitimate", "legit", "false", "no",
             "organic", "verified"}
    extra = os.environ.get("EXT_BOT_VALUES")
    if extra:
        bot = {v.strip().lower() for v in extra.split(",")}
        human = set()   # everything else (non-null) becomes human
    return bot, human


def map_label(series):
    bot, human = _bot_human_sets()
    out = []
    for v in series:
        if pd.isna(v):
            out.append(np.nan)
            continue
        s = str(v).strip().lower()
        if s.endswith(".0"):
            s = s[:-2]
        if s in bot:
            out.append(1)
        elif s in human or (not human):
            out.append(0)
        else:
            out.append(np.nan)
    return pd.Series(out, index=series.index, dtype="float")


def _pick(cols, names):
    for pre in _PREFIXES:
        for n in names:
            if pre + n in cols:
                return pre + n
    return None


def standardize_profiles(raw, label_col=None, labels_df=None, require_label=True,
                         detect_label=True):
    """Return (df, audit). df has the paper schema. Missing count columns become NaN (the
    pipeline median-imputes them) and are listed in audit['missing_features']."""
    d = raw.copy()
    d.columns = [norm_col(c) for c in d.columns]
    cols = set(d.columns)
    found, out = {}, pd.DataFrame(index=d.index)
    tc = _pick(cols, ALIASES["description"])
    if tc is None:
        raise ValueError(f"No description/bio column found. Columns: {sorted(cols)[:40]}")
    out["description"] = d[tc].fillna("").astype(str).str.strip()
    found["description"] = tc
    missing = []
    for c in COUNT_COLS:
        src = _pick(cols, ALIASES[c])
        if src is None:
            out[c] = np.nan
            missing.append(c)
        else:
            out[c] = pd.to_numeric(d[src].astype(str).str.replace(",", "").str.strip(),
                                   errors="coerce")
            found[c] = src
    if len(missing) > 2:
        raise ValueError(f"Too many metadata columns missing: {missing}")
    out["reputation_ratio"] = (out["followers_count"] /
                               (out["followers_count"] + out["friends_count"] + 1e-5)
                               ).replace([np.inf, -np.inf], np.nan)
    idc = _pick(cols, ID_NAMES)
    if idc is not None:
        out["id"] = d[idc].map(norm_id)
        found["id"] = idc
    lab = None
    if labels_df is not None:
        ld = labels_df.copy()
        ld.columns = [norm_col(c) for c in ld.columns]
        lid = _pick(set(ld.columns), ID_NAMES) or ld.columns[0]
        llab = label_col and norm_col(label_col) in ld.columns and norm_col(label_col) or \
            _pick(set(ld.columns), LABEL_NAMES) or ld.columns[1]
        mp = dict(zip(ld[lid].map(norm_id), ld[llab]))
        if "id" not in out:
            raise ValueError("A separate label file needs an id column in the profile file.")
        lab = out["id"].map(mp)
        found["label"] = f"labels_df:{llab}"
    elif detect_label:
        lc = (norm_col(label_col) if label_col else None) or _pick(cols, LABEL_NAMES)
        if lc is not None and lc in cols:
            lab = d[lc]
            found["label"] = lc
    if lab is not None:
        out["_label"] = map_label(lab)
    elif require_label:
        raise ValueError("No label column found (set EXT_LABEL_COL or provide EXT_LABELS).")
    n0 = len(out)
    if "_label" in out:
        out = out[out["_label"].notna()].copy()
        out["_label"] = out["_label"].astype(int)
    audit = {"rows_read": int(n0), "rows_labelled": int(len(out)), "columns_used": found,
             "missing_features": missing}
    return out.reset_index(drop=True), audit


def bio_feats(s):
    """Cheap, language-agnostic features of the biography string."""
    s = pd.Series(s).fillna("").astype(str)
    return pd.DataFrame({
        "bio_len": s.str.len(),
        "bio_words": s.str.split().str.len().fillna(0),
        "bio_empty": (s.str.strip() == "").astype(int),
        "bio_has_url": s.str.contains(r"https?://|www\.|t\.co/", regex=True).astype(int),
        "bio_n_hashtag": s.str.count("#"),
        "bio_n_mention": s.str.count("@"),
        "bio_n_digit": s.str.count(r"\d"),
        "bio_nonascii_frac": s.apply(lambda x: sum(ord(c) > 127 for c in x) / max(len(x), 1)),
    }).reset_index(drop=True)
