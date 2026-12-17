#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_final_detector.py - a deployable bot/spam-profile detector that uses ONLY the profile
biography text and the metadata counts (no tweets, no graph).

Model = gradient-boosted trees (XGBoost) on
    * six metadata features (statuses, followers, friends, favourites, listed, reputation ratio)
    * optionally cheap biography features (length, empty flag, URL/hashtag/mention/digit counts,
      non-ASCII fraction)  ->  --features meta+bio
chosen because it was the strongest, cheapest and best-calibrated model in the study.

  # train (Cresci-2017 only)
  python train_final_detector.py train --data_dir ./data --features meta+bio --out detector.joblib

  # train on Cresci + another labelled dataset (recommended: more diverse humans and bots)
  EXT_PATH=./twibot20.json python train_final_detector.py train --data_dir ./data --out detector.joblib

  # score new profiles (csv / json / jsonl with the same fields)
  python train_final_detector.py predict --model detector.joblib --input profiles.csv --output scored.csv

IMPORTANT LIMITS: Cresci-2017 is old (2014-2017) and its human accounts come from one file, so
scores on new platforms/years can be much worse than the held-out numbers printed here. Use the
output as a TRIAGE SCORE for human review, never as a basis for automatic suspension.
"""
import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, roc_auc_score,
                             average_precision_score, recall_score, roc_curve)
from sklearn.model_selection import train_test_split
import xgboost as xgb

import bot_io

FILES = ["genuine.csv", "social_spambots_1.csv", "social_spambots_2.csv", "social_spambots_3.csv",
         "traditional_spambots_1.csv", "traditional_spambots_2.csv", "traditional_spambots_4.csv",
         "fake_followers.csv"]
XGB_PARAMS = dict(n_estimators=700, learning_rate=0.04, max_depth=5, subsample=0.9,
                  colsample_bytree=0.9)


def feature_matrix(d, features):
    X = d[bot_io.BASE_NUMERIC_FEATURES].reset_index(drop=True)
    if features == "meta+bio":
        X = pd.concat([X, bot_io.bio_feats(d["description"])], axis=1)
    return X


def load_cresci(data_dir):
    frames = []
    for f in FILES:
        raw = bot_io.read_any(Path(data_dir) / f)
        d, _ = bot_io.standardize_profiles(raw, require_label=False, detect_label=False)
        d["_label"] = 0 if f == "genuine.csv" else 1
        d["_source"] = f
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def train(a):
    d = load_cresci(a.data_dir)
    if os.environ.get("EXT_PATH"):
        raw = bot_io.read_any(os.environ["EXT_PATH"])
        lab = bot_io.read_any(os.environ["EXT_LABELS"]) if os.environ.get("EXT_LABELS") else None
        e, au = bot_io.standardize_profiles(raw, label_col=os.environ.get("EXT_LABEL_COL"), labels_df=lab)
        if "id" in e.columns and "id" in d.columns:      # avoid duplicated accounts
            e = e[~e["id"].isin(set(d["id"]))]
        e["_source"] = os.environ.get("EXT_NAME", "external")
        d = pd.concat([d, e], ignore_index=True)
        print("Added external dataset:", len(e), "rows", au["missing_features"], "missing features")
    d = d.drop_duplicates(subset=["description", "statuses_count", "followers_count", "friends_count",
                                  "_label"]).reset_index(drop=True)
    print(f"Training rows: {len(d)}  bots: {int(d['_label'].sum())}  humans: {int((d['_label'] == 0).sum())}")
    tr_all, te = train_test_split(d, test_size=0.2, random_state=42, stratify=d["_label"])
    tr, va = train_test_split(tr_all, test_size=0.125, random_state=42, stratify=tr_all["_label"])
    imp = SimpleImputer(strategy="median").fit(feature_matrix(tr, a.features))
    X = lambda x: imp.transform(feature_matrix(x, a.features))
    clf = xgb.XGBClassifier(**XGB_PARAMS, eval_metric="logloss", early_stopping_rounds=40,
                            random_state=42, n_jobs=-1, tree_method="hist")
    clf.fit(X(tr), tr["_label"], eval_set=[(X(va), va["_label"])], verbose=False)
    pv, pt = clf.predict_proba(X(va))[:, 1], clf.predict_proba(X(te))[:, 1]
    thr = 0.5
    if a.fpr is not None:                               # threshold for a target human FPR
        hv = pv[va["_label"].to_numpy() == 0]
        thr = float(np.quantile(hv, 1 - a.fpr)) if len(hv) else 0.5
    yt = te["_label"].to_numpy()
    pred = (pt >= thr).astype(int)
    rep = {"accuracy": accuracy_score(yt, pred), "balanced_accuracy": balanced_accuracy_score(yt, pred),
           "roc_auc": roc_auc_score(yt, pt), "average_precision": average_precision_score(yt, pt),
           "bot_recall": recall_score(yt, pred), "human_fpr": float(((pred == 1) & (yt == 0)).sum() / max((yt == 0).sum(), 1)),
           "threshold": thr, "n_train": int(len(tr)), "n_test": int(len(te))}
    print("Held-out RANDOM-SPLIT performance (optimistic - see warning in the header):")
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rep.items()}, indent=2))
    # drift check: per-source recall
    te = te.assign(p=pt)
    for s, g in te.groupby("_source"):
        r = (g["p"] >= thr).mean()
        print(f"  {s:32s} n={len(g):5d}  flagged-as-bot rate={r:.3f}")
    joblib.dump({"model": clf, "imputer": imp, "features": a.features, "threshold": thr,
                 "report": rep, "columns": list(feature_matrix(tr, a.features).columns)}, a.out)
    print("Saved", a.out)


def predict(a):
    bundle = joblib.load(a.model)
    raw = bot_io.read_any(a.input)
    d, _ = bot_io.standardize_profiles(raw, require_label=False, detect_label=False)
    X = bundle["imputer"].transform(feature_matrix(d, bundle["features"]))
    p = bundle["model"].predict_proba(X)[:, 1]
    thr = a.threshold if a.threshold is not None else bundle["threshold"]
    contrib = bundle["model"].get_booster().predict(xgb.DMatrix(X, feature_names=bundle["columns"]),
                                                     pred_contribs=True)[:, :-1]
    cols = np.array(bundle["columns"])
    top = [", ".join(f"{cols[j]}({contrib[i, j]:+.2f})" for j in np.argsort(-np.abs(contrib[i]))[:3])
           for i in range(len(d))]
    out = pd.DataFrame({"bot_probability": p.round(4), "predicted_bot": (p >= thr).astype(int),
                        "top_reasons_logodds": top})
    if "id" in d.columns:
        out.insert(0, "id", d["id"].values)
    out.to_csv(a.output, index=False)
    print(f"Scored {len(out)} profiles -> {a.output}  (flagged {int(out['predicted_bot'].sum())} at threshold {thr:.3f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data_dir", default="./data"); t.add_argument("--out", default="detector.joblib")
    t.add_argument("--features", choices=["meta", "meta+bio"], default="meta+bio")
    t.add_argument("--fpr", type=float, default=None, help="target human false-positive rate, e.g. 0.01")
    t.set_defaults(fn=train)
    p = sub.add_parser("predict")
    p.add_argument("--model", required=True); p.add_argument("--input", required=True)
    p.add_argument("--output", default="scored.csv"); p.add_argument("--threshold", type=float, default=None)
    p.set_defaults(fn=predict)
    a = ap.parse_args()
    a.fn(a)
