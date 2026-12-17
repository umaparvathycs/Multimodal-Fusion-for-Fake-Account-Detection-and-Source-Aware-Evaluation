#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FULL PIPELINE: multimodal bot detection on Cresci-2017 (text + metadata)
=========================================================================
One file that produces every result table and figure suggested in the review.

  python bot_pipeline_full.py --stage all        # train + analyze + figures
  python bot_pipeline_full.py --stage train      # only model training (resumable)
  python bot_pipeline_full.py --stage analyze    # tables, statistics, diagnostics
  python bot_pipeline_full.py --stage figures    # figures only

  QUICK=1 python bot_pipeline_full.py --stage all   # 10-minute smoke test

Experiments
  A. Random stratified split: 5 models + XGBoost, SPLIT_SEEDS x INIT_SEEDS repeats,
     plus log1p-count variants of the neural metadata branch (preprocessing control).
  B. Leave-one-source-out (LOSO): each bot source held out entirely; ALL 6 models.
     Genuine accounts (single file) are split randomly 70/10/20 once; the held-out
     bots + genuine TEST accounts form the test set.
  C. Diagnostics: source identifiability, adversarial validation per source,
     correlation between measurable shift and performance drop, XGBoost SHAP.
  D. Statistics: paired bootstrap CIs (accuracy, AUC), exact McNemar + Holm.

Environment variables (all optional)
  DATA_DIR    folder with the 8 CSV files            (default ./data)
  OUTPUT_DIR  results folder                         (default ./results_final)
  QUICK       1 = tiny run for testing
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import re
import sys
import json
import time
import random
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score,
                             average_precision_score, brier_score_loss,
                             confusion_matrix, roc_curve, precision_recall_curve)
from sklearn.calibration import calibration_curve
from scipy.stats import binomtest, spearmanr, t as t_dist

try:
    import tensorflow as tf
except ImportError:          # figures/analysis stages still work without TF
    tf = None

# ============================================================
# 1. CONFIGURATION
# ============================================================
QUICK = os.environ.get("QUICK", "0") == "1"
DATA_DIR = Path(os.environ.get("DATA_DIR", "./data"))
OUT = Path(os.environ.get("OUTPUT_DIR", "./results_final_quick" if QUICK else "./results_final"))
PRED_DIR, FIG_DIR, TAB_DIR = OUT / "preds", OUT / "figures", OUT / "tables"
for _d in (OUT, PRED_DIR, FIG_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

EXPECTED_FILES = [
    "genuine.csv", "social_spambots_1.csv", "social_spambots_2.csv",
    "social_spambots_3.csv", "traditional_spambots_1.csv",
    "traditional_spambots_2.csv", "traditional_spambots_4.csv", "fake_followers.csv",
]
BOT_SOURCES = [f for f in EXPECTED_FILES if f != "genuine.csv"]
SHORT = {"genuine.csv": "Genuine", "social_spambots_1.csv": "SS1",
         "social_spambots_2.csv": "SS2", "social_spambots_3.csv": "SS3",
         "traditional_spambots_1.csv": "TS1", "traditional_spambots_2.csv": "TS2",
         "traditional_spambots_4.csv": "TS4", "fake_followers.csv": "FF"}

TEXT_CANDIDATES = ["description", "bio", "biography", "profile_description",
                   "user_description", "profile_bio"]
ID_CANDIDATES = ["id", "id_str", "user_id", "userid"]
COUNT_COLS = ["statuses_count", "followers_count", "friends_count",
              "favourites_count", "listed_count"]
BASE_NUMERIC_FEATURES = COUNT_COLS + ["reputation_ratio"]

# Repetition protocol
SPLIT_SEEDS = [42] if QUICK else [42, 43, 44, 45, 46]   # different train/val/test splits
INIT_SEEDS = [42, 43] if QUICK else [42, 43, 44]         # different model initialisations
LOSO_SPLIT_SEED = 42
LOSO_INIT_SEEDS = [42] if QUICK else [42, 43, 44]

# Neural settings 
MAX_TOKENS, MAX_LENGTH, EMBEDDING_DIM = 10000, 100, 128
LSTM_UNITS_PER_DIRECTION, LATENT_DIM = 40, 128
BATCH_SIZE = 32
MAX_EPOCHS = 3 if QUICK else 25
PATIENCE = 3
LEARNING_RATE = 1e-3
DROPOUT_RATE = 0.30

ATTN_POOL = "mean"

# XGBoost 
XGB_PARAMS = dict(n_estimators=700, learning_rate=0.04, max_depth=5,
                  subsample=0.9, colsample_bytree=0.9)
XGB_EARLY_STOP = 40

NEURAL_MODELS = ["text_only", "metadata_only", "concatenation",
                 "cross_modal_attention", "gated_fusion"]
LOG_MODELS = ["metadata_only", "concatenation", "gated_fusion"]  # log1p variants
MAIN_MODELS = NEURAL_MODELS + ["xgboost"]
RANDOM_MODELS = MAIN_MODELS + [f"{m}_log" for m in LOG_MODELS]
FUSION_MODELS = ["concatenation", "cross_modal_attention", "gated_fusion"]

BOOTSTRAP_B = 300 if QUICK else 2000

DISPLAY = {"text_only": "Text only (BiLSTM)", "metadata_only": "Metadata only (NN)",
           "concatenation": "Concatenation", "cross_modal_attention": "Cross-modal attention",
           "gated_fusion": "Gated fusion", "xgboost": "XGBoost (metadata)"}
# Okabe-Ito colour-blind-safe palette, fixed order, one colour per entity
COLORS = {"text_only": "#CC79A7", "metadata_only": "#E69F00", "concatenation": "#0072B2",
          "cross_modal_attention": "#D55E00", "gated_fusion": "#009E73", "xgboost": "#333333"}
MARKERS = {"text_only": "v", "metadata_only": "s", "concatenation": "o",
           "cross_modal_attention": "D", "gated_fusion": "^", "xgboost": "P"}


def disp(m):
    return DISPLAY.get(m) or (DISPLAY.get(m.replace("_log", ""), m) + " + log1p")


def base_of(m):
    return m.replace("_log", "")


def col_of(m):
    return COLORS[base_of(m)]


METRIC_COLS = ["accuracy", "balanced_accuracy", "precision_bot", "recall_bot", "f1_bot",
               "macro_f1", "roc_auc", "average_precision", "brier_score", "ece"]

# ============================================================
# 2. UTILITIES
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    if os.environ.get("DETERMINISTIC", "0") == "1":
        tf.config.experimental.enable_op_determinism()


def norm_col(x):
    return re.sub(r"[^a-z0-9]+", "_", str(x).strip().lower()).strip("_")


def find_column(columns, candidates):
    lookup = {norm_col(c): c for c in columns}
    for c in candidates:
        if norm_col(c) in lookup:
            return lookup[norm_col(c)]
    return None


def need_tf():
    if tf is None:
        raise ImportError("TensorFlow is required for the train stage: pip install tensorflow")


def upsert_row(path, row, key_cols):
    """Append a result row, replacing any previous row with the same key."""
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        mask = np.ones(len(old), dtype=bool)
        for k in key_cols:
            mask &= (old[k].astype(str) == str(row[k])).to_numpy()
        old = old.loc[~mask]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


def done_keys(path, key_cols, pred_fn):
    if not path.exists():
        return set()
    d = pd.read_csv(path)
    out = set()
    for _, r in d.iterrows():
        key = tuple(r[k] for k in key_cols)
        if pred_fn(r).exists():
            out.add(tuple(str(x) for x in key))
    return out


# ============================================================
# 3. DATA
# ============================================================

def load_dataset():
    missing = [f for f in EXPECTED_FILES if not (DATA_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing in {DATA_DIR.resolve()}: {missing}")
    frames, audit = [], []
    for f in EXPECTED_FILES:
        d = pd.read_csv(DATA_DIR / f, low_memory=False, encoding_errors="replace")
        d["_label"] = 0 if f == "genuine.csv" else 1
        d["_source_file"] = f
        audit.append({"file": f, "rows_loaded": len(d), "label": int(d["_label"].iloc[0])})
        frames.append(d)
    raw = pd.concat(frames, ignore_index=True, sort=False)
    raw_rows = len(raw)
    raw = raw.rename(columns={c: norm_col(c) for c in raw.columns if not str(c).startswith("_")})

    text_col = find_column(raw.columns, TEXT_CANDIDATES)
    id_col = find_column(raw.columns, ID_CANDIDATES)
    if text_col is None:
        raise ValueError(f"No description column found. Columns: {list(raw.columns)}")
    miss = [c for c in COUNT_COLS if c not in raw.columns]
    if miss:
        raise ValueError(f"Missing metadata columns: {miss}")

    n0 = len(raw)
    raw = raw.drop_duplicates().reset_index(drop=True)
    exact_dups = n0 - len(raw)
    id_dups = 0
    if id_col is not None:
        dup = raw[id_col].notna() & raw[id_col].duplicated(keep="first")
        id_dups = int(dup.sum())
        raw = raw.loc[~dup].reset_index(drop=True)

    for c in COUNT_COLS:
        raw[c] = pd.to_numeric(raw[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    raw["reputation_ratio"] = (raw["followers_count"] /
                               (raw["followers_count"] + raw["friends_count"] + 1e-5)
                               ).replace([np.inf, -np.inf], np.nan)
    raw[text_col] = raw[text_col].fillna("").astype(str).str.strip()
    raw["_row_id"] = np.arange(len(raw))

    audit_summary = {
        "source_files": audit, "raw_rows_loaded": int(raw_rows),
        "exact_duplicate_rows_removed": int(exact_dups),
        "duplicate_account_ids_removed": id_dups,
        "final_rows": int(len(raw)),
        "genuine": int((raw["_label"] == 0).sum()), "bot": int((raw["_label"] == 1).sum()),
        "rows_per_source": raw["_source_file"].value_counts().to_dict(),
        "text_column": text_col, "id_column": id_col,
        "empty_bio_fraction": float((raw[text_col] == "").mean()),
        "features": BASE_NUMERIC_FEATURES,
    }
    with open(OUT / "dataset_audit.json", "w") as fh:
        json.dump(audit_summary, fh, indent=2, default=str)
    print("DATASET:", json.dumps({k: audit_summary[k] for k in
          ["raw_rows_loaded", "exact_duplicate_rows_removed", "duplicate_account_ids_removed",
           "final_rows", "genuine", "bot"]}))
    return raw, text_col


def split_data(df, seed):
    trval, test = train_test_split(df, test_size=0.20, random_state=seed, stratify=df["_label"])
    train, val = train_test_split(trval, test_size=0.125, random_state=seed,
                                  stratify=trval["_label"])
    return [d.reset_index(drop=True) for d in (train, val, test)]


def loso_split(df, held_out, seed):
    """Hold out one bot source entirely. Genuine accounts split 70/10/20 at random."""
    g = df[df["_label"] == 0]
    others = df[(df["_label"] == 1) & (df["_source_file"] != held_out)]
    held = df[df["_source_file"] == held_out]
    g_trval, g_test = train_test_split(g, test_size=0.20, random_state=seed)
    g_train, g_val = train_test_split(g_trval, test_size=0.125, random_state=seed)
    o_train, o_val = train_test_split(others, test_size=0.125, random_state=seed,
                                      stratify=others["_source_file"])
    train = pd.concat([g_train, o_train]).sample(frac=1, random_state=seed)
    val = pd.concat([g_val, o_val]).sample(frac=1, random_state=seed)
    test = pd.concat([g_test, held]).sample(frac=1, random_state=seed)
    return [d.reset_index(drop=True) for d in (train, val, test)]


def numeric_frame(d, log_counts):
    out = d[BASE_NUMERIC_FEATURES].copy()
    if log_counts:
        out[COUNT_COLS] = np.log1p(out[COUNT_COLS].clip(lower=0))
    return out


def prepare(train, val, test, text_col, log_counts):
    need_tf()
    vec = tf.keras.layers.TextVectorization(
        max_tokens=MAX_TOKENS, output_mode="int", output_sequence_length=MAX_LENGTH,
        standardize="lower_and_strip_punctuation")
    vec.adapt(tf.data.Dataset.from_tensor_slices(train[text_col].astype(str).to_numpy()).batch(256))
    imp, sc = SimpleImputer(strategy="median"), StandardScaler()
    ntr = sc.fit_transform(imp.fit_transform(numeric_frame(train, log_counts)))
    nva = sc.transform(imp.transform(numeric_frame(val, log_counts)))
    nte = sc.transform(imp.transform(numeric_frame(test, log_counts)))
    txt = lambda d: vec(d[text_col].astype(str).to_numpy()).numpy()
    return dict(Xtr_text=txt(train), Xva_text=txt(val), Xte_text=txt(test),
                Xtr_num=ntr.astype("float32"), Xva_num=nva.astype("float32"),
                Xte_num=nte.astype("float32"),
                ytr=train["_label"].to_numpy().astype("float32"),
                yva=val["_label"].to_numpy().astype("float32"),
                yte=test["_label"].to_numpy().astype("int32"),
                vocab_size=len(vec.get_vocabulary()))


# ============================================================
# 4. MODELS
# ============================================================

if tf is not None:
    class MaskedMeanPool(tf.keras.layers.Layer):
        """Mean of sequence states over real tokens only.
        Empty bios (all padding) give a zero vector instead of NaN (0/0)."""

        def call(self, inputs):
            seq, ids = inputs
            m = tf.cast(tf.expand_dims(tf.not_equal(ids, 0), -1), seq.dtype)
            return tf.reduce_sum(seq * m, axis=1) / tf.maximum(tf.reduce_sum(m, axis=1), 1.0)

        def compute_mask(self, inputs, mask=None):
            return None

        def compute_output_shape(self, input_shape):
            return (input_shape[0][0], input_shape[0][2])


def build_model(model_type, vocab_size):
    L = tf.keras.layers
    text_in = tf.keras.Input((MAX_LENGTH,), dtype="int32", name="text_ids")
    meta_in = tf.keras.Input((len(BASE_NUMERIC_FEATURES),), dtype="float32", name="metadata")

    if model_type == "metadata_only":
        x = L.Dense(64, activation="relu")(meta_in)
        x = L.Dropout(DROPOUT_RATE)(x)
        x = L.Dense(32, activation="relu")(x)
        out = L.Dense(1, activation="sigmoid", name="bot_probability")(x)
        return tf.keras.Model(meta_in, out, name=model_type)

    # Text encoder: Embedding -> BiLSTM (80-d) -> masked mean pooling -> Dense(128)
    e = L.Embedding(vocab_size, EMBEDDING_DIM, mask_zero=True, name="text_embedding")(text_in)
    h = L.Bidirectional(L.LSTM(LSTM_UNITS_PER_DIRECTION, return_sequences=True),
                        name="text_bilstm")(e)
    h = MaskedMeanPool(name="text_masked_mean_pool")([h, text_in])  # safe for empty bios
    text_vec = L.Dense(LATENT_DIM, name="text_projection")(h)

    if model_type == "text_only":
        x = text_vec
        inputs = text_in
    else:
        m = L.Dense(64, activation="relu", name="metadata_dense")(meta_in)
        m = L.Dropout(0.10)(m)
        meta_vec = L.Dense(LATENT_DIM, name="metadata_projection")(m)
        inputs = [text_in, meta_in]
        if model_type == "concatenation":
            x = L.Concatenate(name="concat")([text_vec, meta_vec])
        elif model_type == "cross_modal_attention":
            t = L.Reshape((1, LATENT_DIM))(text_vec)
            mm = L.Reshape((1, LATENT_DIM))(meta_vec)
            z = L.Concatenate(axis=1, name="modality_tokens")([t, mm])        # (B, 2, 128)
            att = L.MultiHeadAttention(num_heads=4, key_dim=32, name="modality_attention")(z, z)
            z = L.LayerNormalization(name="modality_ln")(L.Add()([z, att]))
            x = (L.GlobalAveragePooling1D(name="modality_pool")(z) if ATTN_POOL == "mean"
                 else L.Flatten(name="modality_flatten")(z))
        elif model_type == "gated_fusion":
            # h = z*h_t + (1-z)*h_m   ==   h_m + z*(h_t - h_m)   (identical, no Lambda layer)
            gate = L.Dense(LATENT_DIM, activation="sigmoid", name="gate")(
                L.Concatenate()([text_vec, meta_vec]))
            diff = L.Subtract()([text_vec, meta_vec])
            x = L.Add(name="gated_output")([meta_vec, L.Multiply()([gate, diff])])
        else:
            raise ValueError(model_type)

    x = L.Dense(128, activation="relu", name="fusion_dense")(x)
    x = L.Dropout(DROPOUT_RATE)(x)
    out = L.Dense(1, activation="sigmoid", name="bot_probability")(x)
    return tf.keras.Model(inputs, out, name=model_type)


def run_neural(model_type, a, seed):
    need_tf()
    tf.keras.backend.clear_session()
    set_seed(seed)                       # AFTER clear_session so the seed is not reset
    model = build_model(model_type, a["vocab_size"])
    model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE, clipnorm=1.0),
                  loss="binary_crossentropy")

    def sel(split):
        t, m = a[f"X{split}_text"], a[f"X{split}_num"]
        return t if model_type == "text_only" else m if model_type == "metadata_only" else [t, m]

    hist = model.fit(sel("tr"), a["ytr"], validation_data=(sel("va"), a["yva"]),
                     epochs=MAX_EPOCHS, batch_size=BATCH_SIZE, verbose=0,
                     callbacks=[tf.keras.callbacks.EarlyStopping(
                         monitor="val_loss", patience=PATIENCE, restore_best_weights=True)])
    p = model.predict(sel("te"), batch_size=256, verbose=0).reshape(-1)
    if not np.isfinite(p).all() or not np.isfinite(hist.history["loss"]).all():
        raise RuntimeError(f"{model_type}: NaN/inf during training or prediction "
                           "(check the data / pooling layer)")
    return p, {"best_epoch": int(np.argmin(hist.history["val_loss"]) + 1),
               "n_params": int(model.count_params())}


def run_xgb(train, val, test, seed, return_model=False):
    import xgboost as xgb
    imp = SimpleImputer(strategy="median").fit(train[BASE_NUMERIC_FEATURES])
    X = lambda d: imp.transform(d[BASE_NUMERIC_FEATURES])
    clf = xgb.XGBClassifier(**XGB_PARAMS, eval_metric="logloss",
                            early_stopping_rounds=XGB_EARLY_STOP,
                            random_state=seed, n_jobs=-1, tree_method="hist")
    clf.fit(X(train), train["_label"], eval_set=[(X(val), val["_label"])], verbose=False)
    p = clf.predict_proba(X(test))[:, 1]
    info = {"best_epoch": int(clf.best_iteration + 1),
            "n_params": int(len(clf.get_booster().trees_to_dataframe()))}  # total tree nodes
    return (p, info, clf, imp) if return_model else (p, info)


# ============================================================
# 5. METRICS
# ============================================================

def ece_score(y, p, bins=10):
    idx = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def compute_metrics(y, p, thr=0.5):
    y = np.asarray(y).astype(int)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision_bot": precision_score(y, pred, zero_division=0),
        "recall_bot": recall_score(y, pred, zero_division=0),
        "f1_bot": f1_score(y, pred, zero_division=0),
        "f1_genuine": f1_score(y, pred, pos_label=0, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "roc_auc": roc_auc_score(y, p), "average_precision": average_precision_score(y, p),
        "brier_score": brier_score_loss(y, p), "ece": ece_score(y, p),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "threshold": thr,
    }


# ============================================================
# 6. TRAINING STAGE
# ============================================================

def rpath(model, split, init):
    return PRED_DIR / f"random_{model}_split{split}_init{init}.csv"


def lpath(model, held, init):
    return PRED_DIR / f"loso_{SHORT[held]}_{model}_init{init}.csv"


def run_random(df, text_col):
    res_path = OUT / "results_random.csv"
    key = ["model", "split_seed", "init_seed"]
    done = done_keys(res_path, key, lambda r: rpath(r["model"], int(r["split_seed"]), int(r["init_seed"])))
    for s in SPLIT_SEEDS:
        train, val, test = split_data(df, s)
        test[["_row_id", "_source_file", "_label"]].to_csv(OUT / f"test_index_split{s}.csv", index=False)
        todo = [(m, i) for m in RANDOM_MODELS for i in INIT_SEEDS
                if (m, str(s), str(i)) not in done]
        print(f"\n=== RANDOM SPLIT {s}: {len(todo)} runs to do "
              f"(train/val/test = {len(train)}/{len(val)}/{len(test)}) ===")
        if not todo:
            continue
        arrays = {}
        if any(m != "xgboost" for m, _ in todo):
            arrays[False] = prepare(train, val, test, text_col, False)
            if any(m.endswith("_log") for m, _ in todo):
                arrays[True] = prepare(train, val, test, text_col, True)
        for m, i in todo:
            t0 = time.time()
            if m == "xgboost":
                p, info = run_xgb(train, val, test, i)
                y = test["_label"].to_numpy()
            else:
                a = arrays[m.endswith("_log")]
                p, info = run_neural(base_of(m), a, i)
                y = a["yte"]
            pd.DataFrame({"row_id": test["_row_id"], "source": test["_source_file"],
                          "y_true": y, "prob": p}).to_csv(rpath(m, s, i), index=False)
            met = compute_metrics(y, p)
            upsert_row(res_path, {"experiment": "random", "model": m, "split_seed": s,
                                  "init_seed": i, **met, **info,
                                  "seconds": round(time.time() - t0, 1)}, key)
            print(f"{m:28s} split={s} init={i}  acc={met['accuracy']:.4f} auc={met['roc_auc']:.4f} "
                  f"f1={met['f1_bot']:.4f}  ({time.time() - t0:.0f}s)")


def run_loso(df, text_col):
    res_path = OUT / "results_loso.csv"
    key = ["model", "heldout", "init_seed"]
    done = done_keys(res_path, key, lambda r: lpath(r["model"], r["heldout"], int(r["init_seed"])))
    for held in BOT_SOURCES:
        train, val, test = loso_split(df, held, LOSO_SPLIT_SEED)
        todo = [(m, i) for m in MAIN_MODELS for i in LOSO_INIT_SEEDS
                if (m, held, str(i)) not in done]
        print(f"\n=== LOSO held-out = {held}: {len(todo)} runs "
              f"(train {len(train)}, test {len(test)}; held-out bots {int((test['_source_file'] == held).sum())}) ===")
        if not todo:
            continue
        a = prepare(train, val, test, text_col, False) if any(m != "xgboost" for m, _ in todo) else None
        for m, i in todo:
            t0 = time.time()
            if m == "xgboost":
                p, info = run_xgb(train, val, test, i)
                y = test["_label"].to_numpy()
            else:
                p, info = run_neural(m, a, i)
                y = a["yte"]
            pd.DataFrame({"row_id": test["_row_id"], "source": test["_source_file"],
                          "y_true": y, "prob": p}).to_csv(lpath(m, held, i), index=False)
            met = compute_metrics(y, p)
            upsert_row(res_path, {"experiment": "loso", "model": m, "heldout": held, "init_seed": i,
                                  "n_heldout": int((test["_source_file"] == held).sum()),
                                  "n_genuine_test": int((test["_label"] == 0).sum()),
                                  "fpr_genuine": 1 - met["specificity"], **met, **info}, key)
            print(f"{m:24s} held={SHORT[held]:3s} init={i}  recall_heldout={met['recall_bot']:.3f} "
                  f"FPR={1 - met['specificity']:.3f} AUC={met['roc_auc']:.3f}  ({time.time() - t0:.0f}s)")


# ============================================================
# 7. ANALYSIS STAGE (tables + statistics + diagnostics)
# ============================================================

def esc(s):
    return (str(s).replace("\\", "").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
            .replace("±", r"$\pm$"))


def save_table(df, name, caption=None, label=None):
    df.to_csv(TAB_DIR / f"{name}.csv", index=False)
    cols = list(df.columns)
    lines = [r"\begin{table}[t]", r"\centering", r"\small"]
    if caption:
        lines.append(rf"\caption{{{esc(caption)}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines += [r"\begin{tabular}{l" + "c" * (len(cols) - 1) + "}", r"\hline",
              " & ".join(esc(c) for c in cols) + r" \\", r"\hline"]
    for _, r in df.iterrows():
        lines.append(" & ".join(esc(x) for x in r.values) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (TAB_DIR / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n--- {name} ---")
    print(df.to_string(index=False))


def pm(mean, std, d=4):
    return f"{mean:.{d}f} ± {0 if np.isnan(std) else std:.{d}f}"


def mean_ci(x, level=0.95):
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    if n < 2:
        return m, m, m
    h = t_dist.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def table_main(res, df):
    rows = []
    maj = max((df["_label"] == 1).mean(), (df["_label"] == 0).mean())
    rows.append({"Model": "Majority class", "n_runs": "-", "Accuracy": f"{maj:.4f}",
                 "Balanced acc.": "0.5000", "Precision": "-", "Recall": "-", "Bot-F1": "-",
                 "Macro-F1": "-", "ROC-AUC": "0.5000", "AP": "-", "Brier": "-", "ECE": "-"})
    names = ["Accuracy", "Balanced acc.", "Precision", "Recall", "Bot-F1", "Macro-F1",
             "ROC-AUC", "AP", "Brier", "ECE"]
    for m in RANDOM_MODELS:
        g = res[res.model == m]
        if g.empty:
            continue
        r = {"Model": disp(m), "n_runs": len(g)}
        for nm, c in zip(names, METRIC_COLS):
            r[nm] = pm(g[c].mean(), g[c].std(ddof=1))
        rows.append(r)
    save_table(pd.DataFrame(rows), "table4_main_results",
               "Random stratified split. Mean ± sample std over all (split seed x init seed) runs.",
               "tab:main")


def table_variance(res):
    rows = []
    for m in RANDOM_MODELS:
        g = res[res.model == m]
        if g.empty:
            continue
        for c in ["accuracy", "roc_auc"]:
            per_split = g.groupby("split_seed")[c]
            between = per_split.mean().std(ddof=1) if per_split.ngroups > 1 else np.nan
            within = per_split.std(ddof=1).mean() if g.init_seed.nunique() > 1 else np.nan
            rows.append({"Model": disp(m), "Metric": c, "Total std": g[c].std(ddof=1),
                         "Std across splits": between, "Std across inits (within split)": within})
    out = pd.DataFrame(rows).round(5)
    save_table(out, "table_variance_decomposition",
               "Variance from data split vs. model initialisation.")


def random_per_source(res):
    rows = []
    for m in RANDOM_MODELS:
        frames = [pd.read_csv(rpath(m, int(r.split_seed), int(r.init_seed)))
                  for r in res[res.model == m].itertuples()
                  if rpath(m, int(r.split_seed), int(r.init_seed)).exists()]
        if not frames:
            continue
        p = pd.concat(frames)
        p["pred"] = (p.prob >= 0.5).astype(int)
        for src, g in p.groupby("source"):
            rate = (g.pred == 1).mean() if src != "genuine.csv" else (g.pred == 0).mean()
            rows.append({"model": m, "source": src, "rate": rate,
                         "kind": "recall" if src != "genuine.csv" else "specificity"})
    out = pd.DataFrame(rows)
    out.to_csv(TAB_DIR / "random_per_source.csv", index=False)
    return out


def stats_tests(res):
    split, init = SPLIT_SEEDS[0], INIT_SEEDS[0]
    fus = res[res.model.isin(FUSION_MODELS)].groupby("model")["accuracy"].mean()
    best_fusion = fus.idxmax() if len(fus) else "concatenation"
    pairs = [("concatenation", "metadata_only"), ("gated_fusion", "metadata_only"),
             ("cross_modal_attention", "metadata_only"), ("concatenation", "cross_modal_attention"),
             ("concatenation", "gated_fusion"), ("cross_modal_attention", "gated_fusion"),
             ("concatenation", "text_only"), ("xgboost", "metadata_only"),
             ("xgboost", best_fusion), ("metadata_only_log", "metadata_only"),
             ("xgboost", "metadata_only_log"), ("concatenation_log", "concatenation"),
             ("xgboost", "concatenation_log")]
    pairs = list(dict.fromkeys(pairs))
    rng = np.random.default_rng(0)
    rows = []
    for a, b in pairs:
        if not (rpath(a, split, init).exists() and rpath(b, split, init).exists()):
            continue
        A, B = pd.read_csv(rpath(a, split, init)), pd.read_csv(rpath(b, split, init))
        assert (A.row_id.values == B.row_id.values).all()
        y = A.y_true.values.astype(int)
        ca, cb = ((A.prob.values >= .5) == y), ((B.prob.values >= .5) == y)
        n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
        pm_ = binomtest(min(n10, n01), n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
        n = len(y)
        idx = rng.integers(0, n, (BOOTSTRAP_B, n))
        d_acc = ca[idx].mean(1) - cb[idx].mean(1)
        d_auc = []
        for ix in idx:
            if len(np.unique(y[ix])) < 2:
                continue
            d_auc.append(roc_auc_score(y[ix], A.prob.values[ix]) - roc_auc_score(y[ix], B.prob.values[ix]))
        d_auc = np.array(d_auc)
        pv = lambda d: min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        rows.append({"A": a, "B": b, "Comparison": f"{disp(a)} vs {disp(b)}",
                     "dAcc": ca.mean() - cb.mean(),
                     "dAcc CI low": np.percentile(d_acc, 2.5), "dAcc CI high": np.percentile(d_acc, 97.5),
                     "p_boot_acc": pv(d_acc),
                     "dAUC": roc_auc_score(y, A.prob) - roc_auc_score(y, B.prob),
                     "dAUC CI low": np.percentile(d_auc, 2.5), "dAUC CI high": np.percentile(d_auc, 97.5),
                     "p_boot_auc": pv(d_auc),
                     "A_only_correct": n10, "B_only_correct": n01, "p_mcnemar": pm_})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_mcnemar_holm"] = holm(out["p_mcnemar"].values)
        out["p_boot_acc_holm"] = holm(out["p_boot_acc"].values)
        out["significant (Holm<0.05, McNemar)"] = out["p_mcnemar_holm"] < 0.05
    out = out.round(5)
    out.to_csv(TAB_DIR / "stats_pairwise_full.csv", index=False)
    compact = out[["Comparison", "dAcc", "dAcc CI low", "dAcc CI high", "dAUC", "p_mcnemar",
                   "p_mcnemar_holm"]] if len(out) else out
    save_table(compact, "table_stats_pairwise",
               f"Paired tests on split {split}, init {init}. 95% paired-bootstrap CIs; exact McNemar with Holm correction.")


def loso_tables(res_l, rps):
    if res_l.empty:
        return
    per = (res_l.groupby(["model", "heldout"])
           .agg(recall_loso=("recall_bot", "mean"), recall_loso_std=("recall_bot", "std"),
                fpr_genuine=("fpr_genuine", "mean"), auc=("roc_auc", "mean")).reset_index())
    per.to_csv(TAB_DIR / "loso_per_source_long.csv", index=False)
    piv = per.pivot(index="model", columns="heldout", values="recall_loso").reindex(MAIN_MODELS)
    piv = piv[[b for b in BOT_SOURCES if b in piv.columns]]
    piv.columns = [SHORT[c] for c in piv.columns]
    piv["Mean"] = piv.mean(axis=1)
    t = piv.round(3).reset_index()
    t["model"] = t["model"].map(disp)
    save_table(t.rename(columns={"model": "Model"}), "table_loso_recall",
               "Recall on the held-out bot source (leave-one-source-out). Mean over init seeds.")

    # random-split recall on the same sources vs LOSO
    rows = []
    for m in MAIN_MODELS:
        r_ = rps[(rps.model == m) & (rps.kind == "recall")].set_index("source")["rate"]
        spec = rps[(rps.model == m) & (rps.kind == "specificity")]["rate"]
        l_ = per[per.model == m].set_index("heldout")
        if l_.empty:
            continue
        common = [s for s in BOT_SOURCES if s in r_.index and s in l_.index]
        rr, ll = r_.loc[common].mean(), l_.loc[common, "recall_loso"].mean()
        rows.append({"Model": disp(m), "Recall random split": f"{rr:.3f}",
                     "Recall LOSO": f"{ll:.3f}", "Drop": f"{rr - ll:.3f}",
                     "FPR genuine (random)": f"{1 - spec.iloc[0]:.3f}" if len(spec) else "-",
                     "FPR genuine (LOSO)": f"{l_['fpr_genuine'].mean():.3f}",
                     "AUC LOSO": f"{l_['auc'].mean():.3f}"})
    save_table(pd.DataFrame(rows), "table_loso_vs_random",
               "Average recall on bot sources: random split vs. source-held-out.")


def source_diagnostics(df, text_col):
    import xgboost as xgb
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    X = SimpleImputer(strategy="median").fit_transform(numeric_frame(df, True))
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    tf_idf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    Xt = tf_idf.fit_transform(df[text_col])

    def identify(mask, name):
        sub = df[mask]
        y = LabelEncoder().fit_transform(sub["_source_file"])
        res = {}
        for feat, Xs, mk in [("metadata (XGBoost)", X[mask.values],
                              lambda: xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                                                        n_jobs=-1, tree_method="hist")),
                             ("bio text (TF-IDF + LR)", Xt[mask.values],
                              lambda: LogisticRegression(max_iter=300))]:
            pred = cross_val_predict(mk(), Xs, y, cv=skf)
            res[feat] = (accuracy_score(y, pred), f1_score(y, pred, average="macro"))
        maj = pd.Series(y).value_counts(normalize=True).iloc[0]
        return [{"Task": name, "Features": f, "Accuracy": round(a, 4), "Macro-F1": round(m, 4),
                 "Majority-class acc.": round(maj, 4)} for f, (a, m) in res.items()]

    rows = identify(pd.Series(True, index=df.index), "8-way source (genuine + 7 bot files)")
    rows += identify(df["_label"] == 1, "7-way source (bots only)")
    save_table(pd.DataFrame(rows), "table_source_identifiability",
               "Can the data source be predicted from the features (5-fold CV)? High = shortcut risk.")

    adv = []
    for s in BOT_SOURCES:
        y = (df["_source_file"] == s).astype(int).values
        r = {"source": s, "Source": SHORT[s]}
        for feat, Xs, mk in [("adv_auc_meta", X, lambda: xgb.XGBClassifier(
                n_estimators=150, max_depth=4, learning_rate=0.1, n_jobs=-1, tree_method="hist")),
                             ("adv_auc_text", Xt, lambda: LogisticRegression(max_iter=300))]:
            pr = cross_val_predict(mk(), Xs, y, cv=skf, method="predict_proba")[:, 1]
            r[feat] = round(roc_auc_score(y, pr), 4)
        adv.append(r)
    adv = pd.DataFrame(adv)
    save_table(adv.drop(columns="source"), "table_adversarial_validation",
               "AUC of a classifier separating one source from all other accounts (1.0 = fully distinguishable).")
    adv.to_csv(TAB_DIR / "adversarial_validation_raw.csv", index=False)
    return adv


def shift_correlation(adv, rps):
    path = TAB_DIR / "loso_per_source_long.csv"
    if not path.exists():
        return
    per = pd.read_csv(path)
    rows, long = [], []
    for m in MAIN_MODELS + ["ALL"]:
        d = []
        for s in BOT_SOURCES:
            sel = per[(per.heldout == s) & ((per.model == m) if m != "ALL" else True)]
            r_ = rps[(rps.source == s) & ((rps.model == m) if m != "ALL" else rps.model.isin(MAIN_MODELS))]
            if sel.empty or r_.empty:
                continue
            drop = r_["rate"].mean() - sel["recall_loso"].mean()
            a = adv.loc[adv.source == s].iloc[0]
            d.append((s, drop, a["adv_auc_meta"], a["adv_auc_text"]))
            long.append({"model": m, "source": s, "drop": drop,
                         "adv_auc_meta": a["adv_auc_meta"], "adv_auc_text": a["adv_auc_text"]})
        if len(d) >= 4:
            dd = pd.DataFrame(d, columns=["s", "drop", "meta", "text"])
            rm, pm_ = spearmanr(dd["meta"], dd["drop"])
            rt, pt_ = spearmanr(dd["text"], dd["drop"])
            rows.append({"Model": disp(m) if m != "ALL" else "All models (avg)",
                         "n sources": len(dd), "Spearman (meta-AUC vs drop)": round(rm, 3),
                         "p (meta)": round(pm_, 3), "Spearman (text-AUC vs drop)": round(rt, 3),
                         "p (text)": round(pt_, 3)})
    pd.DataFrame(long).to_csv(TAB_DIR / "shift_vs_drop_long.csv", index=False)
    save_table(pd.DataFrame(rows), "table_shift_correlation",
               "Does measurable source shift predict the drop from random-split to held-out recall?")


def xgb_importance(df):
    import xgboost as xgb
    train, val, test = split_data(df, SPLIT_SEEDS[0])
    p, info, clf, imp = run_xgb(train, val, test, INIT_SEEDS[0], return_model=True)
    X = imp.transform(test[BASE_NUMERIC_FEATURES])
    contrib = clf.get_booster().predict(xgb.DMatrix(X, feature_names=None), pred_contribs=True)[:, :-1]
    imp_df = pd.DataFrame({"feature": BASE_NUMERIC_FEATURES,
                           "mean_abs_shap": np.abs(contrib).mean(0)}).sort_values("mean_abs_shap", ascending=False)
    imp_df.to_csv(TAB_DIR / "xgb_shap_importance.csv", index=False)
    np.save(OUT / "xgb_shap_values.npy", contrib)
    pd.DataFrame(X, columns=BASE_NUMERIC_FEATURES).to_csv(OUT / "xgb_shap_features.csv", index=False)
    print("\n--- XGBoost mean |SHAP| ---\n", imp_df.to_string(index=False))


def complexity_table(res):
    g = res[res.model.isin(RANDOM_MODELS)].groupby("model").agg(
        n_params=("n_params", "mean"), accuracy=("accuracy", "mean"), roc_auc=("roc_auc", "mean"),
        seconds=("seconds", "mean") if "seconds" in res.columns else ("accuracy", "size")).reset_index()
    g["Model"] = g["model"].map(disp)
    g.round(4).to_csv(TAB_DIR / "complexity_vs_performance.csv", index=False)


def analyze():
    df, text_col = load_dataset()
    res = pd.read_csv(OUT / "results_random.csv") if (OUT / "results_random.csv").exists() else pd.DataFrame()
    resl = pd.read_csv(OUT / "results_loso.csv") if (OUT / "results_loso.csv").exists() else pd.DataFrame()
    if res.empty:
        raise SystemExit("No results found. Run --stage train first.")
    table_main(res, df)
    table_variance(res)
    rps = random_per_source(res)
    stats_tests(res)
    loso_tables(resl, rps)
    complexity_table(res)
    adv = source_diagnostics(df, text_col)
    shift_correlation(adv, rps)
    xgb_importance(df)
    # class/source counts for Fig. 1 / Table of the cohort
    cohort = df.groupby("_source_file").agg(n=("_row_id", "size"), label=("_label", "first")).reset_index()
    cohort.to_csv(TAB_DIR / "cohort_counts.csv", index=False)


# ============================================================
# 8. FIGURES
# ============================================================

def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    mpl.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
                         "axes.titlesize": 10, "axes.titleweight": "bold"})

    def save(fig, name):
        fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
        fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        print("saved", name)

    res = pd.read_csv(OUT / "results_random.csv")
    split, init = SPLIT_SEEDS[0], INIT_SEEDS[0]
    df, text_col = load_dataset()

    # ---- Fig 1: cohort composition
    cnt = df.groupby("_source_file").size().reindex(EXPECTED_FILES)
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    cols = ["#0072B2" if f == "genuine.csv" else "#D55E00" for f in cnt.index]
    bars = ax.bar([SHORT[f] for f in cnt.index], cnt.values, color=cols, width=0.65)
    for b, v in zip(bars, cnt.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Accounts"); ax.set_title(f"Cohort by source (N = {len(df):,})")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#0072B2"), plt.Rectangle((0, 0), 1, 1, color="#D55E00")],
              labels=["Genuine", "Bot"], frameon=False)
    save(fig, "fig01_cohort")

    # ---- Fig 2: Spearman correlation of metadata (training split)
    train, _, _ = split_data(df, split)
    corr = train[BASE_NUMERIC_FEATURES].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_yticks(range(len(corr)))
    lab = [c.replace("_count", "").replace("_", " ") for c in corr.columns]
    ax.set_xticklabels(lab, rotation=40, ha="right"); ax.set_yticklabels(lab)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(corr.values[i, j]) > 0.6 else "black")
    ax.grid(False); fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman ρ")
    ax.set_title("Metadata correlations (training split)")
    save(fig, "fig02_correlation")

    # ---- dot plot helper (mean + 95% CI + individual runs)
    def dotplot(models, metrics, fname, title):
        metrics = [m for m in metrics]
        fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics), 0.55 * len(models) + 1.3),
                                 sharey=True)
        axes = np.atleast_1d(axes)
        names = {"accuracy": "Accuracy", "roc_auc": "ROC-AUC", "f1_bot": "Bot-F1",
                 "balanced_accuracy": "Balanced accuracy", "macro_f1": "Macro-F1"}
        for ax, met in zip(axes, metrics):
            for k, m in enumerate(models):
                g = res[res.model == m][met].values
                if len(g) == 0:
                    continue
                mu, lo, hi = mean_ci(g)
                ax.scatter(g, np.full(len(g), k) + np.linspace(-.12, .12, len(g)), s=10,
                           color=col_of(m), alpha=.35, linewidths=0)
                ax.plot([lo, hi], [k, k], color=col_of(m), lw=2)
                ax.scatter([mu], [k], s=55, color=col_of(m), marker=MARKERS[base_of(m)],
                           edgecolor="white", linewidth=.8, zorder=3,
                           facecolors=col_of(m) if not m.endswith("_log") else "white")
                ax.annotate(f"{mu:.3f}", (hi, k), xytext=(5, 0), textcoords="offset points",
                            va="center", fontsize=7.5)
            ax.set_yticks(range(len(models))); ax.set_yticklabels([disp(m) for m in models])
            ax.set_xlabel(names.get(met, met)); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
            ax.margins(x=0.12)
        fig.suptitle(title, y=1.02, fontsize=10, fontweight="bold")
        fig.text(0.5, -0.04, "Dot = mean, bar = 95% t-interval over runs, small dots = individual runs",
                 ha="center", fontsize=7.5, color="#555")
        save(fig, fname)

    avail = [m for m in MAIN_MODELS if m in res.model.unique()]
    dotplot(avail, ["accuracy", "roc_auc", "f1_bot"], "fig03_performance_dotplot",
            "Performance on the random stratified split")
    # ---- log1p preprocessing control
    ctl = [m for m in ["metadata_only", "metadata_only_log", "concatenation", "concatenation_log",
                       "gated_fusion", "gated_fusion_log", "xgboost"] if m in res.model.unique()]
    dotplot(ctl, ["accuracy", "roc_auc"], "fig04_log_transform_control",
            "Does log1p preprocessing close the neural-vs-XGBoost gap?")

    # ---- Fig 5/6: ROC and PR (first split / first init)
    P = {m: pd.read_csv(rpath(m, split, init)) for m in avail if rpath(m, split, init).exists()}
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9))
    for m, p in P.items():
        f, t_, _ = roc_curve(p.y_true, p.prob)
        for ax in axes:
            ax.plot(f, t_, color=col_of(m), lw=1.6, label=f"{disp(m)} ({roc_auc_score(p.y_true, p.prob):.3f})")
    axes[0].plot([0, 1], [0, 1], color="#999", lw=.8, ls="--")
    axes[0].set_title("ROC (full)"); axes[1].set_xlim(0, .1); axes[1].set_ylim(.9, 1.003)
    axes[1].set_title("ROC (zoom: FPR ≤ 0.10)")
    for ax in axes:
        ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right", title=f"AUC (split {split}, seed {init})",
                   title_fontsize=7.5)
    save(fig, "fig05_roc")

    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    for m, p in P.items():
        pr, rc, _ = precision_recall_curve(p.y_true, p.prob)
        ax.plot(rc, pr, color=col_of(m), lw=1.6,
                label=f"{disp(m)} (AP {average_precision_score(p.y_true, p.prob):.3f})")
    ax.set_xlabel("Recall (bot)"); ax.set_ylabel("Precision (bot)"); ax.set_ylim(.5, 1.01)
    ax.set_title("Precision–recall"); ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    save(fig, "fig06_pr")

    # ---- Fig 7: reliability diagrams
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.8), sharex=True, sharey=True)
    for ax, m in zip(axes.ravel(), avail):
        if m not in P:
            continue
        p = P[m]
        fr, mp = calibration_curve(p.y_true, p.prob, n_bins=10, strategy="uniform")
        ax.plot([0, 1], [0, 1], color="#999", lw=.8, ls="--")
        ax.plot(mp, fr, marker=MARKERS[m], color=col_of(m), lw=1.5, ms=5)
        ax.set_title(f"{disp(m)}\nECE {ece_score(p.y_true.values, p.prob.values):.3f}  "
                     f"Brier {brier_score_loss(p.y_true, p.prob):.3f}", fontsize=8.5)
    for ax in axes[1]:
        ax.set_xlabel("Mean predicted probability")
    for ax in axes[:, 0]:
        ax.set_ylabel("Observed bot fraction")
    save(fig, "fig07_reliability")

    # ---- Fig 8: confusion matrices
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    for ax, m in zip(axes.ravel(), avail):
        if m not in P:
            continue
        p = P[m]
        cm = confusion_matrix(p.y_true, (p.prob >= .5).astype(int), labels=[0, 1])
        nrm = cm / cm.sum(1, keepdims=True)
        ax.imshow(nrm, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({nrm[i, j]:.1%})", ha="center", va="center",
                        color="white" if nrm[i, j] > .5 else "black", fontsize=8.5)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Genuine", "Bot"]); ax.set_yticklabels(["Genuine", "Bot"])
        ax.set_title(disp(m), fontsize=9); ax.grid(False)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.tight_layout()
    save(fig, "fig08_confusion")

    # ---- LOSO figures
    lp = TAB_DIR / "loso_per_source_long.csv"
    rp = TAB_DIR / "random_per_source.csv"
    if lp.exists() and rp.exists():
        per, rps = pd.read_csv(lp), pd.read_csv(rp)
        srcs = BOT_SOURCES
        # Fig 9: dumbbell random vs LOSO
        fig, axes = plt.subplots(2, 3, figsize=(10, 6.2), sharex=True, sharey=True)
        for ax, m in zip(axes.ravel(), MAIN_MODELS):
            for k, s in enumerate(srcs):
                r = rps[(rps.model == m) & (rps.source == s)]["rate"]
                l = per[(per.model == m) & (per.heldout == s)]["recall_loso"]
                if r.empty or l.empty:
                    continue
                ax.plot([l.iloc[0], r.iloc[0]], [k, k], color="#BBB", lw=2, zorder=1)
                ax.scatter(r.iloc[0], k, s=45, color="#0072B2", zorder=3, label="Random split")
                ax.scatter(l.iloc[0], k, s=45, color="#D55E00", marker="D", zorder=3, label="Source held out")
            ax.set_yticks(range(len(srcs))); ax.set_yticklabels([SHORT[s] for s in srcs])
            ax.set_title(disp(m), fontsize=9); ax.set_xlim(-.03, 1.03); ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
        for ax in axes[1]:
            ax.set_xlabel("Recall on bot source")
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(.5, 1.03))
        fig.tight_layout()
        save(fig, "fig09_random_vs_heldout_dumbbell")

        # Fig 10: LOSO heatmap (recall) + FPR column
        piv = per.pivot(index="model", columns="heldout", values="recall_loso").reindex(MAIN_MODELS)[srcs]
        fpr = per.groupby("model")["fpr_genuine"].mean().reindex(MAIN_MODELS)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.6), gridspec_kw={"width_ratios": [7, 1.1]})
        im = a1.imshow(piv.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        a1.set_xticks(range(len(srcs))); a1.set_xticklabels([SHORT[s] for s in srcs])
        a1.set_yticks(range(len(MAIN_MODELS))); a1.set_yticklabels([disp(m) for m in MAIN_MODELS])
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                a1.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v < .6 else "black", fontsize=8.5)
        a1.set_title("Recall on held-out bot source"); a1.grid(False)
        a2.imshow(fpr.values.reshape(-1, 1), cmap="Reds", vmin=0, vmax=max(.2, np.nanmax(fpr.values)), aspect="auto")
        for i, v in enumerate(fpr.values):
            a2.text(0, i, f"{v:.3f}", ha="center", va="center", fontsize=8.5)
        a2.set_xticks([0]); a2.set_xticklabels(["FPR\n(genuine)"]); a2.set_yticks([]); a2.grid(False)
        a2.set_title("Genuine test", fontsize=9)
        fig.colorbar(im, ax=[a1], shrink=.85, label="Recall", pad=.02)
        save(fig, "fig10_loso_heatmap")

        # Fig 11: summary dumbbell per model (mean random vs mean LOSO)
        fig, ax = plt.subplots(figsize=(5.6, 3.3))
        for k, m in enumerate(MAIN_MODELS):
            r = rps[(rps.model == m) & (rps.kind == "recall")]["rate"].mean()
            l = per[per.model == m]["recall_loso"].mean()
            ax.plot([l, r], [k, k], color="#BBB", lw=2.5, zorder=1)
            ax.scatter(r, k, s=55, color="#0072B2", zorder=3, label="Random split")
            ax.scatter(l, k, s=55, color="#D55E00", marker="D", zorder=3, label="Source held out")
            ax.annotate(f"−{r - l:.2f}", ((r + l) / 2, k), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=8)
        ax.set_yticks(range(len(MAIN_MODELS))); ax.set_yticklabels([disp(m) for m in MAIN_MODELS])
        ax.invert_yaxis(); ax.set_xlabel("Mean bot recall across 7 sources"); ax.grid(axis="y", visible=False)
        h, l = ax.get_legend_handles_labels()
        ax.legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), frameon=False, loc="lower left")
        ax.set_title("Generalisation gap: random split vs held-out source")
        save(fig, "fig11_generalisation_gap")

    # ---- Fig 12: complexity vs performance
    cp = TAB_DIR / "complexity_vs_performance.csv"
    if cp.exists():
        c = pd.read_csv(cp)
        c = c[~c.model.str.endswith("_log")]
        fig, ax = plt.subplots(figsize=(5.8, 3.8))
        for r in c.itertuples():
            ax.scatter(r.n_params, r.accuracy, s=70, color=col_of(r.model), marker=MARKERS[base_of(r.model)],
                       edgecolor="white", zorder=3)
            ax.annotate(disp(r.model), (r.n_params, r.accuracy), xytext=(6, 4), textcoords="offset points", fontsize=7.5)
        ax.set_xscale("log"); ax.set_xlabel("Trainable parameters (XGBoost: total tree nodes)")
        ax.set_ylabel("Accuracy (mean over runs)"); ax.set_title("Model complexity vs. accuracy")
        ax.margins(x=.25)
        save(fig, "fig12_complexity_vs_accuracy")

    # ---- Fig 13: forest plot of paired bootstrap differences
    sp = TAB_DIR / "stats_pairwise_full.csv"
    if sp.exists():
        s = pd.read_csv(sp)
        if len(s):
            fig, ax = plt.subplots(figsize=(6.8, 0.38 * len(s) + 1.2))
            for k, r in enumerate(s.itertuples()):
                sig = r.p_mcnemar_holm < .05
                ax.plot([r._5, r._6], [k, k], color="#0072B2" if sig else "#888", lw=2)
                ax.scatter(r.dAcc, k, s=40, color="#0072B2" if sig else "#888", zorder=3,
                           marker="o" if sig else "s")
            ax.axvline(0, color="#333", lw=.8)
            ax.set_yticks(range(len(s))); ax.set_yticklabels(s.Comparison, fontsize=7.5); ax.invert_yaxis()
            ax.set_xlabel("Accuracy difference (A − B), 95% paired-bootstrap CI")
            ax.set_title("Paired comparisons (blue circle = McNemar-Holm p < 0.05)")
            ax.grid(axis="y", visible=False)
            save(fig, "fig13_paired_differences")

    # ---- Fig 14: shift vs drop
    sd = TAB_DIR / "shift_vs_drop_long.csv"
    if sd.exists():
        d = pd.read_csv(sd)
        d = d[d.model == "ALL"]
        if len(d) >= 4:
            fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), sharey=True)
            for ax, c, ttl in zip(axes, ["adv_auc_meta", "adv_auc_text"],
                                  ["Metadata distinguishability", "Bio-text distinguishability"]):
                ax.scatter(d[c], d["drop"], s=50, color="#0072B2", zorder=3)
                for r in d.itertuples():
                    ax.annotate(SHORT[r.source], (getattr(r, c), r.drop), xytext=(5, 4),
                                textcoords="offset points", fontsize=8)
                rho, pv = spearmanr(d[c], d["drop"])
                ax.set_title(f"{ttl}\nSpearman ρ = {rho:.2f} (p = {pv:.2f})", fontsize=9)
                ax.set_xlabel("Adversarial-validation AUC (source vs rest)")
            axes[0].set_ylabel("Recall drop: random → held-out (avg. models)")
            save(fig, "fig14_shift_vs_drop")

    # ---- Fig 15: XGBoost SHAP importance
    sh = TAB_DIR / "xgb_shap_importance.csv"
    if sh.exists():
        s = pd.read_csv(sh).sort_values("mean_abs_shap")
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.barh(s.feature.str.replace("_count", "").str.replace("_", " "), s.mean_abs_shap, color="#333333", height=.6)
        ax.set_xlabel("Mean |SHAP| (log-odds)"); ax.set_title("XGBoost feature importance"); ax.grid(axis="y", visible=False)
        save(fig, "fig15_xgb_shap")

    # ---- Fig 16: source identifiability confusion (metadata, 8-way)
    # (kept as table; see table_source_identifiability.csv)


# ============================================================
# 9. MAIN
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "train", "analyze", "figures", "random", "loso"])
    a = ap.parse_args()
    print(f"QUICK={QUICK}  OUT={OUT.resolve()}  splits={SPLIT_SEEDS} inits={INIT_SEEDS}")
    if a.stage in ("all", "train", "random", "loso"):
        need_tf()
        print("TensorFlow", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))
        df, text_col = load_dataset()
        if a.stage in ("all", "train", "random"):
            run_random(df, text_col)
        if a.stage in ("all", "train", "loso"):
            run_loso(df, text_col)
    if a.stage in ("all", "analyze"):
        analyze()
    if a.stage in ("all", "figures"):
        figures()
    print("\nDONE. Tables:", TAB_DIR.resolve(), "\n      Figures:", FIG_DIR.resolve())


if __name__ == "__main__":
    main()
