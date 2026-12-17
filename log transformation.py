#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Option B: Run missing experiments
1. Evaluate log-transformed models under Leave-One-Source-Out (LOSO)
2. Evaluate XGBoost on Metadata + Text Embeddings (Random Split & LOSO)
"""
import os
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from pathlib import Path
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, f1_score

# Import utilities from your pipeline
import bot_pipeline_full_1 as pipe

OUT = pipe.OUT
TAB_DIR = pipe.TAB_DIR
PRED_DIR = pipe.PRED_DIR
df, text_col = pipe.load_dataset()

print("="*60)
print("EXPERIMENT 1: RUNNING LOG-TRANSFORMED MODELS UNDER LOSO")
print("="*60)

res_loso_path = OUT / "results_loso.csv"
loso_log_models = ["metadata_only_log", "concatenation_log", "gated_fusion_log"]

for held in pipe.BOT_SOURCES:
    train, val, test = pipe.loso_split(df, held, pipe.LOSO_SPLIT_SEED)
    arrays_log = None
    
    for m in loso_log_models:
        base_m = pipe.base_of(m)
        for i in pipe.LOSO_INIT_SEEDS:
            pred_file = PRED_DIR / f"loso_{pipe.SHORT[held]}_{m}_init{i}.csv"
            if pred_file.exists():
                print(f"Skipping {m} held={pipe.SHORT[held]} init={i} (already completed)")
                continue

            if arrays_log is None:
                print(f"\n--- LOSO held-out = {held} (Log Models) ---")
                arrays_log = pipe.prepare(train, val, test, text_col, log_counts=True)

            t0 = time.time()
            p, info = pipe.run_neural(base_m, arrays_log, i)
            y = arrays_log["yte"]
            
            pd.DataFrame({
                "row_id": test["_row_id"],
                "source": test["_source_file"],
                "y_true": y,
                "prob": p
            }).to_csv(pred_file, index=False)
            
            met = pipe.compute_metrics(y, p)
            key = ["model", "heldout", "init_seed"]
            pipe.upsert_row(res_loso_path, {
                "experiment": "loso",
                "model": m,
                "heldout": held,
                "init_seed": i,
                "n_heldout": int((test["_source_file"] == held).sum()),
                "n_genuine_test": int((test["_label"] == 0).sum()),
                "fpr_genuine": 1 - met["specificity"],
                **met, **info,
                "seconds": round(time.time() - t0, 1)
            }, key)
            print(f"{m:24s} held={pipe.SHORT[held]:3s} init={i} recall={met['recall_bot']:.3f} "
                  f"FPR={1-met['specificity']:.3f} AUC={met['roc_auc']:.3f} ({time.time()-t0:.1f}s)")

print("\n" + "="*60)
print("EXPERIMENT 2: RUNNING XGBOOST (METADATA + TEXT EMBEDDINGS)")
print("="*60)

# Helper function to extract pooled text embeddings from trained text-only models
def extract_text_embeddings(model_neural, arr):
    # Keras 3 compatible input access
    submodel = pipe.tf.keras.Model(
        inputs=model_neural.input,
        outputs=model_neural.get_layer("text_projection").output
    )
    tr_emb = submodel.predict(arr["Xtr_text"], batch_size=256, verbose=0)
    va_emb = submodel.predict(arr["Xva_text"], batch_size=256, verbose=0)
    te_emb = submodel.predict(arr["Xte_text"], batch_size=256, verbose=0)
    return tr_emb, va_emb, te_emb

# 2A. Random splits for XGBoost (Metadata + Text)
res_rand_path = OUT / "results_random.csv"
for s in pipe.SPLIT_SEEDS:
    train, val, test = pipe.split_data(df, s)
    arr = pipe.prepare(train, val, test, text_col, log_counts=False)
    
    pipe.set_seed(s)
    text_model = pipe.build_model("text_only", arr["vocab_size"])
    text_model.compile(optimizer=pipe.tf.keras.optimizers.Adam(pipe.LEARNING_RATE), loss="binary_crossentropy")
    text_model.fit(arr["Xtr_text"], arr["ytr"], validation_data=(arr["Xva_text"], arr["yva"]),
                   epochs=pipe.MAX_EPOCHS, batch_size=pipe.BATCH_SIZE, verbose=0,
                   callbacks=[pipe.tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=pipe.PATIENCE, restore_best_weights=True)])
    
    tr_emb, va_emb, te_emb = extract_text_embeddings(text_model, arr)
    
    # Combine 6 metadata attributes + 128 text embedding features
    X_tr_combo = np.hstack([arr["Xtr_num"], tr_emb])
    X_va_combo = np.hstack([arr["Xva_num"], va_emb])
    X_te_combo = np.hstack([arr["Xte_num"], te_emb])
    
    for i in pipe.INIT_SEEDS:
        t0 = time.time()
        clf = xgb.XGBClassifier(**pipe.XGB_PARAMS, eval_metric="logloss",
                                early_stopping_rounds=pipe.XGB_EARLY_STOP,
                                random_state=i, n_jobs=-1, tree_method="hist")
        clf.fit(X_tr_combo, arr["ytr"], eval_set=[(X_va_combo, arr["yva"])], verbose=False)
        p = clf.predict_proba(X_te_combo)[:, 1]
        
        pred_file = PRED_DIR / f"random_xgboost_multimodal_split{s}_init{i}.csv"
        pd.DataFrame({
            "row_id": test["_row_id"], "source": test["_source_file"],
            "y_true": arr["yte"], "prob": p
        }).to_csv(pred_file, index=False)
        
        met = pipe.compute_metrics(arr["yte"], p)
        info = {"best_epoch": int(clf.best_iteration + 1), "n_params": int(len(clf.get_booster().trees_to_dataframe()))}
        pipe.upsert_row(res_rand_path, {
            "experiment": "random", "model": "xgboost_multimodal",
            "split_seed": s, "init_seed": i, **met, **info,
            "seconds": round(time.time() - t0, 1)
        }, ["model", "split_seed", "init_seed"])
        print(f"XGBoost (Meta+Text) split={s} init={i} acc={met['accuracy']:.4f} "
              f"auc={met['roc_auc']:.4f} f1={met['f1_bot']:.4f} ({time.time()-t0:.1f}s)")

print("\n" + "="*60)
print("RE-GENERATING ALL FINAL TABLES AND FIGURES")
print("="*60)
pipe.analyze()
pipe.figures()
print("\nALL OPTION B RUNS COMPLETED SUCCESSFULLY!")