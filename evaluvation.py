#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
option_c_extra.py - the extra experiments that close the gaps a reviewer would raise.

Needs: bot_pipeline_full_1.py and bot_io.py in the same folder, plus the 8 Cresci-2017 CSVs.

  EXPERIMENTS (--exps a,b,c ; default "crossdata,attnlog")
    crossdata  Train on Cresci-2017, test on an INDEPENDENT dataset (and the reverse).
               Needs EXT_PATH (see README_option_c.md).        <- the most valuable one
    attnlog    Attention + log1p on random splits and LOSO (the missing model).
    slow       Fusion models retrained with a slow learning rate / longer patience
               (tests the "fusion models stop after 1 epoch / undertrained" objection).
    tabular    More tabular baselines (LightGBM, RF, logistic regression, class-balanced
               XGBoost, XGBoost + bio features) on random splits AND LOSO.
    textenc    XGBoost + TF-IDF/SVD bio features (and SBERT if SBERT=1) on random splits + LOSO.
    summarize  Rebuild the summary tables only (also runs automatically at the end).

  ENVIRONMENT (all optional)
    DATA_DIR      folder with the 8 Cresci CSVs            (default ./data)
    OUTPUT_DIR    results folder                           (default ./results_extra)
    QUICK=1       tiny smoke test
    EXT_PATH      external dataset file (csv/tsv/json/jsonl)
    EXT_LABELS    optional separate label file (id,label)
    EXT_LABEL_COL label column name if not auto-detected
    EXT_BOT_VALUES  comma list of label values meaning "bot" (everything else = human)
    EXT_NAME      short name used in the tables             (default external)
    EXT_MAX       cap on external rows, stratified           (default 30000)
    CD_DIRS       cresci2ext,ext2cresci                      (default both)
    SBERT=1       also run xgboost_sbert (needs sentence-transformers)

  Resumable: re-run the same command and finished runs are skipped.
"""
import os
os.environ.setdefault("OUTPUT_DIR", "./results_extra")

import argparse
import contextlib
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import roc_curve

warnings.filterwarnings("ignore")
import bot_io
import bot_pipeline_full_1 as pipe

OUT, PRED_DIR = pipe.OUT, pipe.PRED_DIR
QUICK = pipe.QUICK
TABX = OUT / "tables_extra"
TABX.mkdir(exist_ok=True)
META = pipe.BASE_NUMERIC_FEATURES
COUNTS = pipe.COUNT_COLS

NEURAL_BASES = ["text_only", "metadata_only", "concatenation", "cross_modal_attention", "gated_fusion"]
TAB_NAMES = ["xgboost", "xgboost_balanced", "logreg_log", "rf", "lightgbm",
             "xgboost_biofeat", "xgboost_tfidf", "xgboost_sbert"]
CD_NEURAL = NEURAL_BASES + [f"{m}_log" for m in ["metadata_only", "concatenation",
                                                  "cross_modal_attention", "gated_fusion"]]
CD_TAB = ["xgboost", "xgboost_balanced", "logreg_log", "rf", "lightgbm", "xgboost_biofeat",
          "xgboost_tfidf"] + (["xgboost_sbert"] if os.environ.get("SBERT") == "1" else [])


# ---------------------------------------------------------------- tabular family
def _xgb(Xtr, ytr, Xva, yva, Xte, seed, w=None):
    import xgboost as xgb
    clf = xgb.XGBClassifier(**pipe.XGB_PARAMS, eval_metric="logloss",
                            early_stopping_rounds=pipe.XGB_EARLY_STOP,
                            random_state=seed, n_jobs=-1, tree_method="hist")
    clf.fit(Xtr, ytr, sample_weight=w, eval_set=[(Xva, yva)], verbose=False)
    return clf.predict_proba(Xte)[:, 1], {
        "best_epoch": int(clf.best_iteration + 1),
        "n_params": int(len(clf.get_booster().trees_to_dataframe()))}


def _meta(d, log=False):
    X = d[META].copy()
    if log:
        X[COUNTS] = np.log1p(X[COUNTS].clip(lower=0))
    return X


_SBERT = {}


def _sbert_embed(texts):
    from sentence_transformers import SentenceTransformer
    if "m" not in _SBERT:
        _SBERT["m"] = SentenceTransformer(os.environ.get(
            "SBERT_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"))
        _SBERT["cache"] = {}
    cache = _SBERT["cache"]
    new = [t for t in dict.fromkeys(texts) if t not in cache]
    if new:
        emb = _SBERT["m"].encode(new, batch_size=128, show_progress_bar=False)
        cache.update(dict(zip(new, emb)))
    return np.vstack([cache[t] for t in texts])


def run_tab(name, ctx, seed):
    tr, va, te, tc = ctx.train, ctx.val, ctx.test, ctx.text_col
    ytr, yva = tr["_label"].to_numpy(), va["_label"].to_numpy()
    if name == "xgboost":
        return pipe.run_xgb(tr, va, te, seed)
    imp = SimpleImputer(strategy="median")
    if name == "xgboost_balanced":
        Xtr = imp.fit_transform(_meta(tr)); Xva = imp.transform(_meta(va)); Xte = imp.transform(_meta(te))
        return _xgb(Xtr, ytr, Xva, yva, Xte, seed, w=compute_sample_weight("balanced", ytr))
    if name == "logreg_log":
        Xtr = imp.fit_transform(_meta(tr, True)); sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=3000, C=1.0, random_state=seed).fit(sc.transform(Xtr), ytr)
        p = clf.predict_proba(sc.transform(imp.transform(_meta(te, True))))[:, 1]
        return p, {"best_epoch": 0, "n_params": len(META) + 1}
    if name == "rf":
        Xtr = imp.fit_transform(_meta(tr))
        clf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, n_jobs=-1,
                                     random_state=seed).fit(Xtr, ytr)
        return (clf.predict_proba(imp.transform(_meta(te)))[:, 1],
                {"best_epoch": 0, "n_params": int(sum(e.tree_.node_count for e in clf.estimators_))})
    if name == "lightgbm":
        import lightgbm as lgb
        Xtr = imp.fit_transform(_meta(tr)); Xva = imp.transform(_meta(va)); Xte = imp.transform(_meta(te))
        clf = lgb.LGBMClassifier(n_estimators=700, learning_rate=0.04, max_depth=5, num_leaves=31,
                                 subsample=0.9, subsample_freq=1, colsample_bytree=0.9,
                                 random_state=seed, verbose=-1, n_jobs=-1)
        clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(pipe.XGB_EARLY_STOP, verbose=False)])
        return clf.predict_proba(Xte)[:, 1], {"best_epoch": int(clf.best_iteration_ or 0),
                                              "n_params": int(clf.booster_.num_trees())}
    if name in ("xgboost_biofeat", "xgboost_tfidf", "xgboost_sbert"):
        base = lambda d: np.hstack([_meta(d).to_numpy(), bot_io.bio_feats(d[tc]).to_numpy()])
        Btr = base(tr); Bva = base(va); Bte = base(te)
        imp = SimpleImputer(strategy="median").fit(Btr)
        Btr, Bva, Bte = imp.transform(Btr), imp.transform(Bva), imp.transform(Bte)
        if name == "xgboost_tfidf":
            vec = TfidfVectorizer(min_df=3, max_features=20000, ngram_range=(1, 2),
                                  sublinear_tf=True).fit(tr[tc].astype(str))
            Ttr = vec.transform(tr[tc].astype(str))
            k = max(2, min(64, Ttr.shape[1] - 1))
            svd = TruncatedSVD(n_components=k, random_state=seed).fit(Ttr)
            f = lambda d: svd.transform(vec.transform(d[tc].astype(str)))
            Btr, Bva, Bte = np.hstack([Btr, f(tr)]), np.hstack([Bva, f(va)]), np.hstack([Bte, f(te)])
        elif name == "xgboost_sbert":
            Etr = _sbert_embed(tr[tc].astype(str).tolist())
            pca = PCA(n_components=32, random_state=seed).fit(Etr)
            f = lambda d: pca.transform(_sbert_embed(d[tc].astype(str).tolist()))
            Btr, Bva, Bte = np.hstack([Btr, f(tr)]), np.hstack([Bva, f(va)]), np.hstack([Bte, f(te)])
        return _xgb(Btr, ytr, Bva, yva, Bte, seed)
    raise ValueError(name)


# ---------------------------------------------------------------- generic model dispatcher
class Ctx:
    def __init__(self, train, val, test, text_col):
        self.train, self.val, self.test, self.text_col = train, val, test, text_col
        self._arr = {}

    def arrays(self, log):
        if log not in self._arr:
            self._arr[log] = pipe.prepare(self.train, self.val, self.test, self.text_col, log)
        return self._arr[log]


@contextlib.contextmanager
def slow_cfg():
    old = (pipe.LEARNING_RATE, pipe.PATIENCE, pipe.MAX_EPOCHS)
    pipe.LEARNING_RATE, pipe.PATIENCE = 2e-4, 8
    pipe.MAX_EPOCHS = 4 if QUICK else 60
    try:
        yield
    finally:
        pipe.LEARNING_RATE, pipe.PATIENCE, pipe.MAX_EPOCHS = old


def predict(name, ctx, seed):
    slow = name.endswith("_slow")
    base = name[:-5] if slow else name
    if base in TAB_NAMES:
        return run_tab(base, ctx, seed)
    a = ctx.arrays(base.endswith("_log"))
    if slow:
        with slow_cfg():
            return pipe.run_neural(pipe.base_of(base), a, seed)
    return pipe.run_neural(pipe.base_of(base), a, seed)


def usable(name):
    if name == "lightgbm":
        try:
            import lightgbm  # noqa
        except ImportError:
            print("  [skip] lightgbm not installed (pip install lightgbm)"); return False
    if name == "xgboost_sbert":
        try:
            import sentence_transformers  # noqa
        except ImportError:
            print("  [skip] sentence-transformers not installed"); return False
    return True


def safe_predict(name, ctx, seed):
    try:
        return predict(name, ctx, seed)
    except Exception as e:      # keep going if one model fails
        print(f"  [FAILED] {name}: {type(e).__name__}: {e}")
        return None


def met_extra(y, p):
    y = np.asarray(y).astype(int)
    m = pipe.compute_metrics(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    m["fpr"] = 1 - m["specificity"]
    m["tpr_at_fpr5"] = float(np.interp(0.05, fpr, tpr))
    m["prevalence"] = float(y.mean()); m["n"] = int(len(y))
    return m


# ---------------------------------------------------------------- random / LOSO evaluators
def eval_random(names, df, text_col, res_name):
    res = OUT / res_name
    key = ["model", "split_seed", "init_seed"]
    for s in pipe.SPLIT_SEEDS:
        train, val, test = pipe.split_data(df, s)
        ctx = Ctx(train, val, test, text_col)
        for name in names:
            if not usable(name):
                continue
            for i in pipe.INIT_SEEDS:
                pf = pipe.rpath(name, s, i)
                if pf.exists():
                    continue
                t0 = time.time()
                r = safe_predict(name, ctx, i)
                if r is None:
                    continue
                p, info = r
                y = test["_label"].to_numpy()
                pd.DataFrame({"row_id": test["_row_id"], "source": test["_source_file"],
                              "y_true": y, "prob": p}).to_csv(pf, index=False)
                met = pipe.compute_metrics(y, p)
                pipe.upsert_row(res, {"experiment": "random", "model": name, "split_seed": s,
                                      "init_seed": i, **met, **info,
                                      "seconds": round(time.time() - t0, 1)}, key)
                print(f"{name:26s} split={s} init={i} acc={met['accuracy']:.4f} "
                      f"auc={met['roc_auc']:.4f} ({time.time() - t0:.0f}s)")


def eval_loso(names, df, text_col, res_name):
    res = OUT / res_name
    key = ["model", "heldout", "init_seed"]
    for held in pipe.BOT_SOURCES:
        train, val, test = pipe.loso_split(df, held, pipe.LOSO_SPLIT_SEED)
        ctx = Ctx(train, val, test, text_col)
        for name in names:
            if not usable(name):
                continue
            for i in pipe.LOSO_INIT_SEEDS:
                pf = pipe.lpath(name, held, i)
                if pf.exists():
                    continue
                t0 = time.time()
                r = safe_predict(name, ctx, i)
                if r is None:
                    continue
                p, info = r
                y = test["_label"].to_numpy()
                pd.DataFrame({"row_id": test["_row_id"], "source": test["_source_file"],
                              "y_true": y, "prob": p}).to_csv(pf, index=False)
                met = pipe.compute_metrics(y, p)
                pipe.upsert_row(res, {"experiment": "loso", "model": name, "heldout": held,
                                      "init_seed": i,
                                      "n_heldout": int((test["_source_file"] == held).sum()),
                                      "n_genuine_test": int((test["_label"] == 0).sum()),
                                      "fpr_genuine": 1 - met["specificity"], **met, **info,
                                      "seconds": round(time.time() - t0, 1)}, key)
                print(f"{name:26s} held={pipe.SHORT[held]:3s} init={i} "
                      f"recall={met['recall_bot']:.3f} FPR={1 - met['specificity']:.3f} "
                      f"AUC={met['roc_auc']:.3f}")


# ---------------------------------------------------------------- external dataset
def load_external(cresci):
    path = os.environ.get("EXT_PATH")
    if not path:
        raise SystemExit("crossdata needs EXT_PATH=/path/to/external_dataset.(csv|json|jsonl). "
                         "See README_option_c.md.")
    name = os.environ.get("EXT_NAME", "external")
    raw = bot_io.read_any(path)
    labels_df = bot_io.read_any(os.environ["EXT_LABELS"]) if os.environ.get("EXT_LABELS") else None
    ext, audit = bot_io.standardize_profiles(raw, label_col=os.environ.get("EXT_LABEL_COL"),
                                             labels_df=labels_df)
    n_before = len(ext)
    # 1) drop accounts already present in Cresci-2017 (TwiBot-20 re-uses Cresci accounts!)
    idc = pipe.find_column(cresci.columns, pipe.ID_CANDIDATES)
    removed_overlap = 0
    if "id" in ext.columns and idc is not None:
        cres_ids = set(cresci[idc].map(bot_io.norm_id))
        m = ext["id"].isin(cres_ids)
        removed_overlap = int(m.sum())
        ext = ext[~m]
    # 2) drop within-dataset duplicates and exact profile clones of Cresci rows
    key = ["description", "statuses_count", "followers_count", "friends_count"]
    cres_keys = set(map(tuple, cresci[[pipe.find_column(cresci.columns, pipe.TEXT_CANDIDATES)]
                                       + ["statuses_count", "followers_count", "friends_count"]]
                        .astype(str).to_numpy()))
    ext_keys = list(map(tuple, ext[key].astype(str).to_numpy()))
    clone = np.array([k in cres_keys for k in ext_keys])
    removed_clone = int(clone.sum())
    ext = ext[~clone]
    if "id" in ext.columns:
        ext = ext.drop_duplicates("id")
    ext = ext.drop_duplicates(subset=key + ["_label"]).reset_index(drop=True)
    cap = int(os.environ.get("EXT_MAX", "30000"))
    if len(ext) > cap:
        ext = ext.groupby("_label", group_keys=False).apply(
            lambda g: g.sample(int(round(cap * len(g) / len(ext))), random_state=0)).reset_index(drop=True)
    tc = pipe.find_column(cresci.columns, pipe.TEXT_CANDIDATES)
    if tc != "description":
        ext = ext.rename(columns={"description": tc})
    ext["_source_file"] = name
    ext["_row_id"] = np.arange(len(ext)) + 10_000_000
    audit.update({"name": name, "rows_after_label_filter": n_before,
                  "removed_id_overlap_with_cresci": removed_overlap,
                  "removed_profile_clones_of_cresci": removed_clone,
                  "final_rows": int(len(ext)), "bots": int(ext["_label"].sum()),
                  "humans": int((ext["_label"] == 0).sum()),
                  "empty_bio_fraction": float((ext[tc] == "").mean())})
    import json
    json.dump(audit, open(OUT / "external_audit.json", "w"), indent=2, default=str)
    print("EXTERNAL:", json.dumps({k: audit[k] for k in audit if k != "columns_used"}, default=str))
    if ext["_label"].nunique() < 2 or min(ext["_label"].sum(), (ext["_label"] == 0).sum()) < 50:
        raise SystemExit("External dataset needs at least ~50 accounts of each class after cleaning.")
    return ext


def exp_crossdata(df, text_col):
    ext = load_external(df)
    name = os.environ.get("EXT_NAME", "external")
    dirs = os.environ.get("CD_DIRS", "cresci2ext,ext2cresci").split(",")
    names = CD_NEURAL + CD_TAB
    res = OUT / "results_crossdata.csv"
    key = ["direction", "model", "split_seed", "init_seed", "subset"]
    for direction in dirs:
        for s in pipe.SPLIT_SEEDS:
            if direction == "cresci2ext":
                train, val, in_test = pipe.split_data(df, s); out_df = ext
            else:
                train, val, in_test = pipe.split_data(ext, s); out_df = df
            test = pd.concat([in_test.assign(_subset="in_domain"),
                              out_df.assign(_subset="out_of_domain")], ignore_index=True)
            print(f"\n=== {direction} split {s}: train {len(train)} | in-domain test {len(in_test)} "
                  f"| out-of-domain test {len(out_df)} ===")
            ctx = Ctx(train, val, test, text_col)
            sub = test["_subset"].to_numpy()
            y = test["_label"].to_numpy()
            for m in names:
                if not usable(m):
                    continue
                for i in pipe.INIT_SEEDS:
                    pf = PRED_DIR / f"cd_{direction}_{m}_split{s}_init{i}.csv"
                    if pf.exists():
                        continue
                    t0 = time.time()
                    r = safe_predict(m, ctx, i)
                    if r is None:
                        continue
                    p, info = r
                    pd.DataFrame({"row_id": test["_row_id"], "subset": sub, "y_true": y,
                                  "prob": p}).to_csv(pf, index=False)
                    for sname in ("in_domain", "out_of_domain"):
                        k = sub == sname
                        mt = met_extra(y[k], p[k])
                        pipe.upsert_row(res, {"experiment": "crossdata", "external": name,
                                              "direction": direction, "model": m, "split_seed": s,
                                              "init_seed": i, "subset": sname, **mt, **info,
                                              "seconds": round(time.time() - t0, 1)}, key)
                        if sname == "out_of_domain":
                            print(f"{m:26s} {direction} s={s} i={i} OOD: acc={mt['accuracy']:.3f} "
                                  f"auc={mt['roc_auc']:.3f} recall={mt['recall_bot']:.3f} "
                                  f"FPR={mt['fpr']:.3f}")


# ---------------------------------------------------------------- experiment wrappers
def exp_attnlog(df, tc):
    eval_random(["cross_modal_attention_log"], df, tc, "results_random_extra.csv")
    eval_loso(["cross_modal_attention_log"], df, tc, "results_loso_extra.csv")


def exp_slow(df, tc):
    names = [f"{m}_slow" for m in pipe.FUSION_MODELS] + \
            [f"{m}_log_slow" for m in pipe.FUSION_MODELS] + ["metadata_only_slow"]
    eval_random(names, df, tc, "results_random_extra.csv")


def exp_tabular(df, tc):
    names = ["xgboost_balanced", "logreg_log", "rf", "lightgbm", "xgboost_biofeat"]
    eval_random(names, df, tc, "results_random_extra.csv")
    eval_loso(names + ["xgboost"], df, tc, "results_loso_extra.csv")


def exp_textenc(df, tc):
    names = ["xgboost_biofeat", "xgboost_tfidf"] + (["xgboost_sbert"] if os.environ.get("SBERT") == "1" else [])
    eval_random(names, df, tc, "results_random_extra.csv")
    eval_loso(names, df, tc, "results_loso_extra.csv")


# ---------------------------------------------------------------- summaries
def summarize():
    f = OUT / "results_crossdata.csv"
    if f.exists():
        d = pd.read_csv(f)
        cols = ["accuracy", "balanced_accuracy", "roc_auc", "average_precision", "recall_bot",
                "fpr", "tpr_at_fpr5", "f1_bot"]
        g = d.groupby(["direction", "subset", "model"])[cols].agg(["mean", "std"]).round(4)
        g.columns = [f"{a}_{b}" for a, b in g.columns]
        g.reset_index().to_csv(TABX / "crossdata_summary.csv", index=False)
        print("\n== CROSS-DATASET (out_of_domain) ==")
        o = d[d.subset == "out_of_domain"].groupby(["direction", "model"])[cols].mean().round(3)
        print(o.to_string())
    for fn, tag in (("results_random_extra.csv", "random"), ("results_loso_extra.csv", "loso")):
        f = OUT / fn
        if not f.exists():
            continue
        d = pd.read_csv(f)
        if tag == "random":
            g = d.groupby("model")[["accuracy", "balanced_accuracy", "roc_auc", "recall_bot",
                                    "specificity", "best_epoch", "seconds"]].agg(["mean", "std"]).round(4)
        else:
            per = d.groupby(["model", "heldout"])[["recall_bot", "roc_auc", "fpr_genuine"]].mean()
            g = per.groupby("model").mean().round(3)
            per.round(3).reset_index().to_csv(TABX / "loso_extra_per_source.csv", index=False)
        g.to_csv(TABX / f"{tag}_extra_summary.csv")
        print(f"\n== {tag.upper()} (extra models) ==\n{g.to_string()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", default="crossdata,attnlog")
    a = ap.parse_args()
    exps = [e.strip() for e in a.exps.split(",") if e.strip()]
    if "all" in exps:
        exps = ["crossdata", "attnlog", "slow", "tabular", "textenc"]
    print(f"QUICK={QUICK} OUT={OUT.resolve()} exps={exps}")
    if any(e != "summarize" for e in exps):
        pipe.need_tf()
        df, tc = pipe.load_dataset()
        table = {"crossdata": exp_crossdata, "attnlog": exp_attnlog, "slow": exp_slow,
                 "tabular": exp_tabular, "textenc": exp_textenc}
        for e in exps:
            if e in table:
                print(f"\n################ EXPERIMENT: {e} ################")
                table[e](df, tc)
    summarize()
    print("\nDONE. Zip and upload:", OUT.resolve(),
          "(CSV files + tables_extra + external_audit.json; the preds folder is optional)")


if __name__ == "__main__":
    main()
