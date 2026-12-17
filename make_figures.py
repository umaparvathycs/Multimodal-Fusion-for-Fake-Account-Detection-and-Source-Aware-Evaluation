#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_figures.py - only the code that generates the images (extracted from bot_pipeline_full_1.py).

Needs bot_pipeline_full_1.py in the same folder, the 8 Cresci CSVs, and the result files
produced by the train + analyze stages (results_random.csv, tables/*.csv, preds/*.csv).

    python make_figures.py

Figures written to <OUTPUT_DIR>/figures as .png and .pdf:
  fig01_cohort, fig02_correlation, fig03_performance_dotplot, fig04_log_transform_control,
  fig05_roc, fig06_pr, fig07_reliability, fig08_confusion,
  fig09_random_vs_heldout_dumbbell, fig10_loso_heatmap, fig11_generalisation_gap,
  fig12_complexity_vs_accuracy, fig13_paired_differences, fig14_shift_vs_drop, fig15_xgb_shap
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.calibration import calibration_curve
from sklearn.metrics import (roc_auc_score, roc_curve, precision_recall_curve,
                             average_precision_score, brier_score_loss, confusion_matrix)

from bot_pipeline_full_1 import (OUT, FIG_DIR, TAB_DIR, SPLIT_SEEDS, INIT_SEEDS, MAIN_MODELS,
                                 BOT_SOURCES, EXPECTED_FILES, SHORT, BASE_NUMERIC_FEATURES,
                                 MARKERS, disp, base_of, col_of, load_dataset, split_data,
                                 rpath, mean_ci, ece_score)


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    mpl.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 13, "axes.labelsize": 13, "xtick.labelsize": 12,
                         "ytick.labelsize": 12, "legend.fontsize": 11, "figure.titlesize": 15,
                         "lines.markersize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
                         "axes.titlesize": 14, "axes.titleweight": "bold"})

    SIZE_SCALE = 1.3

    def save(fig, name, scale=None):
        # Keep the existing size scaling for the other figures.
        # Figures 3 and 4 set their own larger dimensions in dotplot().
        fig.set_size_inches(fig.get_size_inches() * (SIZE_SCALE if scale is None else scale))

        # PNG is exported at 600 DPI for the two performance dot plots.
        png_dpi = 600 if name in {
            "fig03_performance_dotplot",
            "fig04_log_transform_control"
        } else 300

        fig.savefig(
            FIG_DIR / f"{name}.png",
            dpi=png_dpi,
            bbox_inches="tight"
        )
        # PDF keeps text, lines, and markers as vector elements.
        fig.savefig(
            FIG_DIR / f"{name}.pdf",
            bbox_inches="tight"
        )
        plt.close(fig)
        print("saved", name)

    # Ensure the output directory exists before saving any figures.
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    results_file = OUT / "results_random.csv"
    if not results_file.exists():
        raise FileNotFoundError(
            f"Missing {results_file}. Run the training/analysis pipeline first "
            "so results_random.csv and the supporting tables are created."
        )
    res = pd.read_csv(results_file)
    required_result_columns = {"model", "accuracy", "roc_auc", "f1_bot"}
    missing_result_columns = required_result_columns.difference(res.columns)
    if missing_result_columns:
        raise ValueError(
            "results_random.csv is missing required columns: "
            + ", ".join(sorted(missing_result_columns))
        )
    split, init = SPLIT_SEEDS[0], INIT_SEEDS[0]
    df, text_col = load_dataset()

    # ---- Fig 1: cohort composition
    cnt = df.groupby("_source_file").size().reindex(EXPECTED_FILES)
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    cols = ["#0072B2" if f == "genuine.csv" else "#D55E00" for f in cnt.index]
    bars = ax.bar([SHORT[f] for f in cnt.index], cnt.values, color=cols, width=0.65)
    for b, v in zip(bars, cnt.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=12.0)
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
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=12.0,
                    color="white" if abs(corr.values[i, j]) > 0.6 else "black")
    ax.grid(False); fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman ρ")
    ax.set_title("Metadata correlations (training split)")
    save(fig, "fig02_correlation")

    # ---- dot plot helper (mean + 95% CI + individual runs)
    def dotplot(models, metrics, fname, title):
        """
        Draw one full-width panel per metric.

        The larger canvas and typography are intended to keep model names,
        confidence intervals, and point estimates readable in a paper PDF.
        """
        n_models = len(models)
        n_metrics = len(metrics)

        # A wide canvas gives the model labels and metric values more room.
        # Panel height grows with the number of models.
        panel_height = max(3.4, 0.55 * n_models + 1.4)
        fig, axes = plt.subplots(
            n_metrics,
            1,
            figsize=(12.5, panel_height * n_metrics),
            sharey=False
        )
        axes = np.atleast_1d(axes)

        names = {
            "accuracy": "Accuracy",
            "roc_auc": "ROC-AUC",
            "f1_bot": "Bot-F1",
            "balanced_accuracy": "Balanced accuracy",
            "macro_f1": "Macro-F1"
        }

        for ax, met in zip(axes, metrics):
            for k, m in enumerate(models):
                g = res.loc[res.model == m, met].dropna().to_numpy()
                if len(g) == 0:
                    continue

                mu, lo, hi = mean_ci(g)

                # Individual experimental runs.
                run_offsets = np.linspace(-0.13, 0.13, len(g)) if len(g) > 1 else [0]
                ax.scatter(
                    g,
                    np.full(len(g), k) + run_offsets,
                    s=24,
                    color=col_of(m),
                    alpha=0.45,
                    linewidths=0,
                    zorder=2
                )

                # 95% confidence interval and mean.
                ax.plot(
                    [lo, hi],
                    [k, k],
                    color=col_of(m),
                    lw=2.8,
                    solid_capstyle="round",
                    zorder=1
                )
                ax.scatter(
                    [mu],
                    [k],
                    s=105,
                    color=col_of(m),
                    marker=MARKERS[base_of(m)],
                    edgecolor="white",
                    linewidth=1.2,
                    zorder=3,
                    facecolors=col_of(m) if not m.endswith("_log") else "white"
                )

                # Numerical mean label.
                ax.annotate(
                    f"{mu:.3f}",
                    (hi, k),
                    xytext=(8, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=13,
                    fontweight="medium"
                )

            ax.set_yticks(range(n_models))
            ax.set_yticklabels([disp(m) for m in models], fontsize=13)
            ax.set_xlabel(names.get(met, met), fontsize=15, labelpad=9)
            ax.tick_params(axis="x", labelsize=12.5, pad=6)
            ax.tick_params(axis="y", length=0, pad=9)
            ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
            ax.grid(axis="x", alpha=0.25)
            ax.margins(x=0.14)
            ax.set_axisbelow(True)

        # Reserve space for the title and explanatory note.
        fig.suptitle(
            title,
            y=0.985,
            fontsize=18,
            fontweight="bold"
        )
        fig.text(
            0.5,
            0.012,
            "Large marker = mean; horizontal bar = 95% t-interval over runs; "
            "small dots = individual runs",
            ha="center",
            fontsize=12,
            color="#555555"
        )

        fig.tight_layout(
            rect=(0.02, 0.045, 0.98, 0.955),
            h_pad=2.0
        )

        # scale=1.0 prevents the global 1.3 multiplier from changing
        # the carefully selected dimensions of Figures 3 and 4.
        save(fig, fname, scale=1.0)

    avail = [m for m in MAIN_MODELS if m in res.model.unique()]

    # ---- Fig 3: model performance on the random stratified split
    dotplot(
        avail,
        ["accuracy", "roc_auc", "f1_bot"],
        "fig03_performance_dotplot",
        "Performance on the random stratified split"
    )

    # ---- Fig 4: log1p preprocessing control
    ctl = [
        m for m in [
            "metadata_only",
            "metadata_only_log",
            "concatenation",
            "concatenation_log",
            "gated_fusion",
            "gated_fusion_log",
            "xgboost"
        ]
        if m in res.model.unique()
    ]

    dotplot(
        ctl,
        ["accuracy", "roc_auc"],
        "fig04_log_transform_control",
        "Does log1p preprocessing close the neural-vs-XGBoost gap?"
    )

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
    axes[0].legend(frameon=False, fontsize=11.2, loc="lower right", title=f"AUC (split {split}, seed {init})",
                   title_fontsize=11.2)
    save(fig, "fig05_roc")

    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    for m, p in P.items():
        pr, rc, _ = precision_recall_curve(p.y_true, p.prob)
        ax.plot(rc, pr, color=col_of(m), lw=1.6,
                label=f"{disp(m)} (AP {average_precision_score(p.y_true, p.prob):.3f})")
    ax.set_xlabel("Recall (bot)"); ax.set_ylabel("Precision (bot)"); ax.set_ylim(.5, 1.01)
    ax.set_title("Precision–recall"); ax.legend(frameon=False, fontsize=11.2, loc="lower left")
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
                     f"Brier {brier_score_loss(p.y_true, p.prob):.3f}", fontsize=12.8)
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
        row_totals = cm.sum(1, keepdims=True)
        nrm = np.divide(cm, row_totals, out=np.zeros_like(cm, dtype=float), where=row_totals != 0)
        ax.imshow(nrm, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({nrm[i, j]:.1%})", ha="center", va="center",
                        color="white" if nrm[i, j] > .5 else "black", fontsize=12.8)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Genuine", "Bot"]); ax.set_yticklabels(["Genuine", "Bot"])
        ax.set_title(disp(m), fontsize=13.5); ax.grid(False)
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
            ax.set_title(disp(m), fontsize=13.5); ax.set_xlim(-.03, 1.03); ax.invert_yaxis()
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
                a1.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v < .6 else "black", fontsize=12.8)
        a1.set_title("Recall on held-out bot source"); a1.grid(False)
        a2.imshow(fpr.values.reshape(-1, 1), cmap="Reds", vmin=0, vmax=max(.2, np.nanmax(fpr.values)), aspect="auto")
        for i, v in enumerate(fpr.values):
            a2.text(0, i, f"{v:.3f}", ha="center", va="center", fontsize=12.8)
        a2.set_xticks([0]); a2.set_xticklabels(["FPR\n(genuine)"]); a2.set_yticks([]); a2.grid(False)
        a2.set_title("Genuine test", fontsize=13.5)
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
                        ha="center", fontsize=12.0)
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
            ax.annotate(disp(r.model), (r.n_params, r.accuracy), xytext=(6, 4), textcoords="offset points", fontsize=11.2)
        ax.set_xscale("log"); ax.set_xlabel("Trainable parameters (XGBoost: total tree nodes)")
        ax.set_ylabel("Accuracy (mean over runs)"); ax.set_title("Model complexity vs. accuracy")
        ax.margins(x=.25)
        save(fig, "fig12_complexity_vs_accuracy")

    # ---- Fig 13: forest plot of paired bootstrap differences
    sp = TAB_DIR / "stats_pairwise_full.csv"
    if sp.exists():
        s = pd.read_csv(sp)
        if len(s):
            # Locate the CI columns by their names. Using r._5/r._6 from
            # itertuples() is unsafe because pandas renames some CSV headers.
            lower_candidates = [c for c in s.columns if any(t in c.lower() for t in ("ci_low", "ci_lower", "lower", "lo"))]
            upper_candidates = [c for c in s.columns if any(t in c.lower() for t in ("ci_high", "ci_upper", "upper", "hi"))]
            lower_col = next((c for c in lower_candidates if "ci" in c.lower() or "lower" in c.lower() or c.lower().endswith("_lo")), None)
            upper_col = next((c for c in upper_candidates if "ci" in c.lower() or "upper" in c.lower() or c.lower().endswith("_hi")), None)

            # Fallback to the two numeric columns immediately surrounding dAcc
            # only when the CSV has no explicitly named CI columns.
            if lower_col is None or upper_col is None:
                raise ValueError(
                    "Cannot identify the 95% CI columns in stats_pairwise_full.csv. "
                    f"Available columns: {s.columns.tolist()}"
                )
            needed = {"p_mcnemar_holm", "dAcc", "Comparison", lower_col, upper_col}
            missing = needed.difference(s.columns)
            if missing:
                raise ValueError("stats_pairwise_full.csv is missing columns: " + ", ".join(sorted(missing)))

            fig, ax = plt.subplots(figsize=(7.5, max(3.0, 0.42 * len(s) + 1.4)))
            for k, (_, row) in enumerate(s.iterrows()):
                sig = pd.notna(row["p_mcnemar_holm"]) and float(row["p_mcnemar_holm"]) < .05
                color = "#0072B2" if sig else "#888888"
                lo = float(row[lower_col])
                hi = float(row[upper_col])
                estimate = float(row["dAcc"])
                ax.plot([lo, hi], [k, k], color=color, lw=2.2)
                ax.scatter(estimate, k, s=48, color=color, zorder=3,
                           marker="o" if sig else "s")
            ax.axvline(0, color="#333333", lw=.9, linestyle="--")
            ax.set_yticks(range(len(s)))
            ax.set_yticklabels(s["Comparison"].astype(str), fontsize=11.2)
            ax.invert_yaxis()
            ax.set_xlabel("Accuracy difference (A − B), 95% paired-bootstrap CI")
            ax.set_title("Paired comparisons (blue circle = McNemar-Holm p < 0.05)")
            ax.grid(axis="y", visible=False)
            fig.tight_layout()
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
                                textcoords="offset points", fontsize=12.0)
                rho, pv = spearmanr(d[c], d["drop"])
                ax.set_title(f"{ttl}\nSpearman ρ = {rho:.2f} (p = {pv:.2f})", fontsize=13.5)
                ax.set_xlabel("Adversarial-validation AUC (source vs rest)")
            axes[0].set_ylabel("Recall drop: random → held-out (avg. models)")
            save(fig, "fig14_shift_drop")

    # ---- Fig 15: XGBoost SHAP importance
    sh = TAB_DIR / "xgb_shap_importance.csv"
    if sh.exists():
        s = pd.read_csv(sh).sort_values("mean_abs_shap")
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.barh(s.feature.str.replace("_count", "").str.replace("_", " "), s.mean_abs_shap, color="#333333", height=.6)
        ax.set_xlabel("Mean |SHAP| (log-odds)"); ax.set_title("XGBoost feature importance"); ax.grid(axis="y", visible=False)
        save(fig, "fig15_shap")


if __name__ == "__main__":
    figures()
    print("Figures saved in:", FIG_DIR.resolve())