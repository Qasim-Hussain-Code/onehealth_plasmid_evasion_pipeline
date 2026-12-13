#!/usr/bin/env python
# step 08: the figures, written as png and pdf at 300 dpi
#
# six figures
#   1 palindrome avoidance by host range, and the same measure on the
#     dinucleotide shuffled control sequences
#   2 the trade off, avoidance against carried anti defence, split into small
#     and large plasmids
#   3 anti defence genes and orphan methyltransferases by mobility class and by
#     whether the plasmid carries amr genes
#   4 the benchmark, auroc under cluster disjoint splits, the gap over the
#     baseline with its bootstrap interval, and what a random split would have
#     given instead
#   5 what the model leaned on, and whether its probabilities can be believed
#   6 the 16 palindromes of 4 bp one by one, broad against narrow host range
#
# every panel is drawn from a table in results/, so nothing here is worked out
# twice and nothing is drawn that the statistics did not produce.
#
# usage: python scripts/08_make_figures.py

import argparse
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helpers as H

STEP = "08_figures"

# three colours, checked for colour blind separation before use. anything that
# needs more than three groups is split into panels instead of adding colours
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.edgecolor": INK2,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "lines.linewidth": 2.0,
    "figure.constrained_layout.use": True,
})


def save(fig, name):
    png = os.path.join(H.FIGURES, name + ".png")
    pdf = os.path.join(H.FIGURES, name + ".pdf")
    fig.savefig(png)
    fig.savefig(pdf)
    plt.close(fig)
    H.say(STEP, "wrote figures/{0}.png and .pdf".format(name))


def soft_grid(ax, axis="y"):
    ax.grid(axis=axis, zorder=0)
    ax.set_axisbelow(True)


def ecdf(ax, values, color, label):
    v = np.sort(np.asarray(values, dtype=float))
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return
    y = np.arange(1, len(v) + 1) / len(v)
    ax.plot(v, y, color=color, label="{0} (n={1})".format(label, len(v)))


def read(name, **kw):
    path = os.path.join(H.RESULTS, name)
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, sep="\t", **kw)


################## the table every figure starts from ##################


def modelling_table():
    cohort = read("cohort.tsv", low_memory=False)
    pal = read("palindrome_features.tsv")
    if cohort is None or pal is None:
        return None
    df = cohort.merge(pal, on="NUCCORE_ACC", how="inner")
    dfx = read("defence_features.tsv")
    if dfx is not None:
        df = df.merge(dfx, on="NUCCORE_ACC", how="left")
    df["is_large"] = (pd.to_numeric(df["length"], errors="coerce") >= 50000).astype(int)
    return df


################## figure 1 ##################


def figure1(df):
    null = read("palindrome_null.tsv")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))

    for ax, col, title in (
        (axes[0], "pal4_mean_log2_oe", "palindromes of 4 bp"),
        (axes[1], "pal6_mean_log2_oe", "palindromes of 6 bp"),
    ):
        lab = pd.to_numeric(df["label_broad_host"], errors="coerce")
        ecdf(ax, df.loc[lab == 1, col], BLUE, "broad host range")
        ecdf(ax, df.loc[lab == 0, col], ORANGE, "one genus only")
        ax.axvline(0, color=INK2, lw=0.8, ls=":")
        ax.set_xlabel("mean log2 observed / expected")
        ax.set_ylabel("share of plasmids at or below")
        ax.set_title(title)
        # the curve climbs from the bottom left, so the top left is the empty
        # corner and the legend does not sit on top of the data there
        ax.legend(loc="upper left")
        soft_grid(ax, "both")

    ax = axes[2]
    if null is not None and len(null):
        nm = null.groupby("NUCCORE_ACC")["pal4_mean_log2_oe"].mean()
        both = df.set_index("NUCCORE_ACC")[["pal4_mean_log2_oe"]].join(nm.rename("shuffled"), how="inner")
        ecdf(ax, both["pal4_mean_log2_oe"], BLUE, "real plasmids")
        ecdf(ax, both["shuffled"], AQUA, "dinucleotide shuffled")
        ax.axvline(0, color=INK2, lw=0.8, ls=":")
        ax.set_title("control: the same plasmids, shuffled")
        ax.set_xlabel("mean log2 observed / expected, 4 bp")
        ax.set_ylabel("share of plasmids at or below")
        ax.legend(loc="upper left")
        soft_grid(ax, "both")
    else:
        ax.axis("off")
    save(fig, "fig1_palindrome_avoidance_by_host_range")


################## figure 2 ##################


def figure2(df):
    pairs = [("antidefence_n", "anti defence genes"), ("orphan_mtase_n", "orphan methyltransferases")]
    have = [p for p in pairs if p[0] in df.columns and pd.to_numeric(df[p[0]], errors="coerce").notna().any()]
    if not have:
        H.say(STEP, "no defence features yet, skipping figure 2")
        return
    fig, axes = plt.subplots(1, len(have) + 1, figsize=(4.2 * (len(have) + 1), 3.4))
    axes = np.atleast_1d(axes)

    for ax, (col, nice) in zip(axes, have):
        for sel, color, lab in ((df["is_large"] == 0, BLUE, "under 50 kb"),
                                (df["is_large"] == 1, ORANGE, "50 kb and up")):
            s = df[sel]
            x = pd.to_numeric(s["pal4_mean_log2_oe"], errors="coerce")
            y = pd.to_numeric(s[col], errors="coerce")
            ok = x.notna() & y.notna()
            if ok.sum() < 10:
                continue
            # a little vertical jitter, because the counts are whole numbers
            rng = np.random.default_rng(7)
            ax.scatter(x[ok], y[ok] + rng.uniform(-0.18, 0.18, ok.sum()), s=9, alpha=0.35,
                       color=color, edgecolors="none", label="{0} (n={1})".format(lab, int(ok.sum())))
            if ok.sum() > 30:
                b = np.polyfit(x[ok], y[ok], 1)
                xs = np.linspace(x[ok].quantile(0.01), x[ok].quantile(0.99), 50)
                ax.plot(xs, np.polyval(b, xs), color=color, lw=2)
        ax.set_xlabel("palindrome avoidance, mean log2 O/E, 4 bp")
        ax.set_ylabel("count per plasmid")
        ax.set_title(nice)
        ax.legend(loc="upper left")
        soft_grid(ax, "both")

    ax = axes[-1]
    rows = []
    for sel, lab in ((df["is_large"] == 0, "under 50 kb"), (df["is_large"] == 1, "50 kb and up")):
        s = df[sel]
        row = {"size": lab}
        for col, nice in have:
            row[nice] = pd.to_numeric(s[col], errors="coerce").mean()
        row["avoidance (negative log2 O/E)"] = -pd.to_numeric(s["pal4_mean_log2_oe"], errors="coerce").mean()
        rows.append(row)
    summ = pd.DataFrame(rows).set_index("size")
    xpos = np.arange(len(summ.columns))
    width = 0.36
    for i, (lab, color) in enumerate((("under 50 kb", BLUE), ("50 kb and up", ORANGE))):
        if lab not in summ.index:
            continue
        vals = summ.loc[lab].values.astype(float)
        bars = ax.bar(xpos + (i - 0.5) * width, vals, width * 0.92, color=color, label=lab)
        for b, v in zip(bars, vals):
            ax.annotate("{0:.2f}".format(v), (b.get_x() + b.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(xpos)
    ax.set_xticklabels([c.replace(" ", "\n") for c in summ.columns], fontsize=7)
    ax.set_ylabel("mean per plasmid")
    ax.set_title("the two strategies side by side")
    ax.legend()
    soft_grid(ax, "y")
    save(fig, "fig2_compact_vs_large_strategy_tradeoff")


################## figure 3 ##################


def figure3(df):
    cols = [c for c in ("antidefence_n", "orphan_mtase_n", "rm_complete_n") if c in df.columns]
    if not cols:
        H.say(STEP, "no defence features yet, skipping figure 3")
        return
    order = ["conjugative", "mobilizable", "non-mobilizable"]
    fig, axes = plt.subplots(1, len(cols), figsize=(3.7 * len(cols), 3.4), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, col in zip(axes, cols):
        xpos = np.arange(len(order))
        width = 0.36
        for i, (amr, color, lab) in enumerate(((1, BLUE, "carries amr genes"), (0, ORANGE, "no amr genes"))):
            means, errs = [], []
            for mob in order:
                s = df[(df["mobility"].fillna("") == mob) & (pd.to_numeric(df["amr_positive"], errors="coerce") == amr)]
                v = pd.to_numeric(s[col], errors="coerce").dropna()
                means.append(v.mean() if len(v) else np.nan)
                errs.append(1.96 * v.sem() if len(v) > 2 else np.nan)
            ax.bar(xpos + (i - 0.5) * width, means, width * 0.92, yerr=errs, capsize=2,
                   color=color, label=lab, error_kw={"lw": 0.8, "ecolor": INK2})
        ax.set_xticks(xpos)
        ax.set_xticklabels([o.replace("-", "-\n") for o in order], fontsize=8)
        ax.set_ylabel("mean count per plasmid")
        ax.set_title(col.replace("_n", "").replace("_", " "))
        soft_grid(ax, "y")
    axes[0].legend(loc="upper right")
    save(fig, "fig3_antidefence_by_mobility_and_amr")


################## figure 4 ##################


MODEL_NICE = {"logistic_l2": "l2 logistic", "gbm_calibrated": "boosted trees", "tabpfn": "tabpfn"}


def figure4():
    met = read("model_metrics.tsv")
    dlt = read("delta_auroc_bootstrap.tsv")
    if met is None or not len(met):
        H.say(STEP, "no model metrics yet, skipping figure 4")
        return
    order = [m for m in ("logistic_l2", "gbm_calibrated", "tabpfn") if m in set(met["model"])]
    targets = sorted(met["target"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    ################## baseline against mechanistic, cluster disjoint ##################

    ax = axes[0]
    m = met[met["split"] == "cluster_disjoint"]
    ypos, labels, k = [], [], 0
    for t in targets:
        for mod in order:
            for fs, color, off in (("baseline", ORANGE, -0.16), ("mechanistic", BLUE, 0.16)):
                r = m[(m["target"] == t) & (m["model"] == mod) & (m["feature_set"] == fs)]
                if not len(r) or not np.isfinite(r["auroc"].values[0]):
                    continue
                ax.plot(r["auroc"].values[0], k + off, "o", color=color, ms=7,
                        label=fs if (t == targets[0] and mod == order[0]) else None)
                ax.annotate("{0:.3f}".format(r["auroc"].values[0]),
                            (r["auroc"].values[0], k + off), textcoords="offset points",
                            xytext=(6, -3), fontsize=7, color=INK)
            ypos.append(k)
            labels.append("{0}\n{1}".format(t.replace("_", " "), MODEL_NICE.get(mod, mod)))
            k += 1
    ax.axvline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("auroc, cluster disjoint folds")
    ax.set_title("baseline against mechanistic")
    # the rows with the highest auroc are at the bottom, so the bottom left
    # corner is the empty one
    ax.legend(loc="lower left")
    soft_grid(ax, "x")

    ################## the two gaps, with their intervals ##################

    ax = axes[1]
    if dlt is not None and len(dlt):
        d1 = dlt[(dlt["comparison"] == "mechanistic_minus_baseline")]
        d2 = dlt[(dlt["comparison"] == "tabpfn_minus_gbm") & (dlt["split"] == "cluster_disjoint")]
        rows = [(r, BLUE, "mechanistic minus baseline",
                 "{0}\n{1}".format(r["target"].replace("_", " "), MODEL_NICE.get(r["model"], r["model"])))
                for _, r in d1.iterrows()]
        rows += [(r, AQUA, "tabpfn minus boosted trees",
                  "{0}\n{1} features".format(r["target"].replace("_", " "), r["model"]))
                 for _, r in d2.iterrows()]
        shown = set()
        for k, (r, color, lab, tick) in enumerate(rows):
            if not np.isfinite(r["delta_auroc"]):
                continue
            ax.errorbar(r["delta_auroc"], k,
                        xerr=[[r["delta_auroc"] - r["ci_low"]], [r["ci_high"] - r["delta_auroc"]]],
                        fmt="o", color=color, ms=7, capsize=3, lw=1.5,
                        label=None if lab in shown else lab)
            shown.add(lab)
            ax.annotate("{0:+.3f}".format(r["delta_auroc"]), (r["delta_auroc"], k),
                        textcoords="offset points", xytext=(8, -3), fontsize=7, color=INK)
        ax.axvline(0, color=INK2, lw=0.8, ls=":")
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([t for _r, _c, _l, t in rows], fontsize=7)
        ax.set_xlabel("auroc gap")
        ax.set_title("the gaps, with 95 percent intervals")
        # one kind of gap needs no legend, two do
        if len(shown) > 1:
            ax.legend(loc="lower left")
        soft_grid(ax, "x")
    else:
        ax.axis("off")

    ################## what a random split would have given ##################

    ax = axes[2]
    mm = met[met["feature_set"] == "mechanistic"]
    xpos, labels, k = [], [], 0
    for t in targets:
        for mod in order:
            d = mm[(mm["target"] == t) & (mm["model"] == mod)]
            for split, color, off in (("cluster_disjoint", BLUE, -0.18),
                                      ("replicon_family_disjoint", AQUA, 0.0),
                                      ("random", ORANGE, 0.18)):
                r = d[d["split"] == split]
                if not len(r) or not np.isfinite(r["auroc"].values[0]):
                    continue
                ax.bar(k + off, r["auroc"].values[0], 0.17, color=color,
                       label=split.replace("_", " ") if (t == targets[0] and mod == order[0]) else None)
            xpos.append(k)
            labels.append("{0}\n{1}".format(t.replace("_", " "), MODEL_NICE.get(mod, mod)))
            k += 1
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set_xticks(xpos)
    # six bars of labels do not fit flat, so they lean
    ax.set_xticklabels([l.replace("\n", " ") for l in labels], fontsize=7,
                       rotation=30, ha="right")
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("auroc")
    ax.set_title("what a random split would add")
    ax.legend(loc="upper left")
    soft_grid(ax, "y")
    save(fig, "fig4_benchmark_auroc_and_leakage")


################## figure 5 ##################


def figure5():
    shp = read("shap_summary.tsv")
    conf = read("conformal_intervals.tsv")
    targets = ["broad_host", "cross_sector_amr"]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))

    ################## what the trees leaned on ##################

    ax = axes[0]
    if shp is not None and len(shp):
        target = sorted(shp["target"].unique())[0]
        s = shp[shp["target"] == target].sort_values("mean_abs_shap", ascending=True).tail(12)
        ax.barh(range(len(s)), s["mean_abs_shap"], color=BLUE, height=0.7)
        ax.set_yticks(range(len(s)))
        ax.set_yticklabels([f.replace("_", " ") for f in s["feature"]], fontsize=7)
        for i, v in enumerate(s["mean_abs_shap"]):
            ax.annotate("{0:.3f}".format(v), (v, i), textcoords="offset points",
                        xytext=(4, -3), fontsize=7, color=INK)
        ax.set_xlabel("mean absolute shap value")
        ax.set_title("what the boosted trees used, {0}".format(target.replace("_", " ")))
        soft_grid(ax, "x")
    else:
        ax.axis("off")

    ################## one calibration panel per target, one line per family ##################

    for ax, target in zip(axes[1:], targets):
        drew = False
        for name, color in (("logistic_l2", BLUE), ("gbm_calibrated", ORANGE), ("tabpfn", AQUA)):
            cal = read("calibration_{0}_{1}.tsv".format(target, name))
            if cal is None or not len(cal):
                continue
            lab = MODEL_NICE.get(name, name)
            if conf is not None and len(conf):
                c = conf[(conf["target"] == target) & (conf["model"] == name) &
                         (conf["alpha"] == 0.1)]
                if len(c):
                    lab += " ({0:.0f}% covered)".format(100 * c["empirical_coverage"].iloc[0])
            ax.plot(cal["mean_predicted"], cal["share_positive"], "o-", color=color, ms=6, label=lab)
            drew = True
        if drew:
            ax.plot([0, 1], [0, 1], ls=":", color=INK2, lw=0.8)
            ax.set_xlabel("predicted probability")
            ax.set_ylabel("share that were positive")
            ax.set_title(target.replace("_", " "))
            ax.legend(loc="upper left", fontsize=7)
            soft_grid(ax, "both")
        else:
            ax.axis("off")
    save(fig, "fig5_shap_and_calibration")


################## figure 6 ##################


def figure6(df):
    oe = read("palindrome_oe_4bp.tsv", index_col=0)
    if oe is None or not len(oe):
        H.say(STEP, "no per palindrome table, skipping figure 6")
        return
    lab = pd.to_numeric(df.set_index("NUCCORE_ACC")["label_broad_host"], errors="coerce")
    oe = oe.join(lab.rename("broad"), how="inner")
    words = [c for c in oe.columns if c != "broad"]
    broad = oe.loc[oe["broad"] == 1, words].median()
    narrow = oe.loc[oe["broad"] == 0, words].median()
    order = broad.sort_values().index
    fig, ax = plt.subplots(figsize=(9, 3.6))
    xpos = np.arange(len(order))
    ax.bar(xpos - 0.2, broad[order], 0.38, color=BLUE, label="broad host range (n={0})".format(int((oe['broad'] == 1).sum())))
    ax.bar(xpos + 0.2, narrow[order], 0.38, color=ORANGE, label="one genus only (n={0})".format(int((oe['broad'] == 0).sum())))
    ax.axhline(1.0, color=INK2, lw=0.8, ls=":")
    ax.set_xticks(xpos)
    ax.set_xticklabels(order, rotation=45, ha="right", fontsize=7, family="monospace")
    ax.set_ylabel("median observed / expected")
    ax.set_title("each palindrome of 4 bp, by host range")
    ax.legend()
    soft_grid(ax, "y")
    save(fig, "fig6_per_palindrome_oe")


def main():
    ap = argparse.ArgumentParser(description="draw the figures from the tables in results/")
    ap.add_argument("--threads", type=int, default=1, help="kept so every step takes the same options")
    args = ap.parse_args()
    started = time.time()
    H.ensure_dirs()

    df = modelling_table()
    if df is None:
        H.say(STEP, "results/cohort.tsv or results/palindrome_features.tsv is missing")
        return 1
    figure1(df)
    figure2(df)
    figure3(df)
    figure4()
    figure5()
    figure6(df)
    H.log_step(STEP, started, args.threads, "figures drawn")
    return 0


if __name__ == "__main__":
    sys.exit(main())
