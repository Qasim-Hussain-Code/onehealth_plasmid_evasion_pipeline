#!/usr/bin/env python
# step 09: a first look at three side questions, kept apart from the main result
#
# this step reads the tables the pipeline already wrote and writes new ones
# whose names all start with gate0_. it changes nothing the main benchmark
# rests on, and none of what it finds feeds back into it.
#
# the three questions, all about the sequence itself rather than its host:
#   1 do longer plasmids avoid palindromes less, and do plasmids that carry
#     anti restriction genes avoid them less than plasmids of the same length
#     that do not. that would be a passive against active trade off.
#   2 do the three mobility classes differ in what they carry and in how much
#     they avoid, once length and gc are taken out
#   3 do plasmids with amr genes differ from those without, once length,
#     gc and mobility are taken out
#
# every test here holds length and gc fixed, and treats the backbone cluster
# as the unit that must not be split: the standard errors are clustered on it,
# the cross validation folds keep it whole, and each test is repeated on one
# row per cluster as a check.
#
# this is exploratory. the numbers are not corrected across the three
# questions, only within each one, and nothing here is a confirmatory result.
#
# usage: python scripts/09_gate0_exploratory.py [--folds 5] [--bins 10]

import argparse
import os
import sys
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helpers as H

STEP = "09_gate0"
warnings.filterwarnings("ignore")

PAL = ["pal4_mean_log2_oe", "pal6_mean_log2_oe", "pal4_frac_avoided", "pal6_frac_avoided"]
MOBILITY = ["conjugative", "mobilizable", "non-mobilizable"]


################## the table, read not written ##################


def read_table():
    co = pd.read_csv(os.path.join(H.RESULTS, "cohort.tsv"), sep="\t", low_memory=False)
    pal = pd.read_csv(os.path.join(H.RESULTS, "palindrome_features.tsv"), sep="\t")
    df = co.merge(pal, on="NUCCORE_ACC", how="inner")
    dfx = os.path.join(H.RESULTS, "defence_features.tsv")
    if os.path.exists(dfx):
        df = df.merge(pd.read_csv(dfx, sep="\t"), on="NUCCORE_ACC", how="left")
    df["log10_length"] = np.log10(df["length"].astype(float))
    for c in ("antidefence_n", "anti_rm_n", "anti_crispr_n", "anti_sos_n",
              "orphan_mtase_n", "rm_complete_n", "cds_n"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df["anti_rm_pos"] = (df["anti_rm_n"] > 0).astype(int)
    df["antidefence_pos"] = (df["antidefence_n"] > 0).astype(int)
    df["mob_conjugative"] = (df["mobility"].fillna("") == "conjugative").astype(int)
    df["mob_mobilizable"] = (df["mobility"].fillna("") == "mobilizable").astype(int)
    # anti defence genes per thousand genes, so a long plasmid with many genes
    # is not counted as carrying more simply because it has more of everything
    df["antidefence_per_kcds"] = 1000.0 * df["antidefence_n"] / df["cds_n"].replace(0, np.nan)
    return df


################## the small statistics ##################


def holm(pvals):
    order = np.argsort(pvals)
    n = len(pvals)
    adj = np.empty(n)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def cliffs_delta(a, b):
    # how often a value from one group beats a value from the other, on a
    # scale from -1 to 1. it does not care about the shape of the two groups
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    # done through the rank sum so it stays quick on thousands of rows
    u, _ = stats.mannwhitneyu(a, b, alternative="two-sided")
    return 2.0 * u / (len(a) * len(b)) - 1.0


def residualise(df, column, covars):
    # what is left of a column once the covariates have had their say
    import statsmodels.api as sm

    use = df[[column] + covars].replace([np.inf, -np.inf], np.nan).dropna()
    if len(use) < 30:
        return pd.Series(dtype=float)
    model = sm.OLS(use[column].astype(float), sm.add_constant(use[covars].astype(float))).fit()
    return pd.Series(model.resid, index=use.index)


def partial_spearman(df, x, y, covars):
    # the rank correlation of x and y once both have been stripped of the
    # covariates
    rx = residualise(df, x, covars)
    ry = residualise(df, y, covars)
    both = rx.index.intersection(ry.index)
    if len(both) < 30:
        return None
    r, p = stats.spearmanr(rx.loc[both], ry.loc[both])
    n = len(both)
    # fisher interval on the transformed correlation
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    se = 1.0 / np.sqrt(max(1, n - len(covars) - 3))
    return {"n": n, "rho": float(r), "ci_low": float(np.tanh(z - 1.96 * se)),
            "ci_high": float(np.tanh(z + 1.96 * se)), "p": float(p)}


def ols_clustered(df, outcome, predictor, covars, cluster_col):
    # an ordinary fit, but the standard errors allow for plasmids of the same
    # backbone cluster being alike
    import statsmodels.api as sm

    cols = [outcome, predictor] + covars + [cluster_col]
    use = df[cols].replace([np.inf, -np.inf], np.nan).dropna()
    if len(use) < 40 or use[predictor].nunique() < 2:
        return None
    X = sm.add_constant(use[[predictor] + covars].astype(float))
    fit = sm.OLS(use[outcome].astype(float), X).fit(
        cov_type="cluster", cov_kwds={"groups": use[cluster_col].astype(str)})
    ci = fit.conf_int().loc[predictor]
    return {"n": len(use), "n_clusters": use[cluster_col].nunique(),
            "beta": float(fit.params[predictor]), "ci_low": float(ci[0]),
            "ci_high": float(ci[1]), "p": float(fit.pvalues[predictor])}


def mixed_effects(df, outcome, predictor, covars, cluster_col):
    # the same question with the cluster as a random intercept
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    cols = [outcome, predictor] + covars + [cluster_col]
    use = df[cols].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if len(use) < 60 or use[predictor].nunique() < 2:
        return None
    use = use.rename(columns={outcome: "y", predictor: "x", cluster_col: "grp"})
    rhs = " + ".join(["x"] + covars)
    try:
        fit = smf.mixedlm("y ~ " + rhs, use, groups=use["grp"]).fit(method="lbfgs", reml=False)
    except Exception:
        return None
    if "x" not in fit.params.index:
        return None
    ci = fit.conf_int().loc["x"]
    return {"n": len(use), "beta": float(fit.params["x"]), "ci_low": float(ci[0]),
            "ci_high": float(ci[1]), "p": float(fit.pvalues["x"])}


def cluster_cv_auroc(df, features, target, cluster_col, folds, seed):
    # how well the features tell the two groups apart when whole clusters are
    # held out. a value near 0.5 means they do not
    use = df[features + [target, cluster_col]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(use) < 100 or use[target].nunique() < 2:
        return None
    X = use[features].astype(float).values
    y = use[target].astype(int).values
    groups = use[cluster_col].astype(str).values
    n_splits = min(folds, len(np.unique(groups)))
    pred = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        model = Pipeline([("scale", StandardScaler()),
                          ("clf", LogisticRegression(max_iter=5000, C=1.0))])
        model.fit(X[tr], y[tr])
        pred[te] = model.predict_proba(X[te])[:, 1]
    ok = ~np.isnan(pred)
    if ok.sum() < 50 or len(np.unique(y[ok])) < 2:
        return None
    return {"n": int(ok.sum()), "n_positive": int(y[ok].sum()),
            "n_clusters": len(np.unique(groups)), "auroc": float(roc_auc_score(y[ok], pred[ok]))}


################## question 1, passive against active ##################


def question1(df, bins):
    rows = []

    # does avoidance change with length, once gc is taken out
    for feat in PAL:
        res = partial_spearman(df, "log10_length", feat, ["gc"])
        if res:
            rows.append(dict(test="length against avoidance, gc held out",
                             measure=feat, group="all plasmids",
                             estimate=res["rho"], ci_low=res["ci_low"],
                             ci_high=res["ci_high"], p=res["p"], n=res["n"],
                             what="partial spearman"))
        oc = ols_clustered(df, feat, "log10_length", ["gc"], "mob_primary")
        if oc:
            rows.append(dict(test="length against avoidance, clustered errors",
                             measure=feat, group="all plasmids",
                             estimate=oc["beta"], ci_low=oc["ci_low"],
                             ci_high=oc["ci_high"], p=oc["p"], n=oc["n"],
                             what="ols beta per log10 bp"))

    # anti restriction carriers against the rest, length and gc held out
    for feat in PAL:
        oc = ols_clustered(df, feat, "anti_rm_pos", ["log10_length", "gc"], "mob_primary")
        if oc:
            rows.append(dict(test="anti-rm carriers against the rest",
                             measure=feat, group="length and gc held out",
                             estimate=oc["beta"], ci_low=oc["ci_low"],
                             ci_high=oc["ci_high"], p=oc["p"], n=oc["n"],
                             what="ols beta"))
        me = mixed_effects(df, feat, "anti_rm_pos", ["log10_length", "gc"], "mob_primary")
        if me:
            rows.append(dict(test="anti-rm carriers, cluster as random effect",
                             measure=feat, group="length and gc held out",
                             estimate=me["beta"], ci_low=me["ci_low"],
                             ci_high=me["ci_high"], p=me["p"], n=me["n"],
                             what="mixed model beta"))

    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"].values)
    return out


def question1_bins(df, bins):
    # the same comparison inside bins of equal length, so the two groups being
    # compared are always plasmids of about the same size
    use = df.dropna(subset=["log10_length"]).copy()
    use["length_bin"] = pd.qcut(use["log10_length"], bins, duplicates="drop")
    rows = []
    for feat in PAL:
        for name, g in use.groupby("length_bin", observed=True):
            a = g.loc[g["anti_rm_pos"] == 1, feat].dropna()
            b = g.loc[g["anti_rm_pos"] == 0, feat].dropna()
            if len(a) < 8 or len(b) < 8:
                continue
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            rows.append({"measure": feat, "length_bin": str(name),
                         "median_bp_in_bin": float(10 ** g["log10_length"].median()),
                         "n_anti_rm": len(a), "n_other": len(b),
                         "median_anti_rm": float(a.median()), "median_other": float(b.median()),
                         "cliffs_delta": cliffs_delta(a, b), "p": float(p)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = np.nan
        for feat, g in out.groupby("measure"):
            out.loc[g.index, "p_holm"] = holm(g["p"].values)
    return out


################## question 2, the mobility classes ##################


def question2(df):
    rows = []
    covars = ["log10_length", "gc"]
    measures = [m for m in PAL + ["antidefence_n", "antidefence_per_kcds",
                                  "anti_rm_n", "orphan_mtase_n"] if m in df.columns]
    for feat in measures:
        resid = residualise(df, feat, covars)
        if not len(resid):
            continue
        sub = df.loc[resid.index].assign(_r=resid)
        groups = [sub.loc[sub["mobility"] == m, "_r"].dropna() for m in MOBILITY]
        groups = [g for g in groups if len(g) > 10]
        if len(groups) < 2:
            continue
        h, p = stats.kruskal(*groups)
        rows.append({"measure": feat, "comparison": "all three classes",
                     "estimate": float(h), "what": "kruskal wallis H",
                     "n": int(sum(len(g) for g in groups)), "p": float(p)})
        for i in range(len(MOBILITY)):
            for j in range(i + 1, len(MOBILITY)):
                a = sub.loc[sub["mobility"] == MOBILITY[i], "_r"].dropna()
                b = sub.loc[sub["mobility"] == MOBILITY[j], "_r"].dropna()
                if len(a) < 10 or len(b) < 10:
                    continue
                u, pp = stats.mannwhitneyu(a, b, alternative="two-sided")
                rows.append({"measure": feat,
                             "comparison": "{0} against {1}".format(MOBILITY[i], MOBILITY[j]),
                             "estimate": cliffs_delta(a, b), "what": "cliffs delta on residuals",
                             "n": len(a) + len(b), "p": float(pp)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"].values)
    return out


################## question 3, amr against no amr ##################


def question3(df):
    rows = []
    covars = ["log10_length", "gc", "mob_conjugative", "mob_mobilizable"]
    measures = [m for m in PAL + ["antidefence_n", "antidefence_per_kcds",
                                  "anti_rm_n", "orphan_mtase_n", "rm_complete_n"]
                if m in df.columns]
    for feat in measures:
        oc = ols_clustered(df, feat, "amr_positive", covars, "mob_primary")
        if oc:
            rows.append({"measure": feat, "what": "ols beta, length gc mobility held out",
                         "estimate": oc["beta"], "ci_low": oc["ci_low"], "ci_high": oc["ci_high"],
                         "n": oc["n"], "n_clusters": oc["n_clusters"], "p": oc["p"]})
        resid = residualise(df, feat, covars)
        if len(resid):
            sub = df.loc[resid.index].assign(_r=resid)
            a = sub.loc[sub["amr_positive"] == 1, "_r"].dropna()
            b = sub.loc[sub["amr_positive"] == 0, "_r"].dropna()
            if len(a) > 10 and len(b) > 10:
                u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
                rows.append({"measure": feat, "what": "cliffs delta on residuals",
                             "estimate": cliffs_delta(a, b), "ci_low": np.nan,
                             "ci_high": np.nan, "n": len(a) + len(b),
                             "n_clusters": sub["mob_primary"].nunique(), "p": float(p)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"].values)
    return out


################## the one row per cluster check ##################


def cluster_level(df):
    # the same three questions asked of cluster averages, so a cluster with
    # many plasmids in the cohort cannot carry a result on its own
    num = ["log10_length", "gc"] + PAL + ["antidefence_n", "anti_rm_n",
                                          "orphan_mtase_n", "antidefence_per_kcds"]
    num = [c for c in num if c in df.columns]
    agg = df.groupby("mob_primary")[num].mean()
    agg["anti_rm_pos"] = df.groupby("mob_primary")["anti_rm_pos"].max()
    agg["amr_positive"] = df.groupby("mob_primary")["amr_positive"].max()
    agg["mobility"] = df.groupby("mob_primary")["mobility"].agg(
        lambda s: s.value_counts().index[0] if len(s.dropna()) else None)
    agg = agg.reset_index()
    rows = []
    for feat in PAL:
        res = partial_spearman(agg, "log10_length", feat, ["gc"])
        if res:
            rows.append({"question": "1 length against avoidance", "measure": feat,
                         "estimate": res["rho"], "what": "partial spearman",
                         "n": res["n"], "p": res["p"]})
        a = agg.loc[agg["anti_rm_pos"] == 1, feat].dropna()
        b = agg.loc[agg["anti_rm_pos"] == 0, feat].dropna()
        if len(a) > 10 and len(b) > 10:
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            rows.append({"question": "1 anti-rm carriers", "measure": feat,
                         "estimate": cliffs_delta(a, b), "what": "cliffs delta",
                         "n": len(a) + len(b), "p": float(p)})
        a = agg.loc[agg["amr_positive"] == 1, feat].dropna()
        b = agg.loc[agg["amr_positive"] == 0, feat].dropna()
        if len(a) > 10 and len(b) > 10:
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            rows.append({"question": "3 amr against no amr", "measure": feat,
                         "estimate": cliffs_delta(a, b), "what": "cliffs delta",
                         "n": len(a) + len(b), "p": float(p)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"].values)
    return out, len(agg)




################## the one figure this step draws ##################

# the same three colours the other figures use, checked for colour blind
# separation before they were picked
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
INK = "#191919"
INK2 = "#666666"


def draw_figure(q1, q2, q3, cv, cl):
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "font.size": 9,
        "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": INK2,
        "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2,
        "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.frameon": False, "legend.fontsize": 8,
        "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "lines.linewidth": 2.0, "figure.constrained_layout.use": True,
    })
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))

    ################## panel a, the mobility classes ##################

    ax = axes[0][0]
    want = ["antidefence_per_kcds", "antidefence_n", "anti_rm_n",
            "pal6_frac_avoided", "orphan_mtase_n"]
    sel = q2[(q2["comparison"] == "conjugative against non-mobilizable")
             & (q2["measure"].isin(want))].set_index("measure").reindex(want).dropna(subset=["estimate"])
    ypos = np.arange(len(sel))
    colours = [AQUA if p >= 0.05 else BLUE for p in sel["p_holm"]]
    ax.barh(ypos, sel["estimate"], color=colours, height=0.65)
    for y, v, p in zip(ypos, sel["estimate"], sel["p_holm"]):
        note = "not significant" if p >= 0.05 else "{0:.0e}".format(p)
        ax.annotate("{0:+.3f}  {1}".format(v, note), (v, y), textcoords="offset points",
                    xytext=(6 if v >= 0 else -6, -3), fontsize=7, color=INK,
                    ha="left" if v >= 0 else "right")
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(ypos)
    ax.set_yticklabels([m.replace("_", " ") for m in sel.index], fontsize=8)
    ax.set_xlim(-0.04, 0.46)
    ax.set_xlabel("cliffs delta, conjugative against non-mobilizable")
    ax.set_title("a  mobility class, length and gc taken out")
    ax.grid(axis="x")
    ax.set_axisbelow(True)

    ################## panel b, amr against no amr ##################

    ax = axes[0][1]
    want = ["antidefence_n", "anti_rm_n", "orphan_mtase_n",
            "pal4_mean_log2_oe", "pal6_frac_avoided"]
    sel = q3[(q3["what"].str.startswith("ols")) & (q3["measure"].isin(want))]
    sel = sel.set_index("measure").reindex(want).dropna(subset=["estimate"])
    ypos = np.arange(len(sel))
    for y, (_, r) in zip(ypos, sel.iterrows()):
        colour = AQUA if r["p_holm"] >= 0.05 else BLUE
        ax.errorbar(r["estimate"], y, xerr=[[r["estimate"] - r["ci_low"]],
                                            [r["ci_high"] - r["estimate"]]],
                    fmt="o", color=colour, ms=7, capsize=3, lw=1.5)
        ax.annotate("{0:+.3f}".format(r["estimate"]), (r["estimate"], y),
                    textcoords="offset points", xytext=(8, -3), fontsize=7, color=INK)
    ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.set_yticks(ypos)
    ax.set_yticklabels([m.replace("_", " ") for m in sel.index], fontsize=8)
    ax.set_xlabel("difference for amr positive, length gc and mobility held out")
    ax.set_title("b  amr against no amr")
    ax.grid(axis="x")
    ax.set_axisbelow(True)

    ################## panel c, the anti restriction carriers ##################

    ax = axes[1][0]
    sel = q1[q1["test"] == "anti-rm carriers against the rest"]
    sel = sel.drop_duplicates("measure").set_index("measure")
    want = [m for m in PAL if m in sel.index]
    sel = sel.reindex(want)
    ypos = np.arange(len(sel))
    for y, (_, r) in zip(ypos, sel.iterrows()):
        colour = AQUA if r["p_holm"] >= 0.05 else BLUE
        ax.errorbar(r["estimate"], y, xerr=[[r["estimate"] - r["ci_low"]],
                                            [r["ci_high"] - r["estimate"]]],
                    fmt="o", color=colour, ms=7, capsize=3, lw=1.5)
        ax.annotate("{0:+.4f}".format(r["estimate"]), (r["estimate"], y),
                    textcoords="offset points", xytext=(8, -3), fontsize=7, color=INK)
    ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.set_yticks(ypos)
    ax.set_yticklabels([m.replace("_", " ") for m in sel.index], fontsize=8)
    ax.set_xlim(-0.085, 0.062)
    ax.set_xlabel("difference for carriers of an anti restriction gene")
    ax.set_title("c  carriers avoid more, not less")
    ax.grid(axis="x")
    ax.set_axisbelow(True)

    ################## panel d, the cross validation ##################

    ax = axes[1][1]
    order = ["length and gc only", "palindromes only", "anti defence only", "everything"]
    targets = list(dict.fromkeys(cv["target"]))
    width = 0.2
    xpos = np.arange(len(targets))
    shades = {"length and gc only": ORANGE, "palindromes only": AQUA,
              "anti defence only": INK2, "everything": BLUE}
    for i, name in enumerate(order):
        vals = []
        for t in targets:
            r = cv[(cv["target"] == t) & (cv["features"] == name)]
            vals.append(r["auroc"].values[0] if len(r) else np.nan)
        bars = ax.bar(xpos + (i - 1.5) * width, vals, width * 0.9,
                      color=shades[name], label=name)
        for b, v in zip(bars, vals):
            if v == v:
                ax.annotate("{0:.3f}".format(v), (b.get_x() + b.get_width() / 2, v),
                            ha="center", va="bottom", fontsize=6.5, color=INK, rotation=90)
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set_xticks(xpos)
    ax.set_xticklabels([t.replace("carries ", "").replace("an ", "") for t in targets],
                       fontsize=8)
    ax.set_ylim(0.4, 1.16)
    ax.set_ylabel("auroc, whole clusters held out")
    ax.set_title("d  length and gc is the strongest single baseline")
    # the bars reach 0.903, so the room above them is the empty corner
    ax.legend(loc="upper left", ncol=2, fontsize=7.5)
    ax.grid(axis="y")
    ax.set_axisbelow(True)

    png = os.path.join(H.FIGURES, "fig07_secondary_exploratory.png")
    pdf = os.path.join(H.FIGURES, "fig07_secondary_exploratory.pdf")
    fig.savefig(png)
    fig.savefig(pdf)
    plt.close(fig)
    return png


################## main ##################


def main():
    ap = argparse.ArgumentParser(description="a first look at three side questions, read only")
    ap.add_argument("--folds", type=int, default=5, help="cross validation folds")
    ap.add_argument("--bins", type=int, default=10, help="how many length bins to match in")
    ap.add_argument("--seed", type=int, default=20241231, help="seed for the folds")
    ap.add_argument("--threads", type=int, default=1, help="kept so every step takes the same options")
    args = ap.parse_args()
    started = time.time()
    H.ensure_dirs()

    df = read_table()
    H.say(STEP, "{0} plasmids, {1} backbone clusters".format(len(df), df["mob_primary"].nunique()))
    H.say(STEP, "anti-rm carriers {0}, amr positive {1}, mobility {2}".format(
        int(df["anti_rm_pos"].sum()), int(df["amr_positive"].sum()),
        dict(df["mobility"].value_counts())))

    ################## question 1 ##################

    H.say(STEP, "question 1: length, and anti restriction carriage, against avoidance")
    q1 = question1(df, args.bins)
    q1.to_csv(os.path.join(H.RESULTS, "gate0_q1_passive_active.tsv"), sep="\t", index=False)
    for _, r in q1[q1["what"] == "partial spearman"].iterrows():
        H.say(STEP, "  {0}: rho {1:+.3f} ({2:+.3f} to {3:+.3f}), holm p {4:.3g}, n {5}".format(
            r["measure"], r["estimate"], r["ci_low"], r["ci_high"], r["p_holm"], int(r["n"])))
    for _, r in q1[q1["test"] == "anti-rm carriers against the rest"].iterrows():
        H.say(STEP, "  anti-rm {0}: beta {1:+.4f} ({2:+.4f} to {3:+.4f}), holm p {4:.3g}".format(
            r["measure"], r["estimate"], r["ci_low"], r["ci_high"], r["p_holm"]))

    q1b = question1_bins(df, args.bins)
    q1b.to_csv(os.path.join(H.RESULTS, "gate0_q1_length_matched_bins.tsv"), sep="\t", index=False)
    if len(q1b):
        hit = q1b[q1b["p_holm"] < 0.05]
        H.say(STEP, "  length matched bins: {0} of {1} comparisons hold up after correction".format(
            len(hit), len(q1b)))

    ################## question 2 ##################

    H.say(STEP, "question 2: the three mobility classes, length and gc taken out")
    q2 = question2(df)
    q2.to_csv(os.path.join(H.RESULTS, "gate0_q2_mobility.tsv"), sep="\t", index=False)
    for _, r in q2[q2["comparison"] == "all three classes"].iterrows():
        H.say(STEP, "  {0}: kruskal H {1:.1f}, holm p {2:.3g}, n {3}".format(
            r["measure"], r["estimate"], r["p_holm"], int(r["n"])))

    ################## question 3 ##################

    H.say(STEP, "question 3: amr against no amr, length gc and mobility taken out")
    q3 = question3(df)
    q3.to_csv(os.path.join(H.RESULTS, "gate0_q3_amr.tsv"), sep="\t", index=False)
    for _, r in q3[q3["what"].str.startswith("ols")].iterrows():
        H.say(STEP, "  {0}: beta {1:+.4f} ({2:+.4f} to {3:+.4f}), holm p {4:.3g}".format(
            r["measure"], r["estimate"], r["ci_low"], r["ci_high"], r["p_holm"]))

    ################## cross validation, clusters kept whole ##################

    H.say(STEP, "cross validation with whole clusters held out")
    cv_rows = []
    sets = {
        "palindromes only": PAL,
        "anti defence only": [c for c in ("antidefence_n", "anti_rm_n", "anti_crispr_n",
                                          "anti_sos_n", "orphan_mtase_n", "rm_complete_n")
                              if c in df.columns],
        "length and gc only": ["log10_length", "gc"],
        "everything": PAL + [c for c in ("antidefence_n", "anti_rm_n", "orphan_mtase_n",
                                         "rm_complete_n") if c in df.columns]
                      + ["log10_length", "gc"],
    }
    targets = {"anti_rm_pos": "carries an anti restriction gene",
               "amr_positive": "carries amr genes",
               "mob_conjugative": "is conjugative"}
    # a feature that the target is built from would give a perfect score and
    # say nothing, so each target drops the columns it is made of
    made_from = {
        "anti_rm_pos": {"anti_rm_n", "antidefence_n", "antidefence_per_kcds"},
        "amr_positive": set(),
        "mob_conjugative": set(),
    }
    for tname, nice in targets.items():
        for sname, feats in sets.items():
            feats = [f for f in feats if f != tname and f not in made_from[tname]]
            if not feats:
                continue
            res = cluster_cv_auroc(df, feats, tname, "mob_primary", args.folds, args.seed)
            if res:
                cv_rows.append({"target": nice, "features": sname,
                                "columns_used": ",".join(feats), **res})
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(os.path.join(H.RESULTS, "gate0_cv_auroc.tsv"), sep="\t", index=False)
    for _, r in cv.iterrows():
        H.say(STEP, "  {0} from {1}: auroc {2:.3f} over {3} plasmids".format(
            r["target"], r["features"], r["auroc"], int(r["n"])))

    ################## the one row per cluster check ##################

    cl, n_cl = cluster_level(df)
    cl.to_csv(os.path.join(H.RESULTS, "gate0_cluster_level_check.tsv"), sep="\t", index=False)
    H.say(STEP, "the same questions on {0} cluster averages: {1} of {2} hold up after correction".format(
        n_cl, int((cl["p_holm"] < 0.05).sum()) if len(cl) else 0, len(cl)))

    png = draw_figure(q1, q2, q3, cv, cl)
    H.say(STEP, "wrote {0} and its pdf".format(os.path.basename(png)))
    H.say(STEP, "wrote the five gate0 tables, nothing else was touched")
    H.log_step(STEP, started, args.threads, "{0} plasmids, exploratory".format(len(df)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
