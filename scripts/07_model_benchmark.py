#!/usr/bin/env python
# step 07: the statistics of aim 1 and the predictive benchmark of aim 2
#
# aim 1 asks whether plasmids with a broad host range avoid palindromes more
# than plasmids with a narrow one, once length, gc and mobility are held
# fixed, and whether small plasmids lean on avoidance while large conjugative
# ones carry anti defence genes instead.
#
# aim 2 trains three model families on the same rows and the same folds
#   logistic regression with an l2 penalty
#   gradient boosted trees, calibrated
#   tabpfn, a tabular foundation model, run on the cpu
# each on two feature sets
#   baseline      length, gc, mobility class, replicon count
#   mechanistic   the baseline plus palindrome avoidance, anti defence genes
#                 and orphan methyltransferases
#
# the folds are worked out once per target and written to results/cv_folds.tsv,
# and every model family is given those same fold numbers. that is what makes
# the comparison between families fair, and it is what the unit test checks.
# a cluster disjoint fold keeps a whole backbone cluster on one side, so no
# near identical plasmid is ever in the training and the test set at once. the
# same rows are also scored under a plain random split, which is the number to
# compare against if you want to see how much leakage would have flattered
# each family.
#
# four control checks are written out whatever they say
#   the real palindrome depletion against the dinucleotide shuffled control
#   how far each feature tracks length and gc rather than the label
#   cluster disjoint splits against random splits, for all three families
#   label permutation p values, paired bootstrap intervals, brier and ece
#
# usage: python scripts/07_model_benchmark.py [--perm 1000] [--boot 2000]
#                                             [--folds 5] [--no-tabpfn]

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helpers as H

STEP = "07_models"
warnings.filterwarnings("ignore")

TARGETS = {
    "broad_host": "label_broad_host",
    "cross_sector_amr": "label_cross_sector_amr",
}

BASE_FEATURES = ["log10_length", "gc", "replicon_count", "mob_conjugative", "mob_mobilizable"]
MECH_FEATURES = [
    "pal4_mean_log2_oe",
    "pal6_mean_log2_oe",
    "pal4_frac_avoided",
    "pal6_frac_avoided",
    "antidefence_n",
    "anti_rm_n",
    "anti_crispr_n",
    "anti_sos_n",
    "orphan_mtase_n",
    "rm_complete_n",
]
FEATURE_SETS = {"baseline": BASE_FEATURES, "mechanistic": BASE_FEATURES + MECH_FEATURES}

LARGE_PLASMID = 50000

# tabpfn was trained on tables of up to about ten thousand rows, so our folds
# are well inside what it can take. the cap here is not about that limit, it is
# about the cpu: a fold of 3200 rows took about seven minutes on this laptop,
# and forty folds of that would be most of a day. the rows that are kept are
# drawn with a fixed seed and keep the share of positives, and the setting ends
# up in logs/tabpfn_settings.json so the number is never in doubt.
TABPFN_MAX_TRAIN_ROWS = 2000
# how many passes tabpfn makes over the table. one is the cheapest setting it
# has, and on a cpu each extra pass costs real time
TABPFN_ESTIMATORS = 1

# tabpfn is only run on the two splits the out of distribution audit needs
TABPFN_SPLITS = ("cluster_disjoint", "random")


################## putting the table together ##################


def build_table():
    cohort = pd.read_csv(os.path.join(H.RESULTS, "cohort.tsv"), sep="\t", low_memory=False)
    pal = pd.read_csv(os.path.join(H.RESULTS, "palindrome_features.tsv"), sep="\t")
    df = cohort.merge(pal, on="NUCCORE_ACC", how="inner")
    dfx = os.path.join(H.RESULTS, "defence_features.tsv")
    if os.path.exists(dfx):
        df = df.merge(pd.read_csv(dfx, sep="\t"), on="NUCCORE_ACC", how="left")
    for c in MECH_FEATURES:
        if c not in df.columns:
            df[c] = np.nan
    df["log10_length"] = np.log10(df["length"].astype(float))
    df["mob_conjugative"] = (df["mobility"].fillna("") == "conjugative").astype(int)
    df["mob_mobilizable"] = (df["mobility"].fillna("") == "mobilizable").astype(int)
    df["is_large"] = (df["length"].astype(float) >= LARGE_PLASMID).astype(int)
    # the defence counts are zero where defense-finder found nothing, not missing
    for c in ("antidefence_n", "anti_rm_n", "anti_crispr_n", "anti_sos_n",
              "orphan_mtase_n", "rm_complete_n", "defence_systems_n", "cds_n"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    return df


def matrix(sub, feats):
    X = sub[feats].astype(float)
    return X.fillna(X.median()).values


################## aim 1 ##################


def ols_effect(df, outcome, predictor, covars):
    # the effect of one predictor on one outcome with the covariates held fixed
    import statsmodels.api as sm

    use = df[[outcome, predictor] + covars].replace([np.inf, -np.inf], np.nan).dropna()
    if len(use) < 30 or use[predictor].nunique() < 2:
        return None
    X = sm.add_constant(use[[predictor] + covars].astype(float))
    m = sm.OLS(use[outcome].astype(float), X).fit()
    ci = m.conf_int().loc[predictor]
    return {
        "n": len(use),
        "beta": float(m.params[predictor]),
        "ci_low": float(ci[0]),
        "ci_high": float(ci[1]),
        "p": float(m.pvalues[predictor]),
        "r2": float(m.rsquared),
    }


def holm(pvals):
    # holm correction, returns the adjusted p values in the original order
    order = np.argsort(pvals)
    n = len(pvals)
    adj = np.empty(n)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def aim1_tests(df):
    rows = []
    covars = ["log10_length", "gc", "mob_conjugative", "mob_mobilizable"]

    ################## does a broad host range go with more avoidance ##################

    sub = df[df["label_broad_host"].notna()].copy()
    sub["broad"] = sub["label_broad_host"].astype(float)
    for feat in ("pal4_mean_log2_oe", "pal6_mean_log2_oe", "pal4_frac_avoided", "pal6_frac_avoided"):
        res = ols_effect(sub, feat, "broad", covars)
        if res:
            rows.append(dict(family="aim1a_host_range", outcome=feat, predictor="broad_host_range",
                             adjusted_for="length, gc, mobility", **res))
        a = sub.loc[sub["broad"] == 1, feat].dropna()
        b = sub.loc[sub["broad"] == 0, feat].dropna()
        if len(a) > 10 and len(b) > 10:
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            rows.append(dict(family="aim1a_host_range_unadjusted", outcome=feat,
                             predictor="broad_host_range", adjusted_for="nothing",
                             n=len(a) + len(b), beta=float(a.median() - b.median()),
                             ci_low=np.nan, ci_high=np.nan, p=float(p), r2=np.nan))

    ################## avoidance against carried anti defence ##################

    # the trade off: if a plasmid carries anti defence genes, does it need to
    # avoid palindromes as much. tested in the two size classes separately
    for size_name, size_sel in (("compact_under_50kb", df["is_large"] == 0),
                                ("large_50kb_and_up", df["is_large"] == 1)):
        s = df[size_sel]
        for feat in ("pal4_mean_log2_oe", "pal6_mean_log2_oe"):
            for carried in ("antidefence_n", "orphan_mtase_n"):
                res = ols_effect(s, feat, carried, ["log10_length", "gc"])
                if res:
                    rows.append(dict(family="aim1b_tradeoff_" + size_name, outcome=feat,
                                     predictor=carried, adjusted_for="length, gc", **res))
        for carried in ("antidefence_n", "orphan_mtase_n", "rm_complete_n"):
            if carried in s.columns and s[carried].notna().sum() > 30:
                rows.append(dict(family="aim1b_counts_" + size_name, outcome=carried,
                                 predictor="median_per_plasmid", adjusted_for="nothing",
                                 n=int(s[carried].notna().sum()), beta=float(s[carried].median()),
                                 ci_low=np.nan, ci_high=np.nan, p=np.nan, r2=np.nan))

    out = pd.DataFrame(rows)
    if len(out):
        # the correction runs inside each family of tests, not over everything
        out["p_holm"] = np.nan
        for fam, g in out.groupby("family"):
            ps = g["p"].values
            ok = ~np.isnan(ps)
            if ok.sum() > 0:
                adj = np.full(len(ps), np.nan)
                adj[ok] = holm(ps[ok])
                out.loc[g.index, "p_holm"] = adj
    return out


################## the controls ##################


def null_control(df):
    # the dinucleotide shuffled sequences against the real ones, same plasmids
    path = os.path.join(H.RESULTS, "palindrome_null.tsv")
    if not os.path.exists(path):
        return pd.DataFrame()
    null = pd.read_csv(path, sep="\t")
    rows = []
    for col in ("pal4_mean_log2_oe", "pal6_mean_log2_oe", "pal4_frac_avoided", "pal6_frac_avoided"):
        nm = null.groupby("NUCCORE_ACC")[col].mean().rename("shuffled")
        both = df.set_index("NUCCORE_ACC")[[col]].join(nm, how="inner").dropna()
        if len(both) < 10:
            continue
        w, p = stats.wilcoxon(both[col], both["shuffled"])
        diff = both[col] - both["shuffled"]
        rows.append({
            "measure": col,
            "n_plasmids": len(both),
            "real_mean": float(both[col].mean()),
            "shuffled_mean": float(both["shuffled"].mean()),
            "mean_difference": float(diff.mean()),
            "ci_low": float(diff.mean() - 1.96 * diff.sem()),
            "ci_high": float(diff.mean() + 1.96 * diff.sem()),
            "wilcoxon_p": float(p),
        })
    return pd.DataFrame(rows)


def confounding_audit(df):
    # for every feature: how strongly does it track length and gc, and how
    # strongly does it track the label. a feature that follows length more
    # closely than the label is a warning, not a result
    rows = []
    for target, col in TARGETS.items():
        sub = df[df[col].notna()]
        if len(sub) < 30:
            continue
        y = sub[col].astype(float)
        for feat in MECH_FEATURES:
            v = pd.to_numeric(sub[feat], errors="coerce")
            ok = v.notna()
            if ok.sum() < 30 or v[ok].nunique() < 3:
                continue
            r_len = stats.spearmanr(v[ok], sub.loc[ok, "log10_length"]).statistic
            r_gc = stats.spearmanr(v[ok], sub.loc[ok, "gc"]).statistic
            r_y = stats.pointbiserialr(y[ok], v[ok]).statistic if y[ok].nunique() == 2 else np.nan
            res = ols_effect(sub.assign(_f=v), "_f", col, ["log10_length", "gc"])
            rows.append({
                "target": target,
                "feature": feat,
                "spearman_with_log_length": float(r_len),
                "spearman_with_gc": float(r_gc),
                "correlation_with_label": float(r_y) if r_y == r_y else np.nan,
                "follows_length_more_than_label": bool(abs(r_len) > abs(r_y)) if r_y == r_y else None,
                "label_effect_adjusted_beta": res["beta"] if res else np.nan,
                "label_effect_adjusted_p": res["p"] if res else np.nan,
            })
    return pd.DataFrame(rows)


def carbapenemase_audit(df):
    # the length matched comparison: kpc and oxa-48 carrying backbones against
    # ndm carrying ones
    rows = []
    for size_name, sel in (("all", df["length"].notna()),
                           ("compact_under_50kb", df["is_large"] == 0),
                           ("large_50kb_and_up", df["is_large"] == 1)):
        s = df[sel]
        a = s[(s["has_kpc"] == 1) | (s["has_oxa48"] == 1)]
        b = s[s["has_ndm"] == 1]
        for feat in ("pal4_mean_log2_oe", "pal6_mean_log2_oe", "antidefence_n", "orphan_mtase_n"):
            x = pd.to_numeric(a[feat], errors="coerce").dropna()
            y = pd.to_numeric(b[feat], errors="coerce").dropna()
            if len(x) < 8 or len(y) < 8:
                continue
            u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
            rows.append({
                "size_class": size_name,
                "feature": feat,
                "n_kpc_or_oxa48": len(x),
                "n_ndm": len(y),
                "median_kpc_or_oxa48": float(x.median()),
                "median_ndm": float(y.median()),
                "mannwhitney_p": float(p),
            })
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["mannwhitney_p"].values)
    return out


################## the folds, worked out once and shared ##################


def make_folds(y, groups, n_splits, seed, kind):
    # returns one fold number per row. every model family is handed these same
    # numbers, which is the only way the comparison between them is fair
    fold = np.full(len(y), -1, dtype=int)
    X = np.zeros((len(y), 1))
    if kind == "random":
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split = splitter.split(X)
    else:
        n_splits = min(n_splits, len(np.unique(groups)))
        splitter = GroupKFold(n_splits=n_splits)
        split = splitter.split(X, y, groups)
    for k, (_tr, te) in enumerate(split):
        fold[te] = k
    return fold


################## the three model families ##################


def build_model(name, seed):
    if name == "logistic_l2":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(penalty="l2", C=1.0, max_iter=5000, solver="lbfgs")),
        ])
    if name == "gbm_calibrated":
        return CalibratedClassifierCV(
            HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06,
                                           max_leaf_nodes=15, min_samples_leaf=20,
                                           l2_regularization=1.0, random_state=seed),
            method="isotonic", cv=3,
        )
    if name == "tabpfn":
        # the model weights are a few hundred MB. they go inside the project so
        # they are not written to a system disk that may have little room left
        cache = os.path.join(H.WORK, "tabpfn_models")
        os.makedirs(cache, exist_ok=True)
        os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", cache)
        from tabpfn import TabPFNClassifier

        return TabPFNClassifier(device="cpu", n_estimators=TABPFN_ESTIMATORS,
                                random_state=seed, ignore_pretraining_limits=True)
    raise ValueError("no model called {0}".format(name))


def tabpfn_available():
    try:
        import tabpfn  # noqa: F401

        return True
    except Exception:
        return False


def cap_training_rows(X, y, seed, notes):
    # tabpfn was trained on tables up to a certain size. if a training fold is
    # bigger we take a seeded sample that keeps the share of positives, and
    # write down that we did
    if len(y) <= TABPFN_MAX_TRAIN_ROWS:
        return X, y
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    share = TABPFN_MAX_TRAIN_ROWS / len(y)
    keep = np.concatenate([
        rng.choice(pos, max(1, int(round(len(pos) * share))), replace=False),
        rng.choice(neg, max(1, int(round(len(neg) * share))), replace=False),
    ])
    rng.shuffle(keep)
    notes.append("capped a training fold from {0} to {1} rows".format(len(y), len(keep)))
    return X[keep], y[keep]


def oof_predict(name, X, y, fold, seed, notes=None):
    # out of fold predictions using fold numbers that were decided elsewhere
    pred = np.full(len(y), np.nan)
    notes = notes if notes is not None else []
    for k in sorted(set(fold[fold >= 0])):
        te = fold == k
        tr = (~te) & (fold >= 0)
        if len(np.unique(y[tr])) < 2 or te.sum() == 0:
            continue
        Xtr, ytr = X[tr], y[tr]
        if name == "tabpfn":
            Xtr, ytr = cap_training_rows(Xtr, ytr, seed, notes)
        m = build_model(name, seed)
        m.fit(Xtr, ytr)
        pred[te] = m.predict_proba(X[te])[:, 1]
    return pred


################## scoring ##################


def ece(y, p, bins=10):
    # expected calibration error, the average gap between confidence and
    # the share that actually turned out positive
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        sel = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= 1.0)
        if sel.sum() == 0:
            continue
        total += sel.sum() / len(p) * abs(y[sel].mean() - p[sel].mean())
    return float(total)


def score(y, p):
    ok = ~np.isnan(p)
    if ok.sum() < 10 or len(np.unique(y[ok])) < 2:
        return {"auroc": np.nan, "auprc": np.nan, "brier": np.nan, "ece": np.nan, "n": int(ok.sum())}
    return {
        "auroc": float(roc_auc_score(y[ok], p[ok])),
        "auprc": float(average_precision_score(y[ok], p[ok])),
        "brier": float(brier_score_loss(y[ok], p[ok])),
        "ece": ece(y[ok], p[ok]),
        "n": int(ok.sum()),
    }


def paired_bootstrap_delta(y, p_a, p_b, reps, seed):
    # the gap in auroc between two sets of predictions on the same rows
    rng = np.random.default_rng(seed)
    ok = ~np.isnan(p_a) & ~np.isnan(p_b)
    y, p_a, p_b = y[ok], p_a[ok], p_b[ok]
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    if len(idx_pos) < 5 or len(idx_neg) < 5:
        return np.nan, np.nan, np.nan
    out = []
    for _ in range(reps):
        take = np.concatenate([rng.choice(idx_pos, len(idx_pos), replace=True),
                               rng.choice(idx_neg, len(idx_neg), replace=True)])
        try:
            out.append(roc_auc_score(y[take], p_b[take]) - roc_auc_score(y[take], p_a[take]))
        except ValueError:
            continue
    if not out:
        return np.nan, np.nan, np.nan
    out = np.array(out)
    return float(out.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def permutation_p(name, X, y, groups, fold, seed, reps, observed):
    # labels are shuffled between whole clusters, because every plasmid in a
    # cluster carries the same label and shuffling rows would break that
    rng = np.random.default_rng(seed)
    uniq = pd.unique(groups)
    gmap = {g: i for i, g in enumerate(uniq)}
    gi = np.array([gmap[g] for g in groups])
    lab = np.array([y[gi == i][0] for i in range(len(uniq))])
    hits = 0
    done = 0
    for _ in range(reps):
        y_perm = rng.permutation(lab)[gi]
        if len(np.unique(y_perm)) < 2:
            continue
        s = score(y_perm, oof_predict(name, X, y_perm, fold, seed))
        done += 1
        if not np.isnan(s["auroc"]) and s["auroc"] >= observed:
            hits += 1
    if done == 0:
        return np.nan, 0
    return (hits + 1) / (done + 1), done


def conformal_sets(y, p, alpha, seed):
    # split conformal: half the rows set the cut, the other half are scored
    rng = np.random.default_rng(seed)
    ok = ~np.isnan(p)
    y, p = y[ok], p[ok]
    n = len(y)
    if n < 40:
        return {}
    idx = rng.permutation(n)
    cal, test = idx[: n // 2], idx[n // 2 :]
    # the score of the true label, low means the model was confident and right
    s_cal = np.where(y[cal] == 1, 1 - p[cal], p[cal])
    q = np.quantile(s_cal, min(1.0, (1 - alpha) * (1 + 1 / len(s_cal))))
    keep1 = (1 - p[test]) <= q
    keep0 = p[test] <= q
    size = keep0.astype(int) + keep1.astype(int)
    covered = np.where(y[test] == 1, keep1, keep0)
    return {
        "alpha": alpha,
        "n_calibration": len(cal),
        "n_test": len(test),
        "empirical_coverage": float(covered.mean()),
        "mean_set_size": float(size.mean()),
        "share_singletons": float((size == 1).mean()),
        "share_empty": float((size == 0).mean()),
        "share_both_labels": float((size == 2).mean()),
    }


################## main ##################


def main():
    ap = argparse.ArgumentParser(description="aim 1 statistics and the aim 2 benchmark")
    ap.add_argument("--folds", type=int, default=5, help="cross validation folds")
    ap.add_argument("--perm", type=int, default=1000, help="label permutations for the logistic model")
    ap.add_argument("--perm-gbm", type=int, default=200,
                    help="label permutations for the boosted trees, 0 to skip them")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap replicates for the auroc gap")
    ap.add_argument("--no-tabpfn", action="store_true", help="leave the foundation model out of the run")
    ap.add_argument("--seed", type=int, default=20241231, help="seed for every random choice here")
    ap.add_argument("--threads", type=int, default=1, help="kept so every step takes the same options")
    args = ap.parse_args()
    started = time.time()
    H.ensure_dirs()

    df = build_table()
    H.say(STEP, "{0} plasmids in the modelling table".format(len(df)))

    use_tabpfn = (not args.no_tabpfn) and tabpfn_available()
    families = ["logistic_l2", "gbm_calibrated"] + (["tabpfn"] if use_tabpfn else [])
    if use_tabpfn:
        import tabpfn

        H.say(STEP, "tabpfn {0} will run on the cpu with {1} passes per fit".format(
            getattr(tabpfn, "__version__", "unknown"), TABPFN_ESTIMATORS))
    else:
        H.say(STEP, "tabpfn is not installed or was switched off, running the other two families")

    ################## aim 1 ##################

    H.say(STEP, "aim 1: palindrome avoidance against host range and against carried anti defence")
    a1 = aim1_tests(df)
    a1.to_csv(os.path.join(H.RESULTS, "aim1_stats.tsv"), sep="\t", index=False)
    for _, r in a1[a1["family"] == "aim1a_host_range"].iterrows():
        H.say(STEP, "  {0}: broad minus narrow {1:+.4f} (95% CI {2:+.4f} to {3:+.4f}), holm p {4:.3g}".format(
            r["outcome"], r["beta"], r["ci_low"], r["ci_high"], r["p_holm"]))

    ################## the controls that need no model ##################

    H.say(STEP, "control 1: the dinucleotide shuffled sequences")
    nc = null_control(df)
    nc.to_csv(os.path.join(H.RESULTS, "control_dinucleotide_null.tsv"), sep="\t", index=False)
    for _, r in nc.iterrows():
        H.say(STEP, "  {0}: real {1:.4f} against shuffled {2:.4f}, difference {3:+.4f}, p {4:.3g}".format(
            r["measure"], r["real_mean"], r["shuffled_mean"], r["mean_difference"], r["wilcoxon_p"]))

    H.say(STEP, "control 2: how much each feature follows length and gc")
    ca = confounding_audit(df)
    ca.to_csv(os.path.join(H.RESULTS, "control_length_gc_audit.tsv"), sep="\t", index=False)
    if len(ca):
        flagged = ca[ca["follows_length_more_than_label"] == True]
        H.say(STEP, "  {0} of {1} feature and target pairs track length more than the label".format(
            len(flagged), len(ca)))
    carbapenemase_audit(df).to_csv(
        os.path.join(H.RESULTS, "control_carbapenemase_audit.tsv"), sep="\t", index=False)

    ################## aim 2 ##################

    metrics = []
    deltas = []
    perms = []
    conf = []
    shap_rows = []
    fold_rows = []
    tabpfn_notes = []
    preds = {}

    for target, col in TARGETS.items():
        sub = df[df[col].notna()].copy().reset_index(drop=True)
        y = sub[col].astype(int).values
        groups = sub["mob_primary"].astype(str).values
        reps = sub["replicon_family_main"].astype(str).values
        if len(sub) < 60 or len(np.unique(y)) < 2:
            H.say(STEP, "{0}: too few labelled plasmids to model".format(target))
            continue
        H.say(STEP, "{0}: {1} plasmids, {2} positive, {3} clusters".format(
            target, len(sub), int(y.sum()), len(np.unique(groups))))

        ################## the folds, once ##################

        folds = {
            "cluster_disjoint": make_folds(y, groups, args.folds, args.seed, "grouped"),
            "random": make_folds(y, groups, args.folds, args.seed, "random"),
            "replicon_family_disjoint": make_folds(y, reps, args.folds, args.seed, "grouped"),
        }
        for split_name, fold in folds.items():
            for acc, cl, mash, rf, f in zip(sub["NUCCORE_ACC"], groups, sub["mash_cluster"], reps, fold):
                fold_rows.append({"target": target, "split": split_name, "NUCCORE_ACC": acc,
                                  "mob_primary": cl, "mash_cluster": mash,
                                  "replicon_family": rf, "fold": int(f)})

        ################## every family on every feature set ##################

        for set_name, feats in FEATURE_SETS.items():
            X = matrix(sub, feats)
            for name in families:
                for split_name, fold in folds.items():
                    if name == "tabpfn" and split_name not in TABPFN_SPLITS:
                        continue
                    t0 = time.time()
                    p = oof_predict(name, X, y, fold, args.seed, tabpfn_notes)
                    s = score(y, p)
                    metrics.append(dict(target=target, feature_set=set_name, model=name,
                                        split=split_name, n_positive=int(y.sum()),
                                        fit_seconds=round(time.time() - t0, 1), **s))
                    preds[(target, set_name, name, split_name)] = p
                    H.say(STEP, "  {0} {1} {2} {3}: auroc {4}".format(
                        target, set_name, name, split_name,
                        "n/a" if np.isnan(s["auroc"]) else "{0:.3f}".format(s["auroc"])))

        ################## the gaps ##################

        for name in families:
            pa = preds.get((target, "baseline", name, "cluster_disjoint"))
            pb = preds.get((target, "mechanistic", name, "cluster_disjoint"))
            if pa is None or pb is None:
                continue
            d, lo, hi = paired_bootstrap_delta(y, pa, pb, args.boot, args.seed)
            deltas.append({"target": target, "comparison": "mechanistic_minus_baseline",
                           "model": name, "split": "cluster_disjoint", "delta_auroc": d,
                           "ci_low": lo, "ci_high": hi, "bootstrap_reps": args.boot})
            H.say(STEP, "  {0} {1}: mechanistic minus baseline auroc {2:+.3f} (95% CI {3:+.3f} to {4:+.3f})".format(
                target, name, d, lo, hi))

        # the foundation model against the boosted trees, same rows same folds
        if use_tabpfn:
            for set_name in FEATURE_SETS:
                for split_name in TABPFN_SPLITS:
                    pg = preds.get((target, set_name, "gbm_calibrated", split_name))
                    pt = preds.get((target, set_name, "tabpfn", split_name))
                    if pg is None or pt is None:
                        continue
                    d, lo, hi = paired_bootstrap_delta(y, pg, pt, args.boot, args.seed)
                    deltas.append({"target": target, "comparison": "tabpfn_minus_gbm",
                                   "model": set_name, "split": split_name, "delta_auroc": d,
                                   "ci_low": lo, "ci_high": hi, "bootstrap_reps": args.boot})
                    H.say(STEP, "  {0} {1} {2}: tabpfn minus boosted trees auroc {3:+.3f} (95% CI {4:+.3f} to {5:+.3f})".format(
                        target, set_name, split_name, d, lo, hi))

        ################## how much a random split would flatter each family ##################

        for name in families:
            sd = score(y, preds[(target, "mechanistic", name, "cluster_disjoint")])
            sr = score(y, preds[(target, "mechanistic", name, "random")])
            metrics.append(dict(target=target, feature_set="mechanistic", model=name,
                                split="leakage_inflation", n_positive=int(y.sum()),
                                fit_seconds=np.nan,
                                auroc=sr["auroc"] - sd["auroc"], auprc=np.nan,
                                brier=np.nan, ece=np.nan, n=sd["n"]))
            H.say(STEP, "  {0} {1}: random split auroc {2:.3f} against cluster disjoint {3:.3f}, inflation {4:+.3f}".format(
                target, name, sr["auroc"], sd["auroc"], sr["auroc"] - sd["auroc"]))

        ################## permutation nulls ##################

        X = matrix(sub, FEATURE_SETS["mechanistic"])
        for name, reps_n in (("logistic_l2", args.perm), ("gbm_calibrated", args.perm_gbm)):
            if reps_n <= 0:
                H.say(STEP, "  {0} {1}: no permutation null asked for, skipping".format(target, name))
                continue
            observed = score(y, preds[(target, "mechanistic", name, "cluster_disjoint")])["auroc"]
            H.say(STEP, "  {0} {1}: running {2} label permutations".format(target, name, reps_n))
            p_perm, done = permutation_p(name, X, y, groups, folds["cluster_disjoint"],
                                         args.seed, reps_n, observed)
            perms.append({"target": target, "model": name, "observed_auroc": observed,
                          "permutations": done, "p_permutation": p_perm})
            H.say(STEP, "    observed auroc {0:.3f}, permutation p {1:.4g} over {2} runs".format(
                observed, p_perm, done))

        ################## prediction sets ##################

        for name in families:
            for alpha in (0.1, 0.2):
                c = conformal_sets(y, preds[(target, "mechanistic", name, "cluster_disjoint")],
                                   alpha, args.seed)
                if c:
                    c.update({"target": target, "model": name, "split": "cluster_disjoint"})
                    conf.append(c)

        ################## what the trees leaned on ##################

        try:
            import shap

            feats = FEATURE_SETS["mechanistic"]
            X = matrix(sub, feats)
            gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=15,
                                                min_samples_leaf=20, l2_regularization=1.0,
                                                random_state=args.seed).fit(X, y)
            take = np.random.default_rng(args.seed).choice(len(X), size=min(400, len(X)), replace=False)
            vals = shap.TreeExplainer(gb).shap_values(X[take])
            if isinstance(vals, list):
                vals = vals[-1]
            for f, v in zip(feats, np.abs(vals).mean(axis=0)):
                shap_rows.append({"target": target, "feature": f, "mean_abs_shap": float(v)})
            np.savetxt(os.path.join(H.RESULTS, "shap_values_{0}.tsv".format(target)),
                       vals, delimiter="\t", header="\t".join(feats), comments="")
        except Exception as err:
            H.say(STEP, "  shap did not run for {0} ({1})".format(target, err))

        ################## calibration curves, one per family ##################

        for name in families:
            p = preds[(target, "mechanistic", name, "cluster_disjoint")]
            ok = ~np.isnan(p)
            if ok.sum() <= 50:
                continue
            q = pd.qcut(p[ok], 10, duplicates="drop")
            cal = pd.DataFrame({"bin": q, "p": p[ok], "y": y[ok]}).groupby("bin", observed=True).agg(
                mean_predicted=("p", "mean"), share_positive=("y", "mean"), n=("y", "size"))
            cal.insert(0, "model", name)
            cal.insert(0, "target", target)
            cal.to_csv(os.path.join(H.RESULTS, "calibration_{0}_{1}.tsv".format(target, name)), sep="\t")

    ################## write everything out ##################

    met = pd.DataFrame(metrics)
    met.to_csv(os.path.join(H.RESULTS, "model_metrics.tsv"), sep="\t", index=False)
    dlt = pd.DataFrame(deltas)
    dlt.to_csv(os.path.join(H.RESULTS, "delta_auroc_bootstrap.tsv"), sep="\t", index=False)
    pd.DataFrame(perms).to_csv(os.path.join(H.RESULTS, "permutation_null.tsv"), sep="\t", index=False)
    cf = pd.DataFrame(conf)
    cf.to_csv(os.path.join(H.RESULTS, "conformal_intervals.tsv"), sep="\t", index=False)
    pd.DataFrame(shap_rows).to_csv(os.path.join(H.RESULTS, "shap_summary.tsv"), sep="\t", index=False)
    pd.DataFrame(fold_rows).to_csv(os.path.join(H.RESULTS, "cv_folds.tsv"), sep="\t", index=False)

    ################## the three families side by side ##################

    # one table that answers the out of distribution question directly: does a
    # tabular foundation model hold up better than the classical models when
    # the test plasmids come from clusters it has never seen
    rows = []
    for (target, set_name, name, split_name), p in preds.items():
        if split_name not in ("cluster_disjoint", "random"):
            continue
        sub = df[df[TARGETS[target]].notna()]
        y = sub[TARGETS[target]].astype(int).values
        s = score(y, p)
        c10 = conformal_sets(y, p, 0.1, args.seed)
        row = {"target": target, "feature_set": set_name, "model": name, "split": split_name}
        row.update({k: s[k] for k in ("auroc", "auprc", "brier", "ece", "n")})
        row["conformal_coverage_at_90"] = c10.get("empirical_coverage", np.nan)
        row["conformal_mean_set_size"] = c10.get("mean_set_size", np.nan)
        fit = met[(met["target"] == target) & (met["feature_set"] == set_name) &
                  (met["model"] == name) & (met["split"] == split_name)]
        row["fit_seconds"] = float(fit["fit_seconds"].iloc[0]) if len(fit) else np.nan
        rows.append(row)
    comp = pd.DataFrame(rows)
    if len(comp):
        # the inflation a random split buys each family, on the same rows
        wide = comp.pivot_table(index=["target", "feature_set", "model"],
                                columns="split", values="auroc")
        if "random" in wide.columns and "cluster_disjoint" in wide.columns:
            wide["random_split_inflation"] = wide["random"] - wide["cluster_disjoint"]
            wide = wide.reset_index()
            comp = comp.merge(wide[["target", "feature_set", "model", "random_split_inflation"]],
                              on=["target", "feature_set", "model"], how="left")
        for _, r in dlt[dlt["comparison"] == "tabpfn_minus_gbm"].iterrows():
            comp.loc[(comp["target"] == r["target"]) & (comp["feature_set"] == r["model"]) &
                     (comp["model"] == "tabpfn") & (comp["split"] == r["split"]),
                     "tabpfn_minus_gbm_delta_auroc"] = r["delta_auroc"]
            comp.loc[(comp["target"] == r["target"]) & (comp["feature_set"] == r["model"]) &
                     (comp["model"] == "tabpfn") & (comp["split"] == r["split"]),
                     "tabpfn_minus_gbm_ci"] = "{0:+.3f} to {1:+.3f}".format(r["ci_low"], r["ci_high"])
        for _, r in dlt[dlt["comparison"] == "mechanistic_minus_baseline"].iterrows():
            comp.loc[(comp["target"] == r["target"]) & (comp["model"] == r["model"]) &
                     (comp["feature_set"] == "mechanistic") & (comp["split"] == r["split"]),
                     "mechanistic_minus_baseline_delta_auroc"] = r["delta_auroc"]
            comp.loc[(comp["target"] == r["target"]) & (comp["model"] == r["model"]) &
                     (comp["feature_set"] == "mechanistic") & (comp["split"] == r["split"]),
                     "mechanistic_minus_baseline_ci"] = "{0:+.3f} to {1:+.3f}".format(r["ci_low"], r["ci_high"])
        comp = comp.sort_values(["target", "feature_set", "model", "split"])
    comp.to_csv(os.path.join(H.RESULTS, "model_comparison_tabpfn.tsv"), sep="\t", index=False)

    ################## what tabpfn was asked to do ##################

    settings = {
        "tabpfn_used": bool(use_tabpfn),
        "tabpfn_device": "cpu",
        "tabpfn_n_estimators": TABPFN_ESTIMATORS,
        "tabpfn_max_train_rows": TABPFN_MAX_TRAIN_ROWS,
        "tabpfn_splits": list(TABPFN_SPLITS),
        "folds": args.folds,
        "seed": args.seed,
        "row_caps_applied": tabpfn_notes,
    }
    with open(os.path.join(H.LOGS, "tabpfn_settings.json"), "w", encoding="utf-8") as fh:
        json.dump(settings, fh, indent=2)
    if tabpfn_notes:
        for n in tabpfn_notes:
            H.say(STEP, n)
    else:
        H.say(STEP, "no training fold needed capping for tabpfn")

    H.say(STEP, "wrote the model metrics, the bootstrap intervals, the permutation nulls, the folds and the three family comparison")
    H.log_step(STEP, started, args.threads, "{0} rows modelled, families: {1}".format(len(df), ",".join(families)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
