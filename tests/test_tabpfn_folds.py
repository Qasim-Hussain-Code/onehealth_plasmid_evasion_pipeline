#!/usr/bin/env python
# checks every family is handed the same folds
# the comparison only means something on identical rows
# a stand in estimator writes down its training rows

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conftest import load

M = load("07_model_benchmark.py")
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

FAMILIES = ["logistic_l2", "gbm_calibrated", "tabpfn"]


class Recorder:
    # writes down which rows it was handed
    # the first column of X is the row
    def __init__(self, store):
        self.store = store

    def fit(self, X, y):
        self.store.append(tuple(sorted(X[:, 0].astype(int).tolist())))
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        half = np.full(len(X), 0.5)
        return np.column_stack([half, half])


def fake_data(n=180, n_clusters=30, seed=0):
    rng = np.random.default_rng(seed)
    cluster = np.repeat(np.array(["c%02d" % i for i in range(n_clusters)]), n // n_clusters)
    # one label per cluster
    lab_per_cluster = rng.integers(0, 2, n_clusters)
    y = np.repeat(lab_per_cluster, n // n_clusters)
    # two near identical groups per cluster
    mash = np.array(["{0}_m{1}".format(c, i % 2) for i, c in enumerate(cluster)])
    X = np.column_stack([np.arange(len(y)), rng.normal(size=(len(y), 3))])
    return X, y, cluster, mash


def test_every_family_is_trained_on_the_same_rows(monkeypatch):
    X, y, cluster, _mash = fake_data()
    fold = M.make_folds(y, cluster, 5, 20241231, "grouped")
    seen = {}
    for name in FAMILIES:
        store = []
        monkeypatch.setattr(M, "build_model", lambda n, s, _st=store: Recorder(_st))
        M.oof_predict(name, X, y, fold, 20241231)
        seen[name] = store
    first = seen[FAMILIES[0]]
    assert len(first) == len(set(fold[fold >= 0]))
    for name in FAMILIES[1:]:
        assert seen[name] == first, name


def test_no_cluster_is_in_a_training_fold_and_its_test_fold(monkeypatch):
    X, y, cluster, mash = fake_data()
    fold = M.make_folds(y, cluster, 5, 20241231, "grouped")
    store = []
    monkeypatch.setattr(M, "build_model", lambda n, s, _st=store: Recorder(_st))
    M.oof_predict("tabpfn", X, y, fold, 20241231)
    for k, train_rows in zip(sorted(set(fold[fold >= 0])), store):
        test_rows = np.where(fold == k)[0]
        assert set(cluster[list(train_rows)]).isdisjoint(set(cluster[test_rows]))
        assert set(mash[list(train_rows)]).isdisjoint(set(mash[test_rows]))


def test_a_random_split_really_does_share_clusters():
    # the audit needs this split to leak
    _X, y, cluster, _mash = fake_data()
    fold = M.make_folds(y, cluster, 5, 20241231, "random")
    shared = 0
    for k in sorted(set(fold)):
        test_rows = np.where(fold == k)[0]
        train_rows = np.where(fold != k)[0]
        if set(cluster[train_rows]) & set(cluster[test_rows]):
            shared += 1
    assert shared == len(set(fold))


def test_every_row_is_tested_exactly_once():
    _X, y, cluster, _mash = fake_data()
    for kind, groups in (("grouped", cluster), ("random", cluster)):
        fold = M.make_folds(y, groups, 5, 20241231, kind)
        assert (fold >= 0).all()
        counts = pd.Series(fold).value_counts()
        assert counts.sum() == len(y)


def test_the_row_cap_keeps_the_share_of_positives():
    rng = np.random.default_rng(1)
    n = M.TABPFN_MAX_TRAIN_ROWS + 500
    y = (rng.random(n) < 0.3).astype(int)
    X = rng.normal(size=(n, 4))
    notes = []
    Xc, yc = M.cap_training_rows(X, y, 7, notes)
    assert len(yc) <= M.TABPFN_MAX_TRAIN_ROWS + 2
    assert len(notes) == 1
    assert abs(yc.mean() - y.mean()) < 0.02
    # a small enough table comes back untouched
    notes2 = []
    Xs, ys = M.cap_training_rows(X[:100], y[:100], 7, notes2)
    assert len(ys) == 100
    assert notes2 == []


def test_the_folds_the_real_run_wrote_are_disjoint():
    path = os.path.join(RESULTS, "cv_folds.tsv")
    if not os.path.exists(path):
        return
    folds = pd.read_csv(path, sep="\t", low_memory=False)
    for (target, split), g in folds.groupby(["target", "split"]):
        if split == "random":
            continue
        # the two splits keep different things whole
        # cluster disjoint keeps the backbone cluster
        # the replicon split keeps the family instead
        if split == "cluster_disjoint":
            keys = ["mob_primary", "mash_cluster"]
        else:
            keys = ["replicon_family"]
        keys = [k for k in keys if k in g.columns]
        for k in sorted(g["fold"].unique()):
            test = g[g["fold"] == k]
            train = g[g["fold"] != k]
            for key in keys:
                assert set(train[key]).isdisjoint(set(test[key])), (target, split, k, key)
        # every plasmid in exactly one fold
        assert g["NUCCORE_ACC"].duplicated().sum() == 0


def test_the_comparison_table_covers_the_families_that_ran():
    path = os.path.join(RESULTS, "model_comparison_tabpfn.tsv")
    if not os.path.exists(path):
        return
    comp = pd.read_csv(path, sep="\t")
    if not len(comp):
        return
    assert {"cluster_disjoint", "random"} <= set(comp["split"])
    assert {"logistic_l2", "gbm_calibrated"} <= set(comp["model"])
    for c in ("auroc", "brier", "ece", "conformal_coverage_at_90"):
        assert c in comp.columns
