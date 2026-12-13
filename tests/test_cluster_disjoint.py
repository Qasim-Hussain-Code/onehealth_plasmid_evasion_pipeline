#!/usr/bin/env python
# checks no cluster is split across a fold
# otherwise the auroc climbs for nothing

import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conftest import load

M = load("07_model_benchmark.py")
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def test_grouped_folds_never_share_a_group():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(60), rng.integers(1, 6, 60))
    y = (groups % 3 == 0).astype(int)
    X = rng.normal(size=(len(groups), 4))
    seen_test = set()
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        assert set(groups[tr]).isdisjoint(set(groups[te]))
        seen_test |= set(groups[te])
    # and every group is tested exactly once
    assert seen_test == set(groups)


def test_a_random_split_does_share_groups():
    # the audit needs this split to leak
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(40), 4)
    X = rng.normal(size=(len(groups), 3))
    shared = 0
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=0).split(X):
        if set(groups[tr]) & set(groups[te]):
            shared += 1
    assert shared == 5


def test_real_cohort_folds_are_disjoint_on_cluster_and_on_near_identical_group():
    path = os.path.join(RESULTS, "cohort.tsv")
    if not os.path.exists(path):
        return
    co = pd.read_csv(path, sep="\t", low_memory=False)
    for label in ("label_broad_host", "label_cross_sector_amr"):
        if label not in co.columns:
            continue
        sub = co[co[label].notna()]
        if len(sub) < 50:
            continue
        groups = sub["mob_primary"].astype(str).values
        mash = sub["mash_cluster"].astype(str).values
        y = sub[label].astype(int).values
        X = np.zeros((len(sub), 1))
        n_splits = min(5, len(np.unique(groups)))
        for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
            assert set(groups[tr]).isdisjoint(set(groups[te]))
            # nor a near identical plasmid
            assert set(mash[tr]).isdisjoint(set(mash[te]))


def test_permutation_keeps_one_label_per_cluster():
    # labels move between clusters, never within one
    rng = np.random.default_rng(3)
    groups = np.repeat(np.array(["c%d" % i for i in range(30)]), 3)
    lab = np.repeat(rng.integers(0, 2, 30), 3)
    uniq = pd.unique(groups)
    gmap = {g: i for i, g in enumerate(uniq)}
    gi = np.array([gmap[g] for g in groups])
    per_cluster = np.array([lab[gi == i][0] for i in range(len(uniq))])
    perm = rng.permutation(per_cluster)
    y_perm = perm[gi]
    # same positives, still one value per cluster
    assert y_perm.sum() == lab.sum()
    for i in range(len(uniq)):
        assert len(set(y_perm[gi == i])) == 1


def test_holm_adjustment():
    # smallest p times n, never decreasing
    p = np.array([0.001, 0.02, 0.5])
    adj = M.holm(p)
    assert adj[0] == 0.003
    assert adj[1] == 0.04
    assert adj[2] == 0.5
    assert np.all(np.diff(adj[np.argsort(p)]) >= 0)
    assert np.all(M.holm(np.array([0.4, 0.4, 0.4])) <= 1.0)


def test_ece_is_zero_for_a_perfectly_calibrated_split():
    # right and certain, no gap to report
    y = np.array([0] * 50 + [1] * 50)
    p = np.array([0.0] * 50 + [1.0] * 50)
    assert M.ece(y, p) == 0.0
    # 0.5 with half positive is calibrated too
    assert M.ece(np.array([0, 1] * 50), np.full(100, 0.5)) == 0.0
    # confident and wrong is the worst case
    assert M.ece(np.array([0] * 50 + [1] * 50), np.array([1.0] * 50 + [0.0] * 50)) == 1.0
