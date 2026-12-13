#!/usr/bin/env python
# checks the statistics the exploratory step leans on
#
# two of them matter most. the first is that a target is never predicted from
# a column it is built from: asking whether a plasmid carries an anti
# restriction gene, while handing the model the count of those genes, gives a
# perfect score and says nothing. that happened once and the guard below is
# what stops it coming back. the second is that residualising really does take
# the covariate out, because every comparison in that step is made on residuals.

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conftest import load

G = load("09_gate0_exploratory.py")
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


################## effect size ##################


def test_cliffs_delta_is_zero_for_two_identical_groups():
    rng = np.random.default_rng(0)
    a = rng.normal(size=300)
    assert abs(G.cliffs_delta(a, a.copy())) < 1e-9


def test_cliffs_delta_is_one_when_one_group_is_wholly_above_the_other():
    assert G.cliffs_delta([10, 11, 12], [1, 2, 3]) == pytest.approx(1.0)
    assert G.cliffs_delta([1, 2, 3], [10, 11, 12]) == pytest.approx(-1.0)


def test_cliffs_delta_has_the_sign_of_the_shift():
    rng = np.random.default_rng(1)
    a = rng.normal(loc=1.0, size=400)
    b = rng.normal(loc=0.0, size=400)
    d = G.cliffs_delta(a, b)
    assert d > 0.3
    assert G.cliffs_delta(b, a) == pytest.approx(-d)


################## residuals ##################


def test_residualising_removes_the_covariate():
    rng = np.random.default_rng(2)
    n = 500
    gc = rng.uniform(0.3, 0.7, n)
    y = 5.0 * gc + rng.normal(scale=0.1, size=n)
    df = pd.DataFrame({"y": y, "gc": gc})
    resid = G.residualise(df, "y", ["gc"])
    assert len(resid) == n
    # what is left no longer moves with gc
    from scipy import stats

    assert abs(stats.pearsonr(resid, gc)[0]) < 1e-9
    # and it is not simply the original column back again
    assert abs(stats.pearsonr(resid, y)[0]) < 0.9


def test_partial_correlation_drops_a_shared_driver():
    # x and y only move together because both follow gc, so once gc is taken
    # out there should be nothing left between them
    rng = np.random.default_rng(3)
    n = 800
    gc = rng.normal(size=n)
    x = gc + rng.normal(scale=0.3, size=n)
    y = gc + rng.normal(scale=0.3, size=n)
    df = pd.DataFrame({"x": x, "y": y, "gc": gc})
    raw = abs(np.corrcoef(x, y)[0, 1])
    res = G.partial_spearman(df, "x", "y", ["gc"])
    assert raw > 0.7
    assert abs(res["rho"]) < 0.15
    assert res["n"] == n


################## holm ##################


def test_holm_matches_the_hand_worked_case():
    adj = G.holm(np.array([0.001, 0.02, 0.5]))
    assert adj[0] == pytest.approx(0.003)
    assert adj[1] == pytest.approx(0.04)
    assert adj[2] == pytest.approx(0.5)


################## the guard against a circular score ##################


def test_a_target_is_never_predicted_from_what_it_is_made_of():
    # anti_rm_pos is anti_rm_n turned into yes or no, and antidefence_n counts
    # anti_rm_n inside it, so neither may be handed to the model
    path = os.path.join(RESULTS, "gate0_cv_auroc.tsv")
    if not os.path.exists(path):
        return
    cv = pd.read_csv(path, sep="\t")
    banned = {"carries an anti restriction gene": {"anti_rm_n", "antidefence_n",
                                                   "antidefence_per_kcds", "anti_rm_pos"}}
    for _, r in cv.iterrows():
        used = set(str(r["columns_used"]).split(","))
        for target, not_allowed in banned.items():
            if r["target"] == target:
                assert used.isdisjoint(not_allowed), (target, used & not_allowed)
    # and nothing scores a perfect auroc, which is what leakage looks like
    assert (cv["auroc"] < 0.99).all()


def test_the_exploratory_tables_do_not_overwrite_the_primary_ones():
    # every table this step writes starts with gate0_, so the primary results
    # cannot be touched by it
    import re

    src = open(os.path.join(os.path.dirname(RESULTS), "scripts",
                            "09_gate0_exploratory.py"), encoding="utf-8").read()
    # only the writing calls, so the tables it reads are not counted
    written = re.findall(r'to_csv\(\s*os\.path\.join\(H\.RESULTS,\s*"([^"]+)"', src)
    assert written, "no written tables found in the source"
    for name in written:
        assert name.startswith("gate0_"), name
    # and it writes one figure, which is the only other thing it leaves behind
    figures = re.findall(r'os\.path\.join\(H\.FIGURES,\s*"([^"]+)"', src)
    for name in figures:
        assert name.startswith("fig07_"), name
    # the tables it reads are the primary ones, and they are only read
    assert 'pd.read_csv(os.path.join(H.RESULTS, "cohort.tsv")' in src
