#!/usr/bin/env python
# checks the palindrome counting and the observed over expected maths
#
# two kinds of check
#   cases worked out by hand, where the answer is exactly 1
#   the numpy counting against a plain dictionary count written from scratch,
#   on random sequences, which catches any slip in the rolling index

import os
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conftest import load

P = load("05_palindrome_features.py")


################## words and palindromes ##################


def test_word_index_round_trip():
    for k in (2, 3, 4, 6):
        for i in range(0, 4 ** k, max(1, 4 ** k // 50)):
            assert P.index_of(P.word_of(i, k)) == i


def test_palindrome_counts():
    # a palindrome of 4 bp is fixed by its first half, so there are 4^2 of them
    assert len(P.PAL4) == 16
    assert len(P.PAL6) == 64
    for i in P.PAL4:
        assert P.revcomp_index(i, 4) == i
    for i in P.PAL6:
        assert P.revcomp_index(i, 6) == i
    assert P.index_of("GATC") in P.PAL4
    assert P.index_of("GAATTC") in P.PAL6
    # not a palindrome, the other strand reads GGGG the other way round
    assert P.index_of("AAAA") not in P.PAL4


################## counting by hand, in a plain dictionary ##################


def naive_counts(seq, k, circular):
    s = seq.upper()
    if circular:
        s = s + s[: k - 1]
    comp = {"A": "T", "C": "G", "G": "C", "T": "A"}
    counts = {}
    for i in range(len(s) - k + 1):
        w = s[i : i + k]
        if any(ch not in comp for ch in w):
            continue
        rc = "".join(comp[ch] for ch in reversed(w))
        counts[w] = counts.get(w, 0) + 1
        counts[rc] = counts.get(rc, 0) + 1
    return counts


def test_kmer_counts_match_a_hand_count():
    rng = random.Random(7)
    for circular in (False, True):
        for _ in range(6):
            seq = "".join(rng.choice("ACGT") for _ in range(400))
            code = P.encode(seq)
            for k in (2, 3, 4, 5, 6):
                mine = P.kmer_counts(code, k, circular)
                hand = naive_counts(seq, k, circular)
                for w, n in hand.items():
                    assert mine[P.index_of(w)] == n, (w, k, circular)
                assert mine.sum() == sum(hand.values())


def test_counts_ignore_other_letters():
    code = P.encode("ACGTNNACGT")
    # of the seven windows of 4 bp, five hold an N and are dropped
    # the two that are left are both ACGT, which is counted on both strands
    counts = P.kmer_counts(code, 4, False)
    assert counts[P.index_of("ACGT")] == 4
    assert counts.sum() == 4


################## the ratio, worked out by hand ##################


def test_oe_is_exactly_one_for_a_single_site():
    # GATC on its own, read on both strands
    #   N(GATC) = 2, N(GAT) = N(ATC) = 2, N(AT) = 2
    #   E = 2 * 2 / 2 = 2, so O/E = 1
    oe, counts = P.oe_ratios(P.encode("GATC"), 4, False)
    i = P.index_of("GATC")
    assert counts[i] == 2
    assert oe[i] == pytest.approx(1.0)


def test_oe_is_exactly_one_for_a_tandem_repeat():
    # GATCGATC gives N(GATC) = 4, N(GAT) = N(ATC) = 4, N(AT) = 4
    oe, counts = P.oe_ratios(P.encode("GATCGATC"), 4, False)
    i = P.index_of("GATC")
    assert counts[i] == 4
    assert oe[i] == pytest.approx(1.0)


def test_oe_is_zero_when_the_site_is_missing_but_its_halves_are_not():
    # GATTATC holds GAT and ATC but never GATC
    seq = "GATTATC"
    oe, counts = P.oe_ratios(P.encode(seq), 4, False)
    i = P.index_of("GATC")
    assert counts[i] == 0
    assert oe[i] == pytest.approx(0.0)


def test_oe_matches_the_formula_on_random_sequences():
    # the same ratio, worked out from the hand counts rather than the arrays
    rng = random.Random(11)
    for circular in (False, True):
        seq = "".join(rng.choice("ACGT") for _ in range(3000))
        code = P.encode(seq)
        for k in (4, 6):
            oe, _ = P.oe_ratios(code, k, circular)
            nk = naive_counts(seq, k, circular)
            n1 = naive_counts(seq, k - 1, circular)
            n2 = naive_counts(seq, k - 2, circular)
            checked = 0
            for w in [P.word_of(i, k) for i in (P.PAL4 if k == 4 else P.PAL6)]:
                pre, suf, mid = w[:-1], w[1:], w[1:-1]
                if n2.get(mid, 0) <= 0:
                    continue
                exp = n1.get(pre, 0) * n1.get(suf, 0) / n2[mid]
                if exp <= 0:
                    continue
                assert oe[P.index_of(w)] == pytest.approx(nk.get(w, 0) / exp, rel=1e-9)
                checked += 1
            assert checked > 0


def test_markov_correction_removes_a_composition_effect():
    # a sequence built heavily of G and C still has O/E near 1 for a GC rich
    # palindrome, because the correction already accounts for the composition
    rng = random.Random(3)
    seq = "".join(rng.choice("GGCCAT") for _ in range(20000))
    oe, _ = P.oe_ratios(P.encode(seq), 4, False)
    vals = oe[P.PAL4]
    vals = vals[np.isfinite(vals)]
    assert abs(np.median(vals) - 1.0) < 0.1


################## the summary of a plasmid ##################


def test_summarise_reports_avoided_sites():
    oe = np.ones(256)
    pal = P.PAL4
    oe[pal[0]] = 0.5
    oe[pal[1]] = 0.25
    s = P.summarise(oe, pal)
    assert s["n_avoided"] == 2
    assert s["frac_avoided"] == pytest.approx(2 / 16)
    assert s["min_log2"] == pytest.approx(-2.0)
