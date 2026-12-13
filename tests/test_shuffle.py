#!/usr/bin/env python
# checks that the control shuffle really is a dinucleotide preserving shuffle
#
# the point of the control is that the shuffled sequence has exactly the same
# dinucleotide counts as the real one, so the gc content and the dinucleotide
# bias cannot explain any difference in palindrome avoidance. if the shuffle
# changed those counts the control would be worthless, so this is checked
# rather than assumed.

import random
import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conftest import load

P = load("05_palindrome_features.py")


def dinuc_counts(code):
    c = [int(x) for x in code if x < 4]
    out = {}
    for i in range(len(c) - 1):
        key = (c[i], c[i + 1])
        out[key] = out.get(key, 0) + 1
    return out


def mono_counts(code):
    out = {}
    for x in code:
        if x < 4:
            out[int(x)] = out.get(int(x), 0) + 1
    return out


def test_shuffle_keeps_every_dinucleotide_count():
    rng = random.Random(42)
    for n in (200, 1000, 5000):
        seq = "".join(rng.choice("ACGTACGGTTAA") for _ in range(n))
        code = P.encode(seq)
        for _ in range(5):
            sh = P.dinucleotide_shuffle(code, rng)
            assert len(sh) == len([x for x in code if x < 4])
            assert dinuc_counts(sh) == dinuc_counts(code)
            assert mono_counts(sh) == mono_counts(code)


def test_shuffle_keeps_the_first_and_last_base():
    rng = random.Random(1)
    seq = "".join(rng.choice("ACGT") for _ in range(2000))
    code = P.encode(seq)
    for _ in range(5):
        sh = P.dinucleotide_shuffle(code, rng)
        assert sh[0] == code[0]
        assert sh[-1] == code[-1]


def test_shuffle_actually_moves_things():
    # a shuffle that returned the input would pass the counting checks above
    rng = random.Random(5)
    seq = "".join(rng.choice("ACGT") for _ in range(4000))
    code = P.encode(seq)
    same = 0
    for _ in range(5):
        sh = P.dinucleotide_shuffle(code, rng)
        if np.array_equal(sh, np.asarray(code)):
            same += 1
    assert same == 0


def test_shuffle_removes_a_planted_palindrome_depletion():
    # build a sequence that avoids GATC, then check the shuffle puts the site
    # back near where the composition alone would have it
    rng = random.Random(9)
    blocks = ["GATT", "GACT", "GAAT", "TATC", "CATC"]
    seq = "".join(rng.choice(blocks) for _ in range(3000))
    code = P.encode(seq)
    oe_real, _ = P.oe_ratios(code, 4, False)
    i = P.index_of("GATC")
    assert oe_real[i] < 0.5
    vals = []
    for _ in range(8):
        sh = P.dinucleotide_shuffle(code, rng)
        oe, _ = P.oe_ratios(sh, 4, False)
        if np.isfinite(oe[i]):
            vals.append(oe[i])
    assert len(vals) >= 5
    assert np.median(vals) > oe_real[i]


def test_shuffle_handles_short_and_odd_input():
    rng = random.Random(2)
    for seq in ("", "A", "AC", "ACGT", "NNNN", "ACGTNNNNACGT"):
        sh = P.dinucleotide_shuffle(P.encode(seq), rng)
        assert len(sh) == len([ch for ch in seq if ch in "ACGT"])
