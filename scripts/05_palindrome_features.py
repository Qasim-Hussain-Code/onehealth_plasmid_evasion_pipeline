#!/usr/bin/env python
# step 05: how strongly does each plasmid avoid short palindromes
#
# restriction enzymes mostly cut palindromes, so a plasmid that moves between
# hosts with different restriction systems gains from carrying fewer of those
# sites than its own base composition would give it. that is what we measure
# here, for all 16 palindromes of 4 bp and all 64 of 6 bp.
#
# the observed over expected ratio uses the highest order markov correction
# that the word length allows
#   for a 4 bp word  E = N(w1w2w3) * N(w2w3w4) / N(w2w3)
#   for a 6 bp word  E = N(w1..w5) * N(w2..w6) / N(w2..w5)
# that holds the gc content, the dinucleotide and the trinucleotide makeup of
# the plasmid fixed, so what is left is avoidance of the site itself.
#
# all words are counted on both strands, and circular records are counted
# round the join, which is where a few sites would otherwise be lost.
#
# the control: the same ratios are worked out on sequences that were shuffled
# so that every dinucleotide count stays exactly as it was. if the real
# plasmids are not more depleted than those, the depletion is an artefact of
# composition and not avoidance.
#
# usage: python scripts/05_palindrome_features.py [--null-subset 500] [--null-reps 3]

import argparse
import os
import random
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helpers as H

STEP = "05_palindromes"

BASES = "ACGT"
COMP = {0: 3, 1: 2, 2: 1, 3: 0}


################## words and their palindromes ##################


def word_of(index, k):
    out = []
    for _ in range(k):
        out.append(BASES[index & 3])
        index >>= 2
    return "".join(reversed(out))


def index_of(word):
    v = 0
    for ch in word:
        v = v * 4 + BASES.index(ch)
    return v


def revcomp_index(index, k):
    out = 0
    for _ in range(k):
        out = out * 4 + COMP[index & 3]
        index >>= 2
    return out


def palindromes(k):
    # a palindrome here is a word that reads the same on the other strand
    return [i for i in range(4 ** k) if revcomp_index(i, k) == i]


PAL4 = palindromes(4)
PAL6 = palindromes(6)


################## counting ##################

LUT = np.full(256, 255, dtype=np.uint8)
for i, b in enumerate(BASES):
    LUT[ord(b)] = i
    LUT[ord(b.lower())] = i


def encode(seq):
    return LUT[np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)]


def kmer_counts(code, k, circular):
    # counts every k-mer of the sequence on both strands
    if circular and len(code) >= k:
        code = np.concatenate([code, code[: k - 1]])
    n = len(code) - k + 1
    if n <= 0:
        return np.zeros(4 ** k, dtype=np.int64)
    valid = code < 4
    safe = np.where(valid, code, 0).astype(np.int64)
    idx = np.zeros(n, dtype=np.int64)
    ok = np.ones(n, dtype=bool)
    for j in range(k):
        idx = idx * 4 + safe[j : j + n]
        ok &= valid[j : j + n]
    counts = np.bincount(idx[ok], minlength=4 ** k).astype(np.int64)
    # add the other strand, so a word and its reverse complement share a count
    rc = np.array([revcomp_index(i, k) for i in range(4 ** k)])
    return counts + counts[rc]


def oe_ratios(code, k, circular):
    # the markov corrected observed over expected ratio of every k-mer
    nk = kmer_counts(code, k, circular)
    n1 = kmer_counts(code, k - 1, circular)
    n2 = kmer_counts(code, k - 2, circular)
    out = np.full(4 ** k, np.nan)
    for w in range(4 ** k):
        pre = w >> 2                      # w1..w(k-1)
        suf = w & (4 ** (k - 1) - 1)      # w2..wk
        mid = (w >> 2) & (4 ** (k - 2) - 1)  # w2..w(k-1)
        denom = n2[mid]
        if denom <= 0:
            continue
        exp = n1[pre] * n1[suf] / denom
        if exp > 0:
            out[w] = nk[w] / exp
    return out, nk


################## the dinucleotide preserving shuffle ##################


def dinucleotide_shuffle(code, rng):
    # Altschul and Erikson 1985. the sequence is an euler path through a graph
    # with one node per base, so any other euler path with the same first and
    # last base has exactly the same dinucleotide counts. we pick one at random.
    c = [int(x) for x in code if x < 4]
    n = len(c)
    if n < 4:
        return np.array(c, dtype=np.uint8)
    first, last = c[0], c[-1]
    edges = [[], [], [], []]
    for i in range(n - 1):
        edges[c[i]].append(c[i + 1])

    # one edge per node is held back to be used last. those held back edges
    # have to lead to the last node without going in a circle, otherwise the
    # walk gets stuck before it has used every edge
    for _ in range(200):
        last_edge = {}
        ok = True
        for u in range(4):
            if u == last or not edges[u]:
                continue
            last_edge[u] = edges[u][rng.randrange(len(edges[u]))]
        for u in list(last_edge):
            seen = set()
            v = u
            while v in last_edge:
                if v in seen:
                    ok = False
                    break
                seen.add(v)
                v = last_edge[v]
            if not ok or v != last:
                ok = False
                break
        if ok:
            break
    else:
        return np.array(c, dtype=np.uint8)

    order = [[], [], [], []]
    for u in range(4):
        rest = list(edges[u])
        if u in last_edge:
            rest.remove(last_edge[u])
        rng.shuffle(rest)
        if u in last_edge:
            rest.append(last_edge[u])
        order[u] = rest

    pos = [0, 0, 0, 0]
    out = [first]
    u = first
    for _ in range(n - 1):
        lst = order[u]
        p = pos[u]
        if p >= len(lst):
            break
        v = lst[p]
        pos[u] = p + 1
        out.append(v)
        u = v
    return np.array(out, dtype=np.uint8)


################## summaries we keep per plasmid ##################

# Gelfand and Koonin used 0.78 as the point below which a site looks avoided
AVOID_CUT = 0.78


def summarise(oe, pal):
    vals = oe[pal]
    good = vals[np.isfinite(vals) & (vals > 0)]
    if len(good) == 0:
        return {"mean_log2": np.nan, "min_log2": np.nan, "n_avoided": np.nan, "frac_avoided": np.nan}
    lg = np.log2(good)
    return {
        "mean_log2": float(lg.mean()),
        "min_log2": float(lg.min()),
        "n_avoided": int((good < AVOID_CUT).sum()),
        "frac_avoided": float((good < AVOID_CUT).mean()),
    }


def main():
    ap = argparse.ArgumentParser(description="palindrome avoidance per plasmid, with a dinucleotide shuffled control")
    ap.add_argument("--null-subset", type=int, default=500,
                    help="how many plasmids to also shuffle, 0 means all of them")
    ap.add_argument("--null-reps", type=int, default=3, help="shuffles per plasmid in the control")
    ap.add_argument("--seed", type=int, default=20241231, help="seed for the shuffles")
    ap.add_argument("--threads", type=int, default=1, help="kept so every step takes the same options")
    args = ap.parse_args()
    started = time.time()
    H.ensure_dirs()

    cohort = pd.read_csv(os.path.join(H.RESULTS, "cohort.tsv"), sep="\t", dtype=str, low_memory=False)
    topo = dict(zip(cohort["NUCCORE_ACC"], cohort["NUCCORE_Topology"].fillna("")))
    # the fasta can hold more than the cohort, because step 04 keeps what it
    # already pulled out of the archive, so we only read what step 03 chose
    want = set(cohort["NUCCORE_ACC"])
    fasta = os.path.join(H.WORK, "cohort.fna")
    if not os.path.exists(fasta):
        H.say(STEP, "data/work/cohort.fna is not there, run step 04 first")
        return 1

    ################## the real plasmids ##################

    H.say(STEP, "measuring palindrome avoidance in the cohort")
    rows = []
    oe4_rows = {}
    oe6_rows = {}
    done = 0
    for name, seq in H.read_fasta(fasta):
        if name not in want:
            continue
        code = encode(seq)
        circular = topo.get(name, "") == "circular"
        oe4, n4 = oe_ratios(code, 4, circular)
        oe6, n6 = oe_ratios(code, 6, circular)
        s4 = summarise(oe4, PAL4)
        s6 = summarise(oe6, PAL6)
        acgt = int((code < 4).sum())
        rows.append({
            "NUCCORE_ACC": name,
            "seq_length": len(seq),
            "acgt_bases": acgt,
            "pal4_mean_log2_oe": s4["mean_log2"],
            "pal4_min_log2_oe": s4["min_log2"],
            "pal4_n_avoided": s4["n_avoided"],
            "pal4_frac_avoided": s4["frac_avoided"],
            "pal6_mean_log2_oe": s6["mean_log2"],
            "pal6_min_log2_oe": s6["min_log2"],
            "pal6_n_avoided": s6["n_avoided"],
            "pal6_frac_avoided": s6["frac_avoided"],
            "pal4_total_sites": int(sum(n4[p] for p in PAL4)),
            "pal6_total_sites": int(sum(n6[p] for p in PAL6)),
        })
        oe4_rows[name] = oe4[PAL4]
        oe6_rows[name] = oe6[PAL6]
        done += 1
        if done % 500 == 0:
            H.say(STEP, "{0} plasmids done".format(done))

    feat = pd.DataFrame(rows)
    feat.to_csv(os.path.join(H.RESULTS, "palindrome_features.tsv"), sep="\t", index=False)
    pd.DataFrame(oe4_rows, index=[word_of(p, 4) for p in PAL4]).T.to_csv(
        os.path.join(H.RESULTS, "palindrome_oe_4bp.tsv"), sep="\t")
    pd.DataFrame(oe6_rows, index=[word_of(p, 6) for p in PAL6]).T.to_csv(
        os.path.join(H.RESULTS, "palindrome_oe_6bp.tsv"), sep="\t")
    H.say(STEP, "{0} plasmids measured, median 4 bp mean log2 O/E {1:.3f}, 6 bp {2:.3f}".format(
        len(feat), feat["pal4_mean_log2_oe"].median(), feat["pal6_mean_log2_oe"].median()))

    ################## the dinucleotide shuffled control ##################

    names = list(feat["NUCCORE_ACC"])
    rng = random.Random(args.seed)
    if args.null_subset and args.null_subset < len(names):
        pick = set(rng.sample(names, args.null_subset))
    else:
        pick = set(names)
    H.say(STEP, "shuffling {0} plasmids {1} times each, keeping every dinucleotide count".format(
        len(pick), args.null_reps))

    null_rows = []
    done = 0
    for name, seq in H.read_fasta(fasta):
        if name not in pick or name not in want:
            continue
        code = encode(seq)
        circular = topo.get(name, "") == "circular"
        for rep in range(args.null_reps):
            sh = dinucleotide_shuffle(code, rng)
            o4, _ = oe_ratios(sh, 4, circular)
            o6, _ = oe_ratios(sh, 6, circular)
            a = summarise(o4, PAL4)
            b = summarise(o6, PAL6)
            null_rows.append({
                "NUCCORE_ACC": name,
                "rep": rep + 1,
                "pal4_mean_log2_oe": a["mean_log2"],
                "pal4_frac_avoided": a["frac_avoided"],
                "pal6_mean_log2_oe": b["mean_log2"],
                "pal6_frac_avoided": b["frac_avoided"],
            })
        done += 1
        if done % 100 == 0:
            H.say(STEP, "{0} plasmids shuffled".format(done))

    nulldf = pd.DataFrame(null_rows)
    nulldf.to_csv(os.path.join(H.RESULTS, "palindrome_null.tsv"), sep="\t", index=False)
    if len(nulldf):
        real = feat[feat["NUCCORE_ACC"].isin(pick)]
        H.say(STEP, "real 4 bp mean log2 O/E {0:.3f} against shuffled {1:.3f}".format(
            real["pal4_mean_log2_oe"].mean(), nulldf["pal4_mean_log2_oe"].mean()))
        H.say(STEP, "real 6 bp mean log2 O/E {0:.3f} against shuffled {1:.3f}".format(
            real["pal6_mean_log2_oe"].mean(), nulldf["pal6_mean_log2_oe"].mean()))
    H.say(STEP, "wrote results/palindrome_features.tsv and results/palindrome_null.tsv")
    H.log_step(STEP, started, args.threads, "{0} plasmids, {1} shuffles".format(len(feat), len(nulldf)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
