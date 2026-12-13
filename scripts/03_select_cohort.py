#!/usr/bin/env python
# step 03: pick the plasmids we actually read the sequence of
#
# the labels in step 02 use all 72556 PLSDB records, because counting hosts and
# sectors only needs the metadata. calling genes and running defense-finder on
# all of them does not fit on a laptop, so this step picks a clean, non
# redundant cohort:
#   complete records only, not suppressed, not flagged as putative viral
#   at least 2 kb
#   Enterobacterales and the other orders the ESKAPE group falls in
#   one plasmid per near identical group, so the same plasmid is not read twice
#   at most a few plasmids per backbone cluster, so the big clusters like the
#   IncF ones do not drown out everything else
#   only clusters that carry one of the two labels, since the rest cannot be
#   scored either way
#
# usage: python scripts/03_select_cohort.py [--target 4000] [--per-cluster 3] [--smoke 50]

import argparse
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helpers as H

STEP = "03_cohort"

# Enterobacterales plus the orders that hold the rest of the ESKAPE group and
# the other proteobacteria people worry about in AMR surveillance
KEEP_ORDERS = {
    "Enterobacterales",
    "Pseudomonadales",
    "Moraxellales",
    "Burkholderiales",
    "Bacillales",
    "Lactobacillales",
}

MIN_LENGTH = 2000


def main():
    ap = argparse.ArgumentParser(description="choose the cluster representative cohort")
    ap.add_argument("--target", type=int, default=4000, help="how many plasmids to keep at most")
    ap.add_argument("--per-cluster", type=int, default=3, help="how many plasmids one backbone cluster may contribute")
    ap.add_argument("--smoke", type=int, default=0, help="keep only this many plasmids, for a quick test run")
    ap.add_argument("--seed", type=int, default=20241231, help="seed for the sampling, so the cohort is the same every time")
    ap.add_argument("--threads", type=int, default=1, help="kept so every step takes the same options")
    args = ap.parse_args()
    started = time.time()
    H.ensure_dirs()

    ################## read step 02 ##################

    pl = pd.read_csv(os.path.join(H.RESULTS, "plasmid_table.tsv"), sep="\t", dtype=str, low_memory=False)
    cl = pd.read_csv(os.path.join(H.RESULTS, "cluster_table.tsv"), sep="\t", dtype=str, low_memory=False)
    pl["length"] = pd.to_numeric(pl["length"], errors="coerce")
    pl["gc"] = pd.to_numeric(pl["gc"], errors="coerce")
    H.say(STEP, "starting from {0} PLSDB records".format(len(pl)))

    ################## quality filters ##################

    before = len(pl)
    pl = pl[pl["NUCCORE_Completeness"].fillna("") == "complete"]
    H.say(STEP, "complete records only: {0} left of {1}".format(len(pl), before))
    pl = pl[pl["STATUS"].fillna("") != "suppressed"]
    pl = pl[pl["viral_putative"].fillna("") != "True"]
    H.say(STEP, "after dropping suppressed and putative viral records: {0}".format(len(pl)))
    pl = pl[pl["length"] >= MIN_LENGTH]
    H.say(STEP, "at least {0} bp: {1}".format(MIN_LENGTH, len(pl)))
    pl = pl[pl["TAXONOMY_order"].fillna("").isin(KEEP_ORDERS)]
    H.say(STEP, "in the orders we read: {0}".format(len(pl)))

    ################## one plasmid per near identical group ##################

    # prefer refseq over the insdc copy, then the longest record, then the
    # accession, so the choice never depends on the row order
    pl["is_refseq"] = (pl["NUCCORE_Source"].fillna("") == "refseq").astype(int)
    pl = pl.sort_values(["mash_cluster", "is_refseq", "length", "NUCCORE_ACC"],
                        ascending=[True, False, False, True])
    reps = pl.drop_duplicates("mash_cluster", keep="first").copy()
    H.say(STEP, "one representative per near identical group: {0}".format(len(reps)))

    ################## only clusters we can score ##################

    cl_keep = cl[["mob_primary", "label_broad_host", "label_cross_sector_amr", "n_records",
                  "n_mash_clusters", "n_biosamples", "n_species", "n_genera", "n_families",
                  "n_sectors", "n_sectors_strict", "sectors", "cluster_amr_positive", "n_sector_known"]]
    reps = reps.merge(cl_keep, on="mob_primary", how="left")
    has_label = reps["label_broad_host"].notna() | reps["label_cross_sector_amr"].notna()
    reps = reps[has_label]
    H.say(STEP, "in a cluster that carries at least one label: {0}".format(len(reps)))

    ################## cap how much one cluster can contribute ##################

    reps = reps.sort_values(["mob_primary", "is_refseq", "length", "NUCCORE_ACC"],
                            ascending=[True, False, False, True])
    reps = reps.groupby("mob_primary", group_keys=False).head(args.per_cluster)
    H.say(STEP, "at most {0} per backbone cluster: {1}".format(args.per_cluster, len(reps)))

    ################## sample down if there are still too many ##################

    target = args.smoke if args.smoke else args.target
    if len(reps) > target:
        # sample inside groups of label and mobility, so the smaller classes do
        # not disappear when the cohort is cut down
        reps["stratum"] = (
            reps["label_broad_host"].fillna("na").astype(str) + "|" +
            reps["label_cross_sector_amr"].fillna("na").astype(str) + "|" +
            reps["mobility"].fillna("na").astype(str)
        )
        frac = target / len(reps)
        picked = []
        for name, g in reps.groupby("stratum", sort=True):
            k = max(1, int(round(len(g) * frac)))
            picked.append(g.sample(n=min(k, len(g)), random_state=args.seed))
        reps = pd.concat(picked).sort_values("NUCCORE_ACC")
        # rounding per group can overshoot a little
        if len(reps) > target:
            reps = reps.sample(n=target, random_state=args.seed).sort_values("NUCCORE_ACC")
        H.say(STEP, "sampled down to {0} plasmids".format(len(reps)))

    ################## write ##################

    out = os.path.join(H.RESULTS, "cohort.tsv")
    reps = reps.drop(columns=[c for c in ("stratum",) if c in reps.columns])
    reps.to_csv(out, sep="\t", index=False)

    H.say(STEP, "cohort of {0} plasmids, {1} backbone clusters, {2} orders".format(
        len(reps), reps["mob_primary"].nunique(), reps["TAXONOMY_order"].nunique()))
    for col, what in (("label_broad_host", "broad host range"), ("label_cross_sector_amr", "amr across sectors")):
        s = pd.to_numeric(reps[col], errors="coerce").dropna()
        if len(s):
            H.say(STEP, "{0}: {1} labelled, {2} positive".format(what, len(s), int(s.sum())))
    # PLSDB writes gc as a fraction between 0 and 1, so we turn it into a
    # percentage for the message only
    H.say(STEP, "median length {0:.0f} bp, median gc {1:.1f} percent".format(
        reps["length"].median(), 100 * reps["gc"].median()))
    H.say(STEP, "wrote results/cohort.tsv")
    H.log_step(STEP, started, args.threads, "{0} plasmids".format(len(reps)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
