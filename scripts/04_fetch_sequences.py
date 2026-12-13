#!/usr/bin/env python
# step 04: pull the cohort sequences out of the PLSDB sequence archive
#
# the archive is a single 2.0 GB bz2 file that holds all 72556 plasmids and
# comes to 7.4 GB once unpacked. we never write that out. the file is read as a
# stream and only the records in results/cohort.tsv are kept, which is a few
# hundred MB, so the laptop keeps its free disk space.
#
# on our laptop the whole archive takes about 9 minutes to read through,
# whatever the size of the cohort, because bz2 has to be unpacked in order.
#
# usage: python scripts/04_fetch_sequences.py [--force]

import argparse
import bz2
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helpers as H

STEP = "04_sequences"

ARCHIVE = "sequences.fasta.bz2"
OUT_NAME = "cohort.fna"


def wanted_accessions(path):
    rows = H.read_tsv(path)
    return [r["NUCCORE_ACC"] for r in rows]


def main():
    ap = argparse.ArgumentParser(description="extract the cohort sequences from the PLSDB archive")
    ap.add_argument("--force", action="store_true", help="read the archive again even if the cohort fasta is complete")
    ap.add_argument("--threads", type=int, default=1, help="kept so every step takes the same options")
    args = ap.parse_args()
    started = time.time()
    H.ensure_dirs()

    cohort_tsv = os.path.join(H.RESULTS, "cohort.tsv")
    if not os.path.exists(cohort_tsv):
        H.say(STEP, "results/cohort.tsv is not there, run step 03 first")
        return 1
    want = set(wanted_accessions(cohort_tsv))
    out_path = os.path.join(H.WORK, OUT_NAME)
    H.say(STEP, "{0} plasmids to pull out".format(len(want)))

    ################## is the cohort fasta already complete ##################

    if os.path.exists(out_path) and not args.force:
        have = {name for name, _ in H.read_fasta(out_path)}
        if want.issubset(have):
            H.say(STEP, "data/work/cohort.fna already holds every plasmid of the cohort")
            H.log_step(STEP, started, args.threads, "reused the cohort fasta")
            return 0
        H.say(STEP, "the cohort fasta is there but {0} plasmids are missing from it".format(len(want - have)))

    ################## read the archive as a stream ##################

    archive = os.path.join(H.RAW, ARCHIVE)
    if not os.path.exists(archive):
        H.say(STEP, "{0} is not in data/raw, run step 01 without --skip-sequences".format(ARCHIVE))
        return 1

    found = 0
    seen = 0
    keep = False
    tmp = out_path + ".part"
    last_report = time.time()
    with bz2.open(archive, "rt", encoding="utf-8", errors="replace") as fh, \
            open(tmp, "w", encoding="utf-8", newline="\n") as out:
        for line in fh:
            if line.startswith(">"):
                acc = line[1:].strip().split()[0]
                seen += 1
                keep = acc in want
                if keep:
                    found += 1
                    out.write(">" + acc + "\n")
                if time.time() - last_report > 60:
                    H.say(STEP, "read {0} records so far, kept {1}".format(seen, found))
                    last_report = time.time()
            elif keep:
                out.write(line)
    os.replace(tmp, out_path)

    ################## check and report ##################

    H.say(STEP, "read {0} records from the archive and kept {1}".format(seen, found))
    if found < len(want):
        got = {name for name, _ in H.read_fasta(out_path)}
        miss = sorted(want - got)
        H.say(STEP, "{0} plasmids of the cohort are not in the archive".format(len(miss)))
        with open(os.path.join(H.LOGS, "missing_sequences.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(miss) + "\n")
        H.say(STEP, "their accessions are in logs/missing_sequences.txt")

    size = os.path.getsize(out_path)
    H.say(STEP, "data/work/cohort.fna is {0:.1f} MB".format(size / 1e6))
    H.log_step(STEP, started, args.threads, "{0} sequences, {1:.1f} MB".format(found, size / 1e6))
    return 0


if __name__ == "__main__":
    sys.exit(main())
