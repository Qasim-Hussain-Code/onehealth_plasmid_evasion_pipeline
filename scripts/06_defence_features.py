#!/usr/bin/env python
# step 06: what each plasmid carries to get past a new host's defences
#
# three things come out of this step
#   anti defence genes, from the antidefensefinder models (anti restriction,
#   anti crispr, anti sos and the rest)
#   complete restriction modification systems
#   orphan methyltransferases, meaning a methyltransferase with no restriction
#   enzyme to go with it, which protects the plasmid without cutting anything
#
# genes are called here with pyrodigal rather than inside defense-finder, for
# one reason: we need the position of every gene on the plasmid so we can ask
# how close the anti defence genes sit to the transfer origin. the settings are
# the ones defense-finder uses itself, meta mode under 100 kb and a trained
# model above it, and the proteins are named the way it names them, so
# defense-finder sees exactly what it would have produced.
#
# about hmmer: defense-finder is python all the way down apart from the
# hmmsearch calls macsyfinder makes, and hmmer has no windows build. when
# there is no hmmsearch on the path, this step puts scripts/hmmsearch_shim.py
# there under that name, which runs the same hmmer3 search through pyhmmer.
# where a real hmmsearch exists it is used and the stand in is left alone.
# logs/versions.tsv records which of the two ran.
#
# usage: python scripts/06_defence_features.py [--threads N] [--keep-work]

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helpers as H

STEP = "06_defence"

# pyrodigal is recommended in meta mode for short sequences, and defense-finder
# draws the line at 100 kb, so we draw it in the same place
META_UNDER = 100000

# how close to the transfer origin counts as the leading region
LEADING_WINDOW = 10000


################## calling the genes ##################


def call_genes(fasta, out_faa, out_coords, want):
    import pyrodigal

    rows = []
    n_cds = 0
    n_seq = 0
    with open(out_faa, "w", encoding="utf-8", newline="\n") as fh:
        for name, seq in H.read_fasta(fasta):
            # the fasta can hold more than the cohort, so we skip the rest
            if name not in want:
                continue
            if len(seq) < META_UNDER:
                finder = pyrodigal.GeneFinder(meta=True)
            else:
                finder = pyrodigal.GeneFinder()
                finder.train(seq)
            genes = finder.find_genes(seq)
            genes.write_translations(fh, name)
            for i, g in enumerate(genes, start=1):
                rows.append({
                    "NUCCORE_ACC": name,
                    "hit_id": "{0}_{1}".format(name, i),
                    "cds_index": i,
                    "start": g.begin,
                    "end": g.end,
                    "strand": g.strand,
                })
            n_cds += len(genes)
            n_seq += 1
            if n_seq % 500 == 0:
                H.say(STEP, "called genes on {0} plasmids".format(n_seq))
    coords = pd.DataFrame(rows)
    coords.to_csv(out_coords, sep="\t", index=False)
    return n_seq, n_cds, coords


################## running defense-finder ##################


def run_defense_finder(proteins, outdir, models_dir, threads, bindir, spawn=False):
    env = H.env_with_hmmsearch(bindir)
    index_dir = os.path.join(H.WORK, "df_index")
    # by default the hmm searches run inside one process, which reads the
    # protein file once instead of once per profile. --spawn-hmmsearch asks
    # for the usual way, one hmmsearch program per profile
    launcher = ([sys.executable, os.path.join(H.SCRIPTS, "df_inprocess.py")]
                if not spawn else H.defense_finder_cmd())
    cmd = launcher + [
        "run",
        "--antidefensefinder",
        "--db-type", "gembase",
        "-o", outdir,
        "--models-dir", models_dir,
        "--index-dir", index_dir,
        "-w", str(threads),
        proteins,
    ]
    H.say(STEP, "running defense-finder with the antidefensefinder models")
    # the searches run in a child process, so we watch it while it works and
    # write down the most memory it ever used
    import threading

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    seen = []
    stop = [False]
    watcher = threading.Thread(target=H.watch_child_memory, args=(proc, stop, seen), daemon=True)
    watcher.start()
    stdout, stderr = proc.communicate()
    stop[0] = True
    watcher.join(timeout=10)
    peak = H.peak_rss_of_children_mb(seen)
    if peak == peak:
        H.say(STEP, "the search used up to {0:.0f} MB".format(peak))
        with open(os.path.join(H.LOGS, "defense_finder_memory.txt"), "w", encoding="utf-8") as fh:
            fh.write("peak working set of the defense-finder process: {0:.0f} MB\n".format(peak))

    class _Done(object):
        pass

    out = _Done()
    out.returncode = proc.returncode
    out.stdout = stdout
    out.stderr = stderr
    if out.returncode != 0:
        H.say(STEP, "defense-finder did not finish")
        sys.stderr.write((out.stdout or "")[-3000:] + "\n")
        sys.stderr.write((out.stderr or "")[-3000:] + "\n")
        return False
    tail = " ".join((out.stdout or "").split()[-40:])
    if tail:
        H.say(STEP, "defense-finder said: {0}".format(tail))
    return True


################## reading what it wrote ##################


def find_table(outdir, keyword):
    # defense-finder writes its own merged tables next to the macsyfinder ones,
    # so we look for its naming first and only then fall back to a wider search
    hits = sorted(glob.glob(os.path.join(outdir, "*defense_finder_{0}*.tsv".format(keyword))))
    hits += sorted(glob.glob(os.path.join(outdir, "**", "*defense_finder_{0}*.tsv".format(keyword)),
                             recursive=True))
    hits += sorted(glob.glob(os.path.join(outdir, "**", "*{0}*.tsv".format(keyword)), recursive=True))
    seen = set()
    hits = [h for h in hits if not (h in seen or seen.add(h))]
    for h in hits:
        try:
            df = pd.read_csv(h, sep="\t", dtype=str, low_memory=False)
        except Exception:
            continue
        if len(df.columns) > 1:
            return h, df
    return None, None


def col(df, *names):
    # the column names of defense-finder have changed between versions, so we
    # look for any of the names we know rather than insist on one
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


################## sorting the genes into groups ##################

ANTI_CRISPR = re.compile(r"\bacr|anti.?crispr", re.I)
ANTI_RM = re.compile(r"anti.?rm|anti.?restriction|\bocr\b|\bard[abck]?\b|\bdar[ab]\b|\bklca\b|\bral\b", re.I)
ANTI_SOS = re.compile(r"anti.?sos|\bpsi[ab]\b|\bgam\b", re.I)


def anti_family(text):
    # which kind of anti defence a hit belongs to. the order matters, because
    # some names would match more than one pattern
    if ANTI_CRISPR.search(text):
        return "anti_crispr"
    if ANTI_RM.search(text):
        return "anti_rm"
    if ANTI_SOS.search(text):
        return "anti_sos"
    return "anti_other"


def rm_role(gene_name):
    # is this the methyltransferase of a restriction modification system, or
    # the enzyme that does the cutting
    t = (gene_name or "").lower()
    toks = [x for x in re.split(r"[^a-z0-9]+", t) if x]
    if any("mtase" in x or "methyl" in x or x in ("hsdm", "mod", "dam", "dcm", "m") for x in toks):
        return "mtase"
    if any("rease" in x or "nuclease" in x or x in ("hsdr", "res", "r", "reas") for x in toks):
        return "rease"
    return "other"


def model_set(fqn):
    # the model package a hit came from tells us what it is, which is steadier
    # than reading the names
    f = (fqn or "").replace("\\", "/").lower()
    if "/adf" in f or "antidefense" in f:
        return "ADF"
    if "/rm" in f:
        return "RM"
    if "casfinder" in f:
        return "Cas"
    return "DefenseFinder"


def classify_genes(genes):
    # one row per detected gene, with the group it belongs to
    c_rep = col(genes, "replicon", "replicon_name")
    c_hit = col(genes, "hit_id", "hit")
    c_gene = col(genes, "gene_name", "gene_ref", "hit_gene_ref")
    c_sys = col(genes, "sys_id", "system_id")
    c_type = col(genes, "type")
    c_sub = col(genes, "subtype")
    c_fqn = col(genes, "model_fqn", "model")
    c_act = col(genes, "activity")

    out = pd.DataFrame({
        "replicon": genes[c_rep] if c_rep else "",
        "hit_id": genes[c_hit] if c_hit else "",
        "gene_name": genes[c_gene] if c_gene else "",
        "sys_id": genes[c_sys] if c_sys else "",
        "type": genes[c_type] if c_type else "",
        "subtype": genes[c_sub] if c_sub else "",
        "model_fqn": genes[c_fqn] if c_fqn else "",
        "activity": genes[c_act] if c_act else "",
    }).fillna("")

    out["model_set"] = out["model_fqn"].map(model_set)
    # the activity column, where there is one, is the plainest signal of all
    anti = out["activity"].str.contains("anti", case=False, na=False) | (out["model_set"] == "ADF")
    text = out["type"] + " " + out["subtype"] + " " + out["gene_name"]
    out["group"] = "defence_other"
    out.loc[anti, "group"] = [anti_family(t) for t in text[anti]]
    rm = (~anti) & (out["model_set"] == "RM")
    out.loc[rm, "group"] = ["rm_" + rm_role(g) for g in out.loc[rm, "gene_name"]]
    out.loc[(~anti) & (out["model_set"] == "Cas"), "group"] = "cas"
    return out


################## orphan methyltransferases ##################

# the names the restriction modification profiles use for the two activities
MTASE_HIT = re.compile(r"mtase|methyl|hsdm", re.I)
REASE_HIT = re.compile(r"rease|endonuc|hsdr", re.I)


def complete_rm_hit_ids(genes):
    # the proteins that sit in a restriction modification system which has
    # both activities in it, so they are not orphans
    g = genes.copy()
    g["acc"] = g["replicon"]
    roles = g[g["group"].isin(["rm_mtase", "rm_rease"])]
    sys_roles = roles.groupby(["acc", "sys_id"])["group"].agg(set)
    complete = {k for k, v in sys_roles.items() if {"rm_mtase", "rm_rease"} <= v}
    iig = g[(g["model_set"] == "RM") & g["subtype"].str.contains("IIG", case=False, na=False)]
    complete |= set(zip(iig["acc"], iig["sys_id"]))
    keep = [(a, s) in complete for a, s in zip(g["acc"], g["sys_id"])]
    return set(g.loc[keep, "hit_id"])


def orphan_mtases(hmmer, genes, accessions):
    # defense-finder only names a restriction modification system when it finds
    # the whole thing, so a methyltransferase sitting on its own never reaches
    # the gene table. counting orphans from that table alone gave 9 of 3998
    # plasmids, which is an artefact of how the tool reports rather than a
    # measurement. the hmmer table holds every profile hit, so we count there:
    # a methyltransferase protein that is not part of a complete system is an
    # orphan, which is the thing that protects a plasmid without cutting.
    base = pd.DataFrame({"NUCCORE_ACC": list(accessions)})
    if hmmer is None or not len(hmmer):
        for c in ("rm_mtase_hits_n", "rm_rease_hits_n", "orphan_mtase_n"):
            base[c] = 0
        return base

    c_hit = col(hmmer, "hit_id")
    c_rep = col(hmmer, "replicon")
    c_gene = col(hmmer, "gene_name")
    h = pd.DataFrame({
        "hit_id": hmmer[c_hit],
        "acc": hmmer[c_rep],
        "gene_name": hmmer[c_gene].fillna(""),
    }).drop_duplicates()
    h["is_mtase"] = h["gene_name"].str.contains(MTASE_HIT)
    h["is_rease"] = h["gene_name"].str.contains(REASE_HIT)

    in_complete = complete_rm_hit_ids(genes) if genes is not None and len(genes) else set()
    h["in_complete"] = h["hit_id"].isin(in_complete)

    mt = h[h["is_mtase"]].groupby("acc")["hit_id"].nunique().rename("rm_mtase_hits_n")
    re_ = h[h["is_rease"]].groupby("acc")["hit_id"].nunique().rename("rm_rease_hits_n")
    orph = (h[h["is_mtase"] & (~h["in_complete"])]
            .groupby("acc")["hit_id"].nunique().rename("orphan_mtase_n"))
    out = pd.concat([mt, re_, orph], axis=1)
    out.index.name = "NUCCORE_ACC"
    out = base.merge(out.reset_index(), on="NUCCORE_ACC", how="left")
    for c in ("rm_mtase_hits_n", "rm_rease_hits_n", "orphan_mtase_n"):
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype(int)
    return out


def per_plasmid(genes, accessions):
    # counts per plasmid, and the orphan methyltransferases
    base = pd.DataFrame({"NUCCORE_ACC": list(accessions)})
    if genes is None or not len(genes):
        for c in ("defence_systems_n", "antidefence_n", "anti_rm_n", "anti_crispr_n",
                  "anti_sos_n", "anti_other_n", "rm_mtase_n", "rm_rease_n",
                  "rm_complete_n", "orphan_mtase_n", "cas_n"):
            base[c] = 0
        base["antidefence_families"] = ""
        return base

    g = genes.copy()
    g["acc"] = g["replicon"]

    # a restriction modification system counts as complete when the same system
    # has both a methyltransferase and a restriction enzyme in it
    roles = g[g["group"].isin(["rm_mtase", "rm_rease"])]
    sys_roles = roles.groupby(["acc", "sys_id"])["group"].agg(set)
    complete_sys = {k for k, v in sys_roles.items() if {"rm_mtase", "rm_rease"} <= v}
    # type IIG enzymes are one protein that both methylates and cuts, so a
    # system of that subtype is complete on its own
    iig = g[(g["model_set"] == "RM") & g["subtype"].str.contains("IIG", case=False, na=False)]
    complete_sys |= set(zip(iig["acc"], iig["sys_id"]))
    g["in_complete_rm"] = [(a, s) in complete_sys for a, s in zip(g["acc"], g["sys_id"])]

    counts = {}
    for name, sel in (
        ("anti_rm_n", g["group"] == "anti_rm"),
        ("anti_crispr_n", g["group"] == "anti_crispr"),
        ("anti_sos_n", g["group"] == "anti_sos"),
        ("anti_other_n", g["group"] == "anti_other"),
        ("rm_mtase_n", g["group"] == "rm_mtase"),
        ("rm_rease_n", g["group"] == "rm_rease"),
        ("cas_n", g["group"] == "cas"),
        # a methyltransferase that is not part of a complete system
        ("orphan_mtase_n", (g["group"] == "rm_mtase") & (~g["in_complete_rm"])),
    ):
        counts[name] = g[sel].groupby("acc").size()
    out = pd.DataFrame(counts)
    out.index.name = "NUCCORE_ACC"

    out["antidefence_n"] = out[["anti_rm_n", "anti_crispr_n", "anti_sos_n", "anti_other_n"]].fillna(0).sum(axis=1)
    rm_complete = (
        pd.Series({a: len({s for (aa, s) in complete_sys if aa == a}) for a in set(g["acc"])})
        if complete_sys else pd.Series(dtype=float)
    )
    out["rm_complete_n"] = rm_complete
    out["defence_systems_n"] = g[~g["group"].str.startswith("anti_")].groupby("acc")["sys_id"].nunique()
    fams = (
        g[g["group"].str.startswith("anti_")]
        .groupby("acc")["subtype"]
        .apply(lambda s: ",".join(sorted({x for x in s if x})))
    )
    out["antidefence_families"] = fams
    out = out.reset_index()
    out = base.merge(out, on="NUCCORE_ACC", how="left")
    for c in out.columns:
        if c.endswith("_n"):
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype(int)
    out["antidefence_families"] = out["antidefence_families"].fillna("")
    return out


################## how close the anti defence genes sit to the transfer origin ##################


def leading_region(genes, coords, markers_path, accessions):
    if not os.path.exists(markers_path):
        H.say(STEP, "no typing_markers.csv, so the leading region distances are skipped")
        return None
    use = ["NUCCORE_ACC", "sstart", "send", "biomarker"]
    mk = pd.read_csv(markers_path, usecols=use, dtype=str, low_memory=False)
    mk = mk[mk["NUCCORE_ACC"].isin(set(accessions))]
    mk = mk[mk["biomarker"].str.lower().isin(["orit", "relaxase", "mob"])]
    if not len(mk):
        H.say(STEP, "none of the cohort has an oriT or relaxase position")
        return None
    mk["pos"] = (pd.to_numeric(mk["sstart"], errors="coerce") +
                 pd.to_numeric(mk["send"], errors="coerce")) / 2
    mk = mk.dropna(subset=["pos"])
    by_acc = mk.groupby("NUCCORE_ACC")["pos"].apply(list).to_dict()

    anti = genes[genes["group"].str.startswith("anti_")]
    pos = coords.set_index("hit_id")[["NUCCORE_ACC", "start", "end"]]
    anti = anti.merge(pos, left_on="hit_id", right_index=True, how="left", suffixes=("", "_c"))
    rows = []
    for acc, g in anti.groupby("NUCCORE_ACC"):
        marks = by_acc.get(acc)
        if not marks:
            continue
        d = []
        for s, e in zip(g["start"], g["end"]):
            if pd.isna(s):
                continue
            mid = (float(s) + float(e)) / 2
            d.append(min(abs(mid - m) for m in marks))
        if d:
            rows.append({
                "NUCCORE_ACC": acc,
                "antidefence_with_position": len(d),
                "nearest_transfer_marker_bp": min(d),
                "median_distance_to_marker_bp": float(pd.Series(d).median()),
                "antidefence_in_leading_region": int(sum(1 for x in d if x <= LEADING_WINDOW)),
            })
    return pd.DataFrame(rows) if rows else None


################## main ##################


def main():
    ap = argparse.ArgumentParser(description="anti defence genes, r-m systems and orphan methyltransferases")
    ap.add_argument("--threads", type=int, default=2, help="workers for defense-finder")
    ap.add_argument("--keep-work", action="store_true", help="keep the protein file and the defense-finder output")
    ap.add_argument("--reuse", action="store_true", help="parse an existing defense-finder output instead of running it")
    ap.add_argument("--reuse-genes", action="store_true",
                    help="keep the genes already called and run the search again, for example with fewer workers")
    ap.add_argument("--spawn-hmmsearch", action="store_true",
                    help="start one hmmsearch program per profile, the way macsyfinder does on its own")
    args = ap.parse_args()
    started = time.time()
    H.ensure_dirs()

    cohort_tsv = os.path.join(H.RESULTS, "cohort.tsv")
    fasta = os.path.join(H.WORK, "cohort.fna")
    if not os.path.exists(cohort_tsv) or not os.path.exists(fasta):
        H.say(STEP, "results/cohort.tsv or data/work/cohort.fna is missing, run steps 03 and 04 first")
        return 1
    accessions = [r["NUCCORE_ACC"] for r in H.read_tsv(cohort_tsv)]

    ################## genes ##################

    proteins = os.path.join(H.WORK, "cohort_proteins.faa")
    coords_path = os.path.join(H.WORK, "cds_coordinates.tsv")
    if (args.reuse or args.reuse_genes) and os.path.exists(proteins) and os.path.exists(coords_path):
        coords = pd.read_csv(coords_path, sep="\t")
        H.say(STEP, "reusing the {0} genes already called".format(len(coords)))
    else:
        H.say(STEP, "calling genes with pyrodigal")
        n_seq, n_cds, coords = call_genes(fasta, proteins, coords_path, set(accessions))
        H.say(STEP, "{0} genes on {1} plasmids, {2:.1f} MB of protein".format(
            n_cds, n_seq, os.path.getsize(proteins) / 1e6))

    ################## defense-finder ##################

    outdir = os.path.join(H.WORK, "df_out")
    models_dir = os.path.join(H.RAW, "models")
    if not args.reuse:
        which, bindir = H.ensure_hmmsearch()
        if not args.spawn_hmmsearch:
            which = "pyhmmer inside one process, see scripts/df_inprocess.py"
        H.say(STEP, "hmm searches will run with {0}".format(which))
        with open(os.path.join(H.LOGS, "hmmsearch_backend.txt"), "w", encoding="utf-8") as fh:
            fh.write(which + "\n")
        if os.path.isdir(outdir):
            shutil.rmtree(outdir, ignore_errors=True)
        os.makedirs(outdir, exist_ok=True)
        if not run_defense_finder(proteins, outdir, models_dir, args.threads, bindir,
                                  spawn=args.spawn_hmmsearch):
            return 1

    ################## read and classify ##################

    gpath, graw = find_table(outdir, "genes")
    spath, sraw = find_table(outdir, "systems")
    if graw is None:
        H.say(STEP, "no gene table came out of defense-finder, nothing to classify")
        return 1
    H.say(STEP, "read {0} gene rows from {1}".format(len(graw), os.path.basename(gpath)))
    genes = classify_genes(graw)
    genes.to_csv(os.path.join(H.RESULTS, "defence_genes.tsv"), sep="\t", index=False)
    H.say(STEP, "groups found: {0}".format(dict(genes["group"].value_counts())))

    feat = per_plasmid(genes, accessions)

    # the orphan methyltransferases are counted from the full hit table, not
    # from the genes that were placed in a system, for the reason given above
    hpath, hraw = find_table(outdir, "hmmer")
    if hraw is not None:
        H.say(STEP, "read {0} profile hits from {1}".format(len(hraw), os.path.basename(hpath)))
        hits = orphan_mtases(hraw, genes, accessions)
        feat = feat.drop(columns=["orphan_mtase_n"]).merge(hits, on="NUCCORE_ACC", how="left")
    else:
        H.say(STEP, "no hmmer hit table, so the orphan count uses the genes in systems only")

    lead = leading_region(genes, coords, os.path.join(H.RAW, "typing_markers.csv"), accessions)
    if lead is not None:
        feat = feat.merge(lead, on="NUCCORE_ACC", how="left")
        H.say(STEP, "transfer origin positions found for {0} plasmids".format(len(lead)))
    cds_n = coords.groupby("NUCCORE_ACC").size().rename("cds_n")
    feat = feat.merge(cds_n, on="NUCCORE_ACC", how="left")
    feat["cds_n"] = feat["cds_n"].fillna(0).astype(int)
    feat.to_csv(os.path.join(H.RESULTS, "defence_features.tsv"), sep="\t", index=False)

    H.say(STEP, "plasmids with any anti defence gene: {0} of {1}".format(
        int((feat["antidefence_n"] > 0).sum()), len(feat)))
    H.say(STEP, "plasmids with a complete r-m system: {0}, with an orphan methyltransferase: {1}".format(
        int((feat["rm_complete_n"] > 0).sum()), int((feat["orphan_mtase_n"] > 0).sum())))
    if "rm_mtase_hits_n" in feat.columns:
        H.say(STEP, "methyltransferase proteins found: {0}, of which {1} sit outside a complete system".format(
            int(feat["rm_mtase_hits_n"].sum()), int(feat["orphan_mtase_n"].sum())))

    ################## tidy up ##################

    if not args.keep_work:
        for path in (proteins, os.path.join(H.WORK, "df_index")):
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            elif os.path.exists(path):
                os.remove(path)
        H.say(STEP, "removed the protein file and the search index to save disk space")

    H.log_step(STEP, started, args.threads, "{0} plasmids".format(len(feat)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
