#!/usr/bin/env python
# step 02: turn the PLSDB tables into one plasmid table and one cluster table
#
# what happens here
#   near identical plasmids are grouped by single linkage on the mash pairs
#   PLSDB publishes, and the records PLSDB dropped as identical are attached to
#   the record they were dropped in favour of, so their host counts too
#   host range and the one health sectors are counted on the MOB-suite primary
#   cluster, which groups whole plasmid backbones rather than copies of the
#   same plasmid
#   the two labels of the benchmark are written at cluster level
#
# why the backbone cluster and not the mash cluster: the mash pairs PLSDB
# publishes stop at a distance of 0.00123693, which is about 99.9 percent
# identity, and 45071 of the 50632 groups that fall out of it hold a single
# plasmid. a group of one can never be seen in two genera, so host range
# counted that way mostly measures how often somebody sequenced the plasmid.
# the backbone clusters are coarser and 2435 of them do span two genera.
#
# usage: python scripts/02_build_labels.py [--threads N]

import argparse
import os
import re
import sys
import time
import zipfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helpers as H

STEP = "02_labels"

TAXDUMP_ZIP = "new_taxdump_2024-06-01.zip"

# the words in the PLSDB ecosystem tags that place a record outside a host
ENV_TAGS = {
    "soil", "aquatic", "freshwater", "marine", "brackish", "sediment", "groundwater",
    "wastewater", "sewage", "sludge", "terrestrial", "wetland", "gaseous", "material",
    "anthropogenic", "bioreactor", "construction", "hospital", "laboratory", "farm",
    "greenhouse", "field", "air", "dust", "rhizosphere", "compost", "lake", "river",
    "estuary", "spring", "pond", "pool", "aquarium", "aquaculture", "iss", "spacecraft",
}
FOOD_TAGS = {"food", "meat", "dairy", "fermented", "milk", "cheese", "vegetable", "fruit", "seafood"}


################## small helpers ##################


def union_find_pairs(pairs, members):
    parent = {m: m for m in members}

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for a, b in pairs:
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    out = {}
    for m in members:
        out[m] = find(m)
    return out


def ranked_lineage(zip_path, taxids):
    # rankedlineage.dmp is about 400 MB, so we read it straight out of the zip
    # and keep only the host taxids PLSDB actually uses
    want = set(str(t) for t in taxids)
    got = {}
    with zipfile.ZipFile(zip_path) as z:
        with z.open("rankedlineage.dmp") as fh:
            for raw in fh:
                line = raw.decode("utf-8", "replace")
                f = [x.strip() for x in line.split("\t|")]
                if not f or f[0] not in want:
                    continue
                # tax_id, tax_name, species, genus, family, order, class, phylum, kingdom, superkingdom
                got[f[0]] = {
                    "name": f[1] if len(f) > 1 else "",
                    "kingdom": f[8] if len(f) > 8 else "",
                    "superkingdom": f[9] if len(f) > 9 else "",
                }
                if len(got) == len(want):
                    break
    return got


def sector_of(host_taxid, tags, lineage):
    # one sector per record, taken in this order, so a pig that was sampled on
    # a farm counts as animal rather than as environment
    tagset = set(t.strip().lower() for t in (tags or "").split(",") if t.strip())
    if host_taxid and host_taxid not in ("-1", "", "nan"):
        if host_taxid == "9606":
            return "human"
        info = lineage.get(host_taxid, {})
        kingdom = info.get("kingdom", "")
        if kingdom == "Metazoa":
            return "animal"
        if kingdom in ("Viridiplantae", "Fungi"):
            return "plant_fungal"
        if info:
            return "other_host"
    if tagset & FOOD_TAGS:
        return "food"
    if tagset & ENV_TAGS:
        return "environment"
    return "unknown"


def uid_list(cell):
    # one biosample often covers every replicon of the same genome, and PLSDB
    # writes them all into one cell, like [2737857725, 2737597347]. we give
    # each plasmid record its own row, otherwise the join finds nothing
    if not isinstance(cell, str):
        return []
    return re.findall(r"\d+", cell)


def replicon_family(name):
    # IncFIB(AP001918) and IncFIB(K) are the same family, and the Col plasmids
    # are named the same way
    base = re.split(r"[(_]", name)[0]
    return base.strip()


################## main ##################


def main():
    ap = argparse.ArgumentParser(description="build the plasmid and cluster tables from the PLSDB metadata")
    ap.add_argument("--threads", type=int, default=1, help="kept so every step takes the same options")
    args = ap.parse_args()
    started = time.time()
    H.ensure_dirs()

    ################## read the PLSDB tables ##################

    H.say(STEP, "reading the PLSDB metadata tables")
    nuc = pd.read_csv(os.path.join(H.RAW, "nuccore.csv"), dtype=str, low_memory=False)
    tax = pd.read_csv(os.path.join(H.RAW, "taxonomy.csv"), dtype=str, low_memory=False)
    bio = pd.read_csv(os.path.join(H.RAW, "biosample.csv"), dtype=str, low_memory=False)
    typ = pd.read_csv(os.path.join(H.RAW, "typing.csv"), dtype=str, low_memory=False)
    pfind = pd.read_csv(os.path.join(H.RAW, "plasmidfinder.csv"), dtype=str, low_memory=False)
    amr = pd.read_csv(os.path.join(H.RAW, "amr.tsv"), sep="\t", dtype=str, low_memory=False)
    ident = pd.read_csv(os.path.join(H.RAW, "nucc_identical.csv"), dtype=str, low_memory=False)
    H.say(STEP, "{0} plasmid records, {1} host taxa, {2} biosamples".format(len(nuc), len(tax), len(bio)))

    ################## host taxonomy of the plasmid ##################

    taxcols = ["TAXONOMY_UID", "TAXONOMY_species", "TAXONOMY_genus", "TAXONOMY_family", "TAXONOMY_order"]
    nuc = nuc.merge(tax[taxcols], on="TAXONOMY_UID", how="left")

    ################## the one health sector of each record ##################

    H.say(STEP, "placing each record in a one health sector")
    bio_small = bio[["NUCCORE_UID", "BIOSAMPLE_ACC", "ECOSYSTEM_tags", "ECOSYSTEM_taxid"]].copy()
    bio_small["NUCCORE_UID"] = bio_small["NUCCORE_UID"].map(uid_list)
    bio_small = bio_small.explode("NUCCORE_UID").dropna(subset=["NUCCORE_UID"])
    # where a record turns up in more than one biosample row, keep the row that
    # actually says something about where it came from
    bio_small["_known"] = (bio_small["ECOSYSTEM_taxid"].fillna("-1") != "-1").astype(int) + \
                          bio_small["ECOSYSTEM_tags"].notna().astype(int)
    bio_small = (bio_small.sort_values(["NUCCORE_UID", "_known"], ascending=[True, False])
                 .drop_duplicates("NUCCORE_UID", keep="first")
                 .drop(columns=["_known"]))
    H.say(STEP, "{0} plasmid records have a biosample behind them".format(len(bio_small)))
    host_taxids = set(bio_small["ECOSYSTEM_taxid"].dropna().unique()) - {"-1"}
    lineage = ranked_lineage(os.path.join(H.RAW, TAXDUMP_ZIP), host_taxids)
    H.say(STEP, "resolved {0} of {1} host taxids in the NCBI snapshot".format(len(lineage), len(host_taxids)))
    bio_small["sector"] = [
        sector_of(t, g, lineage)
        for t, g in zip(bio_small["ECOSYSTEM_taxid"].fillna(""), bio_small["ECOSYSTEM_tags"].fillna(""))
    ]
    nuc = nuc.merge(bio_small, on="NUCCORE_UID", how="left")
    nuc["sector"] = nuc["sector"].fillna("unknown")

    ################## typing, mobility and replicons ##################

    typcols = {
        "NUCCORE_ACC": "NUCCORE_ACC",
        "predicted_mobility": "mobility",
        "rep_type(s)": "rep_types",
        "relaxase_type(s)": "relaxase_types",
        "orit_type(s)": "orit_types",
        "mpf_type": "mpf_type",
        "primary_cluster_id": "mob_primary",
        "secondary_cluster_id": "mob_secondary",
    }
    t2 = typ[list(typcols)].rename(columns=typcols)
    nuc = nuc.merge(t2, on="NUCCORE_ACC", how="left")

    H.say(STEP, "counting replicons")
    pf = pfind[["NUCCORE_ACC", "typing"]].dropna()
    pf["family"] = pf["typing"].map(replicon_family)
    rep_n = pf.groupby("NUCCORE_ACC")["typing"].nunique().rename("replicon_count")
    rep_fam = pf.groupby("NUCCORE_ACC")["family"].apply(lambda s: ",".join(sorted(set(s)))).rename("replicon_families")
    nuc = nuc.merge(rep_n, on="NUCCORE_ACC", how="left").merge(rep_fam, on="NUCCORE_ACC", how="left")
    nuc["replicon_count"] = nuc["replicon_count"].fillna(0).astype(int)
    nuc["replicon_families"] = nuc["replicon_families"].fillna("none")
    # one family per plasmid for the replicon disjoint split, the first in
    # alphabetical order so the choice does not depend on the input order
    nuc["replicon_family_main"] = nuc["replicon_families"].map(lambda s: s.split(",")[0])

    ################## amr genes ##################

    H.say(STEP, "reading the amr calls")
    amr = amr[amr["gene_symbol"].notna()]
    amr_n = amr.groupby("NUCCORE_ACC")["gene_symbol"].nunique().rename("amr_gene_count")
    amr_cls = (
        amr.dropna(subset=["drug_class"])
        .groupby("NUCCORE_ACC")["drug_class"]
        .apply(lambda s: ",".join(sorted({x.strip() for v in s for x in str(v).split(";") if x.strip()})))
        .rename("amr_drug_classes")
    )
    nuc = nuc.merge(amr_n, on="NUCCORE_ACC", how="left").merge(amr_cls, on="NUCCORE_ACC", how="left")
    nuc["amr_gene_count"] = nuc["amr_gene_count"].fillna(0).astype(int)
    nuc["amr_drug_classes"] = nuc["amr_drug_classes"].fillna("")
    nuc["amr_positive"] = (nuc["amr_gene_count"] > 0).astype(int)

    # the carbapenemase families we compare later
    sym = amr.assign(low=amr["gene_symbol"].str.lower())
    for flag, pat in (
        ("has_kpc", r"kpc"),
        ("has_ndm", r"ndm"),
        ("has_oxa48", r"oxa-(?:48|181|232|204|244)"),
        ("has_ctxm", r"ctx-m"),
        ("has_mcr", r"^mcr"),
    ):
        accs = set(sym.loc[sym["low"].str.contains(pat, regex=True, na=False), "NUCCORE_ACC"])
        nuc[flag] = nuc["NUCCORE_ACC"].isin(accs).astype(int)

    ################## near identical groups ##################

    H.say(STEP, "grouping near identical plasmids on the published mash pairs")
    pairs = []
    with open(os.path.join(H.RAW, "plsdb_mashdb_sim.tsv"), encoding="utf-8", errors="replace") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2:
                pairs.append((p[0], p[1]))
    accs = list(nuc["NUCCORE_ACC"])
    roots = union_find_pairs(pairs, accs)
    nuc["mash_cluster"] = nuc["NUCCORE_ACC"].map(roots)
    H.say(STEP, "{0} near identical groups over {1} records".format(nuc["mash_cluster"].nunique(), len(nuc)))

    ################## numbers that come from the record itself ##################

    nuc["length"] = pd.to_numeric(nuc["NUCCORE_Length"], errors="coerce")
    nuc["gc"] = pd.to_numeric(nuc["NUCCORE_GC"], errors="coerce")
    nuc["viral_putative"] = nuc.get("VIRAL_putative", pd.Series([""] * len(nuc))).fillna("")

    ################## host observations, including the dropped copies ##################

    # PLSDB removes records that are identical to one it keeps. those records
    # were still found in a host, so we count their host and their sector with
    # the record they were dropped in favour of
    H.say(STEP, "adding the hosts of the {0} records PLSDB dropped as identical".format(len(ident)))
    ident = ident.merge(tax[taxcols], on="TAXONOMY_UID", how="left")
    ident = ident.merge(bio_small, on="NUCCORE_UID", how="left")
    ident["sector"] = ident["sector"].fillna("unknown")
    keep = nuc[["NUCCORE_ACC", "mob_primary", "mash_cluster"]].rename(columns={"NUCCORE_ACC": "NUCCORE_Identical"})
    ident = ident.merge(keep, on="NUCCORE_Identical", how="inner")

    obs_cols = ["mob_primary", "mash_cluster", "TAXONOMY_species", "TAXONOMY_genus",
                "TAXONOMY_family", "sector", "BIOSAMPLE_ACC"]
    obs = pd.concat([nuc[obs_cols], ident[obs_cols]], ignore_index=True)

    ################## the cluster table and the two labels ##################

    H.say(STEP, "counting host range and sectors per backbone cluster")

    def nuniq(s):
        return s.dropna().replace("", pd.NA).dropna().nunique()

    grp = obs.groupby("mob_primary")
    cl = pd.DataFrame({
        "n_records": grp.size(),
        "n_mash_clusters": grp["mash_cluster"].nunique(),
        "n_biosamples": grp["BIOSAMPLE_ACC"].apply(nuniq),
        "n_species": grp["TAXONOMY_species"].apply(nuniq),
        "n_genera": grp["TAXONOMY_genus"].apply(nuniq),
        "n_families": grp["TAXONOMY_family"].apply(nuniq),
    }).reset_index()

    sect = obs[obs["sector"] != "unknown"].groupby("mob_primary")["sector"]
    cl = cl.merge(sect.nunique().rename("n_sectors"), on="mob_primary", how="left")
    cl = cl.merge(sect.apply(lambda s: ",".join(sorted(set(s)))).rename("sectors"), on="mob_primary", how="left")
    cl["n_sectors"] = cl["n_sectors"].fillna(0).astype(int)
    cl["sectors"] = cl["sectors"].fillna("")
    # the stricter reading of one health, human and animal and environment only
    strict = {"human", "animal", "environment"}
    cl["n_sectors_strict"] = cl["sectors"].map(lambda s: len(set(s.split(",")) & strict))

    amr_any = nuc.groupby("mob_primary")["amr_positive"].max().rename("cluster_amr_positive")
    cl = cl.merge(amr_any, on="mob_primary", how="left")
    cl["cluster_amr_positive"] = cl["cluster_amr_positive"].fillna(0).astype(int)

    # label 1, broad host range. only clusters seen in at least two places can
    # show a second genus, so the narrow class is the ones seen twice or more
    # and still in one genus
    cl["label_broad_host"] = pd.NA
    measurable = cl["n_records"] >= 2
    cl.loc[measurable & (cl["n_genera"] >= 2), "label_broad_host"] = 1
    cl.loc[measurable & (cl["n_genera"] == 1), "label_broad_host"] = 0

    # label 2, amr carriage across sectors. the same rule applies, a cluster
    # needs two records with a known sector before it can show two sectors
    cl["label_cross_sector_amr"] = pd.NA
    sector_measurable = cl["cluster_amr_positive"] == 1
    n_known = obs[obs["sector"] != "unknown"].groupby("mob_primary").size().rename("n_sector_known")
    cl = cl.merge(n_known, on="mob_primary", how="left")
    cl["n_sector_known"] = cl["n_sector_known"].fillna(0).astype(int)
    sector_measurable = sector_measurable & (cl["n_sector_known"] >= 2)
    cl.loc[sector_measurable & (cl["n_sectors"] >= 2), "label_cross_sector_amr"] = 1
    cl.loc[sector_measurable & (cl["n_sectors"] == 1), "label_cross_sector_amr"] = 0

    ################## write ##################

    nuc_out = [
        "NUCCORE_ACC", "NUCCORE_UID", "NUCCORE_Description", "NUCCORE_Completeness",
        "NUCCORE_Topology", "NUCCORE_Source", "STATUS", "viral_putative", "length", "gc",
        "TAXONOMY_species", "TAXONOMY_genus", "TAXONOMY_family", "TAXONOMY_order",
        "BIOSAMPLE_ACC", "ECOSYSTEM_tags", "ECOSYSTEM_taxid", "sector",
        "mobility", "rep_types", "relaxase_types", "orit_types", "mpf_type",
        "mob_primary", "mob_secondary", "mash_cluster",
        "replicon_count", "replicon_families", "replicon_family_main",
        "amr_gene_count", "amr_drug_classes", "amr_positive",
        "has_kpc", "has_ndm", "has_oxa48", "has_ctxm", "has_mcr",
    ]
    for c in nuc_out:
        if c not in nuc.columns:
            nuc[c] = ""
    nuc[nuc_out].to_csv(os.path.join(H.RESULTS, "plasmid_table.tsv"), sep="\t", index=False)
    cl.to_csv(os.path.join(H.RESULTS, "cluster_table.tsv"), sep="\t", index=False)

    b = cl["label_broad_host"].dropna()
    c2 = cl["label_cross_sector_amr"].dropna()
    H.say(STEP, "clusters {0}, labelled for host range {1} ({2} broad), labelled for sectors {3} ({4} cross sector)".format(
        len(cl), len(b), int(b.sum()), len(c2), int(c2.sum())))
    H.say(STEP, "wrote results/plasmid_table.tsv and results/cluster_table.tsv")
    H.log_step(STEP, started, args.threads, "{0} plasmids, {1} clusters".format(len(nuc), len(cl)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
