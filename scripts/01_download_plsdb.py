#!/usr/bin/env python
# step 01: get every input the pipeline reads from its public archive
#
# three sources, all public and all pinned to one version
#   PLSDB 2024_05_31_v2, from the figshare copy, because figshare serves the
#   single files and the website only offers one 3.4 GB bundle that also holds
#   blast and mash files we never open
#   the NCBI taxonomy snapshot of 2024-06-01, which is the one closest to the
#   PLSDB release date, so the host names resolve the way they did then
#   the defense-finder and casfinder models, installed by defense-finder itself
#
# every file is checked against the md5 that figshare publishes, and the url,
# the date, the size and a sha-256 of our own copy go into data/manifest.tsv
#
# usage: python scripts/01_download_plsdb.py [--skip-sequences] [--force]

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helpers as H

STEP = "01_download"

# the figshare record for PLSDB 2024_05_31_v2
FIGSHARE_ARTICLE = 27252609
FIGSHARE_VERSION = 2
PLSDB_DOI = "10.6084/m9.figshare.27252609.v2"
PLSDB_VERSION = "2024_05_31_v2"

# the metadata tables we actually read, and the sequences
META_FILES = [
    "nuccore.csv",
    "nucc_identical.csv",
    "taxonomy.csv",
    "biosample.csv",
    "typing.csv",
    "typing_markers.csv",
    "plasmidfinder.csv",
    "amr.tsv",
    "plsdb_mashdb_sim.tsv",
    "ecopaths.csv",
    "assembly.csv",
    "biosample_attributes_plsdb.csv",
    "README.md",
]
SEQ_FILE = "sequences.fasta.bz2"

# the name we save the PLSDB readme under, so it does not clash with ours
RENAME = {"README.md": "PLSDB_README.md"}

TAXDUMP_URL = (
    "https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump_archive/new_taxdump_2024-06-01.zip"
)
TAXDUMP_NAME = "new_taxdump_2024-06-01.zip"


################## downloading ##################


def fetch(url, dest, expect_md5=None, tries=3):
    # writes to a .part file first, so a half finished download is never
    # mistaken for a good one
    for attempt in range(1, tries + 1):
        part = dest + ".part"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "onehealth-plasmid-pipeline"})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as fh:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            if expect_md5:
                got = H.md5(part)
                if got != expect_md5:
                    H.say(STEP, "md5 of {0} does not match, trying again".format(os.path.basename(dest)))
                    os.remove(part)
                    continue
            os.replace(part, dest)
            return True
        except Exception as err:
            H.say(STEP, "attempt {0} for {1} failed ({2})".format(attempt, os.path.basename(dest), err))
            if os.path.exists(part):
                os.remove(part)
            time.sleep(5 * attempt)
    return False


def figshare_files():
    url = "https://api.figshare.com/v2/articles/{0}/versions/{1}".format(
        FIGSHARE_ARTICLE, FIGSHARE_VERSION
    )
    req = urllib.request.Request(url, headers={"User-Agent": "onehealth-plasmid-pipeline"})
    with urllib.request.urlopen(req, timeout=120) as r:
        rec = json.load(r)
    out = {}
    for f in rec.get("files", []):
        out[f["name"]] = {
            "url": f["download_url"],
            "md5": f.get("computed_md5") or f.get("supplied_md5") or "",
            "size": f.get("size"),
        }
    return out


################## the models ##################


def install_models(models_dir, force):
    # defense-finder installs its own models and casfinder with macsydata, so
    # we let it do that rather than guess the layout it wants
    os.makedirs(models_dir, exist_ok=True)
    have = os.path.isdir(os.path.join(models_dir, "defense-finder-models"))
    if have and not force:
        H.say(STEP, "the defense-finder models are already in data/raw/models")
        return True
    # macsyfinder wants to see hmmsearch before it will even read its own
    # configuration, so the stand in goes on the path first
    which, bindir = H.ensure_hmmsearch()
    H.say(STEP, "hmm searches will run with {0}".format(which))
    cmd = H.defense_finder_cmd() + ["update", "--models-dir", models_dir]
    if force:
        cmd.append("--force-reinstall")
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=3600,
                             env=H.env_with_hmmsearch(bindir))
    except Exception as err:
        H.say(STEP, "could not start defense-finder update ({0})".format(err))
        return False
    if out.returncode != 0:
        H.say(STEP, "defense-finder update failed, this is what it said")
        sys.stderr.write((out.stdout or "")[-3000:] + "\n")
        sys.stderr.write((out.stderr or "")[-3000:] + "\n")
        return False
    return True


def model_versions(models_dir):
    # macsydata writes a metadata.yml next to each model package
    rows = []
    for pkg in sorted(os.listdir(models_dir)) if os.path.isdir(models_dir) else []:
        meta = os.path.join(models_dir, pkg, "metadata.yml")
        ver = ""
        if os.path.exists(meta):
            with open(meta, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.lower().startswith("vers"):
                        ver = line.split(":", 1)[1].strip()
                        break
        rows.append({"package": pkg, "version": ver})
    return rows


################## main ##################


def main():
    ap = argparse.ArgumentParser(description="download PLSDB, the NCBI taxonomy snapshot and the defense-finder models")
    ap.add_argument("--skip-sequences", action="store_true",
                    help="leave the 2.0 GB sequence archive alone, for a metadata only run")
    ap.add_argument("--force", action="store_true", help="download again even if the file is already here")
    ap.add_argument("--threads", type=int, default=1, help="kept so every step takes the same options")
    args = ap.parse_args()

    started = time.time()
    H.ensure_dirs()
    manifest = []

    ################## PLSDB from figshare ##################

    H.say(STEP, "asking figshare which files version {0} of PLSDB has".format(PLSDB_VERSION))
    avail = figshare_files()
    wanted = list(META_FILES) + ([] if args.skip_sequences else [SEQ_FILE])
    missing = [w for w in wanted if w not in avail]
    if missing:
        H.say(STEP, "figshare does not list {0}, so we stop here".format(", ".join(missing)))
        return 1

    for name in wanted:
        info = avail[name]
        local = os.path.join(H.RAW, RENAME.get(name, name))
        if os.path.exists(local) and not args.force:
            H.say(STEP, "{0} is already here".format(os.path.basename(local)))
        else:
            mb = (info["size"] or 0) / 1e6
            H.say(STEP, "downloading {0} ({1:.1f} MB)".format(name, mb))
            if not fetch(info["url"], local, info["md5"] or None):
                H.say(STEP, "could not download {0}".format(name))
                return 1
        manifest.append(
            {
                "file": os.path.relpath(local, H.REPO).replace("\\", "/"),
                "source": "PLSDB {0} (figshare {1})".format(PLSDB_VERSION, PLSDB_DOI),
                "url": info["url"],
                "downloaded": time.strftime("%Y-%m-%d"),
                "bytes": os.path.getsize(local),
                "published_md5": info["md5"],
                "sha256": H.sha256(local),
            }
        )

    ################## the NCBI taxonomy snapshot ##################

    tax_local = os.path.join(H.RAW, TAXDUMP_NAME)
    if os.path.exists(tax_local) and not args.force:
        H.say(STEP, "the NCBI taxonomy snapshot is already here")
    else:
        H.say(STEP, "downloading the NCBI taxonomy snapshot of 2024-06-01 (136 MB)")
        if not fetch(TAXDUMP_URL, tax_local):
            H.say(STEP, "could not download the NCBI taxonomy snapshot")
            return 1
    # a quick look inside, because a truncated zip only shows up when it is read
    with zipfile.ZipFile(tax_local) as z:
        if "rankedlineage.dmp" not in z.namelist():
            H.say(STEP, "the taxonomy zip has no rankedlineage.dmp in it")
            return 1
    manifest.append(
        {
            "file": os.path.relpath(tax_local, H.REPO).replace("\\", "/"),
            "source": "NCBI taxonomy new_taxdump snapshot 2024-06-01",
            "url": TAXDUMP_URL,
            "downloaded": time.strftime("%Y-%m-%d"),
            "bytes": os.path.getsize(tax_local),
            "published_md5": "",
            "sha256": H.sha256(tax_local),
        }
    )

    ################## the defense-finder models ##################

    models_dir = os.path.join(H.RAW, "models")
    H.say(STEP, "installing the defense-finder and casfinder models")
    if not install_models(models_dir, args.force):
        return 1
    for row in model_versions(models_dir):
        H.say(STEP, "model package {0} version {1}".format(row["package"], row["version"]))
        manifest.append(
            {
                "file": "data/raw/models/{0}".format(row["package"]),
                "source": "macsy-models package installed by defense-finder update",
                "url": "https://github.com/mdmparis/defense-finder-models",
                "downloaded": time.strftime("%Y-%m-%d"),
                "bytes": H.tree_bytes(os.path.join(models_dir, row["package"])),
                "published_md5": "",
                "sha256": "version {0}".format(row["version"]),
            }
        )

    ################## write the manifest ##################

    H.write_tsv(
        os.path.join(H.DATA, "manifest.tsv"),
        ["file", "source", "url", "downloaded", "bytes", "published_md5", "sha256"],
        manifest,
    )
    total = sum(r["bytes"] for r in manifest if isinstance(r["bytes"], int))
    H.say(STEP, "{0} entries in data/manifest.tsv, {1:.2f} GB on disk".format(len(manifest), total / 1e9))
    H.log_step(STEP, started, args.threads, "{0} files".format(len(manifest)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
