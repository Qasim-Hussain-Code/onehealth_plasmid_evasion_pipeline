#!/usr/bin/env python
# checks the hmmsearch stand in against pyhmmer itself
#
# hmmer has no windows build, so on this laptop the hmmsearch calls that
# macsyfinder makes are answered by scripts/hmmsearch_shim.py, which runs the
# same hmmer3 search through pyhmmer and writes the report in the shape
# macsyfinder reads. if either end were wrong, defense-finder would quietly
# find nothing at all, so both are checked here:
#   the numbers in the report are the ones pyhmmer returned
#   macsyfinder's own way of reading the report finds every hit again
#
# the profile is a real one out of data/raw/models, and the query is that
# profile's own consensus sequence, which is certain to hit it. that means the
# test needs the models, which step 01 installs. without them it skips.

import os
import subprocess
import sys
from itertools import groupby

import pytest

pyhmmer = pytest.importorskip("pyhmmer")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SHIM = os.path.join(REPO, "scripts", "hmmsearch_shim.py")
MODELS = os.path.join(REPO, "data", "raw", "models")

# something that will not look like a defence gene
UNRELATED = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHQYREQIKRVKDSDDVPMVLVGNKCDL"


def a_real_profile():
    # the first profile in alphabetical order that carries gathering cutoffs,
    # so both the --cut_ga and the -E path can be tested on it
    if not os.path.isdir(MODELS):
        pytest.skip("data/raw/models is not there, run scripts/01_download_plsdb.py first")
    from pyhmmer.plan7 import HMMFile

    found = []
    for root, _dirs, files in os.walk(MODELS):
        for name in sorted(files):
            if name.endswith(".hmm"):
                found.append(os.path.join(root, name))
    if not found:
        pytest.skip("no .hmm profiles under data/raw/models")
    for path in sorted(found):
        try:
            with HMMFile(path) as hf:
                hmm = hf.read()
        except Exception:
            continue
        if hmm is None or not hmm.consensus:
            continue
        if hmm.cutoffs.gathering_available():
            return path, hmm
    # no profile carries cutoffs, so take the first readable one
    for path in sorted(found):
        with HMMFile(path) as hf:
            hmm = hf.read()
        if hmm is not None and hmm.consensus:
            return path, hmm
    pytest.skip("none of the profiles could be read")


def write_proteins(path, consensus):
    # the names are in the shape prodigal gives them, replicon then a number,
    # because macsyfinder reads the replicon back off the name
    recs = [
        ("NZ_CP012345.1_1", consensus),
        ("NZ_CP012345.1_2", consensus),
        ("NZ_CP012345.1_7", UNRELATED),
        ("NZ_CP999999.9_1", consensus),
    ]
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for name, seq in recs:
            fh.write(">{0}\n{1}\n".format(name, seq))
    return recs


def run_shim(tmp_path, extra):
    profile, hmm = a_real_profile()
    consensus = hmm.consensus.upper()
    prt_path = str(tmp_path / "prots.prt")
    out_path = str(tmp_path / "out.res")
    write_proteins(prt_path, consensus)
    cmd = [sys.executable, SHIM, "--cpu", "1", "-o", out_path] + extra + [profile, prt_path]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stderr
    with open(out_path, encoding="utf-8") as fh:
        return fh.read(), profile, prt_path


################## reading the report the way macsyfinder does ##################


def parse_like_macsyfinder(text):
    # the same steps macsypy.report.HMMReport.extract takes: group the lines on
    # the ">>" marks, drop the first group, then read the domain table
    lines = text.splitlines(keepends=True)
    groups = [list(g) for _k, g in groupby(lines, lambda line: line.startswith(">>"))]
    hits = {}
    it = iter(groups)
    next(it)  # the summary before the first hit
    for header in it:
        hit_id = header[-1].split()[1]
        try:
            body = next(it)
        except StopIteration:
            break
        if not body[0].startswith("   #    score"):
            continue
        rows = []
        for line in body[1:]:
            if line[0] == "\n":
                break
            if line.startswith(" ---   ------ ----- --------"):
                continue
            f = line.split()
            if len(f) > 1:
                rows.append({"score": float(f[2]), "i_evalue": float(f[5]),
                             "hmm_from": int(f[6]), "hmm_to": int(f[7]),
                             "ali_from": int(f[9]), "ali_to": int(f[10])})
        hits[hit_id] = rows
    return hits


def pyhmmer_direct(profile, prt_path, **kw):
    from pyhmmer.easel import SequenceFile
    from pyhmmer.plan7 import HMMFile

    with HMMFile(profile) as hf:
        hmm = hf.read()
    with SequenceFile(prt_path, digital=True, alphabet=hmm.alphabet) as sf:
        seqs = sf.read_block()
    top = next(iter(pyhmmer.hmmsearch([hmm], seqs, cpus=1, **kw)))
    out = {}
    for hit in top:
        if not hit.reported:
            continue
        # pyhmmer has returned bytes here in the past and a str since 0.12
        name = hit.name.decode() if isinstance(hit.name, bytes) else str(hit.name)
        out[name] = [
            {"score": float(d.score), "i_evalue": float(d.i_evalue),
             "hmm_from": int(d.alignment.hmm_from), "hmm_to": int(d.alignment.hmm_to),
             "ali_from": int(d.alignment.target_from), "ali_to": int(d.alignment.target_to)}
            for d in hit.domains
        ]
    return out


################## the checks ##################


def test_report_can_be_read_back_and_finds_the_consensus(tmp_path):
    text, _profile, _prt = run_shim(tmp_path, ["-E", "0.1"])
    hits = parse_like_macsyfinder(text)
    # the three copies of the consensus are found, the unrelated one is not
    assert "NZ_CP012345.1_1" in hits
    assert "NZ_CP012345.1_2" in hits
    assert "NZ_CP999999.9_1" in hits
    assert "NZ_CP012345.1_7" not in hits
    for rows in hits.values():
        assert len(rows) >= 1
        assert rows[0]["score"] > 0
        assert rows[0]["i_evalue"] <= 0.1
        assert 1 <= rows[0]["hmm_from"] <= rows[0]["hmm_to"]
        assert 1 <= rows[0]["ali_from"] <= rows[0]["ali_to"]


def test_the_numbers_are_the_ones_pyhmmer_returned(tmp_path):
    text, profile, prt = run_shim(tmp_path, ["-E", "0.1"])
    hits = parse_like_macsyfinder(text)
    direct = pyhmmer_direct(profile, prt, E=0.1)
    assert set(hits) == set(direct)
    for name, rows in direct.items():
        assert len(hits[name]) == len(rows)
        for got, want in zip(hits[name], rows):
            assert got["score"] == pytest.approx(want["score"], abs=0.05)
            assert got["i_evalue"] == pytest.approx(want["i_evalue"], rel=0.05)
            assert got["hmm_from"] == want["hmm_from"]
            assert got["hmm_to"] == want["hmm_to"]
            assert got["ali_from"] == want["ali_from"]
            assert got["ali_to"] == want["ali_to"]


def test_cut_ga_uses_the_profile_cutoffs(tmp_path):
    text, profile, prt = run_shim(tmp_path, ["--cut_ga"])
    hits = parse_like_macsyfinder(text)
    from pyhmmer.plan7 import HMMFile

    with HMMFile(profile) as hf:
        hmm = hf.read()
    if hmm.cutoffs.gathering_available():
        direct = pyhmmer_direct(profile, prt, bit_cutoffs="gathering")
    else:
        direct = pyhmmer_direct(profile, prt, E=0.1)
    assert set(hits) == set(direct)
    assert len(hits) >= 1


def test_every_table_ends_with_a_blank_line(tmp_path):
    # macsyfinder reads a table until it meets an empty line and returns
    # nothing at all if it never does, so this is worth its own check
    text, _profile, _prt = run_shim(tmp_path, ["-E", "0.1"])
    blocks = text.split(">> ")[1:]
    assert blocks
    for b in blocks:
        assert "\n\n" in b


def test_no_hits_still_gives_a_readable_report(tmp_path):
    profile, _hmm = a_real_profile()
    prt_path = str(tmp_path / "only_unrelated.prt")
    out_path = str(tmp_path / "out.res")
    with open(prt_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(">NZ_CP000000.1_1\n" + UNRELATED + "\n")
    cmd = [sys.executable, SHIM, "--cpu", "1", "-o", out_path, "-E", "1e-30", profile, prt_path]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stderr
    with open(out_path, encoding="utf-8") as fh:
        assert parse_like_macsyfinder(fh.read()) == {}


def test_option_parsing():
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import hmmsearch_shim

    o = hmmsearch_shim.parse_args(["--cpu", "4", "-o", "out.res", "--cut_ga", "p.hmm", "db.prt"])
    assert o["cpu"] == 4
    assert o["out"] == "out.res"
    assert o["cut_ga"] is True
    assert o["positional"] == ["p.hmm", "db.prt"]
    o = hmmsearch_shim.parse_args(["--cpu", "1", "-o", "o", "-E", "0.100000", "p.hmm", "db.prt"])
    assert o["evalue"] == pytest.approx(0.1)
    assert o["cut_ga"] is False
