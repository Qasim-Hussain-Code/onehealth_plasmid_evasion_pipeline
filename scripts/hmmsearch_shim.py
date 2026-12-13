#!/usr/bin/env python
# stands in for the hmmsearch program using pyhmmer
#
# hmmer is not built for windows, and that is the only piece of defense-finder
# that is not pure python. pyhmmer carries the same hmmer3 search code as a
# python module with a windows wheel, and defense-finder 3 already depends on
# it, so we use pyhmmer to answer the hmmsearch calls that macsyfinder makes.
#
# macsyfinder runs one search per profile like this
#   hmmsearch --cpu 4 -o out.res --cut_ga profile.hmm proteins.prt
# and then reads out.res, looking only at the ">>" lines and the domain table
# under each of them. we write exactly those two things.
#
# usage: hmmsearch_shim.py --cpu N -o OUT [--cut_ga | -E X] PROFILE SEQDB

import os
import sys

import pyhmmer


################## read the options macsyfinder sends ##################


def parse_args(argv):
    opts = {"cpu": 1, "out": None, "cut_ga": False, "evalue": None, "positional": []}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--cpu":
            opts["cpu"] = int(argv[i + 1])
            i += 2
        elif a == "-o":
            opts["out"] = argv[i + 1]
            i += 2
        elif a == "--cut_ga":
            opts["cut_ga"] = True
            i += 1
        elif a in ("-E", "--incE", "--domE"):
            opts["evalue"] = float(argv[i + 1])
            i += 2
        elif a.startswith("-"):
            # anything else hmmsearch accepts but macsyfinder does not send
            i += 1
        else:
            opts["positional"].append(a)
            i += 1
    return opts


################## write what the parser expects ##################

HEADER = (
    "# hmmsearch :: search profile(s) against a sequence database\n"
    "# answered by pyhmmer through scripts/hmmsearch_shim.py\n"
)

TABLE_HEAD = (
    "   #    score  bias  c-Evalue  i-Evalue hmmfrom  hmm to    alifrom  ali to"
    "    envfrom  env to     acc\n"
    " ---   ------ ----- --------- --------- ------- -------    ------- -------"
    "    ------- -------    ----\n"
)


def write_report(out_path, profile_path, seqdb_path, query_name, query_len, hits):
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(HEADER)
        fh.write("# query HMM file:                  {0}\n".format(profile_path))
        fh.write("# target sequence database:        {0}\n".format(seqdb_path))
        fh.write("\n")
        fh.write("Query:       {0}  [M={1}]\n".format(query_name, query_len))
        fh.write("\n")
        fh.write("Domain annotation for each sequence (and alignments):\n")
        for name, domains in hits:
            fh.write(">> {0}  \n".format(name))
            fh.write(TABLE_HEAD)
            for n, d in enumerate(domains, start=1):
                # the reader takes score from column 3, the independent e-value
                # from column 6, the profile range from columns 7 and 8 and the
                # alignment range from columns 10 and 11
                fh.write(
                    "  {0:2d} !  {1:6.1f} {2:5.1f} {3:9.2g} {4:9.2g} "
                    "{5:7d} {6:7d} .. {7:7d} {8:7d} .. {9:7d} {10:7d} ..    -\n".format(
                        n,
                        d["score"],
                        d["bias"],
                        d["c_evalue"],
                        d["i_evalue"],
                        d["hmm_from"],
                        d["hmm_to"],
                        d["ali_from"],
                        d["ali_to"],
                        d["env_from"],
                        d["env_to"],
                    )
                )
            # the reader stops at the first empty line, so every table needs one
            fh.write("\n")
        fh.write("# done\n")


################## run the search ##################


def collect_domains(hit):
    rows = []
    for d in hit.domains:
        ali = d.alignment
        rows.append(
            {
                "score": float(d.score),
                "bias": float(getattr(d, "bias", 0.0) or 0.0),
                "c_evalue": float(d.c_evalue),
                "i_evalue": float(d.i_evalue),
                "hmm_from": int(ali.hmm_from),
                "hmm_to": int(ali.hmm_to),
                "ali_from": int(ali.target_from),
                "ali_to": int(ali.target_to),
                "env_from": int(d.env_from),
                "env_to": int(d.env_to),
            }
        )
    return rows


def main(argv):
    opts = parse_args(argv)
    if len(opts["positional"]) < 2 or opts["out"] is None:
        sys.stderr.write("hmmsearch_shim: need a profile, a sequence file and -o out\n")
        return 2
    profile_path, seqdb_path = opts["positional"][0], opts["positional"][1]

    with pyhmmer.plan7.HMMFile(profile_path) as hf:
        hmm = hf.read()
    with pyhmmer.easel.SequenceFile(seqdb_path, digital=True, alphabet=hmm.alphabet) as sf:
        seqs = sf.read_block()

    # --cut_ga means use the gathering thresholds stored in the profile
    # a few profiles do not carry them, and then we fall back on an e-value,
    # which is the same thing macsyfinder does when it checks the profile first
    search = {"cpus": opts["cpu"]}
    if opts["cut_ga"] and hmm.cutoffs.gathering_available():
        search["bit_cutoffs"] = "gathering"
    else:
        search["E"] = opts["evalue"] if opts["evalue"] is not None else 0.1
    top = next(iter(pyhmmer.hmmsearch([hmm], seqs, **search)))

    hits = []
    for hit in top:
        if not hit.reported:
            continue
        name = hit.name.decode() if isinstance(hit.name, bytes) else str(hit.name)
        doms = collect_domains(hit)
        if doms:
            hits.append((name, doms))

    qname = hmm.name.decode() if isinstance(hmm.name, bytes) else str(hmm.name)
    write_report(opts["out"], profile_path, seqdb_path, qname, hmm.M, hits)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
