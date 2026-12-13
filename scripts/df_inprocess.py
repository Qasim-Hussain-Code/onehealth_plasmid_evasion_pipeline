#!/usr/bin/env python
# runs defense-finder with the hmm searches done inside this process
#
# why this exists. macsyfinder normally starts hmmsearch once per profile, as
# a separate program, and each of those runs reads the whole protein file from
# scratch. with 3998 plasmids the protein file is 140 MB and there are about
# two thousand profiles, so the same 140 MB would be parsed two thousand times
# over, which on our laptop came to roughly 12 profiles a minute.
#
# so we hand macsyfinder a different way of running one profile: pyhmmer, in
# this process, against a protein file that is read once and kept. everything
# else stays exactly as defense-finder and macsyfinder wrote it, the models,
# the gathering cutoffs, the coverage and e-value rules, the way systems are
# put together and scored, and the report file is written in the same format
# and read back by macsyfinder's own parser.
#
# usage: python scripts/df_inprocess.py <the arguments defense-finder run takes>

import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pyhmmer
from hmmsearch_shim import write_report

from macsypy import profile as msf_profile
from macsypy import report as msf_report
from macsypy.report import GembaseHMMReport, GeneralHMMReport, OrderedHMMReport


################## the protein file, read once ##################

_db_cache = {}
_db_lock = threading.Lock()


def load_db(path, alphabet):
    with _db_lock:
        block = _db_cache.get(path)
        if block is None:
            with pyhmmer.easel.SequenceFile(path, digital=True, alphabet=alphabet) as sf:
                block = sf.read_block()
            _db_cache[path] = block
            sys.stderr.write("df_inprocess: read {0} sequences from {1}\n".format(len(block), os.path.basename(path)))
            sys.stderr.flush()
        return block


################## one profile against that file ##################


def execute(self, cpu=1):
    # this replaces macsypy.profile.Profile.execute. the contract it has to
    # keep: write the report file, remember where it is, build the report
    # object that matches the database type and hand it back
    with self._lock:
        if self._report is not None:
            return self._report

        hmmer_dir = os.path.join(self.cfg.working_dir(), self.cfg.hmmer_dir())
        if not os.path.exists(hmmer_dir):
            os.makedirs(hmmer_dir, exist_ok=True)
        output_path = os.path.join(hmmer_dir, self.gene.name + self.cfg.res_search_suffix())

        with pyhmmer.plan7.HMMFile(self.path) as hf:
            hmm = hf.read()
        seqs = load_db(self.cfg.sequence_db(), hmm.alphabet)

        # the same choice macsyfinder makes: gathering cutoffs when the run
        # asks for them and the profile carries them, an e-value otherwise
        search = {"cpus": cpu}
        if self.cfg.cut_ga() and self.ga_threshold and hmm.cutoffs.gathering_available():
            search["bit_cutoffs"] = "gathering"
        else:
            search["E"] = float(self.cfg.e_value_search())

        top = next(iter(pyhmmer.hmmsearch([hmm], seqs, **search)))

        # only write the hits macsyfinder would keep. it drops anything above
        # its independent e-value and anything that covers too little of the
        # profile, so writing those out and reading them back again is work
        # for nothing, and with 365274 proteins in the file there can be a lot
        # of them. the hits that survive are the same either way.
        i_eval_sel = float(self.cfg.i_evalue_sel())
        cov_min = float(self.cfg.coverage_profile())
        profile_len = float(hmm.M)
        hits = []
        for hit in top:
            if not hit.reported:
                continue
            doms = []
            for d in hit.domains:
                if float(d.i_evalue) > i_eval_sel:
                    continue
                ali = d.alignment
                if (int(ali.hmm_to) - int(ali.hmm_from) + 1) / profile_len < cov_min:
                    continue
                doms.append({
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
                })
            if doms:
                name = hit.name.decode() if isinstance(hit.name, bytes) else str(hit.name)
                hits.append((name, doms))
        qname = hmm.name.decode() if isinstance(hmm.name, bytes) else str(hmm.name)
        write_report(output_path, self.path, self.cfg.sequence_db(), qname, hmm.M, hits)

        self.hmm_raw_output = output_path
        db_type = self.cfg.db_type()
        if db_type == "gembase":
            report = GembaseHMMReport(self.gene, output_path, self.cfg)
        elif db_type == "ordered_replicon":
            report = OrderedHMMReport(self.gene, output_path, self.cfg)
        else:
            report = GeneralHMMReport(self.gene, output_path, self.cfg)
        self._report = report
        return report


################## the sequence index, read once ##################

_idx_cache = {}
_idx_lock = threading.Lock()


def fill_my_db(self, db):
    # this replaces macsypy.report.HMMReport._fill_my_db, which walks the
    # whole sequence index once per profile to find the length and the rank of
    # each hit. with 365274 proteins and about two thousand profiles that is
    # seven hundred million steps through a python loop, and because it holds
    # the interpreter lock it stops the searches in the other threads from
    # running. the index is the same for every profile in a run, so we read it
    # once into a dictionary and look the hits up in it. the values that end
    # up in db are the same either way.
    from macsypy.database import Indexes

    key = self.cfg.sequence_db()
    with _idx_lock:
        table = _idx_cache.get(key)
        if table is None:
            table = {seqid: (int(length), int(rank)) for seqid, length, rank in Indexes(self.cfg)}
            _idx_cache[key] = table
            sys.stderr.write("df_inprocess: indexed {0} proteins once\n".format(len(table)))
            sys.stderr.flush()
    for seqid in db:
        found = table.get(seqid)
        if found is not None:
            db[seqid] = found


def main():
    msf_profile.Profile.execute = execute
    msf_report.HMMReport._fill_my_db = fill_my_db
    from defense_finder_cli.main import cli

    sys.argv = ["defense-finder"] + sys.argv[1:]
    cli()


if __name__ == "__main__":
    main()
