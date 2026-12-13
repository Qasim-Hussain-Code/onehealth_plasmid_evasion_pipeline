#!/usr/bin/env python
# step 00: write down what this machine and this environment actually are
#
# every number in the README comes from a run on one machine with one set of
# package versions, so the versions go in logs/versions.tsv next to the run
# times and the disk usage
#
# usage: python scripts/00_env_report.py

import argparse
import os
import platform
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helpers as H

STEP = "00_environment"


def main():
    ap = argparse.ArgumentParser(description="record the tool versions and what this machine has")
    ap.add_argument("--threads", type=int, default=1, help="kept so every step takes the same options")
    args = ap.parse_args()
    started = time.time()
    H.ensure_dirs()

    rows = H.tool_versions()
    rows.append({"what": "cpu_count", "version": str(os.cpu_count())})
    du = shutil.disk_usage(H.REPO)
    rows.append({"what": "disk_free_gb", "version": "{0:.1f}".format(du.free / 1e9)})
    rows.append({"what": "machine", "version": platform.machine()})
    rows.append({"what": "run_started", "version": time.strftime("%Y-%m-%d %H:%M:%S")})

    H.write_tsv(os.path.join(H.LOGS, "versions.tsv"), ["what", "version"], rows)
    for r in rows:
        H.say(STEP, "{0} {1}".format(r["what"], r["version"]))
    H.log_step(STEP, started, args.threads, "versions written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
