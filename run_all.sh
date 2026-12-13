#!/usr/bin/env bash
# run the whole thing, archives through to figures
#
# the steps in order
#   00 the tool versions and what this machine has
#   01 download PLSDB, the NCBI taxonomy snapshot and the defense-finder models
#   02 host range and sectors, all 72556 records
#   03 pick the cluster representative cohort we read sequences for
#   04 pull those sequences out of the archive
#   05 palindrome avoidance, and the dinucleotide shuffled control
#   06 genes with pyrodigal, then defense-finder and antidefensefinder
#   07 the aim 1 statistics and the aim 2 benchmark
#   08 the figures
#   09 three exploratory side questions
#
# usage: ./run_all.sh [--threads N] [--smoke N] [--from STEP] [--no-tests] [--skip-sequences]
#   --threads N         threads for the steps that can use more than one
#   --smoke N           run on N plasmids only, a few minutes
#   --from STEP         start at this step number, for example --from 05
#   --no-tests          do not run the unit tests first
#   --skip-sequences    leave the sequence archive alone, metadata steps only

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"

THREADS=4
SMOKE=0
FROM="00"
RUN_TESTS=1
SKIP_SEQ=0

################## read the options ##################

while [ $# -gt 0 ]; do
  case "$1" in
    --threads) THREADS="$2"; shift 2 ;;
    --smoke) SMOKE="$2"; shift 2 ;;
    --from) FROM="$2"; shift 2 ;;
    --no-tests) RUN_TESTS=0; shift ;;
    --skip-sequences) SKIP_SEQ=1; shift ;;
  # print the header to the first blank line
    -h|--help) sed -n '2,/^$/p' "$0"; exit 0 ;;
    *) echo "run_all: I do not know the option $1"; exit 2 ;;
  esac
done

PY="${PYTHON:-python}"

# a step runs at or after --from
# the sed strips the zero, bash reads 08 as octal
want() { [ "$(printf '%s' "$1" | sed 's/^0*//')" -ge "$(printf '%s' "$FROM" | sed 's/^0*//')" ]; }

echo "run_all: using $THREADS threads, starting from step $FROM"
if [ "$SMOKE" -gt 0 ]; then
  echo "run_all: this is a smoke run on $SMOKE plasmids, the results are not the real ones"
fi

################## the unit tests ##################

if [ "$RUN_TESTS" -eq 1 ]; then
  echo "run_all: running the unit tests"
  # on a fresh clone these skip, no models yet
  # run pytest again after step 01
  "$PY" -m pytest tests -q
fi

################## the pipeline ##################

if want 00; then "$PY" scripts/00_env_report.py --threads "$THREADS"; fi

if want 01; then
  if [ "$SKIP_SEQ" -eq 1 ]; then
    "$PY" scripts/01_download_plsdb.py --skip-sequences --threads "$THREADS"
  else
    "$PY" scripts/01_download_plsdb.py --threads "$THREADS"
  fi
fi

if want 02; then "$PY" scripts/02_build_labels.py --threads "$THREADS"; fi

if want 03; then
  if [ "$SMOKE" -gt 0 ]; then
    "$PY" scripts/03_select_cohort.py --smoke "$SMOKE" --threads "$THREADS"
  else
    "$PY" scripts/03_select_cohort.py --threads "$THREADS"
  fi
fi

if want 04; then "$PY" scripts/04_fetch_sequences.py --threads "$THREADS"; fi

if want 05; then
  if [ "$SMOKE" -gt 0 ]; then
    "$PY" scripts/05_palindrome_features.py --null-subset 25 --null-reps 2 --threads "$THREADS"
  else
    "$PY" scripts/05_palindrome_features.py --threads "$THREADS"
  fi
fi

if want 06; then "$PY" scripts/06_defence_features.py --threads "$THREADS"; fi

if want 07; then
  if [ "$SMOKE" -gt 0 ]; then
    "$PY" scripts/07_model_benchmark.py --perm 50 --perm-gbm 20 --boot 200 --threads "$THREADS"
  else
    "$PY" scripts/07_model_benchmark.py --threads "$THREADS"
  fi
fi

if want 08; then "$PY" scripts/08_make_figures.py --threads "$THREADS"; fi

# step 09 only writes gate0_ tables
if want 09; then "$PY" scripts/09_gate0_exploratory.py --threads "$THREADS"; fi

echo "run_all: done. the tables are in results/, the figures in figures/ and the timings in logs/"
