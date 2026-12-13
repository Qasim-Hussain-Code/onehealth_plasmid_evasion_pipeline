#!/usr/bin/env python
# things every step needs
# folders, log rows, fasta and checksums

import csv
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import time


################## where things live ##################

# so the cwd does not matter
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "data")
RAW = os.path.join(DATA, "raw")
WORK = os.path.join(DATA, "work")
RESULTS = os.path.join(REPO, "results")
FIGURES = os.path.join(REPO, "figures")
LOGS = os.path.join(REPO, "logs")
SCRIPTS = os.path.join(REPO, "scripts")


def ensure_dirs():
    for d in (DATA, RAW, WORK, RESULTS, FIGURES, LOGS):
        os.makedirs(d, exist_ok=True)


################## peak memory ##################


def peak_rss_mb():
    # windows and linux share nothing here
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        c = COUNTERS()
        c.cb = ctypes.sizeof(c)
        # ctypes truncates the handle without these
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        get_info = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(COUNTERS), wintypes.DWORD]
        get_info.restype = wintypes.BOOL
        if not get_info(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return float("nan")
        return c.PeakWorkingSetSize / 1e6
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # kilobytes on linux, bytes on macos
    if sys.platform == "darwin":
        return peak / 1e6
    return peak / 1e3


def peak_rss_of_children_mb(pid_list_peak):
    # the biggest working set, in MB
    return max(pid_list_peak) / 1e6 if pid_list_peak else float("nan")


def watch_child_memory(proc, stop_flag, seen):
    # a finished process cannot be asked
    # so watch it on a thread
    import time as _time

    while not stop_flag[0] and proc.poll() is None:
        try:
            if os.name == "nt":
                import ctypes
                from ctypes import wintypes

                PROCESS_QUERY_INFORMATION = 0x0400
                PROCESS_VM_READ = 0x0010

                class COUNTERS(ctypes.Structure):
                    _fields_ = [
                        ("cb", wintypes.DWORD),
                        ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                    ]

                k32 = ctypes.WinDLL("kernel32")
                k32.OpenProcess.restype = wintypes.HANDLE
                h = k32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, proc.pid)
                if h:
                    c = COUNTERS()
                    c.cb = ctypes.sizeof(c)
                    gi = ctypes.WinDLL("psapi").GetProcessMemoryInfo
                    gi.argtypes = [wintypes.HANDLE, ctypes.POINTER(COUNTERS), wintypes.DWORD]
                    gi.restype = wintypes.BOOL
                    if gi(h, ctypes.byref(c), c.cb):
                        seen.append(c.PeakWorkingSetSize)
                    k32.CloseHandle(h)
            else:
                import resource

                seen.append(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024)
        except Exception:
            pass
        _time.sleep(5)


################## disk ##################


def tree_bytes(path):
    # os.walk, this runs on windows too
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def free_bytes(path):
    return shutil.disk_usage(path).free


################## the two log tables ##################

RUNTIME_COLS = ["step", "started", "wall_seconds", "peak_rss_mb", "threads", "note"]
DISK_COLS = ["step", "when", "project_bytes", "data_raw_bytes", "data_work_bytes", "free_bytes"]


def _append_row(path, cols, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        if new:
            w.writerow(cols)
        w.writerow([row.get(c, "") for c in cols])


def log_step(step, started, threads=1, note=""):
    # called at the end of every step
    ensure_dirs()
    _append_row(
        os.path.join(LOGS, "runtime.tsv"),
        RUNTIME_COLS,
        {
            "step": step,
            "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)),
            "wall_seconds": round(time.time() - started, 1),
            "peak_rss_mb": round(peak_rss_mb(), 1),
            "threads": threads,
            "note": note,
        },
    )
    _append_row(
        os.path.join(LOGS, "disk_usage.tsv"),
        DISK_COLS,
        {
            "step": step,
            "when": time.strftime("%Y-%m-%d %H:%M:%S"),
            "project_bytes": tree_bytes(REPO),
            "data_raw_bytes": tree_bytes(RAW) if os.path.isdir(RAW) else 0,
            "data_work_bytes": tree_bytes(WORK) if os.path.isdir(WORK) else 0,
            "free_bytes": free_bytes(REPO),
        },
    )


def say(step, msg):
    # keeps a piped log readable
    print("{0}: {1}".format(step, msg), flush=True)


################## checksums, tables and fasta ##################


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# figshare publishes an md5
def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_tsv(path, cols, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])


def read_tsv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def read_fasta(path):
    # gives back (name, sequence)
    opener = open
    if path.endswith(".gz"):
        import gzip

        opener = gzip.open
    name = None
    parts = []
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(parts)
                name = line[1:].strip().split()[0]
                parts = []
            else:
                parts.append(line.strip())
    if name is not None:
        yield name, "".join(parts)


def write_fasta(fh, name, seq, width=80):
    fh.write(">" + name + "\n")
    for i in range(0, len(seq), width):
        fh.write(seq[i : i + width] + "\n")


################## making hmmsearch available ##################


def ensure_hmmsearch():
    # nobody builds hmmer for windows
    # gives back what runs, and where
    found = shutil.which("hmmsearch")
    if found:
        return "hmmsearch from {0}".format(found), None
    bindir = os.path.join(WORK, "bin")
    os.makedirs(bindir, exist_ok=True)
    shim = os.path.join(SCRIPTS, "hmmsearch_shim.py")
    if os.name == "nt":
        path = os.path.join(bindir, "hmmsearch.bat")
        with open(path, "w", encoding="utf-8", newline="\r\n") as fh:
            fh.write("@echo off\r\n")
            fh.write('"{0}" "{1}" %*\r\n'.format(sys.executable, shim))
    else:
        path = os.path.join(bindir, "hmmsearch")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("#!/bin/sh\n")
            fh.write('exec "{0}" "{1}" "$@"\n'.format(sys.executable, shim))
        os.chmod(path, 0o755)
    return "pyhmmer through scripts/hmmsearch_shim.py", bindir


def env_with_hmmsearch(bindir):
    env = dict(os.environ)
    if bindir:
        env["PATH"] = bindir + os.pathsep + env.get("PATH", "")
    # keep the scratch files in the project
    env["TMPDIR"] = WORK
    env["TEMP"] = WORK
    env["TMP"] = WORK
    return env


################## finding defense-finder ##################


def defense_finder_cmd():
    # next to the python pip installed it for
    here = os.path.dirname(sys.executable)
    for cand in (
        os.path.join(here, "Scripts", "defense-finder.exe"),
        os.path.join(here, "defense-finder.exe"),
        os.path.join(here, "bin", "defense-finder"),
        os.path.join(here, "defense-finder"),
        shutil.which("defense-finder"),
    ):
        if cand and os.path.exists(cand):
            return [cand]
    return [sys.executable, "-m", "defense_finder_cli.main"]


################## versions ##################


def tool_versions():
    # step 00 writes these into logs/versions.tsv
    rows = []
    rows.append({"what": "python", "version": platform.python_version()})
    rows.append({"what": "platform", "version": platform.platform()})
    for mod in (
        "numpy",
        "scipy",
        "pandas",
        "sklearn",
        "statsmodels",
        "matplotlib",
        "seaborn",
        "shap",
        "pyrodigal",
        "pyhmmer",
        "torch",
        "tabpfn",
    ):
        try:
            m = __import__(mod)
            rows.append({"what": mod, "version": getattr(m, "__version__", "unknown")})
        except Exception as err:
            rows.append({"what": mod, "version": "not installed ({0})".format(err)})
    # command line only
    asked = [
        ("defense-finder", defense_finder_cmd() + ["version"]),
        ("macsyfinder", [sys.executable, "-c", "import macsypy; print(macsypy.__version__)"]),
    ]
    for name, cmd in asked:
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            txt = " ".join((out.stdout + " " + out.stderr).split())
            rows.append({"what": name, "version": txt[:200] if txt else "no output"})
        except Exception as err:
            rows.append({"what": name, "version": "not available ({0})".format(err)})
    return rows
