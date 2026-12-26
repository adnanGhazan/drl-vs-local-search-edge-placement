"""
run_parallel.py - run all experiment jobs of run_experiments.py in parallel
processes (longest first, respecting dependencies), then build the report.

    python run_parallel.py --workers 4                 # full paper run
    python run_parallel.py --workers 4 --smoke         # code check
Any other argument is forwarded to run_experiments.py.  Jobs whose output
already exists are skipped (so an interrupted run can be resumed).
Per-job logs go to paper/results/logs/<job>.log.
"""
import os
import subprocess
import sys
import time


HERE = os.path.dirname(os.path.abspath(__file__))
MIN_FREE_FIRST_MB = 900        # commit memory needed before starting the first job
MIN_FREE_COMMIT_MB = 1500      # ... and before starting each additional parallel job
MAX_RETRIES = 20               # retries for jobs that died from lack of memory
OOM_BACKOFF_S = 120            # wait this long after an out-of-memory crash
# Windows exit codes for STATUS_COMMITMENT_LIMIT / STATUS_NO_MEMORY
OOM_RC = {3221225773, 3221225495, -1073741523, -1073741801}


def free_commit_mb():
    """Available commit memory (RAM + page file) in MB (Windows); inf elsewhere."""
    if os.name != "nt":
        return float("inf")
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS(); m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPageFile / 2 ** 20


def memory_failure(log_path, rc=None):
    if rc in OOM_RC:
        return True
    try:
        txt = open(log_path, errors="ignore").read()
    except OSError:
        return False
    return any(s in txt for s in ("WinError 1455", "MemoryError", "paging file", "not enough memory",
                                  "DefaultCPUAllocator"))



