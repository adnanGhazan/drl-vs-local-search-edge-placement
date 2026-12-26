"""
prepare_data.py - builds the input files of the revision experiments from the downloaded datasets.

    python prepare_data.py            build data/*.npz (and data/agents_v3.pt) and write MANIFEST.sha256
    python prepare_data.py --smoke    write MANIFEST.sha256 only (enough for the smoke test on synthetic data)

Reads the raw files from ../data/shanghai and ../data/milan (see README.md) with the loaders of code_v3/data.py.
  shanghai_a_60min.npz     stations ranked 1-200, hourly       (training and validation)
  shanghai_c_60min.npz     stations ranked 601-800, hourly     (test)
  shanghai_c_15min.npz     stations ranked 601-800, 15 minutes (burst test)
  milan_without_test.npz   Milan, the test hours are blank      (ablation on the validation part)
  agents_v3.pt             the 20 trained policies of the main comparison; needs the finished jobs
                           main_shanghaib_<0-9>_core and main_milan_<0-9>_core of code_v3/run_v3.py
Input files that exist already are kept.  run_revision1.py checks MANIFEST.sha256 before every start.
"""
import argparse
import hashlib
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(HERE, "data")
JOBS = os.path.join(REPO, "paper", "results_v3", "jobs")


def shanghai(offset, minutes):
    import data as D
    return D.load_city("shanghai", n_sites=200, slot_minutes=minutes, rank_offset=offset)


def milan():
    import numpy as np
    import data as D
    c = D.load_city("milan")
    c.base_demand = c.base_demand.copy()
    c.base_demand[int(len(c.base_demand) * 0.75):] = np.nan        # the test part is never used in the revision
    return c


def policies():
    import torch
    out = {}
    for city in ("shanghaib", "milan"):
        for s in range(10):
            p = os.path.join(JOBS, f"main_{city}_{s}_core.pkl")
            if not os.path.exists(p):
                return p
            with open(p, "rb") as f:
                out[f"{city}_{s}"] = pickle.load(f)["agents"]["JointPlace"]
    torch.save(out, os.path.join(OUT, "agents_v3.pt"))
    return None


def build():
    import numpy as np
    sys.path.insert(0, os.path.join(REPO, "code_v3"))
    os.makedirs(OUT, exist_ok=True)
    problems = 0
    for name, fn in (("shanghai_a_60min", lambda: shanghai(0, 60)), ("shanghai_c_60min", lambda: shanghai(600, 60)),
                     ("shanghai_c_15min", lambda: shanghai(600, 15)), ("milan_without_test", milan)):
        path = os.path.join(OUT, name + ".npz")
        if os.path.exists(path):
            print(name + ": exists, kept")
            continue
        try:
            c = fn()
        except Exception as e:
            print(f"{name}: NOT built ({type(e).__name__}: {e})")
            problems += 1
            continue
        np.savez_compressed(path, coords=c.coords, demand=c.base_demand, start_hour=c.start_hour)
        print(f"{name}: {c.base_demand.shape[1]} sites, {c.base_demand.shape[0]} time slots")
    if os.path.exists(os.path.join(OUT, "agents_v3.pt")):
        print("agents_v3: exists, kept")
    else:
        missing = policies()
        if missing:
            print("agents_v3: NOT built, missing " + os.path.relpath(missing, REPO)
                  + "\n  (needed by the jobs xfer_* and abl_*_ref only)")
            problems += 1
        else:
            print("agents_v3: 20 policies")
    return problems


def manifest():
    lines = []
    for d in ("code", "config", "data"):
        folder = os.path.join(HERE, d)
        for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            p = os.path.join(folder, f)
            if os.path.isfile(p):
                with open(p, "rb") as fh:
                    lines.append(hashlib.sha256(fh.read()).hexdigest() + "  " + d + "/" + f)
    with open(os.path.join(HERE, "MANIFEST.sha256"), "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"MANIFEST.sha256: {len(lines)} files")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    n = 0 if a.smoke else build()
    manifest()
    sys.exit(1 if n else 0)
