"""
smoke_test.py - runs both experiment programs on small synthetic data, without any dataset.

    python smoke_test.py               paper code, then revision code
    python smoke_test.py paper         paper code only
    python smoke_test.py revision      revision code only

Only shows that the code runs; the numbers have no meaning.  The frozen settings are used with much shorter
training and searches.  Output: paper/smoke_v3/ and revision1/results/smoke/ (can be deleted).
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def run(folder, *args):
    print("\n>>> " + folder + ": python " + " ".join(args), flush=True)
    return subprocess.run([sys.executable, *args], cwd=os.path.join(ROOT, folder)).returncode


def paper():
    out = os.path.join(ROOT, "paper", "smoke_v3")
    target = os.path.join(out, "FROZEN_CONFIG_v3.json")
    if not os.path.exists(target):
        with open(os.path.join(ROOT, "paper", "results_v3", "FROZEN_CONFIG_v3.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        cfg["status"] = "Short settings for the smoke test only"
        cfg["train"] = dict(updates=4, eval_every=2, n_val_es=2)
        cfg["lp_updates"] = 4
        cfg["ga"] = dict(pop=6, gens=3)
        cfg["agent_improved"] = dict(site_window=24, site_sets=16, train_h=2, site_credit="loo")
        os.makedirs(out, exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=1)
    run("code_v3", "run_v3.py", "--smoke", "--launch", "--workers", "2")
    # run_v3.py ends without an error code even if a job failed, so the result files are counted here
    code = ("import os, run_v3 as R; R.set_smoke(); "
            "m = [j[0] for j in R.job_list(True) if not os.path.exists(R.job_path(j[0]))]; "
            "print('missing jobs:', m or 'none'); raise SystemExit(bool(m))")
    return run("code_v3", "-c", code)


def revision():
    return run("revision1", "prepare_data.py", "--smoke") or \
        run("revision1", os.path.join("code", "run_revision1.py"), "--smoke", "--launch", "--workers", "2")


if __name__ == "__main__":
    which = sys.argv[1:] or ["paper", "revision"]
    parts = dict(paper=paper, revision=revision)
    if any(w not in parts for w in which):
        raise SystemExit(__doc__)
    bad = [w for w in which if parts[w]()]
    print("\nSMOKE TEST " + ("FAILED: " + ", ".join(bad) if bad else "PASSED: " + ", ".join(which)))
    sys.exit(1 if bad else 0)
