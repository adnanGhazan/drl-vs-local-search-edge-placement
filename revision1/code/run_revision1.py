"""
run_revision1.py - the experiments of Revision 1.

    python run_revision1.py --launch          run every job that is not finished (resumes automatically)
    python run_revision1.py --status          progress summary
    python run_revision1.py --test            quick check of the installation (about 1 minute)
    add --smoke for a tiny run on synthetic data (separate results folder)

RULES
  * Tuning uses the training and validation parts of Shanghai-A only.
  * All test results come from Shanghai-C (stations ranked 601-800), never used before.
  * Exception: the ablation asked for on Milan (R1.2) is evaluated on the VALIDATION part of Milan, which was
    already used for model selection (checkpoint and placement rule).  It is not a test result.
  * The old test sets (test parts of Shanghai-A and Milan, Shanghai-B, EUA) cannot be loaded; the test hours of
    Milan are not in the package (blank values).
  * No job touches Shanghai-C before the tuning is complete and its choice is written to TUNED_SETTINGS.json.
  * Code, data and configuration are checked against MANIFEST.sha256 before every start.

Results: $REV1_OUT (default ../results): jobs/<name>.pkl, ckpt/, logs/, machines.json, TUNED_SETTINGS.json
"""
import argparse
import copy
import glob
import hashlib
import itertools
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import uuid

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
OUT = os.environ.get("REV1_OUT", os.path.join(ROOT, "results"))
CONFIG = json.load(open(os.path.join(ROOT, "config", "FROZEN_CONFIG_REV1.json"), encoding="utf8"))
SMOKE = False
S = {k: list(range(v)) for k, v in CONFIG["seeds"].items()}
N_CONFIGS = CONFIG["tuning"]["configs"]
MULTS = CONFIG["budget_mults"]


# ==================================================================== launcher side (no heavy imports)
def jp(name):
    return os.path.join(OUT, "jobs", name + ".pkl")


def is_done(name):
    return os.path.exists(jp(name))


def job_list():
    """(name, dependencies, hours on one core of the authors' laptop, group, runs alone) in order of priority."""
    H = CONFIG["hours"]
    j = []
    tune = [f"tune_{m}_{c}_{s}" for s in S["tune"] for c in range(N_CONFIGS) for m in ("ga", "gasa", "jsa")]
    for n in tune:
        j.append((n, [], H["tune_" + n.split("_")[1]], "1 Tuning (R1.1, R2.4)", False))
    T = tune
    for s in S["core"]:
        j.append((f"core_{s}", T, H["core"], "2 Main comparison (R1.1, R3.2, R3.6, R3.7, R2.13)", False))
    core = lambda s: T + [f"core_{s}"]
    for s in S["budget"]:
        for m in MULTS:
            j.append((f"bud_{s}_{m:g}", core(s), max(0.02, H["bud_per_mult"] * m), "3 Budget sweep (R1.3, R2.6, R3.12)", False))
    for s in S["ablation"]:
        for w in ("mlp", "noalpha", "ref"):
            j.append((f"abl_{s}_{w}", T, H["abl" if w != "ref" else "abl_ref"], "4 Ablation, Milan validation part (R1.2)", False))
    for i in range(CONFIG["small_instances"] if not SMOKE else 1):
        j.append((f"small_{i}", T, H["small"], "5 Dynamic optimum bounds (R1.4, R2.9, R2.10)", False))
    for s in S["transfer"]:
        for src in ("shanghaib", "milan"):
            j.append((f"xfer_{src}_{s}", T, H["xfer"], "6 Transfer to a new network (R2.15, R3.4)", False))
    for s in S["des"]:
        j.append((f"des_{s}", core(s), H["des"], "7 Queueing check (R1.6, R2.12, R3.10)", False))
    for s in S["desburst"]:
        j.append((f"desburst_{s}", T, H["desburst"], "7 Queueing check (R1.6, R2.12, R3.10)", False))
    for s in S["sizes"]:
        for w in CONFIG["K_values"] if not SMOKE else [3]:
            j.append((f"ks_K{w}_{s}", T, H["ks_K"] * (0.55 + w / 45), "8 Servers and sites (R1.3, R2.14)", False))
        for w in CONFIG["N_values"] if not SMOKE else [30]:
            j.append((f"ks_N{w}_{s}", T, H["ks_N"] * w / 100, "8 Servers and sites (R1.3, R2.14)", False))
    for s in S["adapt"]:
        j.append((f"adapt_{s}", core(s), H["adapt"], "9 Weekly retraining (R1.5)", False))
    for s in S["assumptions"]:
        for c in CONFIG["assumption_cases"]:
            j.append((f"sim_{c}_{s}", T, H["sim"], "10 Simulator assumptions (R2.11, R3.7, R3.8, R3.9)", False))
    tj = [f"time_{p}_{s}" for s in S["timing"] for p in ("ppo", "search", "jsa", "gasa", "ga")]
    for n in tj:
        j.append((n, core(int(n.split("_")[2])), H["time_" + n.split("_")[1]], "11 Timing, one job at a time (R2.7)", True))
    for s in S["walltime"]:
        for w in ("single", "peruse"):
            j.append((f"wt_{w}_{s}", T + tj, H["wt_" + w], "12 Equal wall time (R2.8)", False))
    return j


def verify_manifest():
    bad = []
    for l in open(os.path.join(ROOT, "MANIFEST.sha256"), encoding="utf8"):
        h, f = l.strip().split("  ", 1)
        p = os.path.join(ROOT, f)
        if not os.path.exists(p) or hashlib.sha256(open(p, "rb").read()).hexdigest() != h:
            bad.append(f)
    if bad:
        raise SystemExit("STOP: these files differ from the frozen package: " + ", ".join(bad)
                         + "\nCopy the original package again. Do not edit its files.")


def cpu_name():
    try:
        for l in open("/proc/cpuinfo"):
            if l.startswith("model name"):
                return l.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def version(package):
    from importlib import metadata
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "missing"


def hardware():
    import torch
    h = dict(cpu=cpu_name(), cpus=os.cpu_count(), os=platform.platform(), python=platform.python_version(),
             torch=torch.__version__, numpy=version("numpy"), numba=version("numba"), scipy=version("scipy"),
             sklearn=version("scikit-learn"), gpu=None)
    if torch.cuda.is_available():
        h["gpu"] = torch.cuda.get_device_name(0)
    try:
        h["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (AttributeError, ValueError, OSError):
        pass
    return h


def _json(path, default):
    try:
        return json.load(open(path, encoding="utf8"))
    except (OSError, ValueError):
        return default


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def plain_sum(v):
    """Plain left-to-right sum: the built-in sum() of floats rounds differently since Python 3.12."""
    s = 0.0
    for x in v:
        s += x
    return s


def compensated_sum(it, start=0):
    """The float summation of the built-in sum() since Python 3.12 (used in the exactness test only)."""
    it = list(it)
    if not it or not all(type(x) is float for x in it):
        return sum(it, start)
    s, c = float(start), 0.0
    for x in it:
        t = s + x
        c += (s - t) + x if abs(s) >= abs(x) else (x - t) + s
        s = t
    return s + c


def archive_other_version():
    """Partial results of another version without any finished job are put aside; they are never read again."""
    keep = {os.path.basename(p) for p in glob.glob(os.path.join(OUT, "discarded_*"))} | {"session_lock.json", "smoke"}
    d = os.path.join(OUT, "discarded_" + time.strftime("%Y%m%d-%H%M%S")); os.makedirs(d)
    for f in os.listdir(OUT):
        if f not in keep and f != os.path.basename(d):
            os.replace(os.path.join(OUT, f), os.path.join(d, f))
    left = [f for f in ("jobs", "ckpt", "times", "PACKAGE.json", "TUNED_SETTINGS.json", "job_times.json") if os.path.exists(os.path.join(OUT, f))]
    if left:
        raise SystemExit(f"STOP: old files could not be put aside: {left}. Please rename the folder revision1-results and choose Run all again.")
    print("Unfinished work of an earlier version of the program was put aside in " + os.path.basename(d) +
          " and is not used. This session starts from zero.", flush=True)


def hms(h):
    return f"{h:.1f} h" if h >= 1 else f"{h * 60:.0f} min"


def status(show=True, workers=None):
    """Progress table; the remaining time uses the speed measured on the finished jobs."""
    jobs = job_list()
    T = _json(os.path.join(OUT, "job_times.json"), {})
    est = {n: h for n, _, h, _, _ in jobs}
    ref = sum(est[n] for n in T if n in est); act = sum(T[n] / 3600 for n in T if n in est)
    ratio = act / ref if ref > 0.05 else CONFIG["colab_slowdown"]
    if ref <= 0.05 and os.environ.get("REV1_SIMULATOR") == "original":
        ratio *= 3.5                                              # rough guess until jobs are measured
    workers = workers or CONFIG["workers"]
    g, order = {}, []
    left = alone = 0.0
    for n, _, h, grp, ex in jobs:
        if grp not in g:
            g[grp] = [0, 0, 0.0]; order.append(grp)
        g[grp][1] += 1
        if is_done(n):
            g[grp][0] += 1
        else:
            g[grp][2] += h * ratio
            if ex:
                alone += h * ratio
            else:
                left += h * ratio
    wall = left / workers + alone
    done = sum(v[0] for v in g.values()); tot = sum(v[1] for v in g.values())
    sess = CONFIG["session_hours"]
    if show:
        print("=" * 78)
        print(f"PROGRESS  {done} of {tot} jobs finished, {tot - done} remaining"
              + ("  (time estimate not yet measured on this machine)" if ref <= 0.05 else ""))
        for k in order:
            v = g[k]
            print(f"  [{'x' if v[0] == v[1] else ('~' if v[0] else ' ')}] {k:56s} {v[0]:3d}/{v[1]:<3d}"
                  + (f" {hms(v[2]):>8s} compute left" if v[0] < v[1] else ""))
        if done < tot:
            print(f"  Estimated remaining: {hms(wall)} of running time, about {max(1, int(-(-wall // sess)))} "
                  f"more sessions of {sess} h")
        else:
            print("  ALL JOBS ARE FINISHED. No further session is needed.")
        print("=" * 78, flush=True)
    return done, tot, wall


class Lock:
    """Only one session at a time may work on the results folder."""
    def __init__(self):
        self.path = os.path.join(OUT, "session_lock.json"); self.id = uuid.uuid4().hex; self.last = 0

    def take(self):
        told = False
        while True:
            l = _json(self.path, None)
            age = time.time() - l["beat"] if l else 1e9
            if age > CONFIG["lock_stale_s"] or age < -CONFIG["lock_stale_s"]:
                break
            if not told:
                print("Another session was active on this folder a moment ago. Waiting until it is certainly closed "
                      f"(at most {CONFIG['lock_stale_s'] // 60 + 1} minutes). If a second notebook is open, close it.", flush=True)
                told = True
            time.sleep(5)
        self.beat(True)

    def beat(self, force=False):
        if force or time.time() - self.last > 45:
            if not force:
                l = _json(self.path, None)
                if l and l["id"] != self.id:
                    return False
            _write_json(self.path, dict(id=self.id, beat=time.time())); self.last = time.time()
        return True

    def release(self):
        l = _json(self.path, None)
        if l and l["id"] == self.id:
            os.remove(self.path)


SAFE_NUMBA = dict(NUMBA_CPU_NAME="generic", NUMBA_CPU_FEATURES="")
SAFE_TORCH = dict(MKL_CBWR="COMPATIBLE", ATEN_CPU_CAPABILITY="default", MKLDNN_ENABLED="0", ONEDNN_MAX_CPU_ISA="SSE41")


def _child(flag, env):
    e = dict(os.environ, REV1_OUT=OUT, PYTHONIOENCODING="utf8", **env)
    if env.get("NUMBA_CPU_NAME") and e.get("NUMBA_CACHE_DIR"):
        e["NUMBA_CACHE_DIR"] += "_generic"
    r = subprocess.run([sys.executable, os.path.abspath(__file__), flag] + (["--smoke"] if SMOKE else []),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace", env=e)
    with open(os.path.join(OUT, "logs", "installation_check.log"), "a", encoding="utf8") as f:
        f.write(f"\n##### {time.strftime('%Y-%m-%d %H:%M:%S')} {flag} {env} exit code {r.returncode}\n{r.stdout}")
    return r


def select_mode():
    """Checks every part of the installation against the original code and chooses how this machine computes:
      compiled simulator (native code), else compiled for a generic processor, else the ORIGINAL simulator;
      if the original PyTorch code does not repeat its own result, slower but repeatable math settings.
    A difference in the resumable loops that none of this explains is an error of the program: STOP."""
    env, simulator, res = {}, "compiled", None
    for _ in range(5):                                            # at most: native, generic, original, then PyTorch settings
        f = os.path.join(OUT, "check_result.json")
        if os.path.exists(f):
            os.remove(f)
        print("Checking the installation against the original code (1 to 3 minutes) ...", flush=True)
        r = _child("--check", dict(env, REV1_SIMULATOR=simulator)); print(r.stdout.rstrip(), flush=True)
        res = _json(f, None)
        if res is None:                                           # the check itself broke off
            if simulator == "compiled":
                simulator = "original"; print("-> the check broke off; next try with the original simulator", flush=True)
                continue
            raise SystemExit(f"STOP: the installation check broke off (exit code {r.returncode}). No experiment was started.\n"
                             "Please send all text above, or the file revision1-results/logs/installation_check.log.")
        if simulator == "compiled" and not res["simulator"]:
            if "NUMBA_CPU_NAME" not in env:
                env.update(SAFE_NUMBA); print("-> compiled simulator differs; next try: code for a generic processor", flush=True)
            else:
                simulator = "original"; print("-> it still differs; the original simulator is used on this machine", flush=True)
            continue
        if not (res["ppo"] and res["ppo_repeats"]) and "MKL_CBWR" not in env:
            env.update(SAFE_TORCH); print("-> PyTorch results differ between runs; next try: repeatable PyTorch settings", flush=True)
            continue
        break
    if not (res and res["loops"] and res["queue"] and (res["ppo"] or not res["ppo_repeats"])):
        raise SystemExit("STOP: a part of the program differs from the original code (see WRONG above). No experiment was started.\n"
                         "Please send all text above, or the file revision1-results/logs/installation_check.log.")
    note = ""
    if not res["ppo"]:
        note = ("PyTorch does not repeat its own results on this machine, not even with the original code. Training is "
                "valid, but a repeated run can differ in the last digits.")
        print("NOTE: " + note, flush=True)
    os.environ.update(env); os.environ["REV1_SIMULATOR"] = simulator
    if env.get("NUMBA_CPU_NAME") and os.environ.get("NUMBA_CACHE_DIR"):
        os.environ["NUMBA_CACHE_DIR"] += "_generic"
    if simulator == "original":
        print("!" * 78 + "\nThe ORIGINAL simulator is used on this machine. Results are the same, but the runs take several times\n"
              "longer. Please send revision1-results/logs/installation_check.log before you spend many sessions.\n" + "!" * 78, flush=True)
    r = _child("--machine", dict(REV1_MODE_NOTE=note, REV1_MODE_ENV=json.dumps(env))); print(r.stdout.strip(), flush=True)
    if r.returncode:
        raise SystemExit("STOP: the hardware check failed (text above). No experiment was started.")


def prepare_folder():
    """Results of different versions of the program are never mixed."""
    me = hashlib.sha256(open(os.path.join(ROOT, "MANIFEST.sha256"), "rb").read()).hexdigest()
    pk = os.path.join(OUT, "PACKAGE.json"); there = _json(pk, None)
    finished = glob.glob(os.path.join(OUT, "jobs", "*.pkl"))
    if there is None or there["manifest"] != me:
        if finished:
            raise SystemExit("STOP: the results folder holds finished jobs of another version of the program. Use the original zip.")
        if there is not None or glob.glob(os.path.join(OUT, "ckpt", "*")) or os.path.exists(os.path.join(OUT, "TUNED_SETTINGS.json")):
            archive_other_version()
        _write_json(pk, dict(manifest=me, version=CONFIG["version"], first_start=time.strftime("%Y-%m-%d %H:%M:%S")))
    os.makedirs(os.path.join(OUT, "jobs"), exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)


def launch(workers, poll=2.0, summary_every=1800):
    verify_manifest()
    os.makedirs(OUT, exist_ok=True)
    lock = Lock(); lock.take()                                    # no other session may be writing from here on
    try:
        prepare_folder()
        select_mode()
    except BaseException:
        lock.release()
        raise
    status(workers=workers)
    jobs = job_list()
    pending = [x for x in jobs if not is_done(x[0])]
    # jobs with a checkpoint first (they were interrupted), then by priority
    started = {os.path.basename(p)[:-2] for p in glob.glob(os.path.join(OUT, "ckpt", "*.[ab]"))}
    pending.sort(key=lambda x: (x[4], x[0] not in started))
    running, failed, tries = {}, set(), {}
    t_sum = time.time()
    import signal
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
    try:
        while pending or running:
            for n, (p, t0, fh, tmp) in list(running.items()):
                if p.poll() is None:
                    continue
                fh.close(); del running[n]
                text = open(tmp, encoding="utf8", errors="replace").read()
                with open(os.path.join(OUT, "logs", n + ".log"), "a", encoding="utf8") as f:
                    f.write(text)
                os.remove(tmp)
                if p.returncode == 0 and is_done(n):
                    T = _json(os.path.join(OUT, "job_times.json"), {}); T[n] = _json(os.path.join(OUT, "times", n + ".json"), 0.0)
                    _write_json(os.path.join(OUT, "job_times.json"), T)
                    print(f"{time.strftime('%H:%M')}  finished {n} ({(time.time() - t0) / 60:.1f} min); "
                          f"{len(pending) + len(running)} left", flush=True)
                else:
                    tries[n] = tries.get(n, 0) + 1
                    if tries[n] < 2:
                        pending.insert(0, next(x for x in jobs if x[0] == n))
                        print(f"{time.strftime('%H:%M')}  {n} stopped with an error, trying once more", flush=True)
                    else:
                        failed.add(n)
                        print(f"{time.strftime('%H:%M')}  FAILED {n}, see results/logs/{n}.log\n" + text[-600:], flush=True)
            if not lock.beat():
                raise SystemExit("STOP: another session has taken over this folder.")
            alone = any(x[4] for x in jobs if x[0] in running)
            # timing jobs run alone: they start only when every other job that can run is finished
            for x in list(pending):
                if len(running) >= workers or alone:
                    break
                n, deps, _, _, ex = x
                if any(d in failed for d in deps):
                    pending.remove(x); failed.add(n)
                    print(f"           {n} skipped: a job it needs has failed", flush=True)
                    continue
                if not all(is_done(d) for d in deps):
                    continue
                if ex and running:
                    continue
                tmp = os.path.join(os.environ.get("REV1_TMP", os.path.join(OUT, "logs")), n + ".running")
                os.makedirs(os.path.dirname(tmp), exist_ok=True)
                fh = open(tmp, "w", encoding="utf8")
                cmd = [sys.executable, "-u", os.path.abspath(__file__), "--job", n] + (["--smoke"] if SMOKE else [])
                running[n] = (subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE,
                                               env=dict(os.environ, PYTHONIOENCODING="utf8")), time.time(), fh, tmp)
                pending.remove(x)
                print(f"{time.strftime('%H:%M')}  start    {n}" + ("  (continues from its checkpoint)" if n in started else ""),
                      flush=True)
                if ex:
                    break
            if time.time() - t_sum > summary_every:
                status(workers=workers); t_sum = time.time()
                print("  running now: " + ", ".join(running), flush=True)
            time.sleep(poll)
    finally:
        for n, (p, *_r) in running.items():
            p.kill()
        lock.release()
    status(workers=workers)
    if failed:
        print("Failed jobs (they are tried again at the next start): " + ", ".join(sorted(failed)))
    return failed


# ==================================================================== job side
def heavy():
    """Imports of the experiment code; installs the compiled simulator and the resumable loops."""
    global np, torch, E, B, D, SR, R3, drl, CKP, FS, L, R3_real_get_city
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import baselines as B, ckpt as CKP, data as D, drl, env as E, rev1_lib as L, run_v3 as R3, search as SR
    FS = None
    if os.environ.get("REV1_SIMULATOR", "compiled") == "compiled":
        import fastsim as FS
    if SMOKE:
        R3.set_smoke()
        L.DES_WARMUP_MS, L.DES_WINDOW_MS = 2000.0, 4000.0
        CKP.CKPT_UPDATES = 2
    R3.FROZEN = os.path.join(ROOT, "config", "FROZEN_CONFIG_v3.json")
    R3.time = CKP.CLOCK
    R3_real_get_city = R3.get_city
    R3.get_city = get_city
    R3.Simulator = make_sim
    real_eval = R3.evaluate

    def evaluate(city, cfg, sim, eps, sites, placer, collect=False):
        r = real_eval(city, cfg, sim, eps, sites, placer, collect=collect)
        EVALS[id(r)] = (r, np.asarray(sites), placer)
        return r
    R3.evaluate = evaluate


EVALS = {}


def make_sim(city, cfg, order=None, cloud_cap=None):
    """The compiled simulator, or the original one if the check found a difference on this machine."""
    if FS is not None:
        return FS.FastSimulator(city, cfg, order=order, cloud_cap=cloud_cap)
    if order is None and cloud_cap is None:
        return E.Simulator(city, cfg)
    return L.SimulatorX(city, cfg, order=order, cloud_cap=cloud_cap)


def enumerate_costs(sim, sites, Q, slots):
    if FS is not None:
        return FS.enumerate_costs(sim, sites, Q, slots)
    n = len(Q)
    return np.array([[[sim.slot_cost(sim.run_slot(sites, np.stack([Q[a], Q[b]]), d), 0.0) for b in range(n)]
                      for a in range(n)] for d in slots])


def get_city(name, smoke, n_sites=None, slot_minutes=60):
    if name not in ("shanghai", "shanghai_c", "milan"):
        raise SystemExit(f"{name}: the old test sets are not available in Revision 1")
    if smoke:
        return R3_real_get_city(name, True, n_sites=n_sites)
    f = {"shanghai": "shanghai_a_60min.npz", "milan": "milan_without_test.npz"}.get(name, f"shanghai_c_{slot_minutes}min.npz")
    z = np.load(os.path.join(ROOT, "data", f))
    c = D.City(name, z["coords"], z["demand"], float(z["start_hour"]))
    return c.subset(np.arange(n_sites)) if n_sites and n_sites != c.N else c       # columns are in rank order


def frozen():
    F = json.load(open(R3.FROZEN))
    if SMOKE:
        F["train"].update(updates=4, eval_every=2); F["ga"]["gens"] = 3
    return F


def context(name="shanghai_c", cfg=None, n_sites=None, slot_minutes=60, ref_K=None):
    if name == "shanghai_c":
        write_tuned()
        if not os.path.exists(os.path.join(OUT, "TUNED_SETTINGS.json")):
            raise SystemExit("Shanghai-C is not used before the tuning is complete")
    city, cfg, sim, wl = R3.setup(name, SMOKE, cfg=cfg, n_sites=n_sites, slot_minutes=slot_minutes)
    if ref_K is not None:
        wl = E.Workload(city, cfg, seed=0, ref_K=ref_K)
    if name in ("shanghai", "milan"):
        wl.bounds["test"] = (0, 0)                              # their test parts are never evaluated
    return city, cfg, sim, wl


def episodes_of(wl, seed, F):
    r = np.random.default_rng([seed, 77])
    return dict(srch=[wl.episode(r, "train") for _ in range(F.get("fitness_eps", 4))],
                val_sel=R3.episodes(wl, "val", R3.N_VAL_SEL, 888),
                val_es=R3.episodes(wl, "val", F["train"].get("n_val_es", 6) if not SMOKE else 2, 777))


def test_eps(wl):
    return R3.episodes(wl, "test", R3.N_TEST, 12345)


# ---- searches with settings
def run_ga(P, seed, k, prm, budget=None, gens=None):
    """GA with both inner placement rules; the one with the lower validation cost is kept."""
    city, cfg, sim, wl, eps, md = P
    runs = {}
    for kind in R3.PLACER_KINDS:
        t = CKP.CLOCK.time(); cnt = [0]
        s, _ = B.ga_sites(city, wl, cfg, sim, cfg.K, np.random.default_rng([seed, k]), pop=prm["pop"], gens=gens or 40,
                          pm=prm["pm"], elite=prm["elite"], tour=prm["tour"], nb=prm["nb"], counter=cnt, eps=eps["srch"],
                          budget_sims=budget, placer_fn=lambda x, kind=kind: R3.base_placer(kind, city, x, cfg, md))
        runs[kind] = (s, R3.base_placer(kind, city, s, cfg, md), CKP.CLOCK.time() - t, cnt[0])
    vb = {q: R3.evaluate(city, cfg, sim, eps["val_sel"], r[0], r[1])["cost"] for q, r in runs.items()}
    q = min(vb, key=vb.get); s, pl, _, n = runs[q]
    return dict(sites=s, placer=pl, kind=q, val_by_placer=vb, sims=n, sims_both=sum(r[3] for r in runs.values()),
                time_s=sum(r[2] for r in runs.values()))


def run_gasa(P, seed, prm, bud_ga, bud_total):
    """GA with half of the budget, then SA over a static placement with the rest."""
    city, cfg, sim, wl, eps, md = P
    g = run_ga(P, seed, 5, prm, budget=bud_ga)
    t = CKP.CLOCK.time(); cnt = [0]
    kw = {} if prm["law"] == "geometric" else dict(law=prm["law"])
    best, _ = B.sa_static_placement(city, cfg, sim, g["sites"], eps["srch"],
                                    E.greedy_model_placement(city, g["sites"], md, cfg), bud_total - g["sims"],
                                    np.random.default_rng([seed, 5]), T0=prm["T0"], T1=prm["T1"], counter=cnt, **kw)
    return dict(sites=g["sites"], placement=best, placer=L.static_placer(best), kind=g["kind"],
                sims=g["sims"] + cnt[0], sims_both=g["sims_both"] + cnt[0], time_s=g["time_s"] + CKP.CLOCK.time() - t)


def run_jsa(P, seed, prm, budget):
    city, cfg, sim, wl, eps, md = P
    st0 = B.topk_sites(city, wl, cfg.K)
    t = CKP.CLOCK.time(); cnt = [0]
    kw = {k: v for k, v in prm.items() if v != L.JSA_DEFAULT[k]}
    bs, bp, _ = SR.sa_joint(city, cfg, sim, eps["srch"], st0, E.greedy_model_placement(city, st0, md, cfg), budget,
                            np.random.default_rng([seed, 9]), counter=cnt, split=wl.split, **kw)
    return dict(sites=bs, placement=bp, placer=L.static_placer(bp), sims=cnt[0], time_s=CKP.CLOCK.time() - t)


def problem(name, seed, F, **kw):
    city, cfg, sim, wl = context(name, **kw)
    return city, cfg, sim, wl, episodes_of(wl, seed, F), R3.train_mean_demand(wl)


def ev(P, eps, r):
    city, cfg, sim = P[:3]
    o = R3.evaluate(city, cfg, sim, eps, r["sites"], r["placer"])
    o.update({k: r[k] for k in ("sims", "sims_both", "time_s", "kind", "placement") if k in r})
    return o


def tuned():
    return json.load(open(os.path.join(OUT, "TUNED_SETTINGS.json"), encoding="utf8"))["chosen"]


def full_budget():
    return CONFIG["B"] if not SMOKE else 600


# ---- 1 tuning
def job_tune(m, c, s):
    c, s = int(c), int(s); F = frozen()
    P = problem("shanghai", s, F); Bu = full_budget()
    prm = L.lhs_configs(m, N_CONFIGS)[c]
    r = (run_ga(P, s, 1, prm, budget=2 * Bu) if m == "ga" else run_gasa(P, s, prm, Bu, 2 * Bu) if m == "gasa"
         else run_jsa(P, s, prm, 2 * Bu))
    diag = R3.episodes(P[3], "val", R3.N_VAL_DIAG, 999)
    return dict(params=prm, res=ev(P, diag, r))


def write_tuned():
    """The configuration with the lowest mean validation cost over the tuning seeds is kept, for every method."""
    p = os.path.join(OUT, "TUNED_SETTINGS.json")
    if os.path.exists(p):
        return
    import ckpt
    table, chosen = {}, {}
    for m in ("ga", "gasa", "jsa"):
        rows = []
        for c in range(N_CONFIGS):
            js = [ckpt.read_blob(jp(f"tune_{m}_{c}_{s}")) for s in S["tune"]]
            if any(x is None for x in js):
                return
            v = [x["res"]["cost"] for x in js]
            rows.append(dict(config=c, params=js[0]["params"], val=v, mean=plain_sum(v) / len(v)))
        b = min(rows, key=lambda r: (r["mean"], r["config"]))
        table[m] = rows; chosen[m] = dict(config=b["config"], params=b["params"], default_val=rows[0]["mean"], val=b["mean"])
    _write_json(p, dict(rule="lowest mean validation cost on Shanghai-A (configuration 0 = settings of the paper)",
                        written=time.strftime("%Y-%m-%d %H:%M:%S"), chosen=chosen, table=table))


# ---- 2 main comparison
CORE = ["Top-K", "K-means", "GA", "Plain-RL", "JointPlace", "GA+SA-static", "JointPlace+Search", "Plain-RL+Search",
        "Joint SA", "Untrained+Search", "DemandRandom+Search", "TopKPerturb+Search"]


def detail(P, eps, sites, placer, des=False, seed=0):
    """Cost terms, coverage repairs and shard paths; des=True adds the discrete-event simulation."""
    city, cfg, sim = P[:3]
    return L.evaluate_x(city, cfg, E.Simulator(city, cfg), eps, np.asarray(sites), placer, des=des, des_seed=seed)


def job_core(s):
    s = int(s); F = frozen()
    P = problem("shanghai_c", s, F); city, cfg, sim, wl, eps, md = P
    test = test_eps(wl)
    CKP.REPAIR.clear(); CKP.SAMPLED.clear()
    res, agents = R3.run_core(city, cfg, sim, wl, s, F, SMOKE, methods=CORE, tag=f"C s{s} ")
    Bu = int(res["_budget_B"]); ag = agents["JointPlace"]
    for k, r in res.items():                                      # static placements of the searched methods
        if not k.startswith("_") and (k.endswith("+Search") or k in ("Joint SA", "GA+SA-static")):
            r["placement"] = np.asarray(EVALS[id(r)][2]())
    t = tuned(); out = {}
    out["GA (tuned)"] = ev(P, test, run_ga(P, s, 1, t["ga"]["params"], budget=2 * Bu))
    out["GA+SA-static (tuned)"] = ev(P, test, run_gasa(P, s, t["gasa"]["params"], Bu, 2 * Bu))
    out["Joint SA (tuned)"] = ev(P, test, run_jsa(P, s, t["jsa"]["params"], 2 * Bu))
    # share of the learned policy and of the later annealing (R3.2)
    a_, smp = CKP.SAMPLED[0]                                      # the first search of run_core is JointPlace+Search
    if a_ is not ag or list(smp["sites"]) != list(res["JointPlace+Search"]["sites"]):
        raise RuntimeError("the stored sampling stage does not belong to JointPlace+Search")
    st = smp["sites"].copy()
    out["Policy, best sampled sites, no SA"] = ev(P, test, dict(sites=st, placer=ag.placer(st), sims=smp["sims"]))
    for nm, sites, p0, k in (("SA on the policy's sites", ag.choose_sites(), None, 61),
                             ("SA on Top-K sites", B.topk_sites(city, wl, cfg.K), 0, 62)):
        p0 = SR.policy_static_placement(city, cfg, ag, sites, eps["srch"]) if p0 is None \
            else E.greedy_model_placement(city, sites, md, cfg)
        cnt = [0]
        b, _ = B.sa_static_placement(city, cfg, sim, sites, eps["srch"], p0, Bu, np.random.default_rng([s, k]), counter=cnt)
        out[nm] = ev(P, test, dict(sites=sites, placer=L.static_placer(b), placement=b, sims=cnt[0]))
    res.update(out)
    det = {}
    for k in ("JointPlace", "JointPlace+Search", "Joint SA", "GA+SA-static", "Top-K", "GA", "Joint SA (tuned)",
              "GA+SA-static (tuned)"):
        r = res[k]; pl = EVALS[id(r)][2]
        det[k] = memo("detail", lambda: detail(P, test, r["sites"], pl))
        if abs(det[k]["cost"] - r["cost"]) > 1e-9:
            raise RuntimeError(f"{k}: the instrumented evaluation gives another cost")
    curves = dict(train=list(ag.train_log), entropy=list(ag.ent_log), diag=list(ag.diag), val=list(ag.val_log))
    return dict(res=res, detail=det, curves=curves, repair_in_search=list(CKP.REPAIR), agent=R3.strip_agent(ag), B=Bu)


def memo(kind, fn):
    return CKP.memo(kind, fn)


def agent_of(P, s, A):
    ag = R3.rebuild_agent(P[0], P[3], P[2], P[1], s, A)
    ag.train_time, ag.n_sims, ag.n_val_sims = A.get("train_time_s", 0.0), A.get("sims", 0), 0
    return ag


# ---- 3 budget sweep: searches with the tuned settings, the policy as trained in core_<s>
def job_bud(s, m):
    s, m = int(s), float(m); F = frozen()
    P = problem("shanghai_c", s, F); city, cfg, sim, wl, eps, md = P; test = test_eps(wl)
    c = CKP.read_blob(jp(f"core_{s}")); Bu = c["B"]; X = int(m * Bu); t = tuned()
    out = {"Joint SA": ev(P, test, run_jsa(P, s, t["jsa"]["params"], X)),
           "GA+SA-static": ev(P, test, run_gasa(P, s, t["gasa"]["params"], X // 2, X))}
    if X > Bu:
        ag = agent_of(P, s, c["agent"]); torch.manual_seed(3000 + 10 * s); t0 = CKP.CLOCK.time()
        st, b, n = SR.policy_search(ag, city, cfg, sim, eps["srch"], X - Bu, np.random.default_rng([s, 60]))
        out["JointPlace+Search"] = ev(P, test, dict(sites=st, placer=L.static_placer(b), placement=b, sims=n + Bu,
                                                    time_s=CKP.CLOCK.time() - t0))
    return dict(res=out, mult=m, X=X, B=Bu)


# ---- 4 ablation on Milan, evaluated on its validation part (used for model selection before: not a test)
def job_abl(s, which):
    s = int(s); F = frozen()
    P = problem("milan", s, F); city, cfg, sim, wl, eps, md = P
    ve = R3.episodes(wl, "val", R3.N_TEST, 999)
    nm = {"mlp": "Joint-MLP", "noalpha": "Joint w/o traffic", "ref": "Plain-RL"}[which]
    res, _ = R3.run_core(city, cfg, sim, wl, s, F, SMOKE, methods=[nm, nm + "+Search"], eval_eps=ve, tag=f"Milan val s{s} ")
    if which == "ref":                                            # full method: the stored policy of the paper
        ag = agent_of(P, s, stored_agent("milan", s, P, F)); Bu = int(ag.n_sims); s0 = ag.choose_sites()
        res["JointPlace"] = ev(P, ve, dict(sites=s0, placer=ag.placer(s0)))
        torch.manual_seed(3000 + 10 * s)
        st, b, n = SR.policy_search(ag, city, cfg, sim, eps["srch"], Bu, np.random.default_rng([s, 60]))
        res["JointPlace+Search"] = ev(P, ve, dict(sites=st, placer=L.static_placer(b), placement=b, sims=n))
    return dict(res=res, evaluated_on="Milan, validation part, 20 episodes, episode seed 999")


def stored_agent(src, s, P, F):
    if SMOKE:
        return dict(state=R3.make_agent(P[0], P[3], P[2], P[1], s, F["agent"]).pi.state_dict(), kw=dict(F["agent"]), sims=600)
    return torch.load(os.path.join(ROOT, "data", "agents_v3.pt"), weights_only=True)[f"{src}_{s}"]


# ---- 5 small instances
def small_problem(i):
    big = get_city("shanghai_c", SMOKE)
    context("shanghai_c")                                         # refuses before the tuning is complete
    tot = big.base_demand[:int(big.T * 0.6)].sum(0)
    groups, used = [], set()
    for c in np.argsort(-tot, kind="stable"):
        nb = np.argsort(big.dist_km[c], kind="stable")[:8 if not SMOKE else 4]
        if not used & set(nb.tolist()):
            groups.append(np.sort(nb)); used |= set(nb.tolist())
        if len(groups) > i:
            break
    if len(groups) <= i:
        raise RuntimeError("not enough disjoint groups of sites")
    city = big.subset(groups[i])
    cfg = R3.city_cfg("shanghai_c", SMOKE, K=2, horizon=6 if not SMOKE else 2)
    return city, cfg, R3.Simulator(city, cfg), E.Workload(city, cfg, seed=0), groups[i]


def job_small(i):
    """Every method optimizes the evaluated episode itself (no generalization error); compared with the exact
    static optimum, a lower bound of the dynamic optimum (best placement of every slot, reloads free) and a
    dynamic solution found by dynamic programming over the TOP_M best placements of every slot."""
    i = int(i); F = frozen()
    city, cfg, sim, wl, idx = small_problem(i)
    test = R3.episodes(wl, "test", 1, 12345); eps = episodes_of(wl, 0, F)
    eps.update(srch=test, val_sel=test); md = R3.train_mean_demand(wl)
    P = (city, cfg, sim, wl, eps, md)
    Q = R3._subsets(cfg.mem_gb); n = len(Q); TOP_M = 200 if not SMOKE else 20
    RL = np.array([[float(((Q[y] & ~Q[x]) * E.ITEM_MEM).sum()) for y in range(n)] for x in range(n)])
    slots = [d[t] for (d, _, _) in test for t in range(1, d.shape[0])]; H = len(slots)

    def pair(comb):
        C = enumerate_costs(sim, np.array(comb), Q, slots)
        Cm = C.mean(0); a, b = np.unravel_index(np.argmin(Cm), Cm.shape)
        flat = C.reshape(H, -1)
        cand = [np.array(sorted(set(np.argsort(flat[t], kind="stable")[:TOP_M].tolist()) | {int(a) * n + int(b)})) for t in range(H)]
        val = flat[0][cand[0]].copy(); back = []
        for t in range(1, H):
            x, y = cand[t - 1], cand[t]
            rel = RL[x // n][:, y // n] + RL[x % n][:, y % n]
            tot = val[:, None] + cfg.delta_swap * rel + flat[t][y][None, :]
            back.append(tot.argmin(0)); val = tot.min(0)
        j = int(val.argmin()); seq = [j]
        for t in range(H - 1, 0, -1):
            j = int(back[t - 1][j]); seq.append(j)
        return dict(comb=comb, stat=float(Cm[a, b]), stat_place=(int(a), int(b)), lb=float(flat.min(1).mean()),
                    dp=float(val.min()) / H, dp_seq=[int(cand[t][q]) for t, q in enumerate(seq[::-1])])
    pairs = memo("enumeration", lambda: [pair(c) for c in itertools.combinations(range(city.N), 2)])
    best = {k: min(pairs, key=lambda r: r[k]) for k in ("stat", "lb", "dp")}
    # the static optimum evaluated by the original simulator must give the enumerated cost
    a, b = best["stat"]["stat_place"]; st = np.array(best["stat"]["comb"])
    chk = float(np.mean([E.Simulator(city, cfg).slot_cost(E.Simulator(city, cfg).run_slot(st, np.stack([Q[a], Q[b]]), d), 0.0)
                         for d in slots]))
    if abs(chk - best["stat"]["stat"]) > 1e-12:
        raise RuntimeError("enumeration and simulator disagree")
    ag = R3.fit_learned(city, wl, sim, cfg, 0, F, "joint", eps["val_es"], F["small_upd_scale"])
    Bu = int(ag.n_sims + ag.n_val_sims); t = tuned(); res = {}
    s0 = ag.choose_sites(); res["JointPlace"] = ev(P, test, dict(sites=s0, placer=ag.placer(s0)))
    torch.manual_seed(3000)
    s1, p1, _ = SR.policy_search(ag, city, cfg, sim, test, Bu, np.random.default_rng([0, 60]))
    res["JointPlace+Search"] = ev(P, test, dict(sites=s1, placer=L.static_placer(p1), placement=p1))
    for tag, g in (("", dict(ga=L.GA_DEFAULT, gasa=L.TUNE_DEFAULT["gasa"], jsa=L.JSA_DEFAULT)),
                   (" (tuned)", {k: v["params"] for k, v in t.items()})):
        res["GA" + tag] = ev(P, test, run_ga(P, 0, 1, g["ga"], budget=2 * Bu))
        res["GA+SA-static" + tag] = ev(P, test, run_gasa(P, 0, g["gasa"], Bu, 2 * Bu))
        res["Joint SA" + tag] = ev(P, test, run_jsa(P, 0, g["jsa"], 2 * Bu))
    return dict(res=res, static_optimum=best["stat"], dynamic_lower_bound=best["lb"], dynamic_dp=best["dp"], B=Bu,
                H=H, n_subsets=n, top_m=TOP_M, sites=[int(x) for x in idx])


# ---- 6 transfer: policies trained on the other networks, no retraining
def job_xfer(src, s):
    s = int(s); F = frozen()
    P = problem("shanghai_c", s, F); city, cfg, sim, wl, eps, md = P; test = test_eps(wl)
    A = stored_agent(src, s, P, F)
    ag = agent_of(P, s, A); Bu = int(A["sims"]); s0 = ag.choose_sites()
    res = {"JointPlace": ev(P, test, dict(sites=s0, placer=ag.placer(s0)))}
    torch.manual_seed(3000 + 10 * s)
    st, b, n = SR.policy_search(ag, city, cfg, sim, eps["srch"], Bu, np.random.default_rng([s, 60]))
    res["JointPlace+Search"] = ev(P, test, dict(sites=st, placer=L.static_placer(b), placement=b, sims=n))
    return dict(res=res, source=src, B=Bu)


# ---- 7 discrete-event simulation
def des_all(P, sols, s):
    """One stored step per method and episode."""
    test = test_eps(P[3]); test = test[:CONFIG["des_episodes"] if not SMOKE else 1]
    return {k: [memo("des", lambda: detail(P, [ep], st, pl, des=True, seed=1000 * s + e)) for e, ep in enumerate(test)]
            for k, (st, pl) in sols.items()}


def job_des(s):
    s = int(s); F = frozen(); P = problem("shanghai_c", s, F); c = CKP.read_blob(jp(f"core_{s}"))["res"]
    return dict(des=des_all(P, {k: (c[k]["sites"], L.static_placer(c[k]["placement"]))
                                for k in ("JointPlace+Search", "Joint SA", "GA+SA-static")}, s))


def job_desburst(s):
    s = int(s); F = frozen(); b = F["burst"]
    kw = dict(slot_minutes=15, target_util=b["util"], horizon=b["horizon"] if not SMOKE else 8, burst_radius_km=b["radius_km"],
              burst_spill=tuple(b["spill"]), burst_dur=tuple(b["dur"]), burst_rate=b["rate"], burst_factor=b["factor"])
    P = problem("shanghai_c", s, F, cfg=R3.city_cfg("shanghai_c", SMOKE, **kw), slot_minutes=15)
    ms = ["JointPlace+Search", "Joint SA", "GA+SA-static"]
    res, _ = R3.run_core(*P[:4], s, F, SMOKE, methods=ms + ["JointPlace"], upd_scale=b["upd_scale"], tag=f"burst s{s} ")
    return dict(res=res, des=des_all(P, {k: (res[k]["sites"], EVALS[id(res[k])][2]) for k in ms}, s))


# ---- 8 number of servers and sites (300 updates as in the main experiments)
def job_ks(what, s):
    s = int(s); F = frozen(); v = int(what[1:]); ref = R3.city_cfg("shanghai_c", SMOKE).K
    if what[0] == "K":                                            # same demand for every K
        P = problem("shanghai_c", s, F, cfg=R3.city_cfg("shanghai_c", SMOKE, K=v), ref_K=ref)
    else:
        P = problem("shanghai_c", s, F, cfg=R3.city_cfg("shanghai_c", SMOKE, K=max(3, v // 10)), n_sites=v)
    res, _ = R3.run_core(*P[:4], s, F, SMOKE, methods=R3.TOP3, tag=f"{what} s{s} ")
    Bu = int(res["_budget_B"]); t = tuned(); test = test_eps(P[3])
    res["GA+SA-static (tuned)"] = ev(P, test, run_gasa(P, s, t["gasa"]["params"], Bu, 2 * Bu))
    res["Joint SA (tuned)"] = ev(P, test, run_jsa(P, s, t["jsa"]["params"], 2 * Bu))
    return dict(K=P[1].K, N=P[0].N, res=res)


# ---- 9 weekly change: policy reused, or trained from scratch every week
def job_adapt(s):
    s = int(s); F = frozen()
    city, cfg, sim, wl = context(); c = CKP.read_blob(jp(f"core_{s}")); t = tuned()
    cfgB = R3.make_cfg(**{k: getattr(cfg, k) for k in dir(cfg) if not k.startswith("_") and not callable(getattr(cfg, k))})
    cfgB.burst_pool = R3.burst_pool_A(city.N)[1]
    simB, wlB = R3.Simulator(city, cfgB), E.Workload(city, cfgB, seed=0)
    P0 = (city, cfgB, simB, wlB)
    ag = agent_of(P0, s, c["agent"]); Bu = c["B"]; md0 = ag.mean_dem; stale = np.asarray(c["res"]["JointPlace"]["sites"])
    lo, hi = wlB.bounds["test"]; week = 168 if not SMOKE else 24
    rng = np.random.default_rng(100 + s); rows = []
    for w0 in range(lo + week, hi - cfg.horizon - 1, week):
        hist = (w0 - week, w0); k = len(rows)
        if SMOKE and k == 2:
            break
        eps = [wlB.episode(rng, window=(w0, min(w0 + week, hi))) for _ in range(4 if not SMOKE else 1)]
        r7 = np.random.default_rng([s, 700 + k]); se = [wlB.episode(r7, window=hist) for _ in range(4 if not SMOKE else 1)]
        prev = wlB.mean_demand(*hist); row = dict(week_start=int(w0))

        def rec(nm, st, pl, sec, sims):
            r = R3.evaluate(city, cfgB, simB, eps, st, pl)
            row[nm] = dict(cost=r["cost"], ep_cost=r["ep_cost"], sla=r["sla"], b_sla=r["b_sla"], time_s=sec, sims=sims)

        def search(a, seed_k, nm, sec0, sims0):
            torch.manual_seed(5000 + 10 * s + k); x = CKP.CLOCK.time()
            st, b, n = SR.policy_search(a, city, cfgB, simB, se, Bu, np.random.default_rng([s, seed_k + k]))
            rec(nm, st, L.static_placer(b), sec0 + CKP.CLOCK.time() - x, sims0 + n)
        ag.mean_dem = md0; rec("Policy unchanged", stale, ag.placer(stale), 0.0, 0)
        ag.mean_dem = prev; search(ag, 800, "Policy reused + search", 0.0, 0)
        wlW = copy.copy(wlB); wlW.bounds = dict(wlB.bounds, train=hist, val=hist)
        an = R3.make_agent(city, wlW, simB, cfgB, s, F["agent"]); an.mean_dem = prev
        R3.train_agent(an, F["train"], R3.episodes(wlW, "val", F["train"].get("n_val_es", 6) if not SMOKE else 2, 777))
        n = int(an.n_sims + an.n_val_sims); st = an.choose_sites()
        rec("PPO from scratch", st, an.placer(st), an.train_time, n)
        search(an, 800, "PPO from scratch + search", an.train_time, n)
        tk = np.sort(np.argsort(-city.base_demand[hist[0]:hist[1]].sum(0), kind="stable")[:cfg.K])
        for nm, prm in (("Joint SA, 2B", L.JSA_DEFAULT), ("Joint SA (tuned), 2B", t["jsa"]["params"])):
            x = CKP.CLOCK.time(); cnt = [0]
            st, b, _ = SR.sa_joint(city, cfgB, simB, se, tk, E.greedy_model_placement(city, tk, prev, cfgB), 2 * Bu,
                                   np.random.default_rng([s, 900 + k]), split=wlB.split, counter=cnt, **prm)
            rec(nm, st, L.static_placer(b), CKP.CLOCK.time() - x, cnt[0])
        rows.append(row)
        print(f"   week {k}: " + ", ".join(f"{a} {v['cost']:.4f}" for a, v in row.items() if isinstance(v, dict)), flush=True)
    return dict(rows=rows, B=Bu)


# ---- 10 simulator assumptions: every method is run again under the changed assumption
def job_sim(case, s):
    s = int(s); F = frozen(); o = L.apply_case(case); t = tuned()
    R3.Simulator = lambda city, cfg: make_sim(city, cfg, order=o["order"], cloud_cap=o["cloud_cap"])
    P = problem("shanghai_c", s, F)
    res, _ = R3.run_core(*P[:4], s, F, SMOKE, tag=f"{case} s{s} ",
                         methods=["JointPlace", "JointPlace+Search", "Joint SA", "GA+SA-static"])
    Bu = int(res["_budget_B"]); test = test_eps(P[3])
    res["GA+SA-static (tuned)"] = ev(P, test, run_gasa(P, s, t["gasa"]["params"], Bu, 2 * Bu))
    res["Joint SA (tuned)"] = ev(P, test, run_jsa(P, s, t["jsa"]["params"], 2 * Bu))
    return dict(case=case, res=res)


# ---- 11 timing: original simulator and original loops, one job at a time, never resumed
def job_time(part, s):
    s = int(s); F = frozen()
    CKP.uninstall(); R3.time = time
    R3.Simulator = E.Simulator
    P = problem("shanghai_c", s, F); city, cfg, sim, wl, eps, md = P
    c = CKP.read_blob(jp(f"core_{s}")); Bu = c["B"]
    if part == "ppo":
        ag = R3.fit_learned(city, wl, sim, cfg, s, F, "joint", eps["val_es"])
        return dict(time_s=ag.train_time, sims=int(ag.n_sims + ag.n_val_sims), role="one-time")
    if part == "search":
        ag = agent_of(P, s, c["agent"]); torch.manual_seed(3000 + 10 * s); t = time.time()
        *_x, n = SR.policy_search(ag, city, cfg, sim, eps["srch"], Bu, np.random.default_rng([s, 60]))
        return dict(time_s=time.time() - t, sims=n, role="per use")
    r = (run_jsa(P, s, L.JSA_DEFAULT, 2 * Bu) if part == "jsa" else timed_ga(P, s, 1, 2 * Bu) if part == "ga"
         else timed_gasa(P, s, Bu))
    return dict(time_s=r["time_s"], sims=r["sims"], sims_both=r.get("sims_both", r["sims"]), role="per use")


def timed_ga(P, seed, k, budget):
    city, cfg, sim, wl, eps, md = P; runs = []
    for kind in R3.PLACER_KINDS:
        t = time.time(); cnt = [0]
        s, _ = B.ga_sites(city, wl, cfg, sim, cfg.K, np.random.default_rng([seed, k]), pop=30, counter=cnt, eps=eps["srch"],
                          budget_sims=budget, placer_fn=lambda x, kind=kind: R3.base_placer(kind, city, x, cfg, md))
        runs.append((s, time.time() - t, cnt[0], R3.evaluate(city, cfg, sim, eps["val_sel"], s, R3.base_placer(kind, city, s, cfg, md))["cost"]))
    b = min(runs, key=lambda r: r[3])
    return dict(sites=b[0], time_s=sum(r[1] for r in runs), sims=b[2], sims_both=sum(r[2] for r in runs))


def timed_gasa(P, seed, Bu):
    city, cfg, sim, wl, eps, md = P; g = timed_ga(P, seed, 5, Bu); t = time.time(); cnt = [0]
    B.sa_static_placement(city, cfg, sim, g["sites"], eps["srch"], E.greedy_model_placement(city, g["sites"], md, cfg), Bu,
                          np.random.default_rng([seed, 5]), counter=cnt)
    return dict(time_s=g["time_s"] + time.time() - t, sims=g["sims"] + cnt[0], sims_both=g["sims_both"] + cnt[0])


# ---- 12 equal wall time: the searches get as many simulations as fit into the time of JointPlace-PPO + search
def job_wt(which, s):
    s = int(s); F = frozen()
    T = {p: [CKP.read_blob(jp(f"time_{p}_{x}")) for x in S["timing"]] for p in ("ppo", "search", "jsa", "gasa")}
    mean = {p: float(np.mean([r["time_s"] for r in v])) for p, v in T.items()}
    per = {p: mean[p] / float(np.mean([r["sims"] for r in T[p]])) for p in ("jsa", "gasa")}
    limit = mean["search"] + (mean["ppo"] if which == "single" else 0.0)
    P = problem("shanghai_c", s, F); test = test_eps(P[3]); t = tuned(); out = {}
    X = {p: int(limit / per[p]) for p in per}
    if SMOKE:
        X = {p: min(v, 2000) for p, v in X.items()}
    for tag, js, gs in (("", L.JSA_DEFAULT, L.TUNE_DEFAULT["gasa"]), (" (tuned)", t["jsa"]["params"], t["gasa"]["params"])):
        out["Joint SA" + tag] = ev(P, test, run_jsa(P, s, js, X["jsa"]))
        out["GA+SA-static" + tag] = ev(P, test, run_gasa(P, s, gs, X["gasa"] // 2, X["gasa"]))
    return dict(res=out, wall_time_s=limit, budgets=X, times=mean)


# ==================================================================== one job, machine check, tests
JOBS = dict(tune=job_tune, core=job_core, bud=job_bud, abl=job_abl, small=job_small, xfer=job_xfer, des=job_des,
            desburst=job_desburst, ks=job_ks, adapt=job_adapt, sim=job_sim, time=job_time, wt=job_wt)


def machine_id():
    return _json(os.path.join(OUT, "current_machine.json"), dict(id=None, device="cpu"))


def follow_parent():
    """A job ends when its launcher has ended, so that no forgotten job keeps writing."""
    import threading
    pid = os.getppid()

    def watch():
        while os.getppid() == pid:
            time.sleep(3)
        os._exit(3)
    threading.Thread(target=watch, daemon=True).start()


def run_job(name):
    follow_parent(); heavy()
    if is_done(name):
        return
    m = machine_id()
    kind, *a = name.split("_")
    ck = CKP.Checkpoint(os.path.join(OUT, "ckpt", name), CONFIG["checkpoint_seconds"] if not SMOKE else
                        float(os.environ.get("REV1_CKPT_S", "1")))
    if kind == "time":
        ck.done, ck.cur = {}, None
    ck.machines = ck.machines + [m.get("id")]
    CKP.install(ck)
    CKP.DEVICE = m["device"] if m["device"] != "cuda" or torch.cuda.is_available() else "cpu"
    t0 = CKP.CLOCK.time(); print(f"== {name}  {time.strftime('%Y-%m-%d %H:%M:%S')}  PPO updates on {CKP.DEVICE}", flush=True)
    out = JOBS[kind](*a)
    sec = CKP.CLOCK.time() - t0
    out["_info"] = dict(job=name, compute_s=sec, resumes=ck.resumes, machines=ck.machines, device=CKP.DEVICE, simulator=os.environ.get("REV1_SIMULATOR", "compiled"),
                        finished=time.strftime("%Y-%m-%d %H:%M:%S"), config=CONFIG["version"])
    for r in out.get("res", {}).values():
        if isinstance(r, dict):
            r.pop("hist", None)
    CKP.write_blob(jp(name), out)
    if CKP.read_blob(jp(name)) is None:
        os.remove(jp(name)); raise RuntimeError("the result file could not be read back")
    _write_json(os.path.join(OUT, "times", name + ".json"), sec)
    ck.remove()
    print(f"== {name} finished, {sec / 60:.1f} min of computing, {ck.resumes} interruptions", flush=True)


def machine():
    """Hardware record and measured choice of the device for the PPO updates (after the exactness checks)."""
    heavy()
    for f in glob.glob(os.path.join(OUT, "jobs", "*.pkl")):       # results cut off by a disconnect are redone
        if CKP.read_blob(f) is None:
            os.replace(f, f + ".damaged"); print("damaged result file set aside, the job is repeated: " + os.path.basename(f))
    h = hardware()
    old = [x for x in _json(os.path.join(OUT, "machines.json"), []) if (x["cpu"], x["gpu"], x["torch"]) == (h["cpu"], h["gpu"], h["torch"])]
    h["ppo_update_s"] = b = old[-1]["ppo_update_s"] if old else bench()
    dev = "cuda" if b.get("cuda") and b["cuda"] * CONFIG["gpu_min_speedup"] < b["cpu"] else "cpu"
    h.update(id=time.strftime("%Y%m%d-%H%M%S"), device=dev, ppo_updates_on=dev, simulator=os.environ.get("REV1_SIMULATOR", "compiled"),
             settings=json.loads(os.environ.get("REV1_MODE_ENV") or "{}"), note=os.environ.get("REV1_MODE_NOTE", ""))
    p = os.path.join(OUT, "machines.json"); _write_json(p, _json(p, []) + [h])
    _write_json(os.path.join(OUT, "current_machine.json"), dict(id=h["id"], device=dev))
    print(f"Installation checks finished. Simulator: {h['simulator']}" + (f", settings {h['settings']}" if h["settings"] else ""))
    print(f"Machine: {h['cpu']}, {h['cpus']} CPUs, GPU: {h['gpu'] or 'none'}")
    print("One PPO update: " + ", ".join(f"{k} {v:.2f} s" if isinstance(v, float) else f"{k}: {v}" for k, v in b.items())
          + f"  ->  PPO updates run on the {dev.upper()}; the simulator and the searches always run on the CPU")


def _bench_agent():
    F = frozen(); city, cfg, sim, wl = context("shanghai")
    return R3.make_agent(city, wl, sim, cfg, 0, F["agent"]), wl


def bench():
    """Median time of one PPO update on the CPU and, if there is one, on the GPU (training demand of Shanghai-A)."""
    def run(dev, reps=3):
        CKP.install(); CKP.DEVICE = dev; ag, wl = _bench_agent(); ts = []
        for _ in range(reps if not SMOKE else 1):
            b = [ag.rollout(wl.episode(ag.rng, "train"))[1] for _ in range(8)]
            t = time.time(); ag.update(b); ts.append(time.time() - t)
        CKP.DEVICE = "cpu"
        return float(np.median(ts)), ag
    out = {}; out["cpu"], a0 = run("cpu")
    if torch.cuda.is_available():
        try:
            out["cuda"], a1 = run("cuda")
            d = abs(a0.diag[0]["kl_mean"] - a1.diag[0]["kl_mean"])
            if d > 1e-3:
                out["cuda"] = None; out["note"] = f"GPU result differs ({d:.1e}), not used"
        except Exception as e:                                    # any GPU problem: use the CPU
            out["cuda"] = None; out["note"] = f"GPU not usable: {type(e).__name__}"
    return out


def _difference(a, b):
    """First difference of two results, in words."""
    x, y = np.asarray(a, dtype=float).ravel(), np.asarray(b, dtype=float).ravel()
    if x.shape != y.shape:
        return f"sizes {x.shape} and {y.shape}"
    i = np.flatnonzero(~((x == y) | (np.isnan(x) & np.isnan(y))))
    d = np.abs(x[i] - y[i]) / np.maximum(np.abs(x[i]), 1e-300)
    return f"{len(i)} of {len(x)} numbers, first {float(x[i[0]]).hex()} and {float(y[i[0]]).hex()}, largest relative difference {d.max():.1e}"


def quick_test():
    """Every part is compared with the original code separately; the result is stored for select_mode()."""
    print("  " + ", ".join(f"{m} {version(m)}" for m in ("torch", "numpy", "scipy", "scikit-learn", "pandas", "numba"))
          + f", Python {platform.python_version()}, {cpu_name()}, PyTorch math {torch.backends.cpu.get_cpu_capability()}", flush=True)
    out = dict(simulator=True, loops=True, ppo=True, ppo_repeats=True, queue=True)

    def check(part, good, what, why=""):
        out[part] &= bool(good)
        print(("  ok     " if good else "  WRONG  ") + what + (f": {why}" if why else ""), flush=True)

    def compare(part, what, a, b):
        bad = [f"result {i + 1}: {_difference(x, y)}" for i, (x, y) in enumerate(zip(a, b))
               if not np.array_equal(np.asarray(x), np.asarray(y))]
        check(part, not bad, what, "; ".join(bad) if bad else "identical")
    F = frozen(); city, cfg, _, wl = context("shanghai"); K = cfg.K; H = cfg.horizon
    rng = np.random.default_rng(1)
    if FS is None:
        print("  --     the original simulator is used, nothing to compare")
    else:
        for tag, kw in (("default", {}), ("LLM first", dict(order=(4, 0, 1, 2, 3))), ("cloud 50%", dict(cloud_cap=0.5)),
                        ("cloud 50%, LLM first", dict(order=(4, 0, 1, 2, 3), cloud_cap=0.5)), ("cloud 20%", dict(cloud_cap=0.2))):
            ref = L.SimulatorX(city, cfg, **kw) if kw else E.Simulator(city, cfg); fast = make_sim(city, cfg, **kw); bad, n = [], 0
            for _ in range(2):
                dem, bm, _t = wl.episode(rng, "train"); st = np.sort(rng.choice(city.N, K, replace=False))
                for t in range(1, dem.shape[0]):
                    p = rng.random((K, E.U)) < rng.uniform(0.05, 0.9); ar = bm[t] > 0 if bm[t].any() else None
                    a, b = ref.run_slot(st, p, dem[t], area=ar), fast.run_slot(st, p, dem[t], area=ar); n += 1
                    bad += [f"slot {n}, {k}: {_difference(a[k], b[k])}" for k in a if k not in ("lat_w", "flows")
                            and not np.array_equal(np.asarray(a[k]), np.asarray(b[k]))]
            check("simulator", not bad, f"compiled simulator, {tag} ({n} slots)", f"{len(bad)} differences; " + "; ".join(bad[:2]) if bad else "identical")
    # the original code must not depend on how this Python version adds numbers (cause of the first stop on Colab)
    rng = np.random.default_rng(1); bad = []; n = 0
    sims = [L.SimulatorX(city, cfg, cloud_cap=0.5), L.SimulatorX(city, cfg, order=(4, 0, 1, 2, 3)), E.Simulator(city, cfg)]
    for ep in range(8):                                           # episodes 5 and 6 contain the two slots of that stop
        dem, bm, _t = wl.episode(rng, "train"); st = np.sort(rng.choice(city.N, K, replace=False))
        for t in range(1, dem.shape[0]):
            p = rng.random((K, E.U)) < rng.uniform(0.05, 0.9); n += 1
            for j, x in enumerate(sims if ep < 2 else sims[:1]):
                res = []
                for f in (plain_sum, compensated_sum):
                    L.sum = E.sum = f
                    try:
                        res.append(x.run_slot(st, p, dem[t]))
                    finally:
                        del L.sum, E.sum
                bad += [f"slot {n}, simulator {j + 1}, {k}: {_difference(res[0][k], res[1][k])}" for k in res[0]
                        if k not in ("lat_w", "flows") and not np.array_equal(np.asarray(res[0][k]), np.asarray(res[1][k]))]
    check("simulator", not bad, f"original simulators, old and new Python summation ({n} slots)", "; ".join(bad[:2]) if bad else "identical")
    # the loops are compared on one and the same simulator, so that a simulator difference cannot appear here
    sim = make_sim(city, cfg); eps = episodes_of(wl, 0, F)["srch"][:1]; md = R3.train_mean_demand(wl)
    tk = B.topk_sites(city, wl, K); p0 = E.greedy_model_placement(city, tk, md, cfg)
    pf = lambda x: R3.base_placer("static", city, x, cfg, md); kw = dict(pop=8, gens=3, eps=eps)
    compare("loops", "GA", CKP._orig["ga"](city, wl, cfg, sim, K, np.random.default_rng(1), placer_fn=pf, **kw),
            CKP.ga_sites(city, wl, cfg, sim, K, np.random.default_rng(1), placer_fn=pf, **kw))
    compare("loops", "SA over placements", CKP._orig["sa"](city, cfg, sim, tk, eps, p0, 60 * H, np.random.default_rng(2)),
            CKP.sa_static_placement(city, cfg, sim, tk, eps, p0, 60 * H, np.random.default_rng(2)))
    compare("loops", "Joint SA", CKP._orig["jsa"](city, cfg, sim, eps, tk, p0, 60 * H, np.random.default_rng(3), split=wl.split),
            CKP.sa_joint(city, cfg, sim, eps, tk, p0, 60 * H, np.random.default_rng(3), split=wl.split))

    weights = lambda ag: np.concatenate([v.numpy().ravel() for v in ag.pi.state_dict().values()])

    def ppo(orig):
        CKP.uninstall() if orig else CKP.install()
        ag = R3.make_agent(city, wl, sim, cfg, 0, F["agent"])
        ag.train(n_updates=1, eps_per_update=1, val_eps=eps, eval_every=1, verbose=False)
        torch.manual_seed(1); r = SR.policy_search(ag, city, cfg, sim, eps, 8 * H, np.random.default_rng(4))
        # second training without validation: its weights are the UPDATED ones, not a restored checkpoint
        ag2 = R3.make_agent(city, wl, sim, cfg, 0, F["agent"]); w0 = weights(ag2)
        ag2.train(n_updates=2, eps_per_update=2, verbose=False); w = weights(ag2)
        assert not np.array_equal(w0, w), "the check trained nothing"
        return ag.train_log, ag.val_log, r[0], r[1], r[2], weights(ag), w, [d["kl_mean"] for d in ag2.diag]
    a, a2, b = ppo(True), ppo(True), ppo(False)                   # the original twice: does it repeat itself?
    compare("ppo_repeats", "PPO training, original code run twice", a, a2)
    compare("ppo", "PPO training and policy search, original and resumable", a, b)
    for rho in (0.3, 0.7):
        d = L.check_des(rho, window_ms=300000.0)
        check("queue", abs(d["des_wait"] - d["md1"]) < 0.1 * d["md1"] + 0.1,
              f"queue simulation at load {rho}", f"wait {d['des_wait']} ms, theory {d['md1']} ms")
    _write_json(os.path.join(OUT, "check_result.json"), out)
    return all(out.values())


def main():
    global SMOKE, OUT, S, N_CONFIGS, MULTS
    ap = argparse.ArgumentParser()
    for a in ("launch", "status", "test", "smoke", "machine", "list", "check"):
        ap.add_argument("--" + a, action="store_true")
    ap.add_argument("--job"); ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    if a.smoke:
        SMOKE = True
        if not OUT.rstrip("/\\").endswith("smoke"):
            OUT = os.path.join(OUT, "smoke")
        S = {k: [0] for k in S}; N_CONFIGS = 2; MULTS = [0.5, 2]
        CONFIG["lock_stale_s"] = 20
    w = a.workers or min(CONFIG["workers"], os.cpu_count() or 1)
    if a.job:
        run_job(a.job)
    elif a.machine:
        machine()
    elif a.check:
        heavy(); quick_test()
    elif a.test:
        heavy(); ok = quick_test(); print("ALL CHECKS PASSED" if ok else "SOMETHING IS WRONG"); sys.exit(0 if ok else 1)
    elif a.list:
        for x in job_list():
            print(f"{x[0]:22s} {x[2]:6.2f} h  {x[3]}" + ("  alone" if x[4] else "") + ("  done" if is_done(x[0]) else ""))
    elif a.launch:
        sys.exit(1 if launch(w, poll=2.0 if not SMOKE else 0.3) else 0)
    else:
        status(workers=w)


if __name__ == "__main__":
    main()
