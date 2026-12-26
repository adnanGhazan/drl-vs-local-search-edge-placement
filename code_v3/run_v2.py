"""
run_v2.py - revised experiment protocol (paper v2).

PROTOCOL
  * Chronological split of every trace: 60 % train / 15 % validation / 25 % test.
  * Training, fitting and GA-fitness episodes come from TRAIN only.
  * Early stopping uses VAL_ES (6 validation episodes); design decisions in the
    ladder use VAL_SEL (12 other validation episodes).  Test episodes are only drawn by
    final jobs, which refuse to run unless results_v2/FROZEN_CONFIG.json exists.

PHASES
  dev   : python run_v2.py --dev NAME --kw '{"catch": true}' --seed 0 [--updates 300]
          -> results_v2/dev/NAME_s0.json  (validation numbers only)
          python run_v2.py --dev_base --seed 0   (baselines on VAL_SEL, reference)
  final : python run_v2.py --freeze '{...}'     write FROZEN_CONFIG.json (once)
          python run_v2.py --launch --workers 3  run every final job (resumable)
          python run_v2.py --report              tables / figures / raw_v2.json
"""
import argparse
import itertools
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import baselines as B                                     # noqa: E402
import search as SR                                       # noqa: E402
from env import coverage_repair                           # noqa: E402
from data import load_city                                # noqa: E402
from drl import JointPlacePPO                             # noqa: E402
from env import (ITEM_MEM, U, Config, Simulator, Workload, coverage_repair,  # noqa: E402
                 greedy_model_placement, run_episode, swap_gb)

RES = os.path.join(ROOT, "paper", "results_v2")
FIG = os.path.join(ROOT, "paper", "figures_v2")
FROZEN = os.path.join(RES, "FROZEN_CONFIG.json")

N_VAL_ES, N_VAL_SEL, N_TEST = 6, 12, 20
SEEDS = 5


def set_smoke():
    global RES, FIG, FROZEN, N_VAL_ES, N_VAL_SEL, N_TEST, SEEDS
    RES = os.path.join(ROOT, "paper", "smoke_v2")
    FIG = os.path.join(RES, "figures")
    FROZEN = os.path.join(RES, "FROZEN_CONFIG.json")
    N_VAL_ES, N_VAL_SEL, N_TEST, SEEDS = 2, 2, 3, 2


def dirs():
    for d in (RES, FIG, os.path.join(RES, "jobs"), os.path.join(RES, "dev"), os.path.join(RES, "logs")):
        os.makedirs(d, exist_ok=True)


# ===================================================================== settings
def make_cfg(**kw):
    c = Config()
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def burst_pool_A(N):
    """Burst centres used for training / validation / E1 test: a fixed random half of the
    sites.  The other half (pool B) is held out for the adaptivity study (E7)."""
    perm = np.random.default_rng(2024).permutation(N)
    return np.sort(perm[: N // 2]), np.sort(perm[N // 2:])


def get_city(name, smoke, n_sites=None, slot_minutes=60):
    if smoke:
        c = load_city("synthetic", n_sites=n_sites or (40 if name != "eua" else 30), n_days=10)
        c.name = name
        return c
    if name == "eua":
        return load_city("eua")
    return load_city("shanghai", n_sites=n_sites or 200, slot_minutes=slot_minutes)


def city_cfg(name, smoke, **over):
    kw = dict(K=20)
    if name == "eua":
        kw["K"] = 15
    if smoke:
        kw.update(K=5, horizon=6)
    kw.update(over)
    return make_cfg(**kw)


def episodes(wl, part, n, seed):
    rng = np.random.default_rng(seed)
    return [wl.episode(rng, part) for _ in range(n)]


def setup(name, smoke, cfg=None, n_sites=None, slot_minutes=60, pool=True):
    city = get_city(name, smoke, n_sites=n_sites, slot_minutes=slot_minutes)
    cfg = cfg or city_cfg(name, smoke)
    if pool and name == "shanghai" and cfg.burst_pool is None:
        cfg.burst_pool = burst_pool_A(city.N)[0]
    sim = Simulator(city, cfg)
    wl = Workload(city, cfg, seed=0)
    return city, cfg, sim, wl


def evaluate(city, cfg, sim, eps, sites, placer, collect=False):
    t0 = time.time()
    chg = [0, 0]                       # [slots whose placement differs from the previous slot, slots]

    def counting(t, dem_prev, prev, util, hour=0.0):
        p = placer(t, dem_prev, prev, util, hour)
        if prev is not None:
            chg[1] += 1
            chg[0] += int(np.any(coverage_repair(np.asarray(p, dtype=bool)) != prev))
        return p
    outs = [run_episode(city, cfg, sim, ep, sites, counting, collect=collect) for ep in eps]
    dt = (time.time() - t0) / (len(eps) * (eps[0][0].shape[0] - 1))
    keys = ["cost", "lat", "latn", "cloud", "route", "sla", "swap", "util_std",
            "b_lat", "b_sla", "b_latn", "nb_lat", "nb_sla", "b_share"]
    r = {k: float(np.mean([o[k] for o in outs])) for k in keys}
    r["ep_cost"] = [float(o["cost"]) for o in outs]
    r["change_frac"] = chg[0] / max(chg[1], 1)
    r["slot_time_ms"] = dt * 1e3
    pt = sum(o["per_type"] for o in outs)
    r["per_type_lat"] = (pt[:, 1] / np.maximum(pt[:, 0], 1e-9)).tolist()
    r["sites"] = [int(x) for x in sites]
    if collect:
        lw = np.array([x for o in outs for x in o["lat_w"]])
        o = np.argsort(lw[:, 0]); x, w = lw[o, 0], np.cumsum(lw[o, 1]) / lw[:, 1].sum()
        r["p95"] = float(x[min(np.searchsorted(w, 0.95), len(x) - 1)])
        q = np.linspace(0, 1, 101)
        r["cdf_q"] = np.interp(q, w, x).tolist()
    return r


def spread_km(city, sites):
    """Mean distance from each chosen site to its nearest other chosen site."""
    D = city.dist_km[np.ix_(sites, sites)] + np.eye(len(sites)) * 1e9
    return float(D.min(1).mean())


def make_agent(city, wl, sim, cfg, seed, kw):
    kw = dict(kw)
    for k in ("updates", "patience", "eval_every", "eps_per_update"):
        kw.pop(k, None)
    ag = JointPlacePPO(city, wl, sim, cfg, seed=seed, **kw)
    ag.ctor_kw = dict(kw)                 # full constructor options (to rebuild the policy later)
    return ag


def train_agent(ag, tr, val_es, verbose=True):
    ag.train(n_updates=tr["updates"], eps_per_update=tr.get("eps_per_update", 8),
             val_eps=val_es, eval_every=tr.get("eval_every", 25), patience=tr.get("patience"),
             verbose=verbose, log_every=25)
    return ag


# ===================================================================== DEV (validation only)
def run_dev(name, kw, seed, updates, smoke, city_name="shanghai"):
    dirs()
    kw = dict(kw)
    if kw.pop("burst", False):          # burst setting (15-min slots, util 0.8, planned parameters)
        cfg = burst_cfg(smoke, dict(burst=DEV_BURST))
        city, cfg, sim, wl = setup("shanghai", smoke, cfg=cfg, slot_minutes=15)
    else:
        city, cfg, sim, wl = setup(city_name, smoke)
    val_es = episodes(wl, "val", kw.pop("n_val_es", N_VAL_ES), 777)
    val_sel = episodes(wl, "val", N_VAL_SEL, 888)
    mode = kw.pop("mode", "joint")
    tr = dict(updates=updates, eval_every=kw.pop("eval_every", 25), patience=kw.pop("patience", None),
              eps_per_update=kw.pop("eps_per_update", 8))
    fs = kw.pop("fixed_sites", None)
    if fs == "GA":           # diagnostic: sites fixed to the GA solution of the same seed (VAL ref)
        fs = json.load(open(os.path.join(RES, "dev", f"BASE_{city_name}_s{seed}.json")))["GA"]["sites"]
    if fs is not None:
        kw["fixed_sites"] = fs
    ag = make_agent(city, wl, sim, cfg, seed, dict(kw, mode=mode))
    t = time.time()
    train_agent(ag, tr, val_es)
    s = ag.choose_sites()
    r = evaluate(city, cfg, sim, val_sel, s, ag.placer(s))
    r.update(name=name, kw=kw, mode=mode, seed=seed, updates_max=updates, eps_per_update=tr["eps_per_update"], updates_done=ag.updates_done,
             n_sims=ag.n_sims, n_val_sims=ag.n_val_sims, train_time_s=time.time() - t,
             best_val_es=ag.best_val, val_log=ag.val_log, train_log=ag.train_log,
             spread_km=spread_km(city, s), city=city_name, diag=getattr(ag, "diag", []))
    if fs is not None:                 # controls on the same sites and episodes
        md = train_mean_demand(city, wl)
        r["controls"] = {k: evaluate(city, cfg, sim, val_sel, s, base_placer(k, city, s, cfg, md))
                         for k in PLACER_KINDS}
    path = os.path.join(RES, "dev", f"{name}_{city_name}_s{seed}.json")
    os.makedirs(os.path.join(RES, "dev", "models"), exist_ok=True)
    import torch
    torch.save(dict(state=ag.pi.state_dict(), kw=dict(kw, mode=mode), seed=seed),
               os.path.join(RES, "dev", "models", f"{name}_{city_name}_s{seed}.pt"))
    json.dump(r, open(path, "w"), indent=1)
    print(f"DEV {name} s{seed}: VAL_SEL cost {r['cost']:.4f} lat {r['lat']:.1f} sla {r['sla']:.3f} "
          f"spread {r['spread_km']:.2f} km, updates {ag.updates_done}, {r['train_time_s']:.0f}s", flush=True)


def run_dev_base(seed, smoke, city_name="shanghai"):
    dirs()
    city, cfg, sim, wl = setup(city_name, smoke)
    val_sel = episodes(wl, "val", N_VAL_SEL, 888)
    rng = np.random.default_rng(seed)
    out = {}
    K = cfg.K
    for n, s in [("Top-K", B.topk_sites(city, wl, K)), ("K-means", B.kmeans_sites(city, wl, K, seed))]:
        out[n] = evaluate(city, cfg, sim, val_sel, s, B.greedy_placer(city, s, cfg))
    t = time.time(); cnt = [0]
    s, _ = B.ga_sites(city, wl, cfg, sim, K, rng, counter=cnt, gens=4 if smoke else 40)
    out["GA"] = evaluate(city, cfg, sim, val_sel, s, B.greedy_placer(city, s, cfg))
    out["GA"].update(fit_time_s=time.time() - t, n_sims=cnt[0])
    for n in out:
        out[n]["spread_km"] = spread_km(city, np.array(out[n]["sites"]))
    json.dump(out, open(os.path.join(RES, "dev", f"BASE_{city_name}_s{seed}.json"), "w"), indent=1)
    for n, r in out.items():
        print(f"DEV-BASE {n:8s} s{seed}: VAL_SEL cost {r['cost']:.4f} lat {r['lat']:.1f} sla {r['sla']:.3f}", flush=True)


def run_dev_hybrid(seed, kw, updates, smoke, city_name="shanghai"):
    """Stage C (validation only).  One general learned placer (LP, trained on random
    demand-weighted site sets) and GA variants that use it as inner placer:
      GA+LP-matched : LP training sims + LP val sims + GA fitness sims <= plain GA's budget
      GA+LP-full    : GA with the full 40 generations (budget NOT matched, labelled as such)
    plus controls with the same GA rng: GA (per-slot greedy) and GA-static (static greedy)."""
    dirs()
    city, cfg, sim, wl = setup(city_name, smoke)
    val_es = episodes(wl, "val", N_VAL_ES, 777)
    val_sel = episodes(wl, "val", N_VAL_SEL, 888)
    base = json.load(open(os.path.join(RES, "dev", f"BASE_{city_name}_s{seed}.json")))["GA"]
    gens = 4 if smoke else 40
    kw = dict(kw)
    budget = int(kw.pop("budget", base["n_sims"]))     # total-simulation budget of GA+LP-matched
    tag = kw.pop("tag", "")
    only = kw.pop("only", None)
    tr = dict(updates=updates, eval_every=kw.pop("eval_every", 25), patience=kw.pop("patience", None))
    ag = make_agent(city, wl, sim, cfg, seed, dict(kw, mode="joint", site_sampler="demand"))
    t = time.time(); train_agent(ag, tr, val_es); lp_time = time.time() - t
    lp_sims = ag.n_sims + ag.n_val_sims
    mean_dem = (city.base_demand[:wl.split].mean(0)[:, None] * wl.mix) * wl.scale
    out = dict(seed=seed, kw=kw, lp_updates=ag.updates_done, lp_sims=lp_sims, lp_time_s=lp_time,
               lp_best_val_es=ag.best_val, lp_val_log=ag.val_log, lp_diag=ag.diag, ga_budget=budget)
    variants = [("GA+LP-matched", ag.placer, dict(budget_sims=budget), [lp_sims]),
                ("GA+LP-full", ag.placer, dict(gens=gens), [lp_sims]),
                ("GA-static", lambda s: B.static_greedy_placer(city, s, cfg, mean_dem), dict(gens=gens), [0]),
                ("GA", None, dict(gens=gens), [0])]
    if only:
        variants = [v for v in variants if v[0] in only]
    for name, pf, extra, cnt in variants:
        rng = np.random.default_rng(seed)
        t = time.time()
        s, hist = B.ga_sites(city, wl, cfg, sim, cfg.K, rng, placer_fn=pf, counter=cnt, **extra)
        ft = time.time() - t
        pl = (pf or (lambda x: B.greedy_placer(city, x, cfg)))(s)
        r = evaluate(city, cfg, sim, val_sel, s, pl)
        r.update(ga_time_s=ft, total_sims=cnt[0], ga_gens=len(hist) - 1, spread_km=spread_km(city, s),
                 total_time_s=ft + (lp_time if pf == ag.placer else 0.0))
        out[name] = r
        print(f"HYB s{seed} {name:14s}: VAL_SEL cost {r['cost']:.4f} lat {r['lat']:.1f} sla {r['sla']:.3f} "
              f"sims {cnt[0]} gens {r['ga_gens']} time {r['total_time_s']:.0f}s", flush=True)
    import torch
    os.makedirs(os.path.join(RES, "dev", "models"), exist_ok=True)
    torch.save(dict(state=ag.pi.state_dict(), kw=dict(kw, mode="joint", site_sampler="demand"), seed=seed),
               os.path.join(RES, "dev", "models", f"HYB{tag}_LP_{city_name}_s{seed}.pt"))
    json.dump(out, open(os.path.join(RES, "dev", f"HYB{tag}_{city_name}_s{seed}.json"), "w"), indent=1)


def run_dev_sa(name, kw, seed, smoke, city_name="shanghai"):
    """Search baseline for a STATIC placement on fixed sites (validation only).  Uses the
    sites and the simulation budget (training + validation slot simulations) of a reference
    learned-placement dev run kw['ref'] (e.g. D1_fixGA, D3_burst) of the same seed; starts
    from static greedy; fitness on kw['n_eps'] fixed TRAIN episodes; evaluated on VAL_SEL."""
    dirs()
    kw = dict(kw)
    ref = json.load(open(os.path.join(RES, "dev", f"{kw['ref']}_{city_name}_s{seed}.json")))
    if kw.get("burst", False):
        cfg = burst_cfg(smoke, dict(burst=DEV_BURST))
        city, cfg, sim, wl = setup("shanghai", smoke, cfg=cfg, slot_minutes=15)
    else:
        city, cfg, sim, wl = setup(city_name, smoke)
    val_sel = episodes(wl, "val", N_VAL_SEL, 888)
    sites = np.array(ref["sites"])
    budget = int(ref["n_sims"] + ref["n_val_sims"])
    rng = np.random.default_rng([seed, 77])
    eps = [wl.episode(rng, "train") for _ in range(kw.get("n_eps", 4))]
    md = train_mean_demand(city, wl)
    init = greedy_model_placement(city, sites, md, cfg)
    t = time.time(); cnt = [0]
    best, hist = B.sa_static_placement(city, cfg, sim, sites, eps, init, budget, rng, counter=cnt,
                                       T0=kw.get("T0", 0.01), T1=kw.get("T1", 0.0002))
    ft = time.time() - t
    r = evaluate(city, cfg, sim, val_sel, sites, lambda *a, **k: best.copy())
    r.update(name=name, kw=kw, seed=seed, n_sims=cnt[0], n_val_sims=0, budget=budget, fit_time_s=ft,
             sa_hist=hist, n_evals=len(hist), spread_km=spread_km(city, sites), city=city_name,
             ref_cost=ref["cost"], val_log=[], train_log=[], updates_done=0, best_val_es=float("nan"),
             placement=best.astype(int).tolist())
    r["controls"] = {k: evaluate(city, cfg, sim, val_sel, sites, base_placer(k, city, sites, cfg, md))
                     for k in PLACER_KINDS}
    json.dump(r, open(os.path.join(RES, "dev", f"{name}_{city_name}_s{seed}.json"), "w"), indent=1)
    print(f"DEV-SA {name} s{seed}: VAL_SEL cost {r['cost']:.4f} (learned ref {ref['cost']:.4f}, static greedy "
          f"{r['controls']['static']['cost']:.4f}, per-slot greedy {r['controls']['greedy']['cost']:.4f}) "
          f"sims {cnt[0]}/{budget} evals {len(hist)} {ft:.0f}s", flush=True)


# ===================================================================== FINAL jobs
def frozen():
    if not os.path.exists(FROZEN):
        raise SystemExit("FROZEN_CONFIG.json missing: final (test) jobs refuse to run before the "
                         "configuration is frozen.")
    return json.load(open(FROZEN))


def job_list(smoke):
    S = SEEDS
    j = []
    for c in ("shanghai", "eua"):
        for s in range(S):
            w = 12 if c == "shanghai" else 6
            j.append((f"main_{c}_{s}_core", [], w))
            j.append((f"main_{c}_{s}_mlp", [], w * 0.4))
            j.append((f"main_{c}_{s}_noalpha", [], w * 0.4))
    for s in range(3 if not smoke else 1):
        j.append((f"burst_{s}", [], 8))
        j.append((f"adapt_{s}", [f"main_shanghai_{s}_core"], 2))
    for K in ([10, 20, 30] if not smoke else [3, 5]):              # lean option (user)
        j.append((f"k_{K}", [], 3 + K / 10))
    for N in ([100, 200, 400] if not smoke else [30, 40]):
        j.append((f"scale_{N}", [], 2 + N / 50))
    j.append(("small", [], 2))
    return j


def job_path(name):
    return os.path.join(RES, "jobs", name + ".pkl")


def save_job(name, out):
    p = job_path(name)
    with open(p + ".tmp", "wb") as f:
        pickle.dump(out, f)
    os.replace(p + ".tmp", p)


def load_job(name):
    p = job_path(name)
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None


def train_mean_demand(city, wl):
    return (city.base_demand[:wl.split].mean(0)[:, None] * wl.mix) * wl.scale


def base_placer(kind, city, sites, cfg, mean_dem):
    """Inner placer of the baselines: 'greedy' (recomputed every slot) or 'static' (greedy
    computed once from mean demand, held fixed)."""
    if kind == "static":
        return B.static_greedy_placer(city, sites, cfg, mean_dem)
    return B.greedy_placer(city, sites, cfg)


PLACER_KINDS = ("greedy", "static")
LEARNED = ("Plain-RL", "JointPlace", "Joint-MLP", "Joint w/o traffic")
SEARCHED = {"JointPlace+Search": "JointPlace", "Plain-RL+Search": "Plain-RL",
            "Joint-MLP+Search": "Joint-MLP", "Joint w/o traffic+Search": "Joint w/o traffic"}


def infer_time(ag):
    """Wall time of one plan from a trained policy: site decode + one placement decode."""
    t = time.perf_counter()
    s = ag.choose_sites()
    ag.placer(s)(1, ag.mean_dem, None, np.zeros(len(s)), 0.0)
    return time.perf_counter() - t


def fit_learned(city, wl, sim, cfg, seed, F, which, val_es, upd_scale=1.0, inner="greedy"):
    """which: 'joint' | 'plain' | 'mlp' | 'noalpha'.  F = frozen config."""
    kw = dict(F["agent"])
    if which == "plain":
        kw = {k: v for k, v in kw.items() if k in F.get("plain_keys", [])}
        kw["mode"] = "sites_only"
        kw["inner"] = inner
    elif which == "mlp":
        kw["graph"] = False
    elif which == "noalpha":
        kw["train_alpha"] = 0.0
    tr = dict(F["train"])
    tr["updates"] = max(10, int(tr["updates"] * upd_scale))
    ag = make_agent(city, wl, sim, cfg, seed, kw)
    train_agent(ag, tr, val_es)
    return ag


def run_core(city, cfg, sim, wl, seed, F, smoke, methods="all", upd_scale=1.0, collect=False,
             tag=""):
    """Train/fit every method for one seed on TRAIN (+VAL_ES early stopping), evaluate on TEST.
    Fair baselines: every baseline (Random, Top-K, K-means, GA and its variants, Plain-RL) is run
    with both inner placers (per-slot greedy and static greedy) and the one with the lower
    VALIDATION cost (VAL_SEL) is reported on test.  The choice and both validation costs are
    stored in the result ('placer', 'val_by_placer')."""
    test = episodes(wl, "test", N_TEST, 12345)
    val_es = episodes(wl, "val", F["train"].get("n_val_es", N_VAL_ES) if not smoke else N_VAL_ES, 777)
    val_sel = episodes(wl, "val", N_VAL_SEL, 888)
    md = train_mean_demand(city, wl)
    rng = np.random.default_rng(seed)
    kinds = {}
    K = cfg.K
    res, agents = {}, {}
    jp_sims = None
    gp = F["ga"]
    gens = 3 if smoke else gp["gens"]

    def ev(name, sites, placer, fit_time, n_sims, extra=None):
        r = evaluate(city, cfg, sim, test, sites, placer, collect=collect)
        r.update(fit_time_s=fit_time, n_sims=n_sims, spread_km=spread_km(city, np.asarray(sites)))
        if extra:
            r.update(extra)
        res[name] = r
        print(f"   {tag}{name:16s} cost={r['cost']:.4f} lat={r['lat']:.1f} sla={r['sla']:.3f} "
              f"cloud={r['cloud']:.3f} sims={n_sims} t={fit_time:.0f}s", flush=True)

    def vcost(sites, placer):
        return evaluate(city, cfg, sim, val_sel, sites, placer)["cost"]

    def pick(name, runs):
        """runs: {kind: (sites, placer, fit_time, n_sims, extra)} -> evaluate the one with the
        lower validation cost on test."""
        vb = {k: vcost(r[0], r[1]) for k, r in runs.items()}
        k = min(vb, key=vb.get)
        s, pl, ft, ns, ex = runs[k]
        ex = dict(ex or {})
        ex.update(placer=k, val_by_placer=vb,
                  n_sims_all_placers=int(sum(r[3] for r in runs.values())),
                  fit_time_all_placers=float(sum(r[2] for r in runs.values())))
        kinds[name] = k
        ev(name, s, pl, ft, ns, ex)
        return k

    def fixed_sites(name, s, ft=0.0):
        pick(name, {k: (s, base_placer(k, city, s, cfg, md), ft, 0, None) for k in PLACER_KINDS})

    def ga_run(kind, seed_k, **kw):
        t = time.time(); cnt = [0]
        s, h = B.ga_sites(city, wl, cfg, sim, K, np.random.default_rng([seed, seed_k]), pop=gp["pop"],
                          counter=cnt, eps=ga_eps, placer_fn=lambda x: base_placer(kind, city, x, cfg, md),
                          **kw)
        return s, base_placer(kind, city, s, cfg, md), time.time() - t, cnt[0], dict(hist=h)

    want = (lambda n: True) if methods == "all" else (lambda n: n in methods)
    if want("Random"):
        fixed_sites("Random", B.random_sites(city, K, rng))
    if want("Top-K"):
        fixed_sites("Top-K", B.topk_sites(city, wl, K))
    if want("K-means"):
        t = time.time(); s = B.kmeans_sites(city, wl, K, seed)
        fixed_sites("K-means", s, time.time() - t)
    ga_eps = [wl.episode(rng, "train") for _ in range(2)]
    if want("GA"):
        pick("GA", {k: ga_run(k, 1, gens=gens) for k in PLACER_KINDS})
    if want("Plain-RL"):
        runs, ags = {}, {}
        for k in PLACER_KINDS:
            ag = fit_learned(city, wl, sim, cfg, seed, F, "plain", val_es, upd_scale, inner=k)
            s = ag.choose_sites()
            runs[k] = (s, ag.placer(s), ag.train_time, ag.n_sims + ag.n_val_sims,
                       dict(val_log=ag.val_log, train_log=ag.train_log, updates_done=ag.updates_done,
                            infer_s=infer_time(ag)))
            ags[k] = ag
        agents["Plain-RL"] = ags[pick("Plain-RL", runs)]
    if want("JointPlace"):
        ag = fit_learned(city, wl, sim, cfg, seed, F, "joint", val_es, upd_scale)
        s = ag.choose_sites()
        ev("JointPlace", s, ag.placer(s), ag.train_time, ag.n_sims + ag.n_val_sims,
           dict(val_log=ag.val_log, train_log=ag.train_log, updates_done=ag.updates_done,
                infer_s=infer_time(ag)))
        agents["JointPlace"] = ag
        jp_sims = ag.n_sims + ag.n_val_sims
        if want("GA-matched"):
            pick("GA-matched", {k: ga_run(k, 2, budget_sims=jp_sims) for k in PLACER_KINDS})
        if want("GA+LP") and "GA" in res:
            # stage-C form: a learned placer (LP) trained on demand-weighted random site sets, then
            # GA with the LP as inner placer.  Total simulations (LP training + LP validation + GA
            # fitness) are matched to GA+SA-static (GA + SA with jp_sims).  One-time cost = LP
            # training; per-use cost = the GA search with the trained LP.
            lkw = dict(F["agent"]); lkw.update(mode="joint", site_sampler="demand")
            ltr = dict(F["train"]); ltr["updates"] = max(10, int(F.get("lp_updates", 100) * upd_scale))
            ltr.pop("patience", None)
            lp = make_agent(city, wl, sim, cfg, seed, lkw)
            train_agent(lp, ltr, val_es)
            lp_sims = lp.n_sims + lp.n_val_sims
            total = int(res["GA"]["n_sims"] + jp_sims)
            t = time.time(); cnt = [lp_sims]
            s, h = B.ga_sites(city, wl, cfg, sim, K, np.random.default_rng([seed, 4]), pop=gp["pop"],
                              counter=cnt, eps=ga_eps, placer_fn=lp.placer, budget_sims=total)
            st = time.time() - t
            ev("GA+LP", s, lp.placer(s), st + lp.train_time, cnt[0],
               dict(hist=h, search_time_s=st, one_time_s=lp.train_time, per_use_s=st, lp_sims=lp_sims,
                    search_sims=cnt[0] - lp_sims, matched_to="GA+SA-static", total_budget=total))
            agents["LP"] = lp
        if want("GA-warm"):
            init = ag.sample_site_sets(gp["pop"])
            runs = {}
            for k in PLACER_KINDS:
                s, pl, ft, ns, ex = ga_run(k, 3, gens=gens, init_pop=init)
                ex.update(search_time_s=ft)
                runs[k] = (s, pl, ft + ag.train_time, ns + jp_sims, ex)
            pick("GA-warm", runs)
        if want("GA+SA-static") and "GA" in res:
            # static-placement search on the GA sites, budget matched to the learned placer
            sg = np.array(res["GA"]["sites"])
            rs = np.random.default_rng([seed, 5]); t = time.time(); cnt = [0]
            sa_eps = [wl.episode(rs, "train") for _ in range(4)]
            best, hist = B.sa_static_placement(city, cfg, sim, sg, sa_eps,
                                               greedy_model_placement(city, sg, md, cfg), jp_sims, rs,
                                               counter=cnt)
            ev("GA+SA-static", sg, (lambda b: (lambda *a, **k: b.copy()))(best),
               time.time() - t + res["GA"]["fit_time_s"], cnt[0] + res["GA"]["n_sims"],
               dict(sa_hist=hist, sa_sims=cnt[0], sa_time_s=time.time() - t, one_time_s=0.0,
                    per_use_s=time.time() - t + res["GA"]["fit_time_s"]))
    for nm, which in (("Joint-MLP", "mlp"), ("Joint w/o traffic", "noalpha")):
        if want(nm) or want(nm + "+Search"):
            ag = fit_learned(city, wl, sim, cfg, seed, F, which, val_es, upd_scale)
            s = ag.choose_sites()
            ev(nm, s, ag.placer(s), ag.train_time, ag.n_sims + ag.n_val_sims,
               dict(val_log=ag.val_log, train_log=ag.train_log, updates_done=ag.updates_done,
                    infer_s=infer_time(ag)))
            agents[nm] = ag
    # ---- proposed method: trained policy + test-time search (sample-N site sets + SA), and the
    # same search on top of each learned ablation.  Search fitness: 4 fixed TRAIN episodes; search
    # budget = the JointPlace training budget (training + validation sims), so the total is
    # 2 x the training budget.  One-time cost = training; per-use cost = the search.
    import torch
    re_ = np.random.default_rng([seed, 77])
    srch_eps = [wl.episode(re_, "train") for _ in range(4)]
    for k_, (nm, base) in enumerate(SEARCHED.items()):
        if not want(nm) or base not in agents:
            continue
        a_ = agents[base]
        tr_sims = int(a_.n_sims + a_.n_val_sims)
        bud = int(jp_sims) if jp_sims is not None else tr_sims
        torch.manual_seed(3000 + 10 * seed + k_)
        t = time.time()
        s_, p_, n_ = SR.policy_search(a_, city, cfg, sim, srch_eps, bud, np.random.default_rng([seed, 60 + k_]))
        st = time.time() - t
        ev(nm, s_, (lambda b: (lambda *a, **k: b.copy()))(p_), a_.train_time + st, tr_sims + n_,
           dict(train_sims=tr_sims, search_sims=n_, search_budget=bud, search_time_s=st,
                one_time_s=a_.train_time, per_use_s=st))
    if want("Joint SA"):
        # pure joint SA over sites + static placement from Top-K + static greedy, budget = 2 x the
        # JointPlace training budget (= the total of JointPlace+Search)
        ref_ = int(jp_sims) if jp_sims is not None else 59472
        st0 = B.topk_sites(city, wl, K)
        t = time.time(); cnt = [0]
        bs_, bp_, h_ = SR.sa_joint(city, cfg, sim, srch_eps, st0, greedy_model_placement(city, st0, md, cfg),
                                   2 * ref_, np.random.default_rng([seed, 9]), counter=cnt)
        st = time.time() - t
        ev("Joint SA", bs_, (lambda b: (lambda *a, **k: b.copy()))(bp_), st, cnt[0],
           dict(sa_hist=h_, budget=2 * ref_, one_time_s=0.0, per_use_s=st))
    # one-time cost (training a learned model, reusable) vs per-use cost (producing a plan)
    for n, r in res.items():
        if not isinstance(r, dict) or "one_time_s" in r:
            continue
        if n in LEARNED:
            r["one_time_s"], r["per_use_s"] = r["fit_time_s"], r.get("infer_s", 0.0)
        elif n == "GA-warm":
            r["one_time_s"] = r["fit_time_s"] - r["search_time_s"]; r["per_use_s"] = r["search_time_s"]
        else:
            r["one_time_s"], r["per_use_s"] = 0.0, r["fit_time_s"]
    res["_placer_choice"] = kinds
    return res, agents


def strip_agent(ag):
    """Keep what the adaptivity study needs (policy weights + constructor options)."""
    return dict(state=ag.pi.state_dict(), kw=dict(getattr(ag, "ctor_kw", {})),
                train_time_s=float(getattr(ag, "train_time", 0.0)),
                sims=int(ag.n_sims + ag.n_val_sims))


def job_main(name, smoke):
    F = frozen()
    _, c, s, part = name.split("_")
    s = int(s)
    city, cfg, sim, wl = setup(c, smoke)
    if part == "core":
        res, agents = run_core(city, cfg, sim, wl, s, F, smoke, collect=(s == 0), tag=f"{c} s{s} ",
                               methods=["Random", "Top-K", "K-means", "GA", "Plain-RL", "JointPlace",
                                        "GA-matched", "GA+LP", "GA-warm", "GA+SA-static",
                                        "JointPlace+Search", "Plain-RL+Search", "Joint SA"])
        out = dict(res=res, agents={k: strip_agent(a) for k, a in agents.items()})
    else:
        nm = "Joint-MLP" if part == "mlp" else "Joint w/o traffic"
        res, _ = run_core(city, cfg, sim, wl, s, F, smoke, methods=[nm, nm + "+Search"], tag=f"{c} s{s} ")
        out = dict(res=res)
    return out


DEV_BURST = {"util": 0.8, "horizon": 48, "radius_km": 4.0, "spill": [0.5, 0.5], "dur": [4, 13],
             "factor": 5.0, "rate": 0.5}   # planned burst parameters (PLAN_v2), dev use only


def burst_cfg(smoke, F):
    b = F["burst"]
    kw = dict(slot_minutes=15, cap_ms=Config.cap_ms / 4, target_util=b["util"], horizon=b["horizon"],
              burst_radius_km=b["radius_km"], burst_spill=tuple(b["spill"]), burst_dur=tuple(b["dur"]),
              burst_rate=b["rate"], burst_factor=b["factor"])
    if smoke:
        kw.update(horizon=8)
    return city_cfg("shanghai", smoke, **kw)


def job_burst(name, smoke):
    F = frozen()
    s = int(name.split("_")[1])
    cfg = burst_cfg(smoke, F)
    city, cfg, sim, wl = setup("shanghai", smoke, cfg=cfg, slot_minutes=15)
    res, _ = run_core(city, cfg, sim, wl, s, F, smoke, upd_scale=F["burst"]["upd_scale"], tag=f"burst s{s} ",
                      methods=["Top-K", "K-means", "GA", "Plain-RL", "JointPlace", "GA+LP", "GA+SA-static",
                               "JointPlace+Search", "Joint SA"])
    return dict(res=res)


def job_adapt(name, smoke):
    """E7: demand shift.  Each test week is a 'change'.  Bursts come from the held-out
    centre pool B.  Methods may use the demand observed in the previous week."""
    F = frozen()
    s = int(name.split("_")[1])
    city, cfg, sim, wl = setup("shanghai", smoke)
    core = load_job(f"main_shanghai_{s}_core")
    poolB = burst_pool_A(city.N)[1]
    cfgB = make_cfg(**{k: getattr(cfg, k) for k in dir(cfg) if not k.startswith("_")})
    cfgB.burst_pool = poolB
    simB, wlB = Simulator(city, cfgB), Workload(city, cfgB, seed=0)
    # rebuild the trained JointPlace policy
    A = core["agents"]["JointPlace"]
    ag = JointPlacePPO(city, wlB, simB, cfgB, seed=s, **{k: v for k, v in A["kw"].items()})
    ag.pi.load_state_dict(A["state"])
    lp = None
    if "LP" in core["agents"]:                      # trained learned placer, reused every week
        L = core["agents"]["LP"]
        lp = JointPlacePPO(city, wlB, simB, cfgB, seed=s, **{k: v for k, v in L["kw"].items()})
        lp.pi.load_state_dict(L["state"])
    mean_dem_train = ag.mean_dem.copy()
    ga_stale = np.array(core["res"]["GA"]["sites"])
    kG = core["res"]["GA"].get("placer", "greedy")
    kT = core["res"]["Top-K"].get("placer", "greedy")
    kW = core["res"].get("GA-warm", {}).get("placer", kG)
    md_train = train_mean_demand(city, wlB)
    jp_stale = np.array(core["res"]["JointPlace"]["sites"])
    lo, hi = wlB.bounds["test"]
    week = 168 * (60 // cfg.slot_minutes) if not smoke else 24
    rng = np.random.default_rng(100 + s)
    gp = F["ga"]
    rows = []
    for w0 in range(lo + week, hi - cfg.horizon - 1, week):
        hist = (w0 - week, w0)                          # observed history (previous week)
        eps = [wlB.episode(rng, window=(w0, min(w0 + week, hi))) for _ in range(4 if not smoke else 1)]
        prev_mean = (city.base_demand[hist[0]:hist[1]].mean(0)[:, None] * wlB.mix) * wlB.scale
        row = dict(week_start=int(w0))

        def rec(nm, sites, placer, dt, one_time=0.0):
            r = evaluate(city, cfgB, simB, eps, sites, placer)
            row[nm] = dict(cost=r["cost"], lat=r["lat"], sla=r["sla"], b_sla=r["b_sla"], decision_s=dt,
                           ep_cost=r["ep_cost"], one_time_s=one_time)
        rec("GA (stale)", ga_stale, base_placer(kG, city, ga_stale, cfgB, md_train), 0.0)
        hist_eps = [wlB.episode(rng, window=hist) for _ in range(2)]
        t = time.time()
        sg, _ = B.ga_sites(city, wlB, cfgB, simB, cfg.K, rng, pop=gp["pop"], gens=3 if smoke else gp["gens"],
                           eps=hist_eps, placer_fn=lambda x: base_placer(kG, city, x, cfgB, prev_mean))
        rec("GA (re-run)", sg, base_placer(kG, city, sg, cfgB, prev_mean), time.time() - t)
        tk = np.sort(np.argsort(-city.base_demand[hist[0]:hist[1]].sum(0))[:cfg.K])
        rec("Top-K (re-run)", tk, base_placer(kT, city, tk, cfgB, prev_mean), 0.0)
        ag.mean_dem = mean_dem_train
        rec("JointPlace (stale)", jp_stale, ag.placer(jp_stale), 0.0)
        t = time.perf_counter(); ag.mean_dem = prev_mean; sj = ag.choose_sites(); dtj = time.perf_counter() - t
        rec("JointPlace (re-infer)", sj, ag.placer(sj), dtj, one_time=A.get("train_time_s", 0.0))
        t = time.time()
        sw, _ = B.ga_sites(city, wlB, cfgB, simB, cfg.K, rng, pop=gp["pop"], gens=max(2, gp["gens"] // 4),
                           eps=hist_eps, init_pop=ag.sample_site_sets(gp["pop"]),
                           placer_fn=lambda x: base_placer(kW, city, x, cfgB, prev_mean))
        rec("GA-warm (re-run, 1/4 gens)", sw, base_placer(kW, city, sw, cfgB, prev_mean), time.time() - t)
        if lp is not None:                            # per-use cost only: the LP is not retrained
            t = time.time(); lp.mean_dem = prev_mean
            sl, _ = B.ga_sites(city, wlB, cfgB, simB, cfg.K, rng, pop=gp["pop"],
                               gens=3 if smoke else gp["gens"], eps=hist_eps, placer_fn=lp.placer)
            rec("GA+LP (re-run, trained LP reused)", sl, lp.placer(sl), time.time() - t,
                one_time=core["agents"]["LP"]["train_time_s"])
        # proposed method, policy reused (no retraining): per-use search budget B = training budget;
        # joint SA re-run with B (same per-use budget) and 2B (= training + search of the proposed)
        import torch
        Bu = int(A.get("sims", 59472)) if not smoke else 600
        rse = np.random.default_rng([s, 700 + len(rows)])      # own stream: other methods' episodes unchanged
        se = [wlB.episode(rse, window=hist) for _ in range(4 if not smoke else 1)]
        ag.mean_dem = prev_mean; torch.manual_seed(5000 + 10 * s + len(rows))
        t = time.time()
        sp, pp, _ = SR.policy_search(ag, city, cfgB, simB, se, Bu, np.random.default_rng([s, 800 + len(rows)]))
        rec("JointPlace+Search (re-run, policy reused)", sp, (lambda b: (lambda *a, **k: b.copy()))(pp),
            time.time() - t, one_time=A.get("train_time_s", 0.0))
        for tg, bud in (("Joint SA (re-run, B)", Bu), ("Joint SA (re-run, 2B)", 2 * Bu)):
            t = time.time()
            bs_, bp_, _ = SR.sa_joint(city, cfgB, simB, se, tk, greedy_model_placement(city, tk, prev_mean, cfgB),
                                      bud, np.random.default_rng([s, 900 + len(rows)]))
            rec(tg, bs_, (lambda b: (lambda *a, **k: b.copy()))(bp_), time.time() - t)
        ag.mean_dem = mean_dem_train
        rows.append(row)
        print("   adapt", s, w0, {k: round(v["cost"], 3) for k, v in row.items() if isinstance(v, dict)}, flush=True)
    return dict(rows=rows)


def job_k(name, smoke):
    F = frozen()
    K = int(name.split("_")[1])
    city = get_city("shanghai", smoke)
    cfg = city_cfg("shanghai", smoke, K=K)
    cfg.burst_pool = burst_pool_A(city.N)[0]
    ref = city_cfg("shanghai", smoke).K
    sim, wl = Simulator(city, cfg), Workload(city, cfg, seed=0, ref_K=ref)
    res, _ = run_core(city, cfg, sim, wl, 0, F, smoke, upd_scale=F["sweep_upd_scale"], tag=f"K={K} ",
                      methods=["Top-K", "K-means", "GA", "Plain-RL", "JointPlace", "GA+LP",
                               "GA+SA-static", "JointPlace+Search", "Joint SA"])
    return dict(K=K, res=res)


def job_scale(name, smoke):
    F = frozen()
    N = int(name.split("_")[1])
    K = max(3, N // 10) if not smoke else 4
    cfg = city_cfg("shanghai", smoke, K=K)
    city, cfg, sim, wl = setup("shanghai", smoke, cfg=cfg, n_sites=N)
    global N_TEST
    keep = N_TEST; N_TEST = min(N_TEST, 6)
    try:
        res, _ = run_core(city, cfg, sim, wl, 0, F, smoke, upd_scale=F["sweep_upd_scale"], tag=f"N={N} ",
                          methods=["Top-K", "K-means", "GA", "Plain-RL", "JointPlace", "GA-matched", "GA+LP",
                                   "GA+SA-static", "JointPlace+Search", "Joint SA"])
    finally:
        N_TEST = keep
    return dict(N=N, K=K, res=res)


# --------------------------------------------------------------- E6 exact (clairvoyant) optimum
def _subsets(mem):
    out = []
    for bits in range(1 << U):
        p = np.array([(bits >> u) & 1 for u in range(U)], dtype=bool)
        if (p * ITEM_MEM).sum() <= mem + 1e-9:
            out.append(p)
    return np.array(out)


def exact_joint(city, cfg, sim, eps):
    """Exact optimum of the JOINT problem (sites + per-slot placements) for K=2 on the given
    episodes, by enumeration of site sets and dynamic programming over slots.  The slot
    cost of every placement pair is computed by the simulator itself (same routing rule),
    so the optimum is exact for the simulated objective.  It is CLAIRVOYANT: placements
    are chosen knowing the demand of their slot, so it is a lower bound for any method
    that places from the previous slot's demand."""
    assert cfg.K == 2
    P = _subsets(cfg.mem_gb)                                       # (S, U)
    S = len(P)
    newgb = ((P[None, :, :] & ~P[:, None, :]) * ITEM_MEM).sum(-1)   # [prev, new] GB loaded
    best = (np.inf, None)
    t0 = time.time()
    for comb in itertools.combinations(range(city.N), 2):
        sites = np.array(comb)
        tot = 0.0
        for (dem, _, _) in eps:
            H = dem.shape[0] - 1
            V = None
            for t in range(1, H + 1):
                C = np.empty((S, S))
                for a in range(S):
                    for b in range(S):
                        m = sim.run_slot(sites, np.stack([P[a], P[b]]), dem[t])
                        C[a, b] = sim.slot_cost(m, 0.0)
                if V is None:
                    V = C.copy()                                    # no reload cost in slot 1
                else:
                    sw = cfg.delta_swap * newgb                     # (prev, new)
                    # T[p1, n2] = min_p2 V[p1, p2] + sw[p2, n2]
                    T = (V[:, :, None] + sw[None, :, :]).min(1)
                    # W[n1, n2] = min_p1 T[p1, n2] + sw[p1, n1]
                    W = (T[:, None, :] + sw[:, :, None]).min(0)
                    V = W + C
            tot += V.min() / H
        tot /= len(eps)
        if tot < best[0]:
            best = (tot, sites)
        print(f"   exact sites {comb}: {tot:.4f}  (best {best[0]:.4f}, {time.time() - t0:.0f}s)", flush=True)
    return dict(cost=float(best[0]), sites=[int(x) for x in best[1]], n_subsets=S, time_s=time.time() - t0)


def job_small(name, smoke):
    F = frozen()
    big = get_city("shanghai", smoke)
    c = int(np.argmax(big.base_demand.sum(0)))
    n = 8 if not smoke else 5
    idx = np.argsort(big.dist_km[c])[:n]
    city = big.subset(idx)
    cfg = city_cfg("shanghai", smoke, K=2, horizon=6 if not smoke else 2)
    sim, wl = Simulator(city, cfg), Workload(city, cfg, seed=0)
    global N_TEST
    keep = N_TEST; N_TEST = 2
    try:
        res, _ = run_core(city, cfg, sim, wl, 0, F, smoke, upd_scale=F["small_upd_scale"], tag="small ",
                          methods=["Top-K", "K-means", "GA", "Plain-RL", "JointPlace", "GA+LP",
                               "GA+SA-static", "JointPlace+Search", "Joint SA"])
        test = episodes(wl, "test", N_TEST, 12345)
    finally:
        N_TEST = keep
    rng = np.random.default_rng(0)
    ga_eps = [wl.episode(rng, "train") for _ in range(2)]
    md = train_mean_demand(city, wl)
    val_sel = episodes(wl, "val", 2, 888)
    best = None
    for k in PLACER_KINDS:
        pf = (lambda kk: (lambda x: base_placer(kk, city, x, cfg, md)))(k)
        s = B.exhaustive_sites(city, wl, cfg, sim, 2, rng, eps=ga_eps, placer_fn=pf)
        vc = evaluate(city, cfg, sim, val_sel, s, pf(s))["cost"]
        if best is None or vc < best[0]:
            best = (vc, k, s, pf)
    r = evaluate(city, cfg, sim, test, best[2], best[3](best[2]))
    r.update(placer=best[1])
    res["Exhaustive sites + best baseline placer"] = r
    ex = exact_joint(city, cfg, sim, test)
    return dict(res=res, exact=ex, n=n, K=2, H=cfg.horizon)


def calib_burst(smoke, F_burst, rates):
    """Share of demand that is burst-affected, on TRAIN episodes, for candidate rates."""
    out = {}
    for rate in rates:
        b = dict(F_burst, rate=rate)
        cfg = burst_cfg(smoke, dict(burst=b))
        city, cfg, sim, wl = setup("shanghai", smoke, cfg=cfg, slot_minutes=15)
        rng = np.random.default_rng(5)
        sh = []
        for _ in range(30):
            dem, bm, _ = wl.episode(rng, "train")
            tot = dem[1:].sum(); aff = (dem[1:].sum(-1) * (bm[1:] > 0)).sum()
            sh.append(aff / tot)
        out[rate] = float(np.mean(sh))
        print(f"burst rate {rate}: burst-affected demand share {out[rate]:.3f}", flush=True)
    return out


JOBS = dict(main=job_main, burst=job_burst, adapt=job_adapt, k=job_k, scale=job_scale, small=job_small)


def run_job(name, smoke):
    dirs()
    t0 = time.time()
    print(f"== job {name}", flush=True)
    out = JOBS[name.split("_")[0]](name, smoke)
    out["job_time_s"] = time.time() - t0
    save_job(name, out)
    print(f"== job {name} done in {(time.time() - t0) / 60:.1f} min", flush=True)


# ===================================================================== parallel launcher
def launch(workers, smoke, extra, only=None):
    import run_parallel as RP
    dirs()
    logs = os.path.join(RES, "logs")
    jobs = sorted(job_list(smoke), key=lambda j: -j[2])
    if only:
        jobs = [j for j in jobs if j[0] in only]
    done = {j for j, _, _ in jobs if os.path.exists(job_path(j))}
    pending = [j for j in jobs if j[0] not in done]
    running, failed, retries = {}, [], {}
    t0 = time.time(); last = 0.0; not_before = 0.0
    print(f"{len(pending)} jobs to run ({len(done)} already done), {workers} workers", flush=True)
    while pending or running:
        for n, (p, job) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            del running[n]
            st = f"[{(time.time() - t0) / 60:6.1f} min]"
            if rc == 0 and os.path.exists(job_path(n)):
                done.add(n); print(f"{st} DONE   {n}", flush=True)
            elif RP.memory_failure(os.path.join(logs, n + ".log"), rc) and retries.get(n, 0) < RP.MAX_RETRIES:
                retries[n] = retries.get(n, 0) + 1; pending.insert(0, job)
                not_before = time.time() + RP.OOM_BACKOFF_S
                print(f"{st} OOM    {n} -> requeued", flush=True)
            else:
                failed.append(n); print(f"{st} FAILED {n} (rc={rc})", flush=True)
        for j in [j for j in pending if any(d in failed for d in j[1])]:
            pending.remove(j); failed.append(j[0]); print(f"SKIPPED {j[0]}", flush=True)
        while len(running) < workers:
            ready = [j for j in pending if all(d in done for d in j[1])]
            if not ready:
                break
            need = RP.MIN_FREE_COMMIT_MB if running else RP.MIN_FREE_FIRST_MB
            if time.time() < not_before or RP.free_commit_mb() < need or (running and time.time() - last < 60):
                break
            job = ready[0]; pending.remove(job); last = time.time()
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
            log = open(os.path.join(logs, job[0] + ".log"), "w")
            running[job[0]] = (subprocess.Popen([sys.executable, os.path.join(HERE, "run_v2.py"), "--job", job[0]]
                                                + extra, stdout=log, stderr=subprocess.STDOUT, cwd=HERE, env=env), job)
            print(f"[{(time.time() - t0) / 60:6.1f} min] START  {job[0]}  (free {RP.free_commit_mb():.0f} MB)", flush=True)
        time.sleep(5)
    print(f"all jobs finished in {(time.time() - t0) / 60:.1f} min; failed: {failed}", flush=True)
    print("ALL DONE" if not failed else f"FINISHED WITH PROBLEMS {failed}", flush=True)


# ===================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--dev"); ap.add_argument("--kw", default="{}")
    ap.add_argument("--dev_base", action="store_true")
    ap.add_argument("--dev_hybrid", action="store_true")
    ap.add_argument("--dev_sa")
    ap.add_argument("--city", default="shanghai")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--updates", type=int, default=300)
    ap.add_argument("--freeze")
    ap.add_argument("--job"); ap.add_argument("--list", action="store_true")
    ap.add_argument("--launch", action="store_true"); ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", default="")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--calib_burst")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(max(1, a.threads))
    if a.smoke:
        set_smoke()
    dirs()
    extra = ["--smoke"] if a.smoke else []
    if a.dev:
        run_dev(a.dev, json.loads(a.kw), a.seed, a.updates, a.smoke, a.city)
    elif a.dev_base:
        run_dev_base(a.seed, a.smoke, a.city)
    elif a.dev_sa:
        run_dev_sa(a.dev_sa, json.loads(a.kw), a.seed, a.smoke, a.city)
    elif a.dev_hybrid:
        run_dev_hybrid(a.seed, json.loads(a.kw), a.updates, a.smoke, a.city)
    elif a.freeze:
        if os.path.exists(FROZEN):
            raise SystemExit("already frozen: " + FROZEN)
        cfg = json.loads(open(a.freeze).read() if os.path.exists(a.freeze) else a.freeze)
        cfg["frozen_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        json.dump(cfg, open(FROZEN, "w"), indent=1)
        print("frozen ->", FROZEN)
    elif a.list:
        for j in job_list(a.smoke):
            print(j)
    elif a.job:
        run_job(a.job, a.smoke)
    elif a.launch:
        launch(a.workers, a.smoke, extra, only=set(a.only.split(",")) if a.only else None)
    elif a.calib_burst:
        b = json.loads(a.calib_burst)
        calib_burst(a.smoke, b, b.pop("rates"))
    elif a.report:
        import report_v2
        report_v2.report(RES, FIG, job_list(a.smoke), smoke=a.smoke)


if __name__ == "__main__":
    main()
