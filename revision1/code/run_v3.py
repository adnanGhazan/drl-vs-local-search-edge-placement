"""
run_v3.py - experiment protocol after the supervisor review (paper v3).

INSTANCES
  shanghai    development instance (Shanghai-A, the 200 busiest stations): TRAIN + VALIDATION only.
              Its test part (the old test window) is never evaluated in v3 (dev functions refuse).
  shanghai_b  fresh test instance (stations ranked 201-400, never used in development)
  milan       fresh test instance (Telecom Italia Milan, 4-24 Nov 2013, 196 zones)
  eua         appendix only (synthetic diurnal profile)

PROTOCOL
  * Chronological split 60/15/25 of every trace.  Training, fitting and search-fitness episodes come
    from TRAIN; early stopping uses VAL_ES, every baseline's placer choice VAL_SEL (both validation).
  * Development (dev_*) runs on Shanghai-A validation only.  Final jobs refuse to run unless
    results_v3/FROZEN_CONFIG_v3.json exists, and they never touch Shanghai-A.
  * Same 4 fitness episodes for every search method (comment 26).
  * Budget B = simulations used to train JointPlace-PPO (training + checkpoint selection).  Methods
    matched to 2B: GA (40 generations x 30 x 4 episodes), Joint SA, GA+SA-static (GA with B, SA with
    B), GA+LP, GA-warm (policy B + GA B), JointPlace-PPO + search, the two hybrids.  Matched to B: GA-B,
    the three non-learned controls (search only) and the policy without search.

    python run_v3.py --dev NAME --kw '{...}' --seed 0          variant on validation (Shanghai-A)
    python run_v3.py --dev_core --seed 0 --kw '{...}'          all methods on validation (diagnostics)
    python run_v3.py --dev_budget --seed 0 --kw '{...}'        budget curve on validation (comment 24)
    python run_v3.py --freeze cfg.json ; --launch --workers 3 ; --report
"""
import argparse
import copy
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

import baselines as B                                       # noqa: E402
import search as SR                                         # noqa: E402
from data import load_city                                  # noqa: E402
from drl import JointPlacePPO                               # noqa: E402
from env import (ITEM_MEM, R, U, Config, Simulator, Workload, coverage_repair,  # noqa: E402
                 greedy_model_placement, run_episode)

RES = os.path.join(ROOT, "paper", "results_v3")
FIG = os.path.join(ROOT, "paper", "figures_v3")
FROZEN = os.path.join(RES, "FROZEN_CONFIG_v3.json")
N_VAL_SEL, N_VAL_DIAG, N_TEST = 12, 12, 20
SMOKE = False


def set_smoke():
    global RES, FIG, FROZEN, N_VAL_SEL, N_VAL_DIAG, N_TEST, SMOKE
    RES = os.path.join(ROOT, "paper", "smoke_v3")
    FIG = os.path.join(RES, "figures")
    FROZEN = os.path.join(RES, "FROZEN_CONFIG_v3.json")
    N_VAL_SEL, N_VAL_DIAG, N_TEST, SMOKE = 2, 2, 3, True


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
    perm = np.random.default_rng(2024).permutation(N)
    return np.sort(perm[: N // 2]), np.sort(perm[N // 2:])


def get_city(name, smoke, n_sites=None, slot_minutes=60):
    if smoke:
        c = load_city("synthetic", n_sites=n_sites or 40, n_days=10)
        c.name = name
        return c
    if name == "eua":
        return load_city("eua")
    if name == "milan":
        return load_city("milan")
    if name == "shanghai_b":
        return load_city("shanghai", n_sites=n_sites or 200, slot_minutes=slot_minutes, rank_offset=200)
    return load_city("shanghai", n_sites=n_sites or 200, slot_minutes=slot_minutes)


def city_cfg(name, smoke, **over):
    kw = dict(K=15 if name == "eua" else 20)
    if smoke:
        kw.update(K=5, horizon=6)
    kw.update(over)
    return make_cfg(**kw)


def episodes(wl, part, n, seed, horizon=None):
    rng = np.random.default_rng(seed)
    return [wl.episode(rng, part, horizon=horizon) for _ in range(n)]


def setup(name, smoke, cfg=None, n_sites=None, slot_minutes=60):
    city = get_city(name, smoke, n_sites=n_sites, slot_minutes=slot_minutes)
    cfg = cfg or city_cfg(name, smoke)
    if name != "eua" and cfg.burst_pool is None:
        cfg.burst_pool = burst_pool_A(city.N)[0]
    sim = Simulator(city, cfg)
    wl = Workload(city, cfg, seed=0)
    return city, cfg, sim, wl


def evaluate(city, cfg, sim, eps, sites, placer, collect=False):
    t0 = time.time()
    chg = [0, 0]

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
    r["per_type_lat"] = (pt[:, 1] / np.maximum(pt[:, 0], 1e-12)).tolist()
    r["per_type_cloud"] = (pt[:, 2] / np.maximum(pt[:, 0], 1e-12)).tolist()      # comment 16
    r["per_type_share"] = (pt[:, 0] / max(pt[:, 0].sum(), 1e-12)).tolist()
    r["sites"] = [int(x) for x in sites]
    if collect:
        lw = np.array([x for o in outs for x in o["lat_w"]])
        o = np.argsort(lw[:, 0]); x, w = lw[o, 0], np.cumsum(lw[o, 1]) / lw[:, 1].sum()
        r["p95"] = float(x[min(np.searchsorted(w, 0.95), len(x) - 1)])
        q = np.linspace(0, 1, 101)
        r["cdf_q"] = np.interp(q, w, x).tolist()
    return r


def spread_km(city, sites):
    D = city.dist_km[np.ix_(sites, sites)] + np.eye(len(sites)) * 1e9
    return float(D.min(1).mean())


AGENT_ONLY = ("updates", "patience", "eval_every", "eps_per_update", "n_val_es")


def make_agent(city, wl, sim, cfg, seed, kw):
    kw = {k: v for k, v in dict(kw).items() if k not in AGENT_ONLY}
    ag = JointPlacePPO(city, wl, sim, cfg, seed=seed, **kw)
    ag.ctor_kw = dict(kw)
    return ag


def train_agent(ag, tr, val_es, verbose=True):
    ag.train(n_updates=tr["updates"], eps_per_update=tr.get("eps_per_update", 8),
             val_eps=val_es, eval_every=tr.get("eval_every", 25), patience=tr.get("patience"),
             verbose=verbose, log_every=25)
    return ag


def train_mean_demand(wl):
    return wl.mean_demand(0, wl.split)


def base_placer(kind, city, sites, cfg, mean_dem):
    if kind == "static":
        return B.static_greedy_placer(city, sites, cfg, mean_dem)
    return B.greedy_placer(city, sites, cfg)


PLACER_KINDS = ("greedy", "static")
LEARNED = ("Plain-RL", "JointPlace", "JointPlace-W", "Joint-MLP", "Joint w/o traffic")
SEARCHED = {"JointPlace+Search": "JointPlace", "Plain-RL+Search": "Plain-RL",
            "Joint-MLP+Search": "Joint-MLP", "Joint w/o traffic+Search": "Joint w/o traffic",
            "JointPlace-W+Search": "JointPlace-W"}
E1_METHODS = ["Random", "Top-K", "K-means", "GA", "GA-B", "Plain-RL", "JointPlace", "GA+LP", "GA-warm",
              "GA+SA-static", "JointPlace+Search", "Plain-RL+Search", "Joint SA",
              "JointPlace-W", "JointPlace-W+Search",
              "Untrained+Search", "DemandRandom+Search", "TopKPerturb+Search",
              "Sample+JointSA", "JointSA-from-policy"]
TOP3 = ["JointPlace", "JointPlace+Search", "Joint SA", "GA+SA-static", "GA"]


def infer_time(ag):
    t = time.perf_counter()
    s = ag.choose_sites()
    ag.placer(s)(1, ag.mean_dem, None, np.zeros(len(s)), 0.0)
    return time.perf_counter() - t


def fit_learned(city, wl, sim, cfg, seed, F, which, val_es, upd_scale=1.0, inner="greedy"):
    kw = dict(F["agent"])
    if which == "plain":
        kw = {k: v for k, v in kw.items() if k in F.get("plain_keys", [])}
        kw["mode"] = "sites_only"
        kw["inner"] = inner
    elif which == "mlp":
        kw["graph"] = False
    elif which == "noalpha":
        kw["train_alpha"] = 0.0
    elif which == "improved":                       # comments 21, 22: varying windows + more site sets
        kw.update(F.get("agent_improved", {}))
    tr = dict(F["train"])
    tr["updates"] = max(10, int(tr["updates"] * upd_scale))
    ag = make_agent(city, wl, sim, cfg, seed, kw)
    train_agent(ag, tr, val_es)
    return ag


def perturb_topk(city, wl, K, rng, n):
    """Top-K first, then random perturbations: 1-5 sites replaced by one of their 7 nearest
    unused sites or by a demand-weighted random unused site (comment 8 control)."""
    top = B.topk_sites(city, wl, K)
    tot = city.base_demand[:wl.split].sum(0); pw = tot / tot.sum()
    out = [top]
    for _ in range(n - 1):
        st = top.copy()
        for _ in range(int(rng.integers(1, 6))):
            j = rng.integers(K)
            if rng.random() < 0.7:
                cand = [x for x in np.argsort(city.dist_km[st[j]], kind="stable")[1:8] if x not in st]
            else:
                cand = [x for x in rng.choice(city.N, 10, replace=False, p=pw) if x not in st]
            if cand:
                st[j] = rng.choice(cand)
        out.append(np.sort(st))
    return out


# ===================================================================== core (all methods, one seed)
def run_core(city, cfg, sim, wl, seed, F, smoke, methods="all", upd_scale=1.0, collect=False, tag="",
             eval_eps=None, keep_agents=False):
    """Fit every method on TRAIN (+ validation for early stopping and placer choice) and evaluate it
    on eval_eps (default: the TEST episodes of this instance)."""
    test = eval_eps if eval_eps is not None else episodes(wl, "test", N_TEST, 12345)
    n_val_es = F["train"].get("n_val_es", 6) if not smoke else 2
    val_es = episodes(wl, "val", n_val_es, 777)
    val_sel = episodes(wl, "val", N_VAL_SEL, 888)
    md = train_mean_demand(wl)
    rng = np.random.default_rng(seed)
    kinds = {}
    K = cfg.K
    res, agents = {}, {}
    gp = F["ga"]
    gens = 3 if smoke else gp["gens"]
    re_ = np.random.default_rng([seed, 77])
    srch_eps = [wl.episode(re_, "train") for _ in range(F.get("fitness_eps", 4))]   # comment 26
    want = (lambda n: True) if methods == "all" else (lambda n: n in methods)
    torch_seed = lambda k: __import__("torch").manual_seed(3000 + 10 * seed + k)

    def ev(name, sites, placer, fit_time, n_sims, extra=None):
        r = evaluate(city, cfg, sim, test, sites, placer, collect=collect)
        r.update(fit_time_s=fit_time, n_sims=int(n_sims), spread_km=spread_km(city, np.asarray(sites)))
        if extra:
            r.update(extra)
        res[name] = r
        print(f"   {tag}{name:20s} cost={r['cost']:.4f} lat={r['lat']:.1f} sla={r['sla']:.3f} "
              f"cloud={r['cloud']:.3f} sims={n_sims} t={fit_time:.0f}s", flush=True)

    def vcost(sites, placer):
        return evaluate(city, cfg, sim, val_sel, sites, placer)["cost"]

    def pick(name, runs):
        vb = {k: vcost(r[0], r[1]) for k, r in runs.items()}
        k = min(vb, key=vb.get)
        s, pl, ft, ns, ex = runs[k]
        ex = dict(ex or {})
        ex.update(placer=k, val_by_placer=vb)
        kinds[name] = k
        ev(name, s, pl, ft, ns, ex)
        return k

    def fixed_sites(name, s, ft=0.0):
        pick(name, {k: (s, base_placer(k, city, s, cfg, md), ft, 0, None) for k in PLACER_KINDS})

    def ga_run(kind, seed_k, **kw):
        t = time.time(); cnt = [0]
        s, h = B.ga_sites(city, wl, cfg, sim, K, np.random.default_rng([seed, seed_k]), pop=gp["pop"],
                          counter=cnt, eps=srch_eps, placer_fn=lambda x: base_placer(kind, city, x, cfg, md), **kw)
        return s, base_placer(kind, city, s, cfg, md), time.time() - t, cnt[0], dict(hist=h)

    static = lambda b: (lambda *a, **k: b.copy())
    if want("Random"):
        fixed_sites("Random", B.random_sites(city, K, rng))
    if want("Top-K"):
        fixed_sites("Top-K", B.topk_sites(city, wl, K))
    if want("K-means"):
        t = time.time(); s = B.kmeans_sites(city, wl, K, seed)
        fixed_sites("K-means", s, time.time() - t)
    if want("GA"):
        pick("GA", {k: ga_run(k, 1, gens=gens) for k in PLACER_KINDS})
    if want("Plain-RL") or want("Plain-RL+Search"):
        runs, ags = {}, {}
        for k in PLACER_KINDS:
            ag = fit_learned(city, wl, sim, cfg, seed, F, "plain", val_es, upd_scale, inner=k)
            s = ag.choose_sites()
            runs[k] = (s, ag.placer(s), ag.train_time, ag.n_sims + ag.n_val_sims,
                       dict(val_log=ag.val_log, updates_done=ag.updates_done, infer_s=infer_time(ag),
                            one_time_s=ag.train_time, per_use_s=0.0))
            ags[k] = ag
        k = pick("Plain-RL", runs)
        agents["Plain-RL"] = ags[k]
    jp_sims = None
    learned_needed = any(want(n) for n in ("JointPlace", "JointPlace+Search", "GA-B", "GA+LP", "GA-warm",
                                           "GA+SA-static", "Joint SA", "Untrained+Search",
                                           "DemandRandom+Search", "TopKPerturb+Search", "Sample+JointSA",
                                           "JointSA-from-policy"))
    if learned_needed:
        ag = fit_learned(city, wl, sim, cfg, seed, F, "joint", val_es, upd_scale)
        jp_sims = int(ag.n_sims + ag.n_val_sims)
        s = ag.choose_sites()
        ex = dict(val_log=ag.val_log, updates_done=ag.updates_done, infer_s=infer_time(ag),
                  one_time_s=ag.train_time, per_use_s=0.0)
        if getattr(ag, "ckpts", None):                       # comment 22: every evaluated checkpoint on test
            live = copy.deepcopy(ag.pi.state_dict()); ck = []
            for (u, vc, st) in ag.ckpts:
                ag.pi.load_state_dict(st); s_ = ag.choose_sites()
                ck.append(dict(update=u, val=vc, test=evaluate(city, cfg, sim, test, s_, ag.placer(s_))["cost"]))
            ag.pi.load_state_dict(live)
            ex["ckpt_eval"] = ck
        if want("JointPlace"):
            ev("JointPlace", s, ag.placer(s), ag.train_time, jp_sims, ex)
        agents["JointPlace"] = ag
    if want("JointPlace-W") or want("JointPlace-W+Search"):
        aw = fit_learned(city, wl, sim, cfg, seed, F, "improved", val_es, upd_scale)
        sw = aw.choose_sites()
        exw = dict(val_log=aw.val_log, updates_done=aw.updates_done, infer_s=infer_time(aw),
                   one_time_s=aw.train_time, per_use_s=0.0, kw=F.get("agent_improved", {}))
        if getattr(aw, "ckpts", None):
            live = copy.deepcopy(aw.pi.state_dict()); ck = []
            for (u, vc, st) in aw.ckpts:
                aw.pi.load_state_dict(st); s_ = aw.choose_sites()
                ck.append(dict(update=u, val=vc, test=evaluate(city, cfg, sim, test, s_, aw.placer(s_))["cost"]))
            aw.pi.load_state_dict(live)
            exw["ckpt_eval"] = ck
        ev("JointPlace-W", sw, aw.placer(sw), aw.train_time, aw.n_sims + aw.n_val_sims, exw)
        agents["JointPlace-W"] = aw
    if jp_sims is not None:
        Bud = jp_sims
        if want("GA-B"):
            pick("GA-B", {k: ga_run(k, 2, budget_sims=Bud) for k in PLACER_KINDS})
        if want("GA+LP"):
            lkw = dict(F["agent"]); lkw.update(mode="joint", site_sampler="demand")
            for k_ in ("site_window", "site_sets", "train_h", "site_credit", "keep_ckpts"):
                lkw.pop(k_, None)
            ltr = dict(F["train"]); ltr["updates"] = max(10, int(F.get("lp_updates", 100) * upd_scale))
            ltr.pop("patience", None)
            lp = make_agent(city, wl, sim, cfg, seed, lkw)
            train_agent(lp, ltr, val_es)
            lp_sims = lp.n_sims + lp.n_val_sims
            t = time.time(); cnt = [lp_sims]
            s, h = B.ga_sites(city, wl, cfg, sim, K, np.random.default_rng([seed, 4]), pop=gp["pop"],
                              counter=cnt, eps=srch_eps, placer_fn=lp.placer, budget_sims=2 * Bud)
            st = time.time() - t
            ev("GA+LP", s, lp.placer(s), st + lp.train_time, cnt[0],
               dict(one_time_s=lp.train_time, per_use_s=st, lp_sims=lp_sims))
            agents["LP"] = lp
        if want("GA-warm"):
            init = ag.sample_site_sets(gp["pop"])
            runs = {}
            for k in PLACER_KINDS:
                s, pl, ft, ns, ex2 = ga_run(k, 3, init_pop=init, budget_sims=Bud)
                ex2.update(one_time_s=ag.train_time, per_use_s=ft)
                runs[k] = (s, pl, ft + ag.train_time, ns + Bud, ex2)
            pick("GA-warm", runs)
        if want("GA+SA-static"):
            # GA with budget B (placer chosen on validation), then SA over a static placement with B
            k_runs = {k: ga_run(k, 5, budget_sims=Bud) for k in PLACER_KINDS}
            vb = {k: vcost(r[0], r[1]) for k, r in k_runs.items()}
            kk = min(vb, key=vb.get); sg, _, gt, gs, _ = k_runs[kk]
            rs = np.random.default_rng([seed, 5]); t = time.time(); cnt = [0]
            best, hist = B.sa_static_placement(city, cfg, sim, sg, srch_eps, greedy_model_placement(city, sg, md, cfg),
                                               Bud, rs, counter=cnt)
            st = time.time() - t
            ev("GA+SA-static", sg, static(best), st + gt, cnt[0] + gs,
               dict(ga_placer=kk, one_time_s=0.0, per_use_s=st + gt))
    # ---- searches (budget B each; the learned ones add their training B)
    import torch
    for k_, (nm, base) in enumerate(SEARCHED.items()):
        if not want(nm) or base not in agents:
            continue
        a_ = agents[base]
        tr_sims = int(a_.n_sims + a_.n_val_sims)
        bud = int(jp_sims) if jp_sims is not None else tr_sims
        torch_seed(k_)
        t = time.time()
        s_, p_, n_ = SR.policy_search(a_, city, cfg, sim, srch_eps, bud, np.random.default_rng([seed, 60 + k_]))
        st = time.time() - t
        ev(nm, s_, static(p_), a_.train_time + st, tr_sims + n_,
           dict(train_sims=tr_sims, search_sims=n_, one_time_s=a_.train_time, per_use_s=st))
    if jp_sims is not None:
        Bud = jp_sims
        st0 = B.topk_sites(city, wl, K)
        if want("Joint SA"):
            t = time.time(); cnt = [0]
            bs_, bp_, h_ = SR.sa_joint(city, cfg, sim, srch_eps, st0, greedy_model_placement(city, st0, md, cfg),
                                       2 * Bud, np.random.default_rng([seed, 9]), counter=cnt, split=wl.split)
            st = time.time() - t
            ev("Joint SA", bs_, static(bp_), st, cnt[0], dict(one_time_s=0.0, per_use_s=st))
        # comment 8 controls: same search, non-learned proposals, budget B
        if want("Untrained+Search"):
            kw0 = {k: v for k, v in dict(F["agent"]).items() if k not in AGENT_ONLY}
            ua = JointPlacePPO(city, wl, sim, cfg, seed=seed, **kw0)        # random initialisation, no training
            torch_seed(20); t = time.time()
            s_, p_, n_ = SR.policy_search(ua, city, cfg, sim, srch_eps, Bud, np.random.default_rng([seed, 61]))
            st = time.time() - t
            ev("Untrained+Search", s_, static(p_), st, n_, dict(one_time_s=0.0, per_use_s=st))
        sp = lambda x: B.static_greedy_placer(city, x, cfg, md)
        sp0 = lambda x: greedy_model_placement(city, x, md, cfg)
        if want("DemandRandom+Search"):
            tot = city.base_demand[:wl.split].sum(0); pw = tot / tot.sum()
            r2 = np.random.default_rng([seed, 62])
            prop = lambda n: [np.sort(r2.choice(city.N, K, replace=False, p=pw)) for _ in range(n)]
            t = time.time()
            s_, p_, n_ = SR.proposal_search(prop, sp, sp0, city, cfg, sim, srch_eps, Bud, np.random.default_rng([seed, 63]))
            st = time.time() - t
            ev("DemandRandom+Search", s_, static(p_), st, n_, dict(one_time_s=0.0, per_use_s=st))
        if want("TopKPerturb+Search"):
            r3 = np.random.default_rng([seed, 64])
            prop = lambda n: perturb_topk(city, wl, K, r3, n)
            t = time.time()
            s_, p_, n_ = SR.proposal_search(prop, sp, sp0, city, cfg, sim, srch_eps, Bud, np.random.default_rng([seed, 65]))
            st = time.time() - t
            ev("TopKPerturb+Search", s_, static(p_), st, n_, dict(one_time_s=0.0, per_use_s=st))
        # comment 23 hybrids (policy + joint SA), search budget B, total 2B
        if want("Sample+JointSA") and "JointPlace" in agents:
            torch_seed(30); t = time.time()
            s_, p_, n_ = SR.sample_then_joint_sa(agents["JointPlace"], city, cfg, sim, srch_eps, Bud,
                                                  np.random.default_rng([seed, 66]), wl.split)
            st = time.time() - t
            ev("Sample+JointSA", s_, static(p_), ag.train_time + st, Bud + n_,
               dict(one_time_s=ag.train_time, per_use_s=st))
        if want("JointSA-from-policy") and "JointPlace" in agents:
            a_ = agents["JointPlace"]; s0 = a_.choose_sites()
            p0 = SR.policy_static_placement(city, cfg, a_, s0, srch_eps)
            t = time.time(); cnt = [0]
            s_, p_, _ = SR.sa_joint(city, cfg, sim, srch_eps, s0, p0, Bud, np.random.default_rng([seed, 67]),
                                    counter=cnt, split=wl.split)
            st = time.time() - t
            ev("JointSA-from-policy", s_, static(p_), a_.train_time + st, Bud + cnt[0],
               dict(one_time_s=a_.train_time, per_use_s=st))
    for nm, which in (("Joint-MLP", "mlp"), ("Joint w/o traffic", "noalpha")):
        if want(nm) or want(nm + "+Search"):
            a2 = fit_learned(city, wl, sim, cfg, seed, F, which, val_es, upd_scale)
            s = a2.choose_sites()
            ev(nm, s, a2.placer(s), a2.train_time, a2.n_sims + a2.n_val_sims,
               dict(val_log=a2.val_log, updates_done=a2.updates_done, one_time_s=a2.train_time, per_use_s=0.0))
            if want(nm + "+Search"):
                torch_seed(40); t = time.time()
                s_, p_, n_ = SR.policy_search(a2, city, cfg, sim, srch_eps, a2.n_sims + a2.n_val_sims,
                                              np.random.default_rng([seed, 70]))
                st = time.time() - t
                ev(nm + "+Search", s_, static(p_), a2.train_time + st, a2.n_sims + a2.n_val_sims + n_,
                   dict(one_time_s=a2.train_time, per_use_s=st))
    for n, r in res.items():
        if "one_time_s" not in r:
            r["one_time_s"], r["per_use_s"] = 0.0, r["fit_time_s"]
    res["_placer_choice"] = kinds
    res["_budget_B"] = jp_sims
    return res, agents


def strip_agent(ag):
    return dict(state=ag.pi.state_dict(), kw=dict(getattr(ag, "ctor_kw", {})),
                train_time_s=float(getattr(ag, "train_time", 0.0)), sims=int(ag.n_sims + ag.n_val_sims))


# ===================================================================== DEV (validation only, Shanghai-A)
def dev_city(smoke):
    return setup("shanghai", smoke)


def run_dev(name, kw, seed, smoke):
    """One learned variant, trained on TRAIN, early-stopped on VAL_ES, scored on VAL_SEL."""
    dirs()
    city, cfg, sim, wl = dev_city(smoke)
    kw = dict(kw)
    n_val_es = kw.pop("n_val_es", 6) if not smoke else 2
    tr = dict(updates=kw.pop("updates", 300) if not smoke else 4, eval_every=kw.pop("eval_every", 25) if not smoke else 2,
              patience=kw.pop("patience", None))
    val_es = episodes(wl, "val", n_val_es, 777)
    val_sel = episodes(wl, "val", N_VAL_SEL, 888)
    ag = make_agent(city, wl, sim, cfg, seed, kw)
    t = time.time(); train_agent(ag, tr, val_es)
    s = ag.choose_sites()
    r = evaluate(city, cfg, sim, val_sel, s, ag.placer(s))
    r.update(name=name, kw=kw, n_val_es=n_val_es, seed=seed, updates_done=ag.updates_done, n_sims=ag.n_sims,
             n_val_sims=ag.n_val_sims, train_time_s=time.time() - t, best_val_es=ag.best_val,
             val_log=ag.val_log, train_log=ag.train_log, spread_km=spread_km(city, s))
    import torch
    os.makedirs(os.path.join(RES, "dev", "models"), exist_ok=True)
    torch.save(dict(state=ag.pi.state_dict(), kw=kw, seed=seed), os.path.join(RES, "dev", "models", f"{name}_s{seed}.pt"))
    json.dump(r, open(os.path.join(RES, "dev", f"{name}_s{seed}.json"), "w"), indent=1)
    print(f"DEV {name} s{seed}: VAL_SEL cost {r['cost']:.4f} lat {r['lat']:.1f} sla {r['sla']:.3f} "
          f"cloud {r['cloud']:.3f} updates {ag.updates_done} {r['train_time_s']:.0f}s", flush=True)


def dev_F(kw):
    """A provisional frozen config for development runs (validation only)."""
    kw = dict(kw)
    imp = kw.pop("improved", {})
    F = dict(agent={k: v for k, v in kw.items() if k not in AGENT_ONLY}, agent_improved=imp,
             train=dict(updates=kw.get("updates", 300), eval_every=kw.get("eval_every", 25),
                        n_val_es=kw.get("n_val_es", 6)),
             ga=dict(pop=30, gens=40), lp_updates=100, fitness_eps=kw.get("fitness_eps", 4))
    return F


def run_dev_core(seed, kw, smoke, methods=None, tag="core", over=None):
    """All methods on Shanghai-A, evaluated on VAL_DIAG validation episodes (comments 8, 23, 26).
    over: simulator overrides (e.g. a CLOUD case) for validation sensitivity runs."""
    dirs()
    if over:
        city, cfg, sim, wl = setup("shanghai", smoke, cfg=city_cfg("shanghai", smoke, **over))
    else:
        city, cfg, sim, wl = dev_city(smoke)
    F = dev_F(kw)
    if smoke:
        F["train"].update(updates=4, eval_every=2)
    diag = episodes(wl, "val", N_VAL_DIAG, 999)
    ms = methods or E1_METHODS
    t0 = time.time()
    res, _ = run_core(city, cfg, sim, wl, seed, F, smoke, methods=ms, eval_eps=diag, tag=f"dev s{seed} ")
    if methods is None:      # comment 26: GA with 2 instead of 4 fitness episodes (v2 setting)
        F2 = dict(F, fitness_eps=2)
        r2, _ = run_core(city, cfg, sim, wl, seed, F2, smoke, methods=["GA"], eval_eps=diag, tag=f"dev s{seed} 2ep ")
        res["GA (2 fitness episodes)"] = r2["GA"]
    out = dict(res=res, kw=kw, seed=seed, over=over or {}, time_s=time.time() - t0)
    pickle.dump(out, open(os.path.join(RES, "dev", f"DEVCORE_{tag}_s{seed}.pkl"), "wb"))
    print(f"DEVCORE {tag} s{seed} done in {(time.time() - t0) / 60:.1f} min", flush=True)


def budget_curve(city, cfg, sim, wl, seed, F, smoke, eval_eps, mults, ag=None, tag=""):
    """Comment 24: cost against TOTAL simulation budget X = m*B for Joint SA, GA+SA-static
    (GA X/2 + SA X/2) and JointPlace-PPO + search (training B + search X - B, for X > B)."""
    md = train_mean_demand(wl)
    re_ = np.random.default_rng([seed, 77])
    srch_eps = [wl.episode(re_, "train") for _ in range(F.get("fitness_eps", 4))]
    val_sel = episodes(wl, "val", N_VAL_SEL, 888)
    n_val_es = F["train"].get("n_val_es", 6) if not smoke else 2
    if ag is None:
        ag = fit_learned(city, wl, sim, cfg, seed, F, "joint", episodes(wl, "val", n_val_es, 777))
    Bud = int(ag.n_sims + ag.n_val_sims)
    st0 = B.topk_sites(city, wl, cfg.K)
    out = dict(B=Bud, mults=list(mults), rows=[])
    import torch
    for m in mults:
        X = int(m * Bud); row = dict(mult=m, X=X)
        t = time.time()
        bs_, bp_, _ = SR.sa_joint(city, cfg, sim, srch_eps, st0, greedy_model_placement(city, st0, md, cfg), X,
                                  np.random.default_rng([seed, 9]), split=wl.split)
        row["Joint SA"] = dict(cost=evaluate(city, cfg, sim, eval_eps, bs_, lambda *a, **k: bp_.copy())["cost"],
                               time_s=time.time() - t)
        t = time.time()
        runs = {}
        for k in PLACER_KINDS:
            cnt = [0]
            s, _ = B.ga_sites(city, wl, cfg, sim, cfg.K, np.random.default_rng([seed, 5]), pop=F["ga"]["pop"],
                              counter=cnt, eps=srch_eps, budget_sims=X // 2,
                              placer_fn=lambda x, k=k: base_placer(k, city, x, cfg, md))
            runs[k] = (s, cnt[0])
        vb = {k: evaluate(city, cfg, sim, val_sel, runs[k][0], base_placer(k, city, runs[k][0], cfg, md))["cost"]
              for k in runs}
        sg, used = runs[min(vb, key=vb.get)]
        best, _ = B.sa_static_placement(city, cfg, sim, sg, srch_eps, greedy_model_placement(city, sg, md, cfg),
                                        X - used, np.random.default_rng([seed, 5]))
        row["GA+SA-static"] = dict(cost=evaluate(city, cfg, sim, eval_eps, sg, lambda *a, **k: best.copy())["cost"],
                                   time_s=time.time() - t)
        if X > Bud:
            torch.manual_seed(3000 + 10 * seed); t = time.time()
            s_, p_, _ = SR.policy_search(ag, city, cfg, sim, srch_eps, X - Bud, np.random.default_rng([seed, 60]))
            row["JointPlace+Search"] = dict(cost=evaluate(city, cfg, sim, eval_eps, s_, lambda *a, **k: p_.copy())["cost"],
                                            time_s=time.time() - t)
        out["rows"].append(row)
        print(f"   {tag}budget x{m}: " + ", ".join(f"{k} {v['cost']:.4f}" for k, v in row.items() if isinstance(v, dict)),
              flush=True)
    return out


def run_dev_budget(seed, kw, smoke):
    dirs()
    city, cfg, sim, wl = dev_city(smoke)
    F = dev_F(kw)
    if smoke:
        F["train"].update(updates=4, eval_every=2)
    diag = episodes(wl, "val", N_VAL_DIAG, 999)
    mults = [0.25, 0.5, 1, 2, 4, 8, 16] if not smoke else [0.5, 2]
    out = budget_curve(city, cfg, sim, wl, seed, F, smoke, diag, mults, tag=f"dev s{seed} ")
    pickle.dump(out, open(os.path.join(RES, "dev", f"DEVBUDGET_s{seed}.pkl"), "wb"))


# ===================================================================== FINAL jobs (frozen config)
def frozen():
    if not os.path.exists(FROZEN):
        raise SystemExit("FROZEN_CONFIG_v3.json missing: final jobs refuse to run before the configuration is frozen.")
    return json.load(open(FROZEN))


def job_list(smoke):
    F = json.load(open(FROZEN)) if os.path.exists(FROZEN) else {}
    S = F.get("seeds", {})
    n_main = S.get("e1_shanghai_b", 20) if not smoke else 1
    n_milan = S.get("e1_milan", 10) if not smoke else 1
    n_app = S.get("appendix", 3) if not smoke else 1
    n_sens = S.get("sensitivity", 5) if not smoke else 1
    j = []
    for s in range(n_main):
        j.append((f"main_shanghaib_{s}_core", [], 16))
        j.append((f"main_shanghaib_{s}_mlp", [], 5))
        j.append((f"main_shanghaib_{s}_noalpha", [], 5))
    for s in range(n_milan):
        j.append((f"main_milan_{s}_core", [], 14))
    for s in range(n_app):
        j.append((f"main_eua_{s}_core", [], 10))
        j.append((f"burst_{s}", [], 9))
        j.append((f"adapt_{s}", [f"main_shanghaib_{s}_core"], 4))
        j.append((f"budget_{s}", [f"main_shanghaib_{s}_core"], 40))     # ~12 h each (measured on validation): start early
        for K in ([10, 30] if not smoke else [3]):
            j.append((f"k_{K}_{s}", [], 4 + K / 10))
        for N in ([100, 400] if not smoke else [30]):
            j.append((f"scale_{N}_{s}", [], 3 + N / 50))
    for s in range(n_sens):
        for w in (["W1", "W2", "W3"] if not smoke else ["W1"]):
            j.append((f"weights_{w}_{s}", [], 5))
        for kk in (["lo", "hi"] if not smoke else ["lo"]):
            j.append((f"kappa_{kk}_{s}", [], 5))
        for cc in (["price", "a100"] if not smoke else ["a100"]):
            j.append((f"cloud_{cc}_{s}", [], 5))
    for i in range(10 if not smoke else 1):
        j.append((f"exact_{i}", [], 3))
    j.append(("retime_shanghaib_0", [], 0))          # run last, alone (comment 37)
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


CITY_OF = {"shanghaib": "shanghai_b", "milan": "milan", "eua": "eua"}


def job_main(name, smoke):
    F = frozen()
    _, c, s, part = name.split("_")
    s = int(s)
    city, cfg, sim, wl = setup(CITY_OF[c], smoke)
    if part == "core":
        ms, w = E1_METHODS, F.get("jointplace_w")       # optional: JointPlace-W only on some cities / seeds
        if w is not None and not (c in w["cities"] and s < w["seeds"]):
            ms = [m for m in ms if not m.startswith("JointPlace-W")]
        res, agents = run_core(city, cfg, sim, wl, s, F, smoke, collect=(s == 0), tag=f"{c} s{s} ", methods=ms)
        return dict(res=res, agents={k: strip_agent(a) for k, a in agents.items() if k in ("JointPlace", "LP")})
    nm = "Joint-MLP" if part == "mlp" else "Joint w/o traffic"
    res, _ = run_core(city, cfg, sim, wl, s, F, smoke, methods=[nm, nm + "+Search"], tag=f"{c} s{s} ")
    return dict(res=res)


def burst_cfg(smoke, F):
    b = F["burst"]
    kw = dict(slot_minutes=15, target_util=b["util"], horizon=b["horizon"], burst_radius_km=b["radius_km"],
              burst_spill=tuple(b["spill"]), burst_dur=tuple(b["dur"]), burst_rate=b["rate"],
              burst_factor=b["factor"])
    if smoke:
        kw.update(horizon=8)
    return city_cfg("shanghai_b", smoke, **kw)


def job_burst(name, smoke):
    F = frozen()
    s = int(name.split("_")[1])
    city, cfg, sim, wl = setup("shanghai_b", smoke, cfg=burst_cfg(smoke, F), slot_minutes=15)
    res, _ = run_core(city, cfg, sim, wl, s, F, smoke, upd_scale=F["burst"]["upd_scale"], tag=f"burst s{s} ",
                      methods=["Top-K", "K-means", "GA", "JointPlace", "GA+SA-static", "JointPlace+Search", "Joint SA"])
    return dict(res=res)


def rebuild_agent(city, wl, sim, cfg, s, A):
    ag = JointPlacePPO(city, wl, sim, cfg, seed=s, **{k: v for k, v in A["kw"].items()})
    ag.pi.load_state_dict(A["state"])
    return ag


def job_adapt(name, smoke):
    """E7 (appendix, exploratory): each test week is a change; bursts from the held-out pool B; methods
    may use the previous week's demand.  The site step of the frozen variant was trained on varying
    demand windows, so re-inference with the previous week's mean demand is meaningful."""
    F = frozen()
    s = int(name.split("_")[1])
    city, cfg, sim, wl = setup("shanghai_b", smoke)
    core = load_job(f"main_shanghaib_{s}_core")
    cfgB = make_cfg(**{k: getattr(cfg, k) for k in dir(cfg) if not k.startswith("_") and not callable(getattr(cfg, k))})
    cfgB.burst_pool = burst_pool_A(city.N)[1]
    simB, wlB = Simulator(city, cfgB), Workload(city, cfgB, seed=0)
    ag = rebuild_agent(city, wlB, simB, cfgB, s, core["agents"]["JointPlace"])
    Bu = int(core["agents"]["JointPlace"]["sims"]) if not smoke else 600
    md_train = wlB.mean_demand(0, wlB.split)
    jp_stale = np.array(core["res"]["JointPlace"]["sites"])
    kT = core["res"]["Top-K"].get("placer", "static")
    lo, hi = wlB.bounds["test"]
    week = 168 * (60 // cfg.slot_minutes) if not smoke else 24
    rng = np.random.default_rng(100 + s)
    rows = []
    import torch
    for w0 in range(lo + week, hi - cfg.horizon - 1, week):
        hist = (w0 - week, w0)
        eps = [wlB.episode(rng, window=(w0, min(w0 + week, hi))) for _ in range(4 if not smoke else 1)]
        prev_mean = wlB.mean_demand(*hist)
        row = dict(week_start=int(w0))

        def rec(nm, sites, placer, dt, one_time=0.0):
            r = evaluate(city, cfgB, simB, eps, sites, placer)
            row[nm] = dict(cost=r["cost"], lat=r["lat"], sla=r["sla"], b_sla=r["b_sla"], decision_s=dt,
                           ep_cost=r["ep_cost"], one_time_s=one_time)
        tk = np.sort(np.argsort(-city.base_demand[hist[0]:hist[1]].sum(0), kind="stable")[:cfg.K])
        rec("Top-K (re-run)", tk, base_placer(kT, city, tk, cfgB, prev_mean), 0.0)
        ag.mean_dem = md_train
        rec("JointPlace (stale)", jp_stale, ag.placer(jp_stale), 0.0)
        t = time.perf_counter(); ag.mean_dem = prev_mean; sj = ag.choose_sites(); dtj = time.perf_counter() - t
        rec("JointPlace (re-infer)", sj, ag.placer(sj), dtj, core["agents"]["JointPlace"]["train_time_s"])
        rse = np.random.default_rng([s, 700 + len(rows)])
        se = [wlB.episode(rse, window=hist) for _ in range(4 if not smoke else 1)]
        torch.manual_seed(5000 + 10 * s + len(rows)); t = time.time()
        sp, pp, _ = SR.policy_search(ag, city, cfgB, simB, se, Bu, np.random.default_rng([s, 800 + len(rows)]))
        rec("JointPlace+Search (re-run, policy reused)", sp, (lambda b: (lambda *a, **k: b.copy()))(pp), time.time() - t,
            core["agents"]["JointPlace"]["train_time_s"])
        for tg, bud in (("Joint SA (re-run, B)", Bu), ("Joint SA (re-run, 2B)", 2 * Bu)):
            t = time.time()
            bs_, bp_, _ = SR.sa_joint(city, cfgB, simB, se, tk, greedy_model_placement(city, tk, prev_mean, cfgB), bud,
                                      np.random.default_rng([s, 900 + len(rows)]), split=wlB.split)
            rec(tg, bs_, (lambda b: (lambda *a, **k: b.copy()))(bp_), time.time() - t)
        ag.mean_dem = md_train
        rows.append(row)
        print("   adapt", s, w0, {k: round(v["cost"], 3) for k, v in row.items() if isinstance(v, dict)}, flush=True)
    return dict(rows=rows)


def job_budget(name, smoke):
    F = frozen()
    s = int(name.split("_")[1])
    city, cfg, sim, wl = setup("shanghai_b", smoke)
    core = load_job(f"main_shanghaib_{s}_core")
    ag = rebuild_agent(city, wl, sim, cfg, s, core["agents"]["JointPlace"])
    ag.n_sims, ag.n_val_sims = core["agents"]["JointPlace"]["sims"], 0
    test = episodes(wl, "test", N_TEST, 12345)
    mults = [0.25, 0.5, 1, 2, 4, 8, 16] if not smoke else [0.5, 2]
    return budget_curve(city, cfg, sim, wl, s, F, smoke, test, mults, ag=ag, tag=f"budget s{s} ")


def job_k(name, smoke):
    F = frozen()
    _, K, s = name.split("_"); K, s = int(K), int(s)
    city = get_city("shanghai_b", smoke)
    cfg = city_cfg("shanghai_b", smoke, K=K)
    cfg.burst_pool = burst_pool_A(city.N)[0]
    ref = city_cfg("shanghai_b", smoke).K
    sim, wl = Simulator(city, cfg), Workload(city, cfg, seed=0, ref_K=ref)
    res, _ = run_core(city, cfg, sim, wl, s, F, smoke, upd_scale=F["sweep_upd_scale"], tag=f"K={K} s{s} ", methods=TOP3)
    return dict(K=K, res=res)


def job_scale(name, smoke):
    F = frozen()
    _, N, s = name.split("_"); N, s = int(N), int(s)
    K = max(3, N // 10) if not smoke else 4
    city, cfg, sim, wl = setup("shanghai_b", smoke, cfg=city_cfg("shanghai_b", smoke, K=K), n_sites=N)
    global N_TEST
    keep = N_TEST; N_TEST = min(N_TEST, 6)
    try:
        res, _ = run_core(city, cfg, sim, wl, s, F, smoke, upd_scale=F["sweep_upd_scale"], tag=f"N={N} s{s} ", methods=TOP3)
    finally:
        N_TEST = keep
    return dict(N=N, K=K, res=res)


WEIGHTS = {"W1": dict(w_sla=2.0), "W2": dict(gamma_cloud=1.0), "W3": dict(alpha=0.5, delta_swap=0.05)}
KAPPA = {"lo": 0.005, "hi": 0.0215}
# Cloud-model sensitivity (decision of 2026-11-15; main model unchanged):
#  "price": cloud cost per LLM token from published prices.  Anchor: gamma_cloud = 0.5 per small-model
#           request = AWS Rekognition $0.001 per image (first 1M images/month).  LLM: DeepInfra
#           Meta-Llama-3.1-8B-Instruct-Turbo $0.02 / $0.04 per 1M input / output tokens -> per generated
#           token (32 in + 96 out)/96 = $4.67e-8 -> gamma_llm = 0.5 * 4.67e-8 / 1e-3 = 2.33e-5.
#           (AWS Bedrock Llama 2 Chat 13B, $0.75 / $1.00 per 1M, would give 4.9e-4: same conclusion.)
#  "a100":  cloud decodes on an A100: 59.1 ms x 0.401 = 23.7 ms per token (median A100/T4 ratio of the
#           7B-class models measured on both GPUs in the HF LLM-Perf data: OPT-6.7B 0.296,
#           Qwen1.5-7B 0.401 / 0.433; Llama-2-7B itself is not in the A100 file).
CLOUD = {"price": dict(gamma_llm=0.5 * ((32 * 0.02e-6 + 96 * 0.04e-6) / 96) / 1e-3),
         "a100": dict(cloud_tok_ms=round(59.1 * 0.401, 1))}


def job_weights(name, smoke):
    """Comment 17: the top methods re-optimised and evaluated under an alternative weighting."""
    F = frozen()
    _, w, s = name.split("_"); s = int(s)
    cfg = city_cfg("shanghai_b", smoke, **WEIGHTS[w])
    city, cfg, sim, wl = setup("shanghai_b", smoke, cfg=cfg)
    res, _ = run_core(city, cfg, sim, wl, s, F, smoke, tag=f"{w} s{s} ", methods=TOP3)
    return dict(weights=w, over=WEIGHTS[w], res=res)


def job_cloud(name, smoke):
    """Cloud-model sensitivity: published per-token price, or measured A100 decode rate (see CLOUD)."""
    F = frozen()
    _, cc, s = name.split("_"); s = int(s)
    cfg = city_cfg("shanghai_b", smoke, **CLOUD[cc])
    city, cfg, sim, wl = setup("shanghai_b", smoke, cfg=cfg)
    res, _ = run_core(city, cfg, sim, wl, s, F, smoke, tag=f"cloud={cc} s{s} ", methods=TOP3)
    return dict(cloud=cc, over=CLOUD[cc], res=res)


def job_kappa(name, smoke):
    """Comment 13: sensitivity to the metro latency per km (lower / higher measured values)."""
    F = frozen()
    _, kk, s = name.split("_"); s = int(s)
    cfg = city_cfg("shanghai_b", smoke, per_km_ms=KAPPA[kk])
    city, cfg, sim, wl = setup("shanghai_b", smoke, cfg=cfg)
    res, _ = run_core(city, cfg, sim, wl, s, F, smoke, tag=f"kappa={KAPPA[kk]} s{s} ", methods=TOP3)
    return dict(kappa=KAPPA[kk], res=res)


# --------------------------------------------------------------- E6: exact STATIC optimum (comment 35)
def _subsets(mem):
    out = []
    for bits in range(1 << U):
        p = np.array([(bits >> u) & 1 for u in range(U)], dtype=bool)
        if (p * ITEM_MEM).sum() <= mem + 1e-9:
            out.append(p)
    return np.array(out)


def exact_static(city, cfg, sim, eps):
    """Exact optimum of the STATIC problem (one site pair, one placement held in every slot) for
    K = 2 on the given episodes, by enumeration of all site pairs and all pairs of memory-feasible
    per-server placements, evaluated by the simulator itself (routing rule G).  With a static
    placement there is no reload, so the episode cost is the mean slot cost."""
    assert cfg.K == 2
    P = _subsets(cfg.mem_gb); S = len(P)
    best = (np.inf, None, None); t0 = time.time()
    slots = [(dem[t]) for (dem, _, _) in eps for t in range(1, dem.shape[0])]
    for comb in itertools.combinations(range(city.N), 2):
        sites = np.array(comb)
        Cm = np.zeros((S, S))
        for d in slots:
            for a in range(S):
                for b in range(S):
                    Cm[a, b] += sim.slot_cost(sim.run_slot(sites, np.stack([P[a], P[b]]), d), 0.0)
        Cm /= len(slots)
        a, b = np.unravel_index(np.argmin(Cm), Cm.shape)
        if Cm[a, b] < best[0]:
            best = (float(Cm[a, b]), sites, (int(a), int(b)))
    return dict(cost=best[0], sites=[int(x) for x in best[1]], placement=best[2], n_subsets=S, time_s=time.time() - t0)


def job_exact(name, smoke):
    F = frozen()
    i = int(name.split("_")[1])
    big = get_city("shanghai_b", smoke)
    tot = big.base_demand[:int(big.T * 0.6)].sum(0)
    centres, used = [], set()
    for c in np.argsort(-tot, kind="stable"):                  # 10 non-overlapping 8-site neighbourhoods
        nb = np.argsort(big.dist_km[c], kind="stable")[:8 if not smoke else 4]
        if not used & set(nb.tolist()):
            centres.append(nb); used |= set(nb.tolist())
        if len(centres) > i:
            break
    city = big.subset(np.sort(centres[i]))
    cfg = city_cfg("shanghai_b", smoke, K=2, horizon=6 if not smoke else 2)
    cfg.burst_pool = None
    sim, wl = Simulator(city, cfg), Workload(city, cfg, seed=0)
    global N_TEST
    keep = N_TEST; N_TEST = 1                 # one 6-slot test episode per instance (enumeration cost)
    try:
        res, _ = run_core(city, cfg, sim, wl, 0, F, smoke, upd_scale=F["small_upd_scale"], tag=f"exact{i} ",
                          methods=["Top-K", "GA", "JointPlace", "GA+SA-static", "JointPlace+Search", "Joint SA"])
        test = episodes(wl, "test", N_TEST, 12345)
    finally:
        N_TEST = keep
    ex = exact_static(city, cfg, sim, test)
    return dict(res=res, exact=ex, sites_global=[int(x) for x in np.sort(centres[i])], K=2, H=cfg.horizon)


def job_retime(name, smoke):
    """Comment 37: the main-table methods of Shanghai-B seed 0 re-run with this job ALONE on the machine."""
    out = job_main("main_shanghaib_0_core", smoke)
    out["note"] = "re-timing run, executed alone (no other job running)"
    return out


JOBS = dict(main=job_main, burst=job_burst, adapt=job_adapt, budget=job_budget, k=job_k, scale=job_scale,
            weights=job_weights, kappa=job_kappa, cloud=job_cloud, exact=job_exact, retime=job_retime)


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
    if os.name == "nt":      # keep Windows from idle-sleeping while the launcher runs (released on exit)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    logs = os.path.join(RES, "logs")
    jobs = sorted(job_list(smoke), key=lambda j: -j[2])
    solo = [j for j in jobs if j[0].startswith("retime")]
    jobs = [j for j in jobs if not j[0].startswith("retime")] + solo        # solo jobs last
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
        wf = os.path.join(RES, "WORKERS")      # optional override (e.g. 3 if the machine runs hot); running jobs finish
        if os.path.exists(wf):
            try:
                w_ = int(open(wf).read().strip())
                if w_ != workers and w_ >= 1:
                    print(f"[{(time.time() - t0) / 60:6.1f} min] workers {workers} -> {w_}", flush=True); workers = w_
            except ValueError:
                pass
        while len(running) < workers:
            ready = [j for j in pending if all(d in done for d in j[1])]
            if not ready:
                break
            job = ready[0]
            is_solo = job[0].startswith("retime")
            if is_solo and (running or any(not x[0].startswith("retime") for x in pending)):
                break                                  # a solo job waits until it is alone
            need = RP.MIN_FREE_COMMIT_MB if running else RP.MIN_FREE_FIRST_MB
            if time.time() < not_before or RP.free_commit_mb() < need or (running and time.time() - last < 60):
                break
            pending.remove(job); last = time.time()
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
            log = open(os.path.join(logs, job[0] + ".log"), "w")
            running[job[0]] = (subprocess.Popen([sys.executable, os.path.join(HERE, "run_v3.py"), "--job", job[0]]
                                                + extra, stdout=log, stderr=subprocess.STDOUT, cwd=HERE, env=env), job)
            print(f"[{(time.time() - t0) / 60:6.1f} min] START  {job[0]}  (free {RP.free_commit_mb():.0f} MB)", flush=True)
            if is_solo:
                break
        time.sleep(5)
    print(f"all jobs finished in {(time.time() - t0) / 60:.1f} min; failed: {failed}", flush=True)
    print("ALL DONE" if not failed else f"FINISHED WITH PROBLEMS {failed}", flush=True)


# ===================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--dev"); ap.add_argument("--kw", default="{}")
    ap.add_argument("--dev_core", action="store_true"); ap.add_argument("--dev_budget", action="store_true")
    ap.add_argument("--methods", default="")
    ap.add_argument("--tag", default="core")
    ap.add_argument("--cloud", default="", help="CLOUD case for --dev_core (validation sensitivity)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--freeze")
    ap.add_argument("--job"); ap.add_argument("--list", action="store_true")
    ap.add_argument("--launch", action="store_true"); ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(max(1, a.threads))
    if a.smoke:
        set_smoke()
    dirs()
    extra = ["--smoke"] if a.smoke else []
    if a.dev:
        run_dev(a.dev, json.loads(a.kw), a.seed, a.smoke)
    elif a.dev_core:
        run_dev_core(a.seed, json.loads(a.kw), a.smoke, methods=a.methods.split(",") if a.methods else None,
                     tag=a.tag, over=CLOUD[a.cloud] if a.cloud else None)
    elif a.dev_budget:
        run_dev_budget(a.seed, json.loads(a.kw), a.smoke)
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


if __name__ == "__main__":
    main()
