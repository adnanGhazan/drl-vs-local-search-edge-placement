"""
baselines.py - Site-placement baselines.  All of them use the same adaptive
demand-density greedy model placement (env.greedy_model_placement) every slot,
so the comparison isolates (i) where servers go and (ii) whether models are
placed jointly with servers by a learned policy.

v2: GA accepts
  * placer_fn(sites) -> placer      inner model placer (default: greedy).  With the
                                     learned placement policy this is the GA+LP hybrid.
  * init_pop                         initial population (GA-warm: samples of the site policy)
  * budget_sims                      total slot-simulation budget (matched-budget GA);
                                     generations are run until the budget is used up
  * counter                          [n] list, incremented by the number of slot simulations
All fitness episodes are drawn from the TRAIN part of the trace.
"""
import itertools

import numpy as np
from sklearn.cluster import KMeans

from env import ITEM_MEM, U, coverage_repair, greedy_model_placement, run_episode


def greedy_placer(city, sites, cfg):
    return lambda t, dem_prev, prev, util, hour=0.0: greedy_model_placement(city, sites, dem_prev, cfg)


def static_greedy_placer(city, sites, cfg, mean_dem):
    """Greedy placement computed once from TRAIN mean demand and held fixed (no reloads)."""
    place = greedy_model_placement(city, sites, mean_dem, cfg)
    return lambda t, dem_prev, prev, util, hour=0.0: place.copy()


def sa_static_placement(city, cfg, sim, sites, eps, init, budget_sims, rng, T0=0.01, T1=0.0002,
                        counter=None):
    """Simulated annealing over a STATIC placement matrix (K x U, memory-feasible) on fixed
    sites.  Fitness = mean episode cost on `eps` (fixed TRAIN episodes, common random numbers)
    with the placement held fixed in every slot.  Moves: add an item, remove an item, replace
    an item by another, move an item to another server.  Geometric cooling T0 -> T1 over the
    number of evaluations the slot-simulation budget allows.  Returns (best placement, history)."""
    cnt = counter if counter is not None else [0]
    K = len(sites)
    H = eps[0][0].shape[0] - 1
    n_iter = max(1, budget_sims // (len(eps) * H) - 1)

    def fit(p):
        pl = coverage_repair(p)
        return float(np.mean([run_episode(city, cfg, sim, ep, sites, lambda *a, **k: pl.copy(),
                                          counter=cnt)["cost"] for ep in eps]))

    def free(p, s):
        return cfg.mem_gb - float(p[s] @ ITEM_MEM)

    def neighbour(p):
        q = p.copy()
        for _ in range(20):
            m = rng.integers(4)
            held = np.argwhere(q)
            if m == 0:                                           # add
                s, u = rng.integers(K), rng.integers(U)
                if not q[s, u] and free(q, s) >= ITEM_MEM[u] - 1e-9:
                    q[s, u] = True; return q
            elif len(held) == 0:
                continue
            elif m == 1:                                         # remove
                s, u = held[rng.integers(len(held))]
                q[s, u] = False; return q
            elif m == 2:                                         # replace
                s, u = held[rng.integers(len(held))]
                v = rng.integers(U)
                if v != u and not q[s, v] and free(q, s) + ITEM_MEM[u] >= ITEM_MEM[v] - 1e-9:
                    q[s, u] = False; q[s, v] = True; return q
            else:                                                # move to another server
                s, u = held[rng.integers(len(held))]
                s2 = rng.integers(K)
                if s2 != s and not q[s2, u] and free(q, s2) >= ITEM_MEM[u] - 1e-9:
                    q[s, u] = False; q[s2, u] = True; return q
        return q

    cur = coverage_repair(init.astype(bool)); fc = fit(cur)
    best, fb = cur.copy(), fc
    hist = [fb]
    for i in range(n_iter):
        if cnt[0] + len(eps) * H > budget_sims:
            break
        T = T0 * (T1 / T0) ** (i / max(1, n_iter - 1))
        q = coverage_repair(neighbour(cur)); fq = fit(q)
        if fq <= fc or rng.random() < np.exp(-(fq - fc) / T):
            cur, fc = q, fq
            if fc < fb:
                best, fb = cur.copy(), fc
        hist.append(fb)
    return best, hist


def random_sites(city, K, rng):
    return np.sort(rng.choice(city.N, K, replace=False))


def topk_sites(city, wl, K):
    tot = city.base_demand[:wl.split].sum(0)
    return np.sort(np.argsort(-tot)[:K])


def kmeans_sites(city, wl, K, seed=0):
    w = city.base_demand[:wl.split].sum(0) + 1e-6
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(city.coords, sample_weight=w)
    chosen = []
    for c in km.cluster_centers_:
        d = np.linalg.norm(city.coords - c, axis=1)
        for j in np.argsort(d):
            if j not in chosen:
                chosen.append(j)
                break
    return np.sort(np.array(chosen))


def _fitness(city, cfg, sim, eps, sites, placer_fn=None, counter=None):
    pf = placer_fn or (lambda s: greedy_placer(city, s, cfg))
    pl = pf(sites)
    return float(np.mean([run_episode(city, cfg, sim, ep, sites, pl, counter=counter)["cost"]
                          for ep in eps]))


def ga_sites(city, wl, cfg, sim, K, rng, pop=30, gens=40, n_eval_eps=2, pm=0.2, elite=2,
             placer_fn=None, init_pop=None, budget_sims=None, counter=None, eps=None):
    """Genetic algorithm over K-site sets.  Returns (best sites, best-fitness history)."""
    cnt = counter if counter is not None else [0]
    eps = eps if eps is not None else [wl.episode(rng, "train") for _ in range(n_eval_eps)]
    tot = city.base_demand[:wl.split].sum(0)
    p = tot / tot.sum()
    popu = [np.sort(np.asarray(s)) for s in (init_pop or [])][:pop]
    while len(popu) < pop:
        popu.append(np.sort(rng.choice(city.N, K, replace=False, p=p)))
    fit = np.array([_fitness(city, cfg, sim, eps, s, placer_fn, cnt) for s in popu])
    history = [float(fit.min())]
    per_gen = pop * len(eps) * cfg.horizon
    g = 0
    while True:
        if budget_sims is None:
            if g >= gens:
                break
        elif cnt[0] + per_gen > budget_sims:
            break
        g += 1
        idx = np.argsort(fit)
        new = [popu[i] for i in idx[:elite]]
        new_fit = [fit[i] for i in idx[:elite]]
        while len(new) < pop:
            a, b = [popu[min(rng.choice(pop, 3), key=lambda i: fit[i])] for _ in range(2)]
            genes = np.unique(np.concatenate([a, b]))
            child = rng.choice(genes, K, replace=False)
            for j in range(K):                       # mutation: move to a near neighbour
                if rng.random() < pm:
                    nb = np.argsort(city.dist_km[child[j]])[1:8]
                    cand = [x for x in nb if x not in child]
                    if cand:
                        child[j] = rng.choice(cand)
            new.append(np.sort(child)); new_fit.append(None)
        popu = new
        # elites keep their fitness (same episodes), only children are simulated
        fit = np.array([f if f is not None else _fitness(city, cfg, sim, eps, s, placer_fn, cnt)
                        for s, f in zip(popu, new_fit)])
        history.append(float(fit.min()))
    return popu[int(np.argmin(fit))], history


def exhaustive_sites(city, wl, cfg, sim, K, rng, n_eval_eps=2, eps=None, placer_fn=None):
    """Exact search over all C(N,K) site sets with greedy placement (tiny instances only)."""
    eps = eps if eps is not None else [wl.episode(rng, "train") for _ in range(n_eval_eps)]
    best, best_c = None, np.inf
    for comb in itertools.combinations(range(city.N), K):
        s = np.array(comb)
        c = _fitness(city, cfg, sim, eps, s, placer_fn)
        if c < best_c:
            best, best_c = s, c
    return best
