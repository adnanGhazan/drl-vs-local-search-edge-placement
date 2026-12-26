"""search.py - test-time search used by the final pipeline (run_v2.py).

  policy_search : the proposed method's search (JointPlace policy + sample-N + SA), identical
                  to dev_search.policy_search (round 5) / TTS variant "RL+sampleN+SA"
  sa_joint      : joint SA over sites and a static placement (baseline "Joint SA"), identical
                  to dev_search.sa_joint
Kept separate from dev_search.py so that run_v2.py does not import the dev module."""
import numpy as np

import baselines as B
from env import ITEM_MEM, U, coverage_repair, run_episode


def fit_static(city, cfg, sim, eps, sites, place, cnt):
    pl = coverage_repair(place)
    return float(np.mean([run_episode(city, cfg, sim, ep, sites, lambda *a, **k: pl.copy(),
                                      counter=cnt)["cost"] for ep in eps]))


def fit_placer(city, cfg, sim, eps, sites, placer, cnt):
    return float(np.mean([run_episode(city, cfg, sim, ep, sites, placer, counter=cnt)["cost"]
                          for ep in eps]))


def policy_static_placement(city, cfg, ag, sites, eps):
    """Most frequent placement the policy produces over the slots of one fitness episode
    (decoder roll-out only; no simulations counted)."""
    seen = {}
    pl = ag.placer(sites)
    dem, _, _ = eps[0]
    prev, util = None, np.zeros(len(sites))
    for t in range(1, dem.shape[0]):
        p = coverage_repair(pl(t, dem[t - 1], prev, util, 0.0))
        key = p.tobytes()
        seen[key] = (seen.get(key, (0, p))[0] + 1, p)
        prev = p
    return max(seen.values(), key=lambda x: x[0])[1]


def policy_search(ag, city, cfg, sim, eps, budget, sa_rng):
    """Half the budget: sample site sets from the trained site head (argmax set first), keep the
    best on the fitness episodes; the rest: SA over a static placement on that set, initialised
    with the policy's placement.  Returns (sites, placement, simulations used)."""
    H = eps[0][0].shape[0] - 1
    per_eval = len(eps) * H
    cnt = [0]; best = (np.inf, None)
    n = max(1, (budget // 2) // per_eval)
    for st in [ag.choose_sites()] + ag.sample_site_sets(n - 1):
        if cnt[0] + per_eval > budget // 2:
            break
        c = fit_placer(city, cfg, sim, eps, st, ag.placer(st), cnt)
        if c < best[0]:
            best = (c, st)
    sH = best[1]
    if sH is None:                                   # budget too small for one evaluation
        sH = ag.choose_sites()
    p0 = policy_static_placement(city, cfg, ag, sH, eps)
    cnt2 = [0]
    bp, _ = B.sa_static_placement(city, cfg, sim, sH, eps, p0, budget - cnt[0], sa_rng, counter=cnt2)
    return np.asarray(sH), bp, cnt[0] + cnt2[0]


def sa_joint(city, cfg, sim, eps, sites0, place0, budget, rng, T0=0.01, T1=0.0002, p_site=0.3, counter=None,
             split=None):
    """SA over (sites, static placement).  Site move: replace one site by one of its 7 nearest
    unused sites or a demand-weighted random unused site (its placement row is kept).
    v3: the demand weights use the TRAINING slots only (split = number of training slots; v2 used
    the whole trace, which leaked the test-period volume into the move distribution)."""
    assert split is not None, "pass split=wl.split (training slots only)"
    cnt = counter if counter is not None else [0]
    K = len(sites0); H = eps[0][0].shape[0] - 1
    tot = city.base_demand[:split].sum(0); pw = tot / tot.sum()
    n_iter = max(1, budget // (len(eps) * H) - 1)

    def nb_place(p):
        q = p.copy()
        for _ in range(20):
            s, u = rng.integers(K), rng.integers(U)
            free = cfg.mem_gb - float(q[s] @ ITEM_MEM)
            if q[s, u]:
                q[s, u] = False; return q
            if free >= ITEM_MEM[u] - 1e-9:
                q[s, u] = True; return q
        return q

    def nb_sites(st):
        st = st.copy(); j = rng.integers(K)
        if rng.random() < 0.7:
            cand = [x for x in np.argsort(city.dist_km[st[j]], kind="stable")[1:8] if x not in st]
        else:
            cand = [x for x in rng.choice(city.N, min(10, int((pw > 0).sum())), replace=False, p=pw)
                        if x not in st]
        if cand:
            st[j] = rng.choice(cand)
        return st

    cs, cp = np.array(sites0), coverage_repair(place0)
    fc = fit_static(city, cfg, sim, eps, cs, cp, cnt)
    bs, bp, fb = cs.copy(), cp.copy(), fc
    hist = [fb]
    for i in range(n_iter):
        if cnt[0] + len(eps) * H > budget:
            break
        T = T0 * (T1 / T0) ** (i / max(1, n_iter - 1))
        if rng.random() < p_site:
            qs, qp = nb_sites(cs), cp
        else:
            qs, qp = cs, coverage_repair(nb_place(cp))
        fq = fit_static(city, cfg, sim, eps, qs, qp, cnt)
        if fq <= fc or rng.random() < np.exp(-(fq - fc) / T):
            cs, cp, fc = qs, qp, fq
            if fc < fb:
                bs, bp, fb = cs.copy(), cp.copy(), fc
        hist.append(fb)
    return bs, bp, hist


# ----------------------------------------------------------------- v3: controls and hybrids
def proposal_search(propose, eval_placer, init_place, city, cfg, sim, eps, budget, sa_rng):
    """The search of JointPlace-PPO with an arbitrary proposal (comment 8 controls):
    half the budget evaluates proposed site sets (propose(n) -> list of site arrays; the first is
    the proposal's 'greedy' set) with eval_placer(sites); the best set is kept; the rest runs SA over
    a static placement started from init_place(sites).  Returns (sites, placement, sims)."""
    H = eps[0][0].shape[0] - 1
    per_eval = len(eps) * H
    cnt = [0]; best = (np.inf, None)
    n = max(1, (budget // 2) // per_eval)
    for st in propose(n):
        if cnt[0] + per_eval > budget // 2:
            break
        c = fit_placer(city, cfg, sim, eps, st, eval_placer(st), cnt)
        if c < best[0]:
            best = (c, np.sort(np.asarray(st)))
    sH = best[1]
    cnt2 = [0]
    bp, _ = B.sa_static_placement(city, cfg, sim, sH, eps, init_place(sH), budget - cnt[0], sa_rng, counter=cnt2)
    return np.asarray(sH), bp, cnt[0] + cnt2[0]


def sample_then_joint_sa(ag, city, cfg, sim, eps, budget, rng, split):
    """Hybrid (comment 23a): sample site sets from the policy for half the budget, then joint SA over
    sites AND placement from the best set (placement start = the policy's static placement)."""
    H = eps[0][0].shape[0] - 1
    per_eval = len(eps) * H
    cnt = [0]; best = (np.inf, None)
    n = max(1, (budget // 2) // per_eval)
    for st in [ag.choose_sites()] + ag.sample_site_sets(n - 1):
        if cnt[0] + per_eval > budget // 2:
            break
        c = fit_placer(city, cfg, sim, eps, st, ag.placer(st), cnt)
        if c < best[0]:
            best = (c, st)
    p0 = policy_static_placement(city, cfg, ag, best[1], eps)
    cnt2 = [0]
    bs, bp, _ = sa_joint(city, cfg, sim, eps, best[1], p0, budget - cnt[0], rng, counter=cnt2, split=split)
    return bs, bp, cnt[0] + cnt2[0]
