"""
ckpt.py - checkpoints for long jobs, and resumable versions of the search and training loops.

Every job has one checkpoint (two alternating files, so a write cut off by a disconnect can never destroy
the last good one).  It holds the results of the finished steps of the job and the full state of the step
in progress, including the random generators.  A restarted job runs its code again from the top: finished
steps return their stored result at once, the interrupted step continues from its last saved state.  The
final result is identical to that of an uninterrupted run (checked by the tests).

The loops below are the ones of baselines.py, search.py and drl.py (same random draws, same order), with
the settings of the tuning study as optional parameters.
"""
import copy
import hashlib
import os
import pickle
import time as _time

import numpy as np
import torch

import baselines as B
import drl
import env as E
import search as SR
from env import ITEM_MEM, U, run_episode

_orig = dict(ga=B.ga_sites, sa=B.sa_static_placement, jsa=SR.sa_joint, ps=SR.policy_search,
             pr=SR.proposal_search, train=drl.JointPlacePPO.train, update=drl.JointPlacePPO.update)


# ---------------------------------------------------------------- files that survive a disconnect
def write_blob(path, obj, atomic=True):
    data = pickle.dumps(obj, protocol=4)
    blob = hashlib.sha256(data).hexdigest().encode() + b"\n" + data
    os.makedirs(os.path.dirname(path), exist_ok=True)
    p = path + ".tmp" if atomic else path
    with open(p, "wb") as f:
        f.write(blob); f.flush(); os.fsync(f.fileno())
    if atomic:
        os.replace(p, path)


def read_blob(path):
    """The stored object, or None if the file is missing or incomplete."""
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError:
        return None
    if len(raw) < 65 or hashlib.sha256(raw[65:]).hexdigest().encode() != raw[:64]:
        return None
    return pickle.loads(raw[65:])


class Clock:
    """Replaces the time module inside the experiment code: compute time continues over interruptions."""
    def __init__(self):
        self.offset = 0.0

    def time(self):
        return _time.time() + self.offset

    def perf_counter(self):
        return _time.perf_counter() + self.offset

    def __getattr__(self, k):
        return getattr(_time, k)


CLOCK = Clock()


class Checkpoint:
    def __init__(self, base, interval=30.0, verbose=True):
        self.base, self.interval, self.verbose = base, interval, verbose
        self.n = 0
        found = [x for x in (read_blob(base + s) for s in (".a", ".b")) if x is not None]
        st = max(found, key=lambda x: x["seq"]) if found else None
        self.seq = st["seq"] if st else 0
        self.done = st["done"] if st else {}
        self.cur = st["cur"] if st else None                 # (key, state, seconds)
        self.resumes = (st["resumes"] + 1) if st else 0
        self.machines = st["machines"] if st else []
        self.last, self.saves = _time.time(), 0
        if st and verbose:
            print(f"[resume] {len(self.done)} finished steps"
                  + (f", continuing step {self.cur[0]} after {self.cur[2]:.0f} s of work" if self.cur else ""), flush=True)

    def save(self):
        self.seq += 1
        write_blob(self.base + (".a" if self.seq % 2 else ".b"),
                   dict(seq=self.seq, done=self.done, cur=self.cur, resumes=self.resumes, machines=self.machines),
                   atomic=False)
        self.last = _time.time(); self.saves += 1

    def begin(self, kind):
        """-> (key, 'done'|'resume'|'new', stored value)"""
        key = f"{self.n:03d}_{kind}"; self.n += 1
        if key in self.done:
            val, sec = self.done[key]
            CLOCK.offset += sec
            return key, "done", val
        self._t0 = _time.time()
        if self.cur is not None and self.cur[0] == key:
            CLOCK.offset += self.cur[2]; self._t0 -= self.cur[2]
            return key, "resume", self.cur[1]
        return key, "new", None

    def progress(self, key, state_fn, force=False):
        if force or _time.time() - self.last > self.interval:
            self.cur = (key, copy.deepcopy(state_fn()), _time.time() - self._t0)
            self.save()

    def finish(self, key, val):
        self.done[key] = (copy.deepcopy(val), _time.time() - self._t0)
        self.cur = None
        if _time.time() - self.last > min(10.0, self.interval):
            self.save()

    def remove(self):
        for s in (".a", ".b"):
            if os.path.exists(self.base + s):
                os.remove(self.base + s)


class _Off:
    """No checkpoints (timing jobs, tests)."""
    n = 0

    def begin(self, kind):
        return kind, "new", None

    def progress(self, *a, **k):
        pass

    def finish(self, *a):
        pass


CK = _Off()
REPAIR = []            # (search, calls of the coverage repair, calls that changed the placement)
SAMPLED = []           # (agent, result of the sampling half) of every policy search of the job


def memo(kind, fn):
    """A step without random state: its result is stored."""
    key, st, val = CK.begin(kind)
    if st == "done":
        return val
    val = fn(); CK.finish(key, val)
    return val


def _rs(rng):
    return rng.bit_generator.state


# ---------------------------------------------------------------- searches
def ga_sites(city, wl, cfg, sim, K, rng, pop=30, gens=40, n_eval_eps=2, pm=0.2, elite=2, placer_fn=None,
             init_pop=None, budget_sims=None, counter=None, eps=None, tour=3, nb=7):
    cnt = counter if counter is not None else [0]
    key, status, S = CK.begin("ga")
    if status == "done":
        cnt[0] = S["cnt"]; rng.bit_generator.state = S["rng"]
        return S["best"].copy(), list(S["history"])
    if status == "resume":
        popu, fit, history, g = S["popu"], S["fit"], S["history"], S["g"]
        cnt[0] = S["cnt"]; rng.bit_generator.state = S["rng"]
    else:
        eps = eps if eps is not None else [wl.episode(rng, "train") for _ in range(n_eval_eps)]
        tot = city.base_demand[:wl.split].sum(0)
        p = tot / tot.sum()
        popu = [np.sort(np.asarray(s)) for s in (init_pop or [])][:pop]
        while len(popu) < pop:
            popu.append(np.sort(rng.choice(city.N, K, replace=False, p=p)))
        fit = np.array([B._fitness(city, cfg, sim, eps, s, placer_fn, cnt) for s in popu])
        history = [float(fit.min())]
        g = 0
    per_gen = pop * len(eps) * cfg.horizon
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
            a, b = [popu[min(rng.choice(pop, tour), key=lambda i: fit[i])] for _ in range(2)]
            genes = np.unique(np.concatenate([a, b]))
            child = rng.choice(genes, K, replace=False)
            for j in range(K):
                if rng.random() < pm:
                    nbr = np.argsort(city.dist_km[child[j]])[1:nb + 1]
                    cand = [x for x in nbr if x not in child]
                    if cand:
                        child[j] = rng.choice(cand)
            new.append(np.sort(child)); new_fit.append(None)
        popu = new
        fit = np.array([f if f is not None else B._fitness(city, cfg, sim, eps, s, placer_fn, cnt)
                        for s, f in zip(popu, new_fit)])
        history.append(float(fit.min()))
        CK.progress(key, lambda: dict(popu=popu, fit=fit, history=history, g=g, cnt=cnt[0], rng=_rs(rng)))
    best = popu[int(np.argmin(fit))]
    CK.finish(key, dict(best=best, history=history, cnt=cnt[0], rng=_rs(rng)))
    return best, history


def _temp(T0, T1, i, n_iter, law):
    x = i / max(1, n_iter - 1)
    return T0 + (T1 - T0) * x if law == "linear" else T0 * (T1 / T0) ** x


def sa_static_placement(city, cfg, sim, sites, eps, init, budget_sims, rng, T0=0.01, T1=0.0002, counter=None,
                        law="geometric"):
    cnt = counter if counter is not None else [0]
    key, status, S = CK.begin("sa")
    if status == "done":
        cnt[0] = S["cnt"]; rng.bit_generator.state = S["rng"]; REPAIR.append(("SA placement", *S["rep"]))
        return S["best"].copy(), list(S["hist"])
    K = len(sites)
    H = eps[0][0].shape[0] - 1
    n_iter = max(1, budget_sims // (len(eps) * H) - 1)
    rep = [0, 0]

    def repair(p):
        q = E.coverage_repair(p)
        rep[0] += 1; rep[1] += int(np.any(q != p))
        return q

    def fit(p):
        return float(np.mean([run_episode(city, cfg, sim, ep, sites, lambda *a, **k: p.copy(), counter=cnt)["cost"]
                              for ep in eps]))

    def free(p, s):
        return cfg.mem_gb - float(p[s] @ ITEM_MEM)

    def neighbour(p):
        q = p.copy()
        for _ in range(20):
            m = rng.integers(4)
            held = np.argwhere(q)
            if m == 0:
                s, u = rng.integers(K), rng.integers(U)
                if not q[s, u] and free(q, s) >= ITEM_MEM[u] - 1e-9:
                    q[s, u] = True; return q
            elif len(held) == 0:
                continue
            elif m == 1:
                s, u = held[rng.integers(len(held))]
                q[s, u] = False; return q
            elif m == 2:
                s, u = held[rng.integers(len(held))]
                v = rng.integers(U)
                if v != u and not q[s, v] and free(q, s) + ITEM_MEM[u] >= ITEM_MEM[v] - 1e-9:
                    q[s, u] = False; q[s, v] = True; return q
            else:
                s, u = held[rng.integers(len(held))]
                s2 = rng.integers(K)
                if s2 != s and not q[s2, u] and free(q, s2) >= ITEM_MEM[u] - 1e-9:
                    q[s, u] = False; q[s2, u] = True; return q
        return q

    if status == "resume":
        cur, fc, best, fb, hist, i0 = (S[k] for k in ("cur", "fc", "best", "fb", "hist", "i"))
        cnt[0] = S["cnt"]; rng.bit_generator.state = S["rng"]; rep[:] = S["rep"]
    else:
        # the original fit() repairs its argument once more (repair of a repaired placement)
        cur = repair(init.astype(bool)); fc = fit(E.coverage_repair(cur))
        best, fb = cur.copy(), fc
        hist, i0 = [fb], 0
    for i in range(i0, n_iter):
        if cnt[0] + len(eps) * H > budget_sims:
            break
        T = _temp(T0, T1, i, n_iter, law)
        q = repair(neighbour(cur)); fq = fit(E.coverage_repair(q))
        if fq <= fc or rng.random() < np.exp(-(fq - fc) / T):
            cur, fc = q, fq
            if fc < fb:
                best, fb = cur.copy(), fc
        hist.append(fb)
        CK.progress(key, lambda: dict(cur=cur, fc=fc, best=best, fb=fb, hist=hist, i=i + 1, cnt=cnt[0], rng=_rs(rng),
                                      rep=list(rep)))
    REPAIR.append(("SA placement", *rep))
    CK.finish(key, dict(best=best, hist=hist, cnt=cnt[0], rng=_rs(rng), rep=list(rep)))
    return best, hist


def sa_joint(city, cfg, sim, eps, sites0, place0, budget, rng, T0=0.01, T1=0.0002, p_site=0.3, counter=None,
             split=None, p_near=0.7, nb=7, law="geometric"):
    assert split is not None, "pass split=wl.split (training slots only)"
    cnt = counter if counter is not None else [0]
    key, status, S = CK.begin("jsa")
    if status == "done":
        cnt[0] = S["cnt"]; rng.bit_generator.state = S["rng"]; REPAIR.append(("Joint SA", *S["rep"]))
        return S["bs"].copy(), S["bp"].copy(), list(S["hist"])
    K = len(sites0); H = eps[0][0].shape[0] - 1
    tot = city.base_demand[:split].sum(0); pw = tot / tot.sum()
    n_iter = max(1, budget // (len(eps) * H) - 1)
    rep = [0, 0]

    def repair(p):
        q = E.coverage_repair(p)
        rep[0] += 1; rep[1] += int(np.any(q != p))
        return q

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
        if rng.random() < p_near:
            cand = [x for x in np.argsort(city.dist_km[st[j]], kind="stable")[1:nb + 1] if x not in st]
        else:
            cand = [x for x in rng.choice(city.N, min(10, int((pw > 0).sum())), replace=False, p=pw) if x not in st]
        if cand:
            st[j] = rng.choice(cand)
        return st

    if status == "resume":
        cs, cp, fc, bs, bp, fb, hist, i0 = (S[k] for k in ("cs", "cp", "fc", "bs", "bp", "fb", "hist", "i"))
        cnt[0] = S["cnt"]; rng.bit_generator.state = S["rng"]; rep[:] = S["rep"]
    else:
        cs, cp = np.array(sites0), repair(place0)
        fc = SR.fit_static(city, cfg, sim, eps, cs, cp, cnt)
        bs, bp, fb = cs.copy(), cp.copy(), fc
        hist, i0 = [fb], 0
    for i in range(i0, n_iter):
        if cnt[0] + len(eps) * H > budget:
            break
        T = _temp(T0, T1, i, n_iter, law)
        if rng.random() < p_site:
            qs, qp = nb_sites(cs), cp
        else:
            qs, qp = cs, repair(nb_place(cp))
        fq = SR.fit_static(city, cfg, sim, eps, qs, qp, cnt)
        if fq <= fc or rng.random() < np.exp(-(fq - fc) / T):
            cs, cp, fc = qs, qp, fq
            if fc < fb:
                bs, bp, fb = cs.copy(), cp.copy(), fc
        hist.append(fb)
        CK.progress(key, lambda: dict(cs=cs, cp=cp, fc=fc, bs=bs, bp=bp, fb=fb, hist=hist, i=i + 1, cnt=cnt[0],
                                      rng=_rs(rng), rep=list(rep)))
    REPAIR.append(("Joint SA", *rep))
    CK.finish(key, dict(bs=bs, bp=bp, hist=hist, cnt=cnt[0], rng=_rs(rng), rep=list(rep)))
    return bs, bp, hist


def _sample_stage(kind, sets_fn, placer_fn, city, cfg, sim, eps, budget, use_torch):
    """The sampling half of a search: evaluates proposed site sets with half of the budget."""
    H = eps[0][0].shape[0] - 1
    per_eval = len(eps) * H
    key, status, S = CK.begin(kind)
    if status == "done":
        if use_torch:
            torch.set_rng_state(S["trng"])
        return S["best"], S["cnt"]
    if status == "resume":
        sets, j0, best, cnt = S["sets"], S["j"], S["best"], [S["cnt"]]
        if use_torch:
            torch.set_rng_state(S["trng"])
    else:
        sets, j0, best, cnt = sets_fn(max(1, (budget // 2) // per_eval)), 0, (np.inf, None), [0]
    trng = torch.get_rng_state()
    for j in range(j0, len(sets)):
        if cnt[0] + per_eval > budget // 2:
            break
        c = SR.fit_placer(city, cfg, sim, eps, sets[j], placer_fn(sets[j]), cnt)
        if c < best[0]:
            best = (c, sets[j])
        CK.progress(key, lambda: dict(sets=sets, j=j + 1, best=best, cnt=cnt[0], trng=trng))
    CK.finish(key, dict(best=best, cnt=cnt[0], trng=trng))
    return best, cnt[0]


def policy_search(ag, city, cfg, sim, eps, budget, sa_rng):
    best, used = _sample_stage("sample", lambda n: [ag.choose_sites()] + ag.sample_site_sets(n - 1), ag.placer,
                               city, cfg, sim, eps, budget, True)
    sH = best[1]
    if sH is None:
        sH = ag.choose_sites()
    p0 = SR.policy_static_placement(city, cfg, ag, sH, eps)
    SAMPLED.append((ag, dict(sites=np.asarray(sH), fit=best[0], sims=used)))
    cnt2 = [0]
    bp, _ = sa_static_placement(city, cfg, sim, sH, eps, p0, budget - used, sa_rng, counter=cnt2)
    return np.asarray(sH), bp, used + cnt2[0]


def proposal_search(propose, eval_placer, init_place, city, cfg, sim, eps, budget, sa_rng):
    best, used = _sample_stage("propose", lambda n: list(propose(n)), eval_placer, city, cfg, sim, eps, budget, False)
    sH = np.sort(np.asarray(best[1]))
    cnt2 = [0]
    bp, _ = sa_static_placement(city, cfg, sim, sH, eps, init_place(sH), budget - used, sa_rng, counter=cnt2)
    return np.asarray(sH), bp, used + cnt2[0]


# ---------------------------------------------------------------- PPO training
_AG = ("train_log", "val_log", "diag", "ckpts", "n_sims", "n_val_sims", "site_base", "rstat", "sstat", "ent_log")
CKPT_UPDATES = 25


def _agent_state(ag):
    return dict(pi=ag.pi.state_dict(), opt=ag.opt.state_dict(), rng=_rs(ag.rng), trng=torch.get_rng_state(),
                att={k: getattr(ag, k) for k in _AG})


def _load_agent(ag, S):
    ag.pi.load_state_dict(S["pi"]); ag.opt.load_state_dict(S["opt"])
    ag.rng.bit_generator.state = S["rng"]; torch.set_rng_state(S["trng"])
    for k, v in S["att"].items():
        setattr(ag, k, copy.deepcopy(v))


def train(self, n_updates=150, eps_per_update=8, log_every=10, verbose=True, val_eps=None, eval_every=25,
          patience=None):
    """drl.JointPlacePPO.train with a checkpoint every CKPT_UPDATES updates."""
    if self.bc or self.ema:
        raise NotImplementedError("behaviour cloning and weight averaging are not part of the frozen method")
    if not hasattr(self, "ent_log"):
        self.ent_log = []
    key, status, S = CK.begin("ppo")
    t0 = CLOCK.time()
    if status == "done":
        _load_agent(self, S["agent"])
        self.best_val, self.updates_done, self.train_time = S["best"], S["updates"], S["time"]
        return self.train_log
    if status == "resume":
        _load_agent(self, S["agent"])
        best, best_state, bad, u0 = S["best"], S["best_state"], S["bad"], S["u"]
        t0 -= S["time"]
        if verbose:
            print(f"  [{self.mode}] resumed after update {u0}", flush=True)
    else:
        best, best_state, bad, u0 = np.inf, None, 0, 0
        if val_eps:
            best, best_state = self.val_cost(val_eps), copy.deepcopy(self.pi.state_dict())
            self.val_log.append((0, best))
            if self.keep_ckpts:
                self.ckpts.append((0, best, copy.deepcopy(best_state)))
    u = u0 - 1
    for u in range(u0, n_updates):
        batch, costs = [], []
        for _ in range(self.site_sets or eps_per_update):
            ep = self.wl.episode(self.rng, "train", horizon=self.train_h)
            st = self.fixed_sites
            if self.site_sampler is not None:
                st = np.sort(self.rng.choice(self.city.N, self.cfg.K, replace=False, p=self._sp))
            _, traj, stats = self.rollout(ep, sites=st)
            batch.append(traj)
            costs.append(np.mean([self.sim.slot_cost(m, sw, self.cfg) for _, m, sw in stats]))
        self.update(batch)
        mc = float(np.mean(costs))
        self.train_log.append(mc)
        if verbose and (u % log_every == 0 or u == n_updates - 1):
            print(f"  [{self.mode}] update {u:4d}  train cost {mc:.4f}  ({CLOCK.time() - t0:.0f}s)", flush=True)
        if val_eps and ((u + 1) % eval_every == 0 or u == n_updates - 1):
            vc, st = self.val_cost(val_eps), copy.deepcopy(self.pi.state_dict())
            self.val_log.append((u + 1, vc))
            if self.keep_ckpts:
                self.ckpts.append((u + 1, vc, copy.deepcopy(st)))
            if vc < best - 1e-6:
                best, best_state, bad = vc, st, 0
            else:
                bad += 1
                if patience and bad >= patience:
                    break
        if (u + 1) % CKPT_UPDATES == 0:
            CK.progress(key, lambda: dict(agent=_agent_state(self), best=best, best_state=best_state, bad=bad, u=u + 1,
                                          time=CLOCK.time() - t0), force=True)
    if best_state is not None:
        self.pi.load_state_dict(best_state)
    self.best_val, self.updates_done, self.train_time = best, u + 1, CLOCK.time() - t0
    CK.finish(key, dict(agent=_agent_state(self), best=best, updates=u + 1, time=self.train_time))
    return self.train_log


# ---------------------------------------------------------------- PPO update on CPU or GPU, with entropy log
DEVICE = "cpu"
_pick = drl.pick_logp


def _move_opt(opt, dev):
    for st in opt.state.values():
        for k, v in st.items():
            if torch.is_tensor(v) and v.dim() > 0:
                st[k] = v.to(dev)


def update(self, batch, *a, **k):
    ents = []

    def pick(logits, masks, choices):
        lp, ent = _pick(logits, masks, choices)
        ents.append(ent.detach())
        return lp, ent
    drl.pick_logp = pick
    try:
        if DEVICE == "cpu":
            r = _orig["update"](self, batch, *a, **k)
        else:                                      # same code; tensors live on the GPU during the update only
            for traj in batch:
                for s in traj:
                    for q, v in s.items():
                        if torch.is_tensor(v):
                            s[q] = v.to(DEVICE)
            A = self.A
            self.A = A.to(DEVICE); self.pi.to(DEVICE); _move_opt(self.opt, DEVICE)
            try:
                with torch.device(DEVICE):
                    r = _orig["update"](self, batch, *a, **k)
            finally:
                self.A = A; self.pi.to("cpu"); _move_opt(self.opt, "cpu")
    finally:
        drl.pick_logp = _pick
    if not hasattr(self, "ent_log"):
        self.ent_log = []
    self.ent_log.append(float(torch.stack([e.cpu() for e in ents]).mean()) if ents else float("nan"))
    return r


def install(ck=None):
    """Puts the resumable versions in place of the originals (run_v3.run_core then uses them unchanged)."""
    global CK
    CK = ck if ck is not None else _Off()
    B.ga_sites, B.sa_static_placement = ga_sites, sa_static_placement
    SR.sa_joint, SR.policy_search, SR.proposal_search = sa_joint, policy_search, proposal_search
    drl.JointPlacePPO.train, drl.JointPlacePPO.update = train, update
    drl.time = CLOCK


def uninstall():
    """The original functions (timing jobs)."""
    global CK
    CK = _Off()
    B.ga_sites, B.sa_static_placement = _orig["ga"], _orig["sa"]
    SR.sa_joint, SR.policy_search, SR.proposal_search = _orig["jsa"], _orig["ps"], _orig["pr"]
    drl.JointPlacePPO.train, drl.JointPlacePPO.update = _orig["train"], _orig["update"]
    drl.time = _time
