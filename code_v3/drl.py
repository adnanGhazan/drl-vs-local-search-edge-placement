"""
drl.py - JointPlace-PPO: one policy that decides
  (1) the K server sites (long-term action, once per episode) and
  (2) which models / model shards each server holds (short-term action, every slot),
trained with PPO on the cost of env.Simulator.

Both actions are combinatorial; they are produced by Plackett-Luce style
sequential sampling without replacement over a single logit vector, with
action masks for memory feasibility.  Log-probabilities are recomputed exactly
during PPO updates from the stored masks.

Variants (for baselines / ablations):
  mode="joint"       proposed method
  mode="sites_only"  plain RL placement: RL chooses sites, models via greedy rule
                     (trained on exactly the same objective as the joint policy)
  graph=False        MLP encoder instead of GNN (ablation)
  train_alpha=0      trained without the traffic term (ablation)

v2 options (each switched on/off in the validation ladder, see run_v2.py):
  catch=True         per-server catchment features: demand per request type from the
                     sites whose nearest server it is, and free memory
  site_credit=True   site action gets its own advantage: undiscounted mean episode reward
                     minus a running baseline, normalised by a running std, and is
                     excluded from the value loss
  ent_site=x         separate entropy coefficient for the site head
  min_sep_km=x       site mask: after choosing a site, sites closer than x km are masked
                     (only while enough sites remain)
  bc=n               behaviour-cloning warm start of the placement head on the greedy
                     placement, n training episodes
  rnorm=True         reward normalisation (divide by running std of per-step reward)
  ppo="token"        (round 2) PPO ratio computed and clipped per pick (token level) instead
                     of one ratio from the summed log-prob of the whole pick sequence; the
                     step's advantage is shared by all its picks.  ppo="seq" = round-1 behaviour
  target_kl=x        (round 2) stop the PPO epochs of an update once the approximate KL
                     ((r-1)-log r, averaged over the picks of each step, then over the
                     steps of the minibatch) exceeds 1.5*x.  The token-level policy loss is
                     averaged the same way (within a step, then across steps), so placement
                     steps with many picks do not outweigh the site step
  sep_value=True     (round 2) separate value baselines: a site value head regresses the
                     undiscounted mean episode reward (site advantage = that minus V_site,
                     normalised by a running std); a placement value head does GAE over the
                     placement steps only.  Overrides site_credit.
  fixed_sites=arr    (diagnostic) sites are fixed; only the placement head is trained
  site_sampler="demand"  (stage C) a new demand-weighted random site set every training
                     episode, only the placement head is trained (general inner placer for
                     GA+LP); early stopping on VAL_ES averaged over 3 fixed sampled site sets
  inner="static"     (fair baselines) for mode="sites_only": the inner placement is static
                     greedy (computed once per site set from self.mean_dem, held fixed) instead
                     of greedy recomputed every slot; used in training and evaluation
  ema=d              (checkpoint noise) keep an exponential moving average of the policy
                     weights (decay d per update); validation, checkpoint selection and the
                     returned policy use the EMA weights
  diag               per-update PPO diagnostics: approx KL, clip fraction, minibatches run
  train(..., val_eps, eval_every, patience) : early stopping on VALIDATION episodes,
                     the best checkpoint is restored
v3 options (supervisor review):
  site_window=h      the site step of every training episode observes the mean demand of a randomly
                     drawn h-slot window of the TRAINING part (default None = the fixed training
                     mean, as in v2).  The policy can then learn a demand -> sites mapping (comment 27).
  site_sets=n, train_h=h   n site sets (= episodes) per update, each of horizon h (comment 21); with
                     n*h = 8*24 the simulation budget per update is unchanged.
  site_credit="loo"  site advantage = return minus the mean return of the OTHER site sets of the same
                     update (leave-one-out multi-sample baseline), normalised within the update;
                     the site step is excluded from the value loss (comment 21).
  keep_ckpts=True    keep every evaluated checkpoint (state dict) so that the test-time choice can be
                     analysed afterwards (comment 22).
Features: demand is normalised PER REQUEST TYPE by the mean training demand of that type (v3: the
LLM is counted in requests, which are ~100x rarer than small-model requests).
Every rollout slot simulation is counted in self.n_sims (validation slots separately
in self.n_val_sims) so that GA can be given a matched budget.
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env import (ITEM_MEM, ITEMS, R, U, coverage_repair, greedy_model_placement,
                 hour_of, run_episode, swap_gb)

NEG = -1e9


def build_adj(city, k=8, graph=True):
    N = city.N
    if not graph:
        return torch.eye(N)
    D = city.dist_km
    sigma = np.median(np.sort(D, 1)[:, 1:k + 1]) + 1e-6
    A = np.zeros((N, N))
    nn_idx = np.argsort(D, 1)[:, 1:k + 1]
    for i in range(N):
        A[i, nn_idx[i]] = np.exp(-D[i, nn_idx[i]] / sigma)
    A = np.maximum(A, A.T) + np.eye(N)
    d = A.sum(1)
    A = A / np.sqrt(d[:, None] * d[None, :])
    return torch.tensor(A, dtype=torch.float32)


class Policy(nn.Module):
    def __init__(self, n_feat, hid=64, item_emb=16, sep_value=False):
        super().__init__()
        self.l1 = nn.Linear(n_feat, hid)
        self.l2 = nn.Linear(hid, hid)
        self.l3 = nn.Linear(hid, hid)
        self.site_head = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, 1))
        self.item_emb = nn.Embedding(U, item_emb)
        self.place_head = nn.Sequential(nn.Linear(hid + item_emb + 1, hid), nn.ReLU(), nn.Linear(hid, 1))
        self.stop_head = nn.Linear(hid, 1)
        self.value = nn.Sequential(nn.Linear(hid + 1, hid), nn.ReLU(), nn.Linear(hid, 1))
        self.sep_value = sep_value
        if sep_value:      # created last, so the default initialisation is unchanged
            self.v_site = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, 1))
            self.v_place = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, 1))

    def encode(self, X, A):
        h = F.relu(A @ self.l1(X))
        h = F.relu(A @ self.l2(h)) + h
        h = F.relu(A @ self.l3(h)) + h
        return h, h.mean(0)

    def forward(self, X, A, phase, sites=None, held=None):
        h, g = self.encode(X, A)
        if self.sep_value:
            v = (self.v_site(g) if phase == 0 else self.v_place(g)).squeeze()
        else:
            v = self.value(torch.cat([g, torch.tensor([float(phase)])])).squeeze()
        if phase == 0:
            return self.site_head(h).squeeze(-1), v
        hs = h[sites]                                               # (K, hid)
        K = hs.shape[0]
        e = self.item_emb.weight                                    # (U, emb)
        z = torch.cat([hs[:, None, :].expand(K, U, -1), e[None].expand(K, U, -1),
                       held.float()[..., None]], -1)
        logits = self.place_head(z).squeeze(-1).reshape(-1)         # (K*U,)
        logits = torch.cat([logits, self.stop_head(g)])             # + stop
        return logits, v


def seq_logp(logits, masks, choices):
    """Exact log-prob and mean entropy of a masked sequential (PL) sample."""
    L = logits[None].expand(masks.shape[0], -1).masked_fill(~masks, NEG)
    lp = F.log_softmax(L, -1)
    p = lp.exp()
    ent = -(p * lp.masked_fill(~masks, 0)).sum(-1).mean()
    return lp.gather(1, choices[:, None]).sum(), ent


def pick_logp(logits, masks, choices):
    """Per-pick log-probs (vector) and mean entropy of a masked sequential sample."""
    L = logits[None].expand(masks.shape[0], -1).masked_fill(~masks, NEG)
    lp = F.log_softmax(L, -1)
    p = lp.exp()
    ent = -(p * lp.masked_fill(~masks, 0)).sum(-1).mean()
    return lp.gather(1, choices[:, None]).squeeze(1), ent


def _draw(l, feas, greedy):
    """One categorical draw over the feasible entries of logit vector l (numpy),
    by the Gumbel-max trick (exact sample from the masked softmax)."""
    z = np.where(feas, l, -np.inf)
    if not greedy:
        u = torch.rand(l.shape[0], dtype=torch.float64).numpy()
        z = z - np.log(-np.log(np.clip(u, 1e-300, 1.0 - 1e-16)))
    return int(np.argmax(z))


def sample_sites(logits, K, greedy=False, dist=None, min_sep_km=0.0):
    N = logits.shape[0]
    l = logits.detach().double().numpy()
    mask = np.ones(N, dtype=bool)
    chosen = np.zeros(N, dtype=bool)
    ch, ms = [], []
    for k in range(K):
        c = _draw(l, mask, greedy)
        ms.append(mask.copy()); ch.append(c)
        chosen[c] = True
        mask[c] = False
        if min_sep_km > 0 and dist is not None:
            cand = mask & (dist[c] >= min_sep_km)
            if cand.sum() >= K - k - 1:
                mask = cand
    return np.array(ch), torch.from_numpy(np.stack(ms)), torch.tensor(ch)


def _place_feas(free, taken):
    M = len(taken) + 1
    feas = np.zeros(M, dtype=bool)
    feas[:-1] = (ITEM_MEM[None, :] <= free[:, None] + 1e-9).reshape(-1) & ~taken
    feas[-1] = True
    return feas


def sample_placement(logits, K, mem_gb, greedy=False):
    M = K * U + 1
    stop = M - 1
    l = logits.detach().double().numpy()
    free = np.full(K, mem_gb)
    taken = np.zeros(K * U, dtype=bool)
    place = np.zeros((K, U), dtype=bool)
    ch, ms = [], []
    for _ in range(K * U):
        feas = _place_feas(free, taken)
        c = _draw(l, feas, greedy)
        ms.append(feas); ch.append(c)
        if c == stop:
            break
        s, u = divmod(c, U)
        place[s, u] = True; taken[c] = True; free[s] -= ITEM_MEM[u]
    return place, torch.from_numpy(np.stack(ms)), torch.tensor(ch)


def teacher_sequence(place, order, mem_gb):
    """Masks/choices that construct `place` item by item in the given (s,u) order."""
    K = place.shape[0]
    free = np.full(K, mem_gb)
    taken = np.zeros(K * U, dtype=bool)
    ch, ms = [], []
    for (s, u) in order:
        c = s * U + u
        feas = _place_feas(free, taken)
        assert feas[c]
        ms.append(feas); ch.append(c)
        taken[c] = True; free[s] -= ITEM_MEM[u]
    ms.append(_place_feas(free, taken)); ch.append(K * U)          # stop
    return torch.from_numpy(np.stack(ms)), torch.tensor(ch)


class RunningStat:
    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def push(self, xs):
        for x in np.ravel(xs):
            self.n += 1
            d = x - self.mean
            self.mean += d / self.n
            self.m2 += d * (x - self.mean)

    @property
    def std(self):
        return float(np.sqrt(self.m2 / max(self.n - 1, 1))) if self.n > 1 else 1.0


class JointPlacePPO:
    def __init__(self, city, wl, sim, cfg, mode="joint", graph=True, train_alpha=None,
                 lr=3e-4, seed=0, hid=64, catch=False, site_credit=False, ent_site=None,
                 min_sep_km=0.0, rnorm=False, bc=0, ent_coef=0.01, ppo="seq", target_kl=None,
                 sep_value=False, fixed_sites=None, site_sampler=None, inner="greedy", ema=None,
                 site_window=None, site_sets=None, train_h=None, keep_ckpts=False):
        torch.manual_seed(seed)
        self.city, self.wl, self.sim, self.cfg = city, wl, sim, cfg
        self.mode, self.train_alpha = mode, train_alpha
        self.train_cfg = copy.copy(cfg)
        if train_alpha is not None:
            self.train_cfg.alpha = train_alpha
        self.catch, self.site_credit, self.rnorm = catch, site_credit, rnorm
        self.ent_coef = ent_coef
        self.ent_site = ent_coef if ent_site is None else ent_site
        self.min_sep_km, self.bc = min_sep_km, bc
        self.A = build_adj(city, graph=graph)
        self.rng = np.random.default_rng(seed)
        self.mean_dem = wl.mean_demand(0, wl.split)                       # (N, R) requests
        self.norm = self.mean_dem.mean(0) + 1e-12                          # (R,) per-type scale
        self.site_window, self.site_sets, self.train_h = site_window, site_sets, train_h
        self.keep_ckpts, self.ckpts = keep_ckpts, []
        self._win_cache = {}
        c = city.coords
        self.xy = (c - c.mean(0)) / (c.std(0) + 1e-9)
        self.n_feat = 2 + R + 1 + 1 + U + 1 + 2 + ((R + 1) if catch else 0)
        self.ppo, self.target_kl, self.sep_value = ppo, target_kl, sep_value
        self.fixed_sites = None if fixed_sites is None else np.sort(np.asarray(fixed_sites))
        self.diag = []
        self.site_sampler = site_sampler
        self.inner = inner
        self.ema = ema
        if site_sampler is not None:
            tot = city.base_demand[:wl.split].sum(0)
            self._sp = tot / tot.sum()
            r = np.random.default_rng(4242)
            self.val_site_sets = [np.sort(r.choice(city.N, cfg.K, replace=False, p=self._sp))
                                  for _ in range(3)]
        self.pi = Policy(self.n_feat, hid=hid, sep_value=sep_value)
        self.opt = torch.optim.Adam(self.pi.parameters(), lr=lr)
        self.train_log, self.val_log = [], []
        self.n_sims = 0          # training slot simulations (rollouts + BC data)
        self.n_val_sims = 0      # validation slot simulations (early stopping)
        self.rstat, self.sstat = RunningStat(), RunningStat()
        self.site_base = None
        self._near_cache = {}
        self.train_time = 0.0
        self.updates_done = 0

    # ---------------- features
    def _nearest(self, sites):
        key = tuple(int(x) for x in sites)
        if key not in self._near_cache:
            self._near_cache[key] = np.argmin(self.city.dist_km[:, sites], axis=1)
        return self._near_cache[key]

    def feats(self, dem_prev, sites=None, held=None, util=None, hour=0.0):
        N = self.city.N
        X = np.zeros((N, self.n_feat))
        X[:, :2] = self.xy
        X[:, 2:2 + R] = np.log1p(dem_prev / self.norm)
        X[:, 2 + R] = np.log1p((self.mean_dem / self.norm).sum(1) / R)
        if sites is not None:
            X[sites, 3 + R] = 1.0
            X[sites, 4 + R:4 + R + U] = held
            X[sites, 4 + R + U] = util
            if self.catch:
                K = len(sites)
                cat = np.zeros((K, R))
                np.add.at(cat, self._nearest(sites), dem_prev)
                c0 = 7 + R + U
                X[sites, c0:c0 + R] = np.log1p(cat / (self.norm * N / K))
                X[sites, c0 + R] = (self.cfg.mem_gb - held.astype(float) @ ITEM_MEM) / self.cfg.mem_gb
        X[:, 5 + R + U] = np.sin(2 * np.pi * hour / 24)
        X[:, 6 + R + U] = np.cos(2 * np.pi * hour / 24)
        return torch.tensor(X, dtype=torch.float32)

    def _window_mean(self):
        """Mean demand of a random site_window-slot window of the training part."""
        h = int(self.site_window)
        lo = int(self.rng.integers(0, max(1, self.wl.split - h)))
        if lo not in self._win_cache:
            self._win_cache[lo] = self.wl.mean_demand(lo, min(lo + h, self.wl.split))
        return self._win_cache[lo]

    def _site_logits(self, md=None):
        X0 = self.feats(self.mean_dem if md is None else md)
        with torch.no_grad():
            logits, v = self.pi(X0, self.A, 0)
        return X0, logits, v

    # ---------------- one episode
    def rollout(self, ep, greedy=False, sites=None):
        cfg, K = self.cfg, self.cfg.K
        dem, _, t0 = ep
        traj = []
        if sites is None:
            X0, logits, v = self._site_logits(self._window_mean() if (self.site_window and not greedy) else None)
            sites, m0, c0 = sample_sites(logits, K, greedy, self.city.dist_km, self.min_sep_km)
            traj.append(dict(X=X0, phase=0, masks=m0, ch=c0, v=float(v),
                             logp=float(seq_logp(logits, m0, c0)[0]),
                             lpv=pick_logp(logits, m0, c0)[0], r=0.0))
        prev, util = None, np.zeros(K)
        H = dem.shape[0] - 1
        stats = []
        static = (greedy_model_placement(self.city, sites, self.mean_dem, cfg)
                  if (self.mode != "joint" and self.inner == "static") else None)
        for t in range(1, H + 1):
            held = prev if prev is not None else np.zeros((K, U), dtype=bool)
            hour = hour_of(cfg, t0, t, self.city.start_hour)
            if self.mode == "joint":
                X = self.feats(dem[t - 1], sites, held, util, hour)
                with torch.no_grad():
                    logits, v = self.pi(X, self.A, 1, torch.tensor(sites), torch.tensor(held))
                place, m, c = sample_placement(logits, K, cfg.mem_gb, greedy)
                lp = float(seq_logp(logits, m, c)[0])
                lpv = pick_logp(logits, m, c)[0]
            elif static is not None:
                place = static.copy()
            else:
                place = greedy_model_placement(self.city, sites, dem[t - 1], cfg)
            place = coverage_repair(place)
            sw = swap_gb(prev, place)
            met = self.sim.run_slot(sites, place, dem[t])
            self.n_sims += 1
            cost = self.sim.slot_cost(met, sw, self.train_cfg)
            stats.append((cost, met, sw))
            if self.mode == "joint":
                traj.append(dict(X=X, phase=1, sites=torch.tensor(sites), held=torch.tensor(held),
                                 masks=m, ch=c, v=float(v), logp=lp, lpv=lpv, r=-cost))
            else:
                traj[0]["r"] += -cost / H
            prev, util = place, met["util"]
        return sites, traj, stats

    # ---------------- behaviour cloning of the greedy placement
    def bc_pretrain(self, n_eps, epochs=3, lr=1e-3, verbose=False):
        if self.mode != "joint" or n_eps <= 0:
            return
        t0w = time.time()
        cfg, K = self.cfg, self.cfg.K
        tot = self.city.base_demand[:self.wl.split].sum(0)
        p = tot / tot.sum()
        data = []
        for e in range(n_eps):
            dem, _, t0 = self.wl.episode(self.rng, "train")
            if e % 2 == 0:
                sites = np.sort(self.rng.choice(self.city.N, K, replace=False, p=p))
            else:
                sites = np.sort(self.rng.choice(self.city.N, K, replace=False))
            nearest = self._nearest(sites)
            prev, util = None, np.zeros(K)
            for t in range(1, dem.shape[0]):
                held = prev if prev is not None else np.zeros((K, U), dtype=bool)
                g = greedy_model_placement(self.city, sites, dem[t - 1], cfg)
                att = np.zeros((K, R)); np.add.at(att, nearest, dem[t - 1])
                order = []
                for s in range(K):
                    val = np.array([att[s, it[3]] * it[2] / it[1] for it in ITEMS])
                    order += [(s, int(u)) for u in np.argsort(-val) if g[s, u]]
                X = self.feats(dem[t - 1], sites, held, util, hour_of(cfg, t0, t, self.city.start_hour))
                ms, ch = teacher_sequence(g, order, cfg.mem_gb)
                data.append((X, torch.tensor(sites), torch.tensor(held), ms, ch))
                met = self.sim.run_slot(sites, g, dem[t]); self.n_sims += 1
                prev, util = g, met["util"]
        opt = torch.optim.Adam(self.pi.parameters(), lr=lr)
        for ep_i in range(epochs):
            self.rng.shuffle(data)
            tot_l = 0.0
            for i in range(0, len(data), 32):
                loss = 0.0
                for (X, s, h, ms, ch) in data[i:i + 32]:
                    logits, _ = self.pi(X, self.A, 1, s, h)
                    lp, _ = seq_logp(logits, ms, ch)
                    loss = loss - lp / len(ch)
                loss = loss / len(data[i:i + 32])
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.pi.parameters(), 1.0)
                opt.step(); tot_l += loss.item()
            if verbose:
                print(f"  [bc] epoch {ep_i} loss {tot_l / max(1, len(data) // 32):.4f}", flush=True)
        self.bc_time = time.time() - t0w

    # ---------------- PPO
    def update(self, batch, gamma=0.99, lam=0.95, clip=0.2, epochs=4, vf_coef=0.5):
        steps = []
        site_steps = []
        if self.rnorm:
            self.rstat.push([s["r"] for traj in batch for s in traj if s["phase"] == 1])
        rs = self.rstat.std if self.rnorm else 1.0
        sep = self.sep_value
        if self.site_credit or sep:
            Rep = []
            for traj in batch:
                if traj[0]["phase"] != 0:
                    continue
                if self.mode == "joint":
                    Rep.append(float(np.mean([s["r"] for s in traj[1:]])))
                else:
                    Rep.append(traj[0]["r"])
            Rep = np.array(Rep)
            if len(Rep):
                if self.site_credit == "loo" and len(Rep) > 1:
                    loo = (Rep.sum() - Rep) / (len(Rep) - 1)
                    d = Rep - loo
                    a_site = d / (d.std() + 1e-8)
                elif sep:
                    Vs = np.array([traj[0]["v"] for traj in batch if traj[0]["phase"] == 0])
                    self.sstat.push(Rep - Vs)
                    a_site = (Rep - Vs) / (self.sstat.std + 1e-8)
                else:
                    if self.site_base is None:
                        self.site_base = float(Rep.mean())
                    self.sstat.push(Rep - self.site_base)
                    a_site = (Rep - self.site_base) / (self.sstat.std + 1e-8)
                    self.site_base = 0.9 * self.site_base + 0.1 * float(Rep.mean())
                k = 0
                for traj in batch:
                    if traj[0]["phase"] == 0:
                        traj[0]["adv_n"] = float(a_site[k])
                        traj[0]["ret"] = float(Rep[k]) if (sep and self.site_credit != "loo") else None
                        k += 1
                        site_steps.append(traj[0])
        for traj in batch:
            seq = traj[1:] if ((self.site_credit or sep) and traj[0]["phase"] == 0) else traj
            if not seq:
                continue
            vals = [s["v"] for s in seq] + [0.0]
            adv, g = [], 0.0
            for k in reversed(range(len(seq))):
                d = seq[k]["r"] / rs + gamma * vals[k + 1] - vals[k]
                g = d + gamma * lam * g
                adv.insert(0, g)
            for s, a in zip(seq, adv):
                s["adv"], s["ret"] = a, a + s["v"]
                steps.append(s)
        if steps:
            A = np.array([s["adv"] for s in steps])
            A = (A - A.mean()) / (A.std() + 1e-8) if len(A) > 1 else A
            for s, a in zip(steps, A):
                s["adv_n"] = float(a)
        steps = steps + site_steps
        kls, cfs, n_mb, stopped = [], [], 0, False
        for _ in range(epochs):
            if stopped:
                break
            self.rng.shuffle(steps)
            for i in range(0, len(steps), 32):
                mb = steps[i:i + 32]
                loss = 0.0
                mb_kl, mb_cf, mb_n = 0.0, 0.0, 0
                for s in mb:
                    if s["phase"] == 0:
                        logits, v = self.pi(s["X"], self.A, 0)
                    else:
                        logits, v = self.pi(s["X"], self.A, 1, s["sites"], s["held"])
                    if self.ppo == "token":
                        lpv, ent = pick_logp(logits, s["masks"], s["ch"])
                        lr_ = lpv - s["lpv"]
                        ratio = torch.exp(lr_)
                        pg = -torch.min(ratio * s["adv_n"],
                                        torch.clamp(ratio, 1 - clip, 1 + clip) * s["adv_n"]).mean()
                    else:                                   # round-1 sequence-level ratio
                        lp, ent = seq_logp(logits, s["masks"], s["ch"])
                        lr_ = (lp - s["logp"]).reshape(1)
                        ratio = torch.exp(lr_)
                        pg = -torch.min(ratio * s["adv_n"],
                                        torch.clamp(ratio, 1 - clip, 1 + clip) * s["adv_n"]).sum()
                    with torch.no_grad():
                        rr = ratio.detach()
                        # averaged within the step first, then across steps (like the loss)
                        mb_kl += float(((rr - 1) - lr_.detach()).mean())
                        mb_cf += float(((rr - 1).abs() > clip).float().mean())
                        mb_n += 1
                    ec = self.ent_site if s["phase"] == 0 else self.ent_coef
                    loss = loss + pg - ec * ent
                    if s["ret"] is not None:
                        loss = loss + vf_coef * (v - s["ret"]) ** 2
                kl = mb_kl / max(mb_n, 1)
                kls.append(kl); cfs.append(mb_cf / max(mb_n, 1))
                if self.target_kl is not None and kl > 1.5 * self.target_kl:
                    stopped = True
                    break
                loss = loss / len(mb)
                self.opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.pi.parameters(), 0.5)
                self.opt.step(); n_mb += 1
        self.diag.append(dict(kl_mean=float(np.mean(kls)) if kls else 0.0,
                              kl_max=float(np.max(kls)) if kls else 0.0,
                              clipfrac=float(np.mean(cfs)) if cfs else 0.0,
                              n_mb=n_mb, n_mb_max=epochs * int(np.ceil(len(steps) / 32)),
                              early_stop=stopped))

    def val_cost(self, val_eps):
        if self.site_sampler is not None:
            cnt, cs = [0], []
            for sites in self.val_site_sets:
                pl = self.placer(sites)
                cs += [run_episode(self.city, self.cfg, self.sim, ep, sites, pl, counter=cnt)["cost"]
                       for ep in val_eps]
            self.n_val_sims += cnt[0]
            return float(np.mean(cs))
        sites = self.choose_sites()
        pl = self.placer(sites)
        cnt = [0]
        c = float(np.mean([run_episode(self.city, self.cfg, self.sim, ep, sites, pl, counter=cnt)["cost"]
                           for ep in val_eps]))
        self.n_val_sims += cnt[0]
        return c

    def train(self, n_updates=150, eps_per_update=8, log_every=10, verbose=True,
              val_eps=None, eval_every=25, patience=None):
        t0 = time.time()
        if self.bc:
            self.bc_pretrain(self.bc, verbose=verbose)
        best, best_state, bad = np.inf, None, 0
        ema_state = ({k: v.detach().clone().float() for k, v in self.pi.state_dict().items()}
                     if self.ema else None)

        def val_with_ema():
            if ema_state is None:
                return self.val_cost(val_eps), copy.deepcopy(self.pi.state_dict())
            live = copy.deepcopy(self.pi.state_dict())
            self.pi.load_state_dict(ema_state)
            c = self.val_cost(val_eps)
            self.pi.load_state_dict(live)
            return c, copy.deepcopy(ema_state)
        if val_eps:
            best, best_state = val_with_ema()
            self.val_log.append((0, best))
            if self.keep_ckpts:
                self.ckpts.append((0, best, copy.deepcopy(best_state)))
        u = -1
        for u in range(n_updates):
            batch, costs = [], []
            n_eps = self.site_sets or eps_per_update
            for _ in range(n_eps):
                ep = self.wl.episode(self.rng, "train", horizon=self.train_h)
                st = self.fixed_sites
                if self.site_sampler is not None:
                    st = np.sort(self.rng.choice(self.city.N, self.cfg.K, replace=False, p=self._sp))
                _, traj, stats = self.rollout(ep, sites=st)
                batch.append(traj)
                # log cost under the evaluation objective (cfg), even if trained with another alpha
                costs.append(np.mean([self.sim.slot_cost(m, sw, self.cfg) for _, m, sw in stats]))
            self.update(batch)
            if ema_state is not None:
                with torch.no_grad():
                    for k, v in self.pi.state_dict().items():
                        ema_state[k].mul_(self.ema).add_(v.float(), alpha=1.0 - self.ema)
            mc = float(np.mean(costs))
            self.train_log.append(mc)
            if verbose and (u % log_every == 0 or u == n_updates - 1):
                print(f"  [{self.mode}] update {u:4d}  train cost {mc:.4f}  ({time.time() - t0:.0f}s)", flush=True)
            if val_eps and ((u + 1) % eval_every == 0 or u == n_updates - 1):
                vc, st = val_with_ema()
                self.val_log.append((u + 1, vc))
                if self.keep_ckpts:
                    self.ckpts.append((u + 1, vc, copy.deepcopy(st)))
                if verbose:
                    print(f"  [{self.mode}] update {u + 1:4d}  VAL cost {vc:.4f}  (best {min(best, vc):.4f})", flush=True)
                if vc < best - 1e-6:
                    best, best_state, bad = vc, st, 0
                else:
                    bad += 1
                    if patience and bad >= patience:
                        break
        if best_state is not None:
            self.pi.load_state_dict(best_state)
        self.best_val = best
        self.updates_done = u + 1
        self.train_time = time.time() - t0
        return self.train_log

    # ---------------- deterministic evaluation interface
    def choose_sites(self):
        if self.fixed_sites is not None:
            return self.fixed_sites.copy()
        _, logits, _ = self._site_logits()
        return np.sort(sample_sites(logits, self.cfg.K, True, self.city.dist_km, self.min_sep_km)[0])

    def sample_site_sets(self, n):
        """Stochastic site sets from the trained site head (GA-warm initial population)."""
        _, logits, _ = self._site_logits()
        return [np.sort(sample_sites(logits, self.cfg.K, False, self.city.dist_km, self.min_sep_km)[0])
                for _ in range(n)]

    def placer(self, sites):
        sites = np.asarray(sites)
        static = (greedy_model_placement(self.city, sites, self.mean_dem, self.cfg)
                  if (self.mode != "joint" and self.inner == "static") else None)

        def f(t, dem_prev, prev, util, hour=0.0):
            K = len(sites)
            if static is not None:
                return static.copy()
            if self.mode != "joint":
                return greedy_model_placement(self.city, sites, dem_prev, self.cfg)
            held = prev if prev is not None else np.zeros((K, U), dtype=bool)
            X = self.feats(dem_prev, sites, held, util, hour)
            with torch.no_grad():
                logits, _ = self.pi(X, self.A, 1, torch.tensor(sites), torch.tensor(held))
            return sample_placement(logits, K, self.cfg.mem_gb, greedy=True)[0]
        return f
