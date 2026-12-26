"""
env.py (v3) - edge-AI simulator used by every method.

Changes with respect to v2 (supervisor review, Nov 2026; every change is documented in the paper):
  * deterministic, stable tie-breaking of the site processing order (v2 used an unstable sort, so
    the order of equal-demand sites depended on floating-point rounding)            [comment 14]
  * C = one GPU: 3.6e6 GPU-ms per 1-h slot (scaled by slot length)                    [comment 14]
  * demand scale calibrated on the TRAINING part of the trace only                     [Step 1]
  * kappa = 0.010 ms/km one way, from measured RTT-vs-distance regressions
    (Martinez et al., IEEE Network 2024: Europe RTT = 10.89 + 0.02 d ms)              [comment 13]
  * LLM served token by token: prefill + (n_out - 1) decode steps; every generated token
    traverses every shard and every shard boundary, plus the loop-back from the last to the
    first shard.  Each server is one NVIDIA T4 (16 GB).  Per-token time = MEASURED decode
    latency of Llama-2-7B fp16 on one T4, batch 1 (Hugging Face LLM-Perf leaderboard,
    optimum-benchmark 0.4.0, transformers 4.44.2, file perf-df-pytorch-cuda-unquantized-1xT4.csv,
    dataset commit 94a9713): 59.06-59.16 ms/token over 4 runs (sdpa/eager), 13.48 GB allocated.
    (v3-draft used 45 ms, a memory-bandwidth estimate; EdgeShard's 140 ms/token is fp32 on a
    Jetson AGX Orin, a different device and precision, and is no longer used.)
    The unit of service of the LLM is a generated token: an LLM request counts as N_OUT
    units in every request-weighted metric (latency, SLA, cloud fraction, traffic).  [comment 15]
  * time-varying request mix: each site's mix is modulated by a city-wide hourly profile
    (vision/traffic at rush hours, ASR/LLM in the evening)                            [comment 20]
  * per-type cloud fraction is reported                                                [comment 16]
Request types R: triage, asr, vision, traffic, llm.  Items U: one per small model + P LLM shards.
"""
import numpy as np

# ------------------------------------------------------------------ catalogue
REQ_TYPES = ["triage", "asr", "vision", "traffic", "llm"]
R = len(REQ_TYPES)
LLM_SHARDS = 4
LLM_N_IN = 32                 # prompt tokens (EdgeShard workload: 32 in, 96 out)
LLM_N_OUT = 96                # generated tokens per request
LLM_TOK_MS = 59.1             # decode time per token, whole model, batch 1 (measured, 1x T4 16 GB)
LLM_SHARD_TOK_MS = LLM_TOK_MS / LLM_SHARDS
LLM_ACT_TOK_MB = 4096 * 2 / 1e6              # one token's hidden state (fp16, d=4096) ~ 8 KB
LLM_ACT_PRE_MB = LLM_N_IN * LLM_ACT_TOK_MB   # prefill activations ~ 0.26 MB
# GPU time per request of the small models: MEASURED batch-1 latencies on one T4 where a comparable
# published benchmark exists (v3; the v2 values 8, 15, 6, 3 ms were assumptions):
#   triage  : ResNet-50 v1.5, PyTorch AMP, batch 1, T4 -> 12.96 ms   (NVIDIA DeepLearningExamples, NGC 21.03)
#   asr     : Jasper (333 M), PyTorch FP16, batch 1, 2 s audio, T4 -> 37.23 ms  (NVIDIA DLE, NGC 20.10)
#   vision  : YOLO11m, TensorRT 10, T4 -> 4.7 ms                       (Ultralytics YOLO11 model card)
#   traffic : no measured T4 benchmark for a traffic-forecasting GNN was found -> 3.0 ms kept (assumption)
SMALL_SVC = [12.96, 37.23, 4.7, 3.0]
# items: name, memory (GB), GPU time per REQUEST (ms), request type
ITEMS = [
    ("triage-cnn", 0.6, SMALL_SVC[0], 0),
    ("asr", 1.2, SMALL_SVC[1], 1),
    ("vision-det", 0.4, SMALL_SVC[2], 2),
    ("traffic-gnn", 0.3, SMALL_SVC[3], 3),
] + [(f"llm-shard{k}", 3.5, LLM_N_OUT * LLM_SHARD_TOK_MS, 4) for k in range(LLM_SHARDS)]
U = len(ITEMS)
ITEM_MEM = np.array([it[1] for it in ITEMS])
ITEM_SVC = np.array([it[2] for it in ITEMS])
SHARD_ITEMS = [U - LLM_SHARDS + k for k in range(LLM_SHARDS)]
TYPE_ITEM = {0: 0, 1: 1, 2: 2, 3: 3}
REQ_SVC = np.array(SMALL_SVC + [LLM_N_OUT * LLM_TOK_MS])          # GPU-ms per request
UNIT_W = np.array([1.0, 1.0, 1.0, 1.0, float(LLM_N_OUT)])           # service units per request
UNIT_SVC = REQ_SVC / UNIT_W                                         # GPU-ms per unit
LLM_TTFT_SLA = 1000.0
LLM_TPOT_SLA = 200.0
SLA_MS = np.array([60.0, 120.0, 60.0, 200.0, LLM_TTFT_SLA + (LLM_N_OUT - 1) * LLM_TPOT_SLA])
# city-wide base mix, defined over SERVICE UNITS (for the LLM: generated tokens)
BASE_MIX_UNITS = np.array([0.18, 0.22, 0.25, 0.15, 0.20])


def _bump(h, c, w=1.5):
    d = np.abs(((h - c) + 12.0) % 24.0 - 12.0)
    return np.exp(-0.5 * (d / w) ** 2)


def mix_profile(hour):
    """City-wide hourly multiplier per request type (time-varying mix, comment 20).
    vision and traffic peak at the commuting hours (08:00, 18:00), ASR and LLM in the evening
    (21:00), triage is flat.  hour: scalar or array -> (..., R)."""
    h = np.asarray(hour, dtype=float)
    rush = _bump(h, 8.0) + _bump(h, 18.0)
    eve = _bump(h, 21.0, 2.0)
    g = np.stack([np.ones_like(h), 1 + 0.5 * eve, 1 + 0.6 * rush, 1 + 0.6 * rush, 1 + 0.5 * eve], -1)
    return g


class Config:
    K = 20                  # number of edge servers
    mem_gb = 16.0           # GPU memory per server
    cap_ms = 3.6e6          # GPU-ms per 1-h slot per server = one GPU (scaled by slot length)
    target_util = 0.65      # average system utilisation the trace is scaled to
    rho_max = 0.92          # admission limit per server
    base_ms = 2.0           # access latency, one way
    per_km_ms = 0.010       # metro latency per km, one way (measured; Martinez et al. 2024)
    hop_ms = 1.5            # per inter-server hop for the prefill activations
    hop_tok_ms = 0.5        # per inter-server hop for one decode token
    cloud_ms = 180.0        # extra latency when served by the remote cloud
    cloud_tok_ms = None     # cloud LLM decode time per token; None = same as the edge (LLM_TOK_MS)
                            # sensitivity "a100": 23.7 ms (measured A100/T4 ratio of 7B models x 59.1)
    gamma_llm = None        # cloud cost per LLM unit (token); None = gamma_cloud
                            # sensitivity "price": from published API prices (see run_v3.CLOUD)
    w_sla = 1.0
    alpha = 0.05            # inter-server traffic (MB*km per unit)
    gamma_cloud = 0.5
    delta_swap = 0.005      # per GB reloaded
    horizon = 24
    slot_minutes = 60
    burst_rate = 0.15
    burst_factor = 5.0
    burst_radius_km = 2.0
    burst_spill = (0.3, 0.0)
    burst_dur = (2, 5)
    burst_pool = None
    mix_conc = 0.6
    time_mix = True         # time-varying request mix (comment 20)
    val_frac = 0.15
    test_frac = 0.25

    def cap(self):
        return self.cap_ms * self.slot_minutes / 60.0


def stable_desc(x):
    """Indices sorting x in decreasing order; ties broken by index (deterministic)."""
    x = np.asarray(x, dtype=float)
    return np.lexsort((np.arange(len(x)), -x))


# ------------------------------------------------------------------ workload
class Workload:
    """Turns a City (real per-site traffic) into per-type AI request demand (requests per slot)."""

    def __init__(self, city, cfg, seed=0, ref_K=None):
        self.city, self.cfg = city, cfg
        ref_K = cfg.K if ref_K is None else ref_K
        rng = np.random.default_rng(seed)
        self.mix_units = rng.dirichlet(cfg.mix_conc * R * BASE_MIX_UNITS, size=city.N)   # (N, R)
        T = city.T
        self.split = int(T * (1 - cfg.test_frac - cfg.val_frac))
        self.val_end = int(T * (1 - cfg.test_frac))
        self.bounds = dict(train=(0, self.split), val=(self.split, self.val_end), test=(self.val_end, T))
        self.start_hour = float(getattr(city, "start_hour", 0.0))
        # request mix per slot of the day: units modulated by the hourly profile, renormalised,
        # then converted from units to requests
        tr = city.base_demand[:self.split]                                  # (Ttr, N)
        hrs = self.hour_of_slot(np.arange(self.split))
        mix_u = self._mix_units_at(hrs)                                     # (Ttr, N, R)
        units_gpu = (mix_u * UNIT_SVC).sum(-1)                              # GPU-ms per unit
        mean_gpu = float((tr * units_gpu).sum(1).mean())
        # scale so the mean total GPU demand over the TRAINING slots = target_util * K * C
        self.scale = cfg.target_util * ref_K * cfg.cap() / (mean_gpu + 1e-9)

    def hour_of_slot(self, t):
        return (self.start_hour + np.asarray(t) * self.cfg.slot_minutes / 60.0) % 24.0

    def _mix_units_at(self, hours):
        """(len(hours), N, R) unit mix of every site at the given hours."""
        if not self.cfg.time_mix:
            return np.broadcast_to(self.mix_units, (len(np.atleast_1d(hours)),) + self.mix_units.shape)
        g = mix_profile(np.atleast_1d(hours))                               # (T, R)
        m = self.mix_units[None] * g[:, None, :]
        return m / m.sum(-1, keepdims=True)

    def mean_demand(self, lo, hi):
        """Mean per-type demand in REQUESTS over slots [lo, hi) (no bursts)."""
        base = self.city.base_demand[lo:hi]
        mu = self._mix_units_at(self.hour_of_slot(np.arange(lo, hi)))
        return (base[:, :, None] * mu / UNIT_W).mean(0) * self.scale

    def episode(self, rng, part="train", window=None, horizon=None):
        """Returns (dem (H+1,N,R) in requests, burst_mask (H+1,N), t0).  horizon overrides
        cfg.horizon (short training episodes of the many-site-sets variant)."""
        cfg = self.cfg
        H = cfg.horizon if horizon is None else int(horizon)
        lo, hi = window if window is not None else self.bounds[part]
        if hi - lo <= H + 1:
            raise ValueError("Trace too short for the chosen horizon/split")
        t0 = int(rng.integers(lo, hi - H - 1))
        base = self.city.base_demand[t0:t0 + H + 1] * self.scale            # (H+1, N) units
        mu = self._mix_units_at(self.hour_of_slot(np.arange(t0, t0 + H + 1)))
        dem = base[:, :, None] * mu                                         # units
        burst_mask = np.zeros((H + 1, self.city.N))
        n_b = rng.poisson(cfg.burst_rate * H)
        pool = cfg.burst_pool
        for _ in range(n_b):
            c = rng.integers(self.city.N) if pool is None else int(rng.choice(pool))
            s = rng.integers(1, H + 1)
            d = rng.integers(*cfg.burst_dur)
            near = self.city.dist_km[c] <= cfg.burst_radius_km
            burst_mask[s:s + d, near] = 1.0
        mult = np.ones_like(dem)
        mult[:, :, 0] += (cfg.burst_factor - 1.0) * burst_mask
        mult[:, :, 1] += cfg.burst_spill[0] * burst_mask
        mult[:, :, 2] += cfg.burst_spill[1] * burst_mask
        dem = dem * mult / UNIT_W                                           # -> requests
        return dem, burst_mask, t0


# ------------------------------------------------------------------ simulator
class Simulator:
    def __init__(self, city, cfg):
        self.city, self.cfg = city, cfg
        self.D = city.dist_km

    def run_slot(self, sites, place, dem_t, collect=False, area=None):
        """
        sites : (K,) site indices of servers;  place : (K, U) bool;  dem_t : (N, R) requests.
        Routing rule G (fixed, identical for all methods): types in the order triage, asr,
        vision, traffic, llm; sites in decreasing order of total demand (ties: site index);
        small-model requests go to the nearest server holding the item with capacity left,
        LLM requests along a shard path built shard by shard (stay on the previous hop's
        server if it holds the next shard and has capacity, else nearest such server);
        the remainder goes to the cloud.  Metrics are weighted by service units (UNIT_W).
        """
        cfg = self.cfg
        K = len(sites)
        capv = cfg.cap()
        cap = [float(capv * cfg.rho_max)] * K
        used = [0.0] * K
        Dsite_np = self.D[:, sites]                                          # (N, K)
        order_srv = np.argsort(Dsite_np, axis=1, kind="stable").tolist()
        Dsite = Dsite_np.tolist()
        Dss = self.D[np.ix_(sites, sites)].tolist()
        dem = dem_t.tolist()
        tot_i = dem_t.sum(1)
        # scale-free key, so the order (and every result) is invariant to the unit of demand
        site_order = stable_desc(np.round(tot_i / (tot_i.max() + 1e-300), 12)).tolist()
        tiny = 1e-12 * capv                                                  # GPU-ms
        place_l = place.tolist()
        flows = []
        for r in range(R):
            if r in TYPE_ITEM:
                u = TYPE_ITEM[r]
                svc = float(ITEM_SVC[u])
                hosts_ok = [place_l[s][u] for s in range(K)]
                for i in site_order:
                    a = dem[i][r]
                    if a * svc <= tiny:
                        continue
                    for s in order_srv[i]:
                        if not hosts_ok[s]:
                            continue
                        if cap[s] - used[s] <= tiny:
                            continue
                        take = min(a, (cap[s] - used[s]) / svc)
                        used[s] += take * svc
                        flows.append((i, r, take, [s]))
                        a -= take
                        if a * svc <= tiny:
                            break
                    if a * svc > tiny:
                        flows.append((i, r, a, None))
            else:
                svc = float(ITEM_SVC[SHARD_ITEMS[0]])
                thr = 1e-9 * capv
                host_lists = [[s for s in range(K) if place_l[s][u]] for u in SHARD_ITEMS]
                for i in site_order:
                    a = dem[i][r]
                    if a * svc <= tiny:
                        continue
                    guard = 0
                    while a * svc > tiny and guard < 3 * K:
                        guard += 1
                        path, ok = [], True
                        drow = Dsite[i]
                        for hl in host_lists:
                            cand = [s for s in hl if cap[s] - used[s] > thr]
                            if not cand:
                                ok = False
                                break
                            if path and path[-1] in cand:
                                s = path[-1]
                            else:
                                s = min(cand, key=lambda x: (drow[x], x))
                            path.append(s)
                            drow = Dss[s]
                        if not ok:
                            break
                        need = {}
                        for s in path:
                            need[s] = need.get(s, 0) + svc
                        take = min([a] + [(cap[s] - used[s]) / need[s] for s in need])
                        if take * svc <= tiny:
                            break
                        for s in need:
                            used[s] += take * need[s]
                        flows.append((i, r, take, path))
                        a -= take
                    if a * svc > tiny:
                        flows.append((i, r, a, None))

        used_np = np.array(used)
        rho = np.clip(used_np / capv, 0, 0.99)
        qf = (1.0 / (1.0 - rho)).tolist()
        tot = lat_sum = cloud = route = sla_v = latn = 0.0
        b_tot = b_lat = b_sla = b_latn = 0.0
        area_l = area.tolist() if area is not None else None
        lat_w = [] if collect else None
        pt = [[0.0, 0.0, 0.0] for _ in range(R)]                            # units, units*lat, cloud units
        sla = SLA_MS.tolist(); item_svc = ITEM_SVC.tolist(); uw = UNIT_W.tolist()
        base, pkm, hop, hop_t = cfg.base_ms, cfg.per_km_ms, cfg.hop_ms, cfg.hop_tok_ms
        n_dec = LLM_N_OUT - 1
        tok = LLM_SHARD_TOK_MS
        for (i, r, a, path) in flows:
            w = a * uw[r]
            if path is None:
                if r in TYPE_ITEM:
                    lat = cfg.cloud_ms + item_svc[TYPE_ITEM[r]]
                else:
                    lat = cfg.cloud_ms + LLM_N_OUT * (LLM_TOK_MS if cfg.cloud_tok_ms is None
                                                      else cfg.cloud_tok_ms)
                cloud += w
                pt[r][2] += w
            elif r in TYPE_ITEM:
                lat = 2.0 * (base + pkm * Dsite[i][path[0]]) + item_svc[TYPE_ITEM[r]] * qf[path[0]]
            else:
                comp = 0.0                                                  # one pass over the shards
                hops_n = 0
                hop_km = 0.0
                for k, s in enumerate(path):
                    comp += tok * qf[s]
                    if k > 0 and path[k - 1] != s:
                        hops_n += 1
                        hop_km += Dss[path[k - 1]][s]
                lb = path[-1] != path[0]                                    # loop-back to shard 1
                lb_km = Dss[path[-1]][path[0]] if lb else 0.0
                prefill = comp + hops_n * hop + pkm * hop_km
                decode = comp + (hops_n + lb) * hop_t + pkm * (hop_km + lb_km)
                lat = (base + pkm * Dsite[i][path[0]]) + prefill + n_dec * decode \
                    + (base + pkm * Dsite[i][path[-1]])
                route += a * (LLM_ACT_PRE_MB * (hops_n + hop_km)
                              + n_dec * LLM_ACT_TOK_MB * ((hops_n + lb) + hop_km + lb_km))
            tot += w
            lat_sum += w * lat
            viol = lat > sla[r]
            sla_v += w * viol
            latn += w * lat / sla[r]
            if area_l is not None and area_l[i]:
                b_tot += w; b_lat += w * lat; b_sla += w * viol; b_latn += w * lat / sla[r]
            pt[r][0] += w
            pt[r][1] += w * lat
            if collect:
                lat_w.append((lat, w))
        tot = max(tot, 1e-12)
        m = dict(requests=tot, mean_lat=lat_sum / tot, cloud_frac=cloud / tot,
                 route_per_req=route / tot, sla_viol=sla_v / tot, mean_latn=latn / tot,
                 util=used_np / capv, per_type=np.array(pt), lat_w=lat_w,
                 burst=(b_tot, b_lat, b_sla, b_latn))
        return m

    def slot_cost(self, m, swap_gb, cfg=None):
        c = cfg or self.cfg
        if c.gamma_llm is None:
            cl = c.gamma_cloud * m["cloud_frac"]
        else:                                    # LLM tokens charged gamma_llm, other units gamma_cloud
            llm = m["per_type"][4][2] / m["requests"]
            cl = c.gamma_cloud * (m["cloud_frac"] - llm) + c.gamma_llm * llm
        return (m["mean_latn"] + c.w_sla * m["sla_viol"] + cl
                + c.delta_swap * swap_gb + c.alpha * m["route_per_req"])


# ------------------------------------------------------------------ helpers
def coverage_repair(place, rng=None):
    """Guarantee that every item exists on at least one server (applied to ALL methods)."""
    place = place.copy()
    for u in range(U):
        if place[:, u].any():
            continue
        free = Config.mem_gb - (place * ITEM_MEM).sum(1)
        s = int(np.argmax(free))
        if free[s] < ITEM_MEM[u]:
            for v in np.argsort(ITEM_MEM, kind="stable"):
                if place[s, v] and place[:, v].sum() > 1:
                    place[s, v] = False
                    if Config.mem_gb - (place[s] * ITEM_MEM).sum() >= ITEM_MEM[u]:
                        break
        if Config.mem_gb - (place[s] * ITEM_MEM).sum() >= ITEM_MEM[u]:
            place[s, u] = True
    return place


def greedy_model_placement(city, sites, dem_est, cfg):
    """Demand-density greedy: credit each server with the demand of the sites for which it is
    nearest; fill memory in decreasing order of credited GPU time per GB (ties: item index)."""
    K = len(sites)
    nearest = np.argmin(city.dist_km[:, sites], axis=1)
    attracted = np.zeros((K, R))
    np.add.at(attracted, nearest, dem_est)
    place = np.zeros((K, U), dtype=bool)
    for s in range(K):
        val = np.array([attracted[s, r] * svc / mem for (_, mem, svc, r) in ITEMS])
        free = cfg.mem_gb
        for u in stable_desc(val):
            if val[u] <= 0:
                continue
            if ITEM_MEM[u] <= free:
                place[s, u] = True
                free -= ITEM_MEM[u]
    return coverage_repair(place)


def swap_gb(prev, new):
    if prev is None:
        return 0.0
    return float(((new & ~prev) * ITEM_MEM).sum())


def hour_of(cfg, t0, t, start_hour=0.0):
    return (start_hour + (t0 + t) * cfg.slot_minutes / 60.0) % 24.0


def run_episode(city, cfg, sim, ep, sites, placer, collect=False, counter=None):
    """Run one episode ep=(dem, burst_mask, t0) with fixed sites and a per-slot placement
    function placer(t, dem_prev, prev_place, util_prev, hour) -> (K,U) bool."""
    dem, bmask, t0 = ep
    H = dem.shape[0] - 1
    sh = float(getattr(city, "start_hour", 0.0))
    prev, util = None, np.zeros(len(sites))
    out = dict(cost=0.0, lat=0.0, latn=0.0, cloud=0.0, route=0.0, sla=0.0, swap=0.0, req=0.0,
               util_std=0.0, lat_w=[], per_type=np.zeros((R, 3)),
               b_req=0.0, b_lat=0.0, b_sla=0.0, b_latn=0.0)
    for t in range(1, H + 1):
        place = coverage_repair(placer(t, dem[t - 1], prev, util, hour_of(cfg, t0, t, sh)))
        sw = swap_gb(prev, place)
        area = bmask[t] > 0 if bmask is not None and bmask[t].any() else None
        m = sim.run_slot(sites, place, dem[t], collect=collect, area=area)
        if counter is not None:
            counter[0] += 1
        c = sim.slot_cost(m, sw, cfg)
        w = m["requests"]
        out["cost"] += c / H
        out["latn"] += m["mean_latn"] * w
        bt, bl, bs, bn = m["burst"]
        out["b_req"] += bt; out["b_lat"] += bl; out["b_sla"] += bs; out["b_latn"] += bn
        out["lat"] += m["mean_lat"] * w
        out["cloud"] += m["cloud_frac"] * w
        out["route"] += m["route_per_req"] * w
        out["sla"] += m["sla_viol"] * w
        out["req"] += w
        out["swap"] += sw
        out["util_std"] += m["util"].std() / H
        out["per_type"] += m["per_type"]
        if collect:
            out["lat_w"].extend(m["lat_w"])
        prev, util = place, m["util"]
    for k in ("lat", "latn", "cloud", "route", "sla"):
        out[k] /= max(out["req"], 1e-12)
    nb = out["req"] - out["b_req"]
    out["nb_lat"] = (out["lat"] * out["req"] - out["b_lat"]) / max(nb, 1e-12)
    out["nb_sla"] = (out["sla"] * out["req"] - out["b_sla"]) / max(nb, 1e-12)
    for k in ("b_lat", "b_sla", "b_latn"):
        out[k] /= max(out["b_req"], 1e-12)
    out["b_share"] = out["b_req"] / max(out["req"], 1e-12)
    return out
