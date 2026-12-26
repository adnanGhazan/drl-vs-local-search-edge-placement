"""
rev1_lib.py - simulator options, instrumented evaluation and discrete-event simulation of Revision 1.

SimulatorX    env.Simulator with a changed processing order, limited cloud capacity, and a record of all flows
evaluate_x    evaluation that also returns the cost terms, coverage repairs and shard paths (and the DES)
des_terms     discrete-event simulation (FIFO servers, Poisson arrivals, constant service times) of one slot
"""
import heapq
import os
import time

import numpy as np

import env as E
from env import ITEM_MEM, coverage_repair, swap_gb

DES_WARMUP_MS = 60000.0
DES_WINDOW_MS = 120000.0
SIM_CASES = {
    "cloud50": dict(cloud_cap=0.5), "llmfirst": dict(order=(4, 0, 1, 2, 3)),
    "slahalf": dict(sla_scale=0.5), "sladouble": dict(sla_scale=2.0), "llm135": dict(llm_shard_gb=3.375)}
GA_DEFAULT = dict(pop=30, pm=0.2, nb=7, tour=3, elite=2)
SA_DEFAULT = dict(T0=0.01, T1=0.0002, law="geometric")
JSA_DEFAULT = dict(T0=0.01, T1=0.0002, law="geometric", p_site=0.3, p_near=0.7)
_GA = dict(pop=[20, 30, 50, 80], pm=(0.05, 0.4), nb=[3, 5, 7, 11], tour=[2, 3, 5], elite=[1, 2, 4])
_SA = dict(T0=(0.002, 0.05, "log"), T1=(1e-5, 1e-3, "log"), law=["geometric", "linear"])
TUNE_SPACE = {"ga": _GA, "gasa": dict(_GA, **_SA), "jsa": dict(_SA, p_site=(0.1, 0.6), p_near=(0.4, 0.9))}
TUNE_DEFAULT = {"ga": GA_DEFAULT, "gasa": dict(GA_DEFAULT, **SA_DEFAULT), "jsa": JSA_DEFAULT}
TUNE_SEED = {"ga": 101, "gasa": 202, "jsa": 303}


class SimulatorX(E.Simulator):
    """env.Simulator with the options of E10 and a record of the flows.

    order        processing order of the request types (default 0..4 = triage, ASR, vision, traffic, LLM)
    proportional first pass: every type may use at most its share of each server's capacity (share =
                 its fraction of the slot's GPU demand); second pass in the default order with what is left
    cloud_cap    cloud capacity as a fraction of the slot's LLM token demand; LLM tokens beyond it that
                 fall back to the cloud count as SLA violations
    record       m["flows"] = [(site, type, requests, path or None, latency ms, violation fraction)]"""

    def __init__(self, city, cfg, order=None, proportional=False, cloud_cap=None, record=False):
        super().__init__(city, cfg)
        self.order = tuple(range(E.R)) if order is None else tuple(order)
        self.proportional, self.cloud_cap, self.record = proportional, cloud_cap, record

    def run_slot(self, sites, place, dem_t, collect=False, area=None):
        cfg = self.cfg
        R, TYPE_ITEM, ITEM_SVC, SHARD_ITEMS = E.R, E.TYPE_ITEM, E.ITEM_SVC, E.SHARD_ITEMS
        K = len(sites)
        capv = cfg.cap()
        cap = [float(capv * cfg.rho_max)] * K
        used = [0.0] * K
        Dsite_np = self.D[:, sites]
        order_srv = np.argsort(Dsite_np, axis=1, kind="stable").tolist()
        Dsite = Dsite_np.tolist()
        Dss = self.D[np.ix_(sites, sites)].tolist()
        dem = dem_t.tolist()
        tot_i = dem_t.sum(1)
        site_order = E.stable_desc(np.round(tot_i / (tot_i.max() + 1e-300), 12)).tolist()
        tiny = 1e-12 * capv
        place_l = place.tolist()
        flows = []

        def route(r, amt, cap, used, to_cloud):
            """Route amt[i] requests of type r of every site; returns what is left per site."""
            left = list(amt)
            if r in TYPE_ITEM:
                u = TYPE_ITEM[r]
                svc = float(ITEM_SVC[u])
                hosts_ok = [place_l[s][u] for s in range(K)]
                for i in site_order:
                    a = left[i]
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
                    if a * svc > tiny and to_cloud:
                        flows.append((i, r, a, None)); a = 0.0
                    left[i] = a
            else:
                svc = float(ITEM_SVC[SHARD_ITEMS[0]])
                thr = 1e-9 * capv
                host_lists = [[s for s in range(K) if place_l[s][u]] for u in SHARD_ITEMS]
                for i in site_order:
                    a = left[i]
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
                    if a * svc > tiny and to_cloud:
                        flows.append((i, r, a, None)); a = 0.0
                    left[i] = a
            return left

        if not self.proportional:
            for r in self.order:
                route(r, [dem[i][r] for i in range(len(dem))], cap, used, True)
        else:
            gpu = np.array([float(dem_t[:, r].sum()) * float(E.REQ_SVC[r]) for r in range(R)])
            share = gpu / max(gpu.sum(), 1e-300)
            rest = {}
            for r in range(R):
                cap_r = [c * float(share[r]) for c in cap]
                used_r = [0.0] * K
                rest[r] = route(r, [dem[i][r] for i in range(len(dem))], cap_r, used_r, False)
                for s in range(K):
                    used[s] += used_r[s]
            for r in self.order:
                route(r, rest[r], cap, used, True)

        used_np = np.array(used)
        rho = np.clip(used_np / capv, 0, 0.99)
        qf = (1.0 / (1.0 - rho)).tolist()
        excess = 0.0
        if self.cloud_cap is not None:
            # plain additions, one after the other: the built-in sum() rounds differently since Python 3.12
            llm_tot = llm_cloud = 0.0
            for (_, r, a, p) in flows:
                if r == 4:
                    llm_tot += a
                    if p is None:
                        llm_cloud += a
            if llm_cloud > 0:
                excess = max(0.0, llm_cloud - self.cloud_cap * llm_tot) / llm_cloud
        tot = lat_sum = cloud = route_t = sla_v = latn = 0.0
        b_tot = b_lat = b_sla = b_latn = 0.0
        area_l = area.tolist() if area is not None else None
        lat_w = [] if collect else None
        rec = [] if self.record else None
        pt = [[0.0, 0.0, 0.0] for _ in range(R)]
        sla = E.SLA_MS.tolist(); item_svc = ITEM_SVC.tolist(); uw = E.UNIT_W.tolist()
        base, pkm, hop, hop_t = cfg.base_ms, cfg.per_km_ms, cfg.hop_ms, cfg.hop_tok_ms
        n_dec = E.LLM_N_OUT - 1
        tok = E.LLM_SHARD_TOK_MS
        for (i, r, a, path) in flows:
            w = a * uw[r]
            if path is None:
                if r in TYPE_ITEM:
                    lat = cfg.cloud_ms + item_svc[TYPE_ITEM[r]]
                else:
                    lat = cfg.cloud_ms + E.LLM_N_OUT * (E.LLM_TOK_MS if cfg.cloud_tok_ms is None
                                                        else cfg.cloud_tok_ms)
                cloud += w
                pt[r][2] += w
            elif r in TYPE_ITEM:
                lat = 2.0 * (base + pkm * Dsite[i][path[0]]) + item_svc[TYPE_ITEM[r]] * qf[path[0]]
            else:
                comp = 0.0
                hops_n = 0
                hop_km = 0.0
                for k, s in enumerate(path):
                    comp += tok * qf[s]
                    if k > 0 and path[k - 1] != s:
                        hops_n += 1
                        hop_km += Dss[path[k - 1]][s]
                lb = path[-1] != path[0]
                lb_km = Dss[path[-1]][path[0]] if lb else 0.0
                prefill = comp + hops_n * hop + pkm * hop_km
                decode = comp + (hops_n + lb) * hop_t + pkm * (hop_km + lb_km)
                lat = (base + pkm * Dsite[i][path[0]]) + prefill + n_dec * decode \
                    + (base + pkm * Dsite[i][path[-1]])
                route_t += a * (E.LLM_ACT_PRE_MB * (hops_n + hop_km)
                                + n_dec * E.LLM_ACT_TOK_MB * ((hops_n + lb) + hop_km + lb_km))
            tot += w
            lat_sum += w * lat
            viol = lat > sla[r]
            if excess > 0.0 and path is None and r == 4 and not viol:
                viol = excess
            sla_v += w * viol
            latn += w * lat / sla[r]
            if area_l is not None and area_l[i]:
                b_tot += w; b_lat += w * lat; b_sla += w * viol; b_latn += w * lat / sla[r]
            pt[r][0] += w
            pt[r][1] += w * lat
            if collect:
                lat_w.append((lat, w))
            if rec is not None:
                rec.append((i, r, a, path, lat, float(viol)))
        tot = max(tot, 1e-12)
        m = dict(requests=tot, mean_lat=lat_sum / tot, cloud_frac=cloud / tot,
                 route_per_req=route_t / tot, sla_viol=sla_v / tot, mean_latn=latn / tot,
                 util=used_np / capv, per_type=np.array(pt), lat_w=lat_w,
                 burst=(b_tot, b_lat, b_sla, b_latn))
        if rec is not None:
            m["flows"] = rec
        return m


def apply_case(case):
    """Changes the module-level constants of env in place (each job is its own process) and returns
    the SimulatorX options of the case."""
    o = dict(SIM_CASES.get(case, {}))
    if "sla_scale" in o:
        E.SLA_MS *= o.pop("sla_scale")
    if "llm_sla_ms" in o:
        E.SLA_MS[4] = o.pop("llm_sla_ms")
    if "llm_shard_gb" in o:
        g = o.pop("llm_shard_gb")
        for u in E.SHARD_ITEMS:
            E.ITEM_MEM[u] = g
            nm, _, svc, r = E.ITEMS[u]
            E.ITEMS[u] = (nm, g, svc, r)
        # 4 x 3.375 + 2.5 = 16.0 GB exactly: allow for rounding in the memory checks
        E.Config.mem_gb = 16.0 + 1e-9
    return dict(order=o.get("order"), proportional=o.get("proportional", False), cloud_cap=o.get("cloud_cap"))


def static_placer(b):
    return lambda *a, **k: b.copy()


def evaluate_x(city, cfg, sim, eps, sites, placer, des=False, des_seed=0):
    """Re-implementation of run_v3.evaluate with SimulatorX(record=True): per-slot cost terms,
    coverage repair, shard-path statistics and, with des=True, the discrete-event simulation of every
    slot.  Its cost equals run_v3.evaluate (checked in sol jobs)."""
    simx = sim if isinstance(sim, SimulatorX) and sim.record else SimulatorX(city, cfg, record=True)
    sh = float(getattr(city, "start_hour", 0.0))
    T = {k: 0.0 for k in ("L", "V", "C", "W", "G")}
    rep = dict(slots=0, changed=0, added=0.0, removed=0.0)
    llm = dict(edge_units=0.0, multi_units=0.0, hops_units=0.0, servers_units=0.0, cloud_units=0.0, units=0.0)
    ep_cost, n_slots = [], 0
    dres = dict(J_mm1=[], J_des=[], bands={}, slots=0, events=0, time_s=0.0) if des else None
    slot_ms = cfg.slot_minutes * 60000.0
    for e_i, ep in enumerate(eps):
        dem, bmask, t0 = ep
        H = dem.shape[0] - 1
        prev, util, c_ep = None, np.zeros(len(sites)), 0.0
        jm, jd = 0.0, 0.0
        for t in range(1, H + 1):
            raw = np.asarray(placer(t, dem[t - 1], prev, util, E.hour_of(cfg, t0, t, sh)), dtype=bool)
            place = coverage_repair(raw)
            rep["slots"] += 1
            if np.any(place != raw):
                rep["changed"] += 1
                rep["added"] += float((place & ~raw).sum()); rep["removed"] += float((raw & ~place).sum())
            sw = swap_gb(prev, place)
            area = bmask[t] > 0 if bmask is not None and bmask[t].any() else None
            m = simx.run_slot(sites, place, dem[t], area=area)
            c = simx.slot_cost(m, sw, cfg)
            if cfg.gamma_llm is None:
                cl = cfg.gamma_cloud * m["cloud_frac"]
            else:
                l_ = m["per_type"][4][2] / m["requests"]
                cl = cfg.gamma_cloud * (m["cloud_frac"] - l_) + cfg.gamma_llm * l_
            for k, v in (("L", m["mean_latn"]), ("V", cfg.w_sla * m["sla_viol"]), ("C", cl),
                         ("W", cfg.delta_swap * sw), ("G", cfg.alpha * m["route_per_req"])):
                T[k] += v
            c_ep += c / H; n_slots += 1
            for (i, r, a, path, lat, viol) in m["flows"]:
                if r != 4:
                    continue
                w = a * E.UNIT_W[4]
                llm["units"] += w
                if path is None:
                    llm["cloud_units"] += w
                    continue
                ns = len(set(path))
                llm["edge_units"] += w
                llm["servers_units"] += w * ns
                llm["hops_units"] += w * sum(1 for k in range(1, len(path)) if path[k] != path[k - 1])
                if ns > 1:
                    llm["multi_units"] += w
            if des:
                t1 = time.time()
                dl, dv, nev = des_terms(m, sites, simx, slot_ms, seed=des_seed * 100003 + e_i * 1009 + t,
                                        bands=dres["bands"])
                dres["time_s"] += time.time() - t1; dres["events"] += nev; dres["slots"] += 1
                jm += c / H
                jd += (c - m["mean_latn"] - cfg.w_sla * m["sla_viol"] + dl + cfg.w_sla * dv) / H
            prev, util = place, m["util"]
        ep_cost.append(c_ep)
        if des:
            dres["J_mm1"].append(jm); dres["J_des"].append(jd)
    out = dict(cost=float(np.mean(ep_cost)), ep_cost=ep_cost, terms={k: v / n_slots for k, v in T.items()},
               repair=rep, llm=llm)
    if des:
        out["des"] = dres
    return out


def _bandix(u):
    return 0 if u < 0.5 else (1 if u < 0.8 else 2)


def des_terms(m, sites, sim, slot_ms, seed, bands):
    """DES of one slot from the flows of SimulatorX.  Returns the slot's normalized latency and SLA
    violation under the DES (cloud flows keep their latency) and accumulates, per (type, utilization
    band), the M/M/1 and DES latencies in `bands`."""
    cfg = sim.cfg
    D = sim.D
    util = m["util"]
    flows = m["flows"]
    sla = E.SLA_MS
    svc_small = E.ITEM_SVC
    tok = E.LLM_SHARD_TOK_MS
    n_out = E.LLM_N_OUT
    base, pkm, hop, hop_t = cfg.base_ms, cfg.per_km_ms, cfg.hop_ms, cfg.hop_tok_ms
    rng = np.random.default_rng(seed)
    T_end = DES_WARMUP_MS + DES_WINDOW_MS
    ev = []                                   # (time, seq, flow, request state)
    seq = 0
    edge = [(f, fl) for f, fl in enumerate(flows) if fl[3] is not None and fl[2] > 0]
    stat = {f: [0, 0.0, 0.0] for f, _ in edge}    # samples, sum latency, sum violations
    for f, (i, r, a, path, lat, viol) in edge:
        lam = a / slot_ms
        k = rng.poisson(lam * T_end)
        if k == 0:
            continue
        ts = np.sort(rng.uniform(0.0, T_end, k))
        gs = [sites[s] for s in path]
        din = D[i, gs[0]]
        for t in ts:
            ev.append((float(t) + base + pkm * din, seq, f, [float(t), 0, 0])); seq += 1
    heapq.heapify(ev)
    free_at = {}
    n_ev = 0
    while ev:
        t, _, f, st = heapq.heappop(ev)
        n_ev += 1
        i, r, a, path, lat, viol = flows[f]
        if r != 4:
            s = path[0]
            svc = float(svc_small[E.TYPE_ITEM[r]])
            dep = max(t, free_at.get(s, 0.0)) + svc
            free_at[s] = dep
            if st[0] >= DES_WARMUP_MS:
                L = dep + base + pkm * D[i, sites[s]] - st[0]
                x = stat[f]; x[0] += 1; x[1] += L; x[2] += float(L > sla[r])
            continue
        k, ps = st[1], st[2]                  # shard index on the path, pass (0 = prefill)
        s = path[k]
        dep = max(t, free_at.get(s, 0.0)) + tok
        free_at[s] = dep
        P = len(path)
        if k < P - 1:
            nxt = path[k + 1]
            h = 0.0 if nxt == s else (hop if ps == 0 else hop_t) + pkm * D[sites[s], sites[nxt]]
            st[1] = k + 1
            heapq.heappush(ev, (dep + h, seq, f, st)); seq += 1
        elif ps < n_out - 1:
            nxt = path[0]
            h = 0.0 if nxt == s else hop_t + pkm * D[sites[s], sites[nxt]]
            st[1], st[2] = 0, ps + 1
            heapq.heappush(ev, (dep + h, seq, f, st)); seq += 1
        elif st[0] >= DES_WARMUP_MS:
            L = dep + base + pkm * D[i, sites[path[-1]]] - st[0]
            x = stat[f]; x[0] += 1; x[1] += L; x[2] += float(L > sla[4])
    tot = lsum = vsum = 0.0
    for f, (i, r, a, path, lat, viol) in enumerate(flows):
        w = a * E.UNIT_W[r]
        tot += w
        if path is not None and f in stat and stat[f][0] > 0:
            n, sl, sv = stat[f]
            mean_l, vf = sl / n, sv / n
            u = max(util[s] for s in path)
            b = bands.setdefault((r, _bandix(u)), [0.0, 0.0, 0.0, 0])   # w*mm1, w, sum des, n des
            b[0] += a * lat; b[1] += a; b[2] += sl; b[3] += n
        else:
            mean_l, vf = lat, viol
        lsum += w * mean_l / sla[r]
        vsum += w * vf
    tot = max(tot, 1e-12)
    return lsum / tot, vsum / tot, n_ev


def check_des(rho=0.7, tau_ms=10.0, window_ms=600000.0):
    """One server, one small type, Poisson arrivals: the DES wait must match M/D/1."""
    global DES_WARMUP_MS, DES_WINDOW_MS
    keep = (DES_WARMUP_MS, DES_WINDOW_MS)
    DES_WARMUP_MS, DES_WINDOW_MS = 60000.0, window_ms

    class _C:
        base_ms, per_km_ms, hop_ms, hop_tok_ms = 0.0, 0.0, 0.0, 0.0

    class _S:
        cfg = _C(); D = np.zeros((1, 1))
    svc_keep = E.ITEM_SVC[0]
    E.ITEM_SVC[0] = tau_ms
    try:
        n = rho * 3.6e6 / tau_ms
        m = dict(util=np.array([rho]), flows=[(0, 0, n, [0], 0.0, 0.0)])
        bands = {}
        des_terms(m, [0], _S(), 3.6e6, seed=1, bands=bands)
        b = bands[(0, _bandix(rho))]
        wait = b[2] / b[3] - tau_ms
    finally:
        E.ITEM_SVC[0] = svc_keep
        DES_WARMUP_MS, DES_WINDOW_MS = keep
    return dict(rho=rho, des_wait=round(wait, 2), md1=round(rho * tau_ms / (2 * (1 - rho)), 2),
                mm1=round(rho * tau_ms / (1 - rho), 2))


def lhs_configs(method, n):
    """The default first, then n-1 configurations by Latin hypercube sampling (fixed seed)."""
    space = TUNE_SPACE[method]
    rng = np.random.default_rng(TUNE_SEED[method]); keys = list(space); out = [dict(TUNE_DEFAULT[method])]
    m = n - 1
    u = (np.argsort(rng.random((len(keys), m)), axis=1) + rng.random((len(keys), m))) / m
    for j in range(m):
        c = {}
        for i, k in enumerate(keys):
            sp = space[k]
            if isinstance(sp, list):
                c[k] = sp[min(int(u[i, j] * len(sp)), len(sp) - 1)]
            elif len(sp) == 3 and sp[2] == "log":
                lo, hi = np.log(sp[0]), np.log(sp[1]); c[k] = float(np.exp(lo + u[i, j] * (hi - lo)))
            else:
                c[k] = float(sp[0] + u[i, j] * (sp[1] - sp[0]))
        if method != "ga":
            c["T1"] = min(c["T1"], 0.5 * c["T0"])
        out.append(c)
    return out
