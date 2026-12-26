"""
fastsim.py - compiled (numba) copy of env.Simulator.run_slot.

The arithmetic is done in the same order as in env.Simulator / SimulatorX, without fast-math, so that
every returned number is IDENTICAL (bit for bit) to the original; `python run_rev1.py --test` checks this
on the real training demand.  It only makes the runs faster.  The timing study uses the original
simulator as well, so that its times remain comparable with the paper.

Options (R2.11, R3.7): order = processing order of the request types; cloud_cap = cloud capacity as a
fraction of the slot's LLM demand (LLM tokens beyond it count as SLA violations).
"""
import numpy as np
from numba import njit

import env as E


@njit(cache=True)
def _slot(dem, site_order, order_srv, Dsite, Dss, place, svc, svc_shard, order, capv, rho_max, sla, uw,
          base, pkm, hop, hop_t, cloud_ms, llm_cloud_ms, tok, n_dec, act_pre, act_tok_dec, first_shard,
          n_shards, cloud_cap, area, use_area):
    N, R = dem.shape
    K = Dsite.shape[1]
    capk = capv * rho_max
    used = np.zeros(K)
    tiny = 1e-12 * capv
    thr = 1e-9 * capv
    cap_f = N * ((R - 1) * (K + 1) + 3 * K + 1)
    fi = np.empty(cap_f, np.int32); fr = np.empty(cap_f, np.int32); fa = np.empty(cap_f)
    fp = np.empty((cap_f, n_shards), np.int32)
    nf = 0
    path = np.empty(n_shards, np.int64)
    need = np.zeros(K)
    LLM = R - 1
    for r in order:
        if r != LLM:
            s_ = svc[r]
            for i in site_order:
                a = dem[i, r]
                if a * s_ <= tiny:
                    continue
                for q in range(K):
                    s = order_srv[i, q]
                    if not place[s, r]:
                        continue
                    if capk - used[s] <= tiny:
                        continue
                    take = min(a, (capk - used[s]) / s_)
                    used[s] += take * s_
                    fi[nf] = i; fr[nf] = r; fa[nf] = take; fp[nf, 0] = s; nf += 1
                    a -= take
                    if a * s_ <= tiny:
                        break
                if a * s_ > tiny:
                    fi[nf] = i; fr[nf] = r; fa[nf] = a; fp[nf, 0] = -1; nf += 1
        else:
            s_ = svc_shard
            for i in site_order:
                a = dem[i, r]
                if a * s_ <= tiny:
                    continue
                guard = 0
                while a * s_ > tiny and guard < 3 * K:
                    guard += 1
                    ok = True
                    for h in range(n_shards):
                        u = first_shard + h
                        prev = path[h - 1] if h > 0 else -1
                        if prev >= 0 and place[prev, u] and capk - used[prev] > thr:
                            path[h] = prev
                            continue
                        bs = -1; bd = 0.0
                        for s in range(K):
                            if place[s, u] and capk - used[s] > thr:
                                d = Dsite[i, s] if h == 0 else Dss[prev, s]
                                if bs < 0 or d < bd:
                                    bs = s; bd = d
                        if bs < 0:
                            ok = False
                            break
                        path[h] = bs
                    if not ok:
                        break
                    for h in range(n_shards):
                        need[path[h]] = 0.0
                    for h in range(n_shards):
                        need[path[h]] += s_
                    take = a
                    for h in range(n_shards):
                        x = (capk - used[path[h]]) / need[path[h]]
                        if x < take:
                            take = x
                    if take * s_ <= tiny:
                        break
                    for h in range(n_shards):
                        s = path[h]
                        if need[s] > 0.0:
                            used[s] += take * need[s]
                            need[s] = 0.0
                    fi[nf] = i; fr[nf] = r; fa[nf] = take
                    for h in range(n_shards):
                        fp[nf, h] = path[h]
                    nf += 1
                    a -= take
                if a * s_ > tiny:
                    fi[nf] = i; fr[nf] = r; fa[nf] = a; fp[nf, 0] = -1; nf += 1
    qf = np.empty(K)
    for s in range(K):
        x = used[s] / capv
        x = min(max(x, 0.0), 0.99)
        qf[s] = 1.0 / (1.0 - x)
    excess = 0.0
    if cloud_cap >= 0.0:
        lt = 0.0; lc = 0.0
        for f in range(nf):
            if fr[f] == LLM:
                lt += fa[f]
                if fp[f, 0] < 0:
                    lc += fa[f]
        if lc > 0:
            excess = max(0.0, lc - cloud_cap * lt) / lc
    tot = 0.0; lat_sum = 0.0; cloud = 0.0; route = 0.0; sla_v = 0.0; latn = 0.0
    b_tot = 0.0; b_lat = 0.0; b_sla = 0.0; b_latn = 0.0
    pt = np.zeros((R, 3))
    for f in range(nf):
        i = fi[f]; r = fr[f]; a = fa[f]
        w = a * uw[r]
        is_cloud = fp[f, 0] < 0
        if is_cloud:
            lat = cloud_ms + svc[r] if r != LLM else llm_cloud_ms
            cloud += w
            pt[r, 2] += w
        elif r != LLM:
            s = fp[f, 0]
            lat = 2.0 * (base + pkm * Dsite[i, s]) + svc[r] * qf[s]
        else:
            comp = 0.0; hops_n = 0; hop_km = 0.0
            for h in range(n_shards):
                s = fp[f, h]
                comp += tok * qf[s]
                if h > 0 and fp[f, h - 1] != s:
                    hops_n += 1
                    hop_km += Dss[fp[f, h - 1], s]
            p0 = fp[f, 0]; p1 = fp[f, n_shards - 1]
            lb = 1 if p1 != p0 else 0
            lb_km = Dss[p1, p0] if lb else 0.0
            prefill = comp + hops_n * hop + pkm * hop_km
            decode = comp + (hops_n + lb) * hop_t + pkm * (hop_km + lb_km)
            lat = (base + pkm * Dsite[i, p0]) + prefill + n_dec * decode + (base + pkm * Dsite[i, p1])
            route += a * (act_pre * (hops_n + hop_km) + act_tok_dec * ((hops_n + lb) + hop_km + lb_km))
        tot += w
        lat_sum += w * lat
        viol = 1.0 if lat > sla[r] else 0.0
        if excess > 0.0 and is_cloud and r == LLM and viol == 0.0:
            viol = excess
        sla_v += w * viol
        latn += w * lat / sla[r]
        if use_area and area[i]:
            b_tot += w; b_lat += w * lat; b_sla += w * viol; b_latn += w * lat / sla[r]
        pt[r, 0] += w
        pt[r, 1] += w * lat
    return used, tot, lat_sum, cloud, route, sla_v, latn, b_tot, b_lat, b_sla, b_latn, pt


_NO_AREA = np.zeros(1, dtype=np.bool_)


class FastSimulator(E.Simulator):
    def __init__(self, city, cfg, order=None, cloud_cap=None):
        super().__init__(city, cfg)
        self.order = np.array(range(E.R) if order is None else order, dtype=np.int64)
        self.default = order is None and cloud_cap is None
        self.cloud_cap = -1.0 if cloud_cap is None else float(cloud_cap)
        self._geo = {}

    def _geometry(self, sites):
        key = np.asarray(sites, dtype=np.int64).tobytes()
        g = self._geo.get(key)
        if g is None:
            if len(self._geo) > 2000:
                self._geo.clear()
            Ds = np.ascontiguousarray(self.D[:, sites])
            g = (np.argsort(Ds, axis=1, kind="stable"), Ds, np.ascontiguousarray(self.D[np.ix_(sites, sites)]))
            self._geo[key] = g
        return g

    def run_slot(self, sites, place, dem_t, collect=False, area=None):
        if collect:
            if not self.default:
                raise NotImplementedError("collect=True with non-default options")
            return super().run_slot(sites, place, dem_t, collect=collect, area=area)
        cfg = self.cfg
        capv = cfg.cap()
        osrv, Ds, Dss = self._geometry(sites)
        tot_i = dem_t.sum(1)
        so = E.stable_desc(np.round(tot_i / (tot_i.max() + 1e-300), 12))
        ctok = E.LLM_TOK_MS if cfg.cloud_tok_ms is None else cfg.cloud_tok_ms
        used, tot, ls, cl, ro, sv, ln, bt, bl, bs, bn, pt = _slot(
            np.ascontiguousarray(dem_t), so, osrv, Ds, Dss, np.ascontiguousarray(place), E.ITEM_SVC,
            float(E.ITEM_SVC[E.SHARD_ITEMS[0]]), self.order, float(capv), float(cfg.rho_max), E.SLA_MS, E.UNIT_W,
            float(cfg.base_ms), float(cfg.per_km_ms), float(cfg.hop_ms), float(cfg.hop_tok_ms), float(cfg.cloud_ms),
            float(cfg.cloud_ms + E.LLM_N_OUT * ctok), float(E.LLM_SHARD_TOK_MS), float(E.LLM_N_OUT - 1),
            float(E.LLM_ACT_PRE_MB), float((E.LLM_N_OUT - 1) * E.LLM_ACT_TOK_MB), int(E.SHARD_ITEMS[0]),
            int(E.LLM_SHARDS), self.cloud_cap, _NO_AREA if area is None else np.ascontiguousarray(area),
            area is not None)
        tot = max(tot, 1e-12)
        return dict(requests=tot, mean_lat=ls / tot, cloud_frac=cl / tot, route_per_req=ro / tot, sla_viol=sv / tot,
                    mean_latn=ln / tot, util=used / capv, per_type=pt, lat_w=None, burst=(bt, bl, bs, bn))


@njit(cache=True)
def _enum(dems, orders, osrv, Ds, Dss, P, svc, svc_shard, order, capv, rho_max, sla, uw, base, pkm, hop, hop_t,
          cloud_ms, llm_cloud_ms, tok, n_dec, act_pre, act_tok_dec, first_shard, n_shards, w_sla, gam, alpha):
    H = dems.shape[0]; S = P.shape[0]; U = P.shape[1]
    C = np.empty((H, S, S)); area = np.zeros(1, np.bool_)
    pl = np.empty((2, U), np.bool_)
    for t in range(H):
        for a in range(S):
            for b in range(S):
                pl[0] = P[a]; pl[1] = P[b]
                o = _slot(dems[t], orders[t], osrv, Ds, Dss, pl, svc, svc_shard, order, capv, rho_max, sla, uw, base,
                          pkm, hop, hop_t, cloud_ms, llm_cloud_ms, tok, n_dec, act_pre, act_tok_dec, first_shard,
                          n_shards, -1.0, area, False)
                tot = max(o[1], 1e-12)
                C[t, a, b] = o[6] / tot + w_sla * (o[5] / tot) + gam * (o[3] / tot) + alpha * (o[4] / tot)
    return C


def enumerate_costs(sim, sites, P, slots):
    """Cost (without reload) of every pair of per-server placements in every slot, two servers."""
    cfg = sim.cfg
    osrv, Ds, Dss = sim._geometry(sites)
    orders = np.array([E.stable_desc(np.round(d.sum(1) / (d.sum(1).max() + 1e-300), 12)) for d in slots])
    capv = float(cfg.cap())
    return _enum(np.array(slots), orders, osrv, Ds, Dss, P, E.ITEM_SVC, float(E.ITEM_SVC[E.SHARD_ITEMS[0]]), sim.order,
                 capv, float(cfg.rho_max), E.SLA_MS, E.UNIT_W, float(cfg.base_ms), float(cfg.per_km_ms),
                 float(cfg.hop_ms), float(cfg.hop_tok_ms), float(cfg.cloud_ms),
                 float(cfg.cloud_ms + E.LLM_N_OUT * E.LLM_TOK_MS), float(E.LLM_SHARD_TOK_MS), float(E.LLM_N_OUT - 1),
                 float(E.LLM_ACT_PRE_MB), float((E.LLM_N_OUT - 1) * E.LLM_ACT_TOK_MB), int(E.SHARD_ITEMS[0]),
                 int(E.LLM_SHARDS), float(cfg.w_sla), float(cfg.gamma_cloud), float(cfg.alpha))
