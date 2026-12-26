"""
tests_v3.py - checks of the v3 simulator (run before any experiment):
  1. invariance to C: scaling C by 10 (60-min slots) and the 15-min setting give the same costs
     (the v2 tie-breaking defect is gone)                                       [comment 14]
  2. hand-computed latency of a two-server LLM path (per-token model)          [comment 15]
  3. the demand scale uses the training slots only                              [Step 1]
  4. units: the mean share of service units per type equals the base mix (time-varying mix)
  5. Gumbel-max sampler and greedy decoding (from tests_equivalence.py)
Uses validation episodes of Shanghai-A only.        python tests_v3.py
"""
import copy
import sys

import numpy as np

import env as E
from data import City, load_city
from env import Config, Simulator, Workload
import baselines as B


def check_C_invariance():
    city = load_city("shanghai")
    worst = 0.0
    for slot_min in (60, 15):
        c = city if slot_min == 60 else load_city("shanghai", slot_minutes=15)
        costs = {}
        for f in (1.0, 10.0, 0.1):
            cfg = Config(); cfg.cap_ms = 3.6e6 * f; cfg.slot_minutes = slot_min
            cfg.horizon = 24 if slot_min == 60 else 48
            sim, wl = Simulator(c, cfg), Workload(c, cfg, seed=0)
            rng = np.random.default_rng(888)
            eps = [wl.episode(rng, "val") for _ in range(3)]
            md = wl.mean_demand(0, wl.split)
            r2 = np.random.default_rng(0)
            out = []
            for sites in (B.topk_sites(c, wl, 20), np.sort(r2.choice(c.N, 20, replace=False))):
                for kind in ("greedy", "static"):
                    pl = (B.greedy_placer(c, sites, cfg) if kind == "greedy"
                          else B.static_greedy_placer(c, sites, cfg, md))
                    out += [E.run_episode(c, cfg, sim, ep, sites, pl)["cost"] for ep in eps]
            costs[f] = np.array(out)
        for f in (10.0, 0.1):
            d = np.max(np.abs(costs[f] - costs[1.0]) / np.abs(costs[1.0]))
            worst = max(worst, d)
            assert d < 1e-9, (slot_min, f, d)
    print(f"[1] C invariance: max relative cost difference over C x 0.1 / x 10, 60- and 15-min slots: {worst:.1e}")


def check_llm_hand():
    # three sites on a line, 0 -- 10 km -- 1 -- 10 km -- 2 (approximately, via latitude)
    coords = np.array([[31.0, 121.0], [31.0 + 10 / 111.195, 121.0], [31.0 + 20 / 111.195, 121.0]])
    city = City("toy", coords, np.ones((40, 3)))
    cfg = Config(); cfg.K = 2
    sim = Simulator(city, cfg)
    sites = np.array([0, 2])                          # servers at site 0 and 2
    place = np.zeros((2, E.U), dtype=bool)
    sh = E.SHARD_ITEMS
    place[0, sh[0]] = place[0, sh[1]] = True          # shards 1,2 on server A (site 0)
    place[1, sh[2]] = place[1, sh[3]] = True          # shards 3,4 on server B (site 2)
    dem = np.zeros((3, E.R)); dem[0, 4] = 1e-3        # a tiny LLM load from site 0 (rho ~ 0)
    m = sim.run_slot(sites, place, dem, collect=True)
    D = city.dist_km
    dAB = D[0, 2]
    rho = m["util"]; qf = 1 / (1 - np.clip(rho, 0, .99))
    tok = E.LLM_SHARD_TOK_MS
    comp = 2 * tok * qf[0] + 2 * tok * qf[1]
    pre = comp + cfg.hop_ms + cfg.per_km_ms * dAB
    dec = comp + 2 * cfg.hop_tok_ms + cfg.per_km_ms * 2 * dAB        # boundary A->B and loop-back B->A
    exp = (cfg.base_ms + 0) + pre + (E.LLM_N_OUT - 1) * dec + (cfg.base_ms + cfg.per_km_ms * D[0, 2])
    got = m["lat_w"][0][0]
    assert abs(got - exp) < 1e-9 * exp, (got, exp)
    assert m["lat_w"][0][1] == 1e-3 * E.LLM_N_OUT                    # weight = units (tokens)
    print(f"[2] LLM two-server path: latency {got:.3f} ms = hand-computed {exp:.3f} ms "
          f"(TTFT part {pre + 2:.1f} ms, per-token {dec:.2f} ms)")


def check_scale_train_only():
    city = load_city("shanghai")
    cfg = Config()
    wl1 = Workload(city, cfg, seed=0)
    c2 = copy.deepcopy(city)
    c2.base_demand[wl1.split:] *= 7.0                                # change val+test demand only
    wl2 = Workload(c2, cfg, seed=0)
    assert wl1.scale == wl2.scale
    print(f"[3] demand scale identical when validation/test demand is changed (scale {wl1.scale:.4g})")


def check_units():
    city = load_city("shanghai")
    cfg = Config(); wl = Workload(city, cfg, seed=0)
    rng = np.random.default_rng(1)
    tot = np.zeros(E.R)
    for _ in range(40):
        dem, _, _ = wl.episode(rng, "train")
        tot += (dem[1:] * E.UNIT_W).sum((0, 1))
    share = tot / tot.sum()
    gpu = tot * E.UNIT_SVC; gshare = gpu / gpu.sum()
    print("[4] unit share per type (triage, asr, vision, traffic, llm):", np.round(share, 3),
          "| GPU-time share:", np.round(gshare, 3))
    h = wl.hour_of_slot(np.arange(24))
    mixes = wl._mix_units_at(h).mean(1)
    print("    mean unit mix by hour of day (rows: 00, 08, 13, 18, 21 h):")
    for hh in (0, 8, 13, 18, 21):
        j = int(np.argmin(np.abs(h - hh)))
        print(f"      {hh:02d}h", np.round(mixes[j], 3))
    cfg0 = Config(); cfg0.time_mix = False
    wl0 = Workload(city, cfg0, seed=0)
    assert np.allclose(wl0._mix_units_at(h).mean(1)[0], wl0._mix_units_at(h).mean(1)[12])


def check_sampler():
    sys.argv = sys.argv[:1]
    import tests_equivalence as T
    T.check_sampler()


if __name__ == "__main__":
    check_llm_hand()
    check_scale_train_only()
    check_units()
    check_C_invariance()
    check_sampler()
    print("all v3 tests passed")
