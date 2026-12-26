"""
tests_equivalence.py - checks that the optimised code paths give the same results
as the original reference implementations.

    python tests_equivalence.py
"""
import numpy as np

from data import load_city
from env import Config, Simulator, Workload, U, coverage_repair, greedy_model_placement


def check_run_slot(n_trials=300):
    worst = 0.0
    for seed in range(6):
        city = load_city("synthetic", n_sites=[60, 120, 200][seed % 3], seed=seed)
        for K in (3, 8, 20):
            cfg = Config(); cfg.K = K
            sim, wl = Simulator(city, cfg), Workload(city, cfg, seed=seed)
            rng = np.random.default_rng(seed * 100 + K)
            for trial in range(n_trials // 18):
                dem = wl.episode(rng)[0]
                t = rng.integers(1, dem.shape[0])
                sites = np.sort(rng.choice(city.N, K, replace=False))
                kind = trial % 3
                if kind == 0:      # random sparse placement (forces cloud fallback / long LLM paths)
                    place = rng.random((K, U)) < rng.uniform(0.05, 0.6)
                elif kind == 1:    # greedy placement as used by the baselines
                    place = greedy_model_placement(city, sites, dem[t - 1], cfg)
                else:              # repaired random placement
                    place = coverage_repair(rng.random((K, U)) < 0.3)
                dem_t = dem[t] * rng.uniform(0.2, 3.0)   # vary load: under- and over-loaded
                a = sim.run_slot(sites, place, dem_t, collect=True)
                b = sim.run_slot_ref(sites, place, dem_t, collect=True)
                for k in ("requests", "mean_lat", "cloud_frac", "route_per_req", "sla_viol"):
                    d = abs(a[k] - b[k]) / max(abs(b[k]), 1e-12)
                    worst = max(worst, d)
                    assert d < 1e-12, (k, a[k], b[k])
                assert np.allclose(a["util"], b["util"], rtol=1e-12, atol=0)
                assert np.allclose(a["per_type"], b["per_type"], rtol=1e-12, atol=0)
                assert len(a["lat_w"]) == len(b["lat_w"])
                assert np.allclose(np.array(a["lat_w"]), np.array(b["lat_w"]), rtol=1e-12, atol=0)
    print(f"run_slot == run_slot_ref on all trials (max rel. diff {worst:.2e})")


def check_sampler(n=200000):
    """Gumbel-max draw must match softmax over the feasible set; greedy must match the
    original masked argmax."""
    import torch
    import drl
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    l = rng.normal(0, 1.5, 12)
    feas = rng.random(12) < 0.7; feas[0] = True
    p = np.where(feas, np.exp(l - l.max()), 0); p /= p.sum()
    torch.manual_seed(1)
    cnt = np.bincount([drl._draw(l, feas, False) for _ in range(n)], minlength=12) / n
    tv = 0.5 * np.abs(cnt - p).sum()
    assert cnt[~feas].sum() == 0
    assert tv < 0.005, tv
    lt = torch.tensor(l, dtype=torch.float32)
    ref = int(lt.masked_fill(~torch.tensor(feas), drl.NEG).argmax())
    assert drl._draw(lt.double().numpy(), feas, True) == ref
    # full placement sampler: greedy result identical to the original implementation
    import importlib.util, os
    spec = importlib.util.spec_from_file_location("drl_orig", os.path.join(os.path.dirname(__file__), "drl_orig.py.bak"))
    if spec is not None and os.path.exists(spec.origin):
        import importlib.machinery
        loader = importlib.machinery.SourceFileLoader("drl_orig", spec.origin)
        orig = loader.load_module()
        for t in range(50):
            K = int(rng.integers(2, 12))
            lg = torch.tensor(rng.normal(0, 1, K * U + 1), dtype=torch.float32)
            a = drl.sample_placement(lg, K, Config.mem_gb, greedy=True)
            b = orig.sample_placement(lg, K, Config.mem_gb, greedy=True)
            assert (a[0] == b[0]).all() and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
            ls = torch.tensor(rng.normal(0, 1, 40), dtype=torch.float32)
            a, b = drl.sample_sites(ls, K, greedy=True), orig.sample_sites(ls, K, greedy=True)
            assert (a[0] == b[0]).all() and torch.equal(a[1], b[1])
    print(f"sampler matches softmax (TV distance {tv:.4f}); greedy decoding identical to original")


if __name__ == "__main__":
    check_run_slot()
    check_sampler()
