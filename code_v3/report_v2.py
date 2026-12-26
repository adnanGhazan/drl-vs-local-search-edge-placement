"""report_v2.py - tables, figures, statistics and raw_v2.json from the v2 job outputs.
Every number in the paper comes from here.  Nothing is entered by hand."""
import glob
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3})
MAIN = ["Random", "Top-K", "K-means", "GA", "GA-matched", "GA+SA-static", "Joint SA", "GA+LP", "GA-warm",
        "Plain-RL", "JointPlace", "JointPlace+Search"]
ABL = ["JointPlace+Search", "JointPlace", "Joint-MLP+Search", "Joint-MLP", "Joint w/o traffic+Search",
       "Joint w/o traffic", "Plain-RL+Search", "Plain-RL"]
COL = {"Random": "#9e9e9e", "Top-K": "#5c6bc0", "K-means": "#8d6e63", "GA": "#26a69a",
       "GA-matched": "#00695c", "Plain-RL": "#ffa726", "JointPlace": "#d32f2f", "GA+LP": "#7b1fa2",
       "GA-warm": "#ec407a", "GA+SA-static": "#004d40", "Joint-MLP": "#f06292", "Joint w/o traffic": "#795548",
       "Exhaustive sites + best baseline placer": "#000000", "JointPlace+Search": "#b71c1c",
       "Joint SA": "#1b5e20", "Plain-RL+Search": "#ef6c00", "Joint-MLP+Search": "#ad1457",
       "Joint w/o traffic+Search": "#4e342e"}
NAME_TEX = {"JointPlace+Search": "JointPlace-PPO + search",
            "JointPlace": "JointPlace-PPO, no search", "GA+LP": "GA+LP (hybrid)",
            "GA-warm": "GA-warm (hybrid)", "Joint SA": "Joint SA (recommended)"}
# short labels for the statistics table
SHORT = {"JointPlace+Search": "JP-PPO + search", "JointPlace": "JP-PPO, no search", "Joint-MLP+Search": "Joint-MLP + search",
         "Joint-MLP": "Joint-MLP, no search", "Plain-RL+Search": "Plain-RL + search"}
# abbreviations for figure axes (explained in the figure captions)
ABBR = {"Random": "Rand", "Top-K": "TopK", "K-means": "KM", "GA": "GA", "GA-matched": "GA-M",
        "GA+SA-static": "GA+SA", "Joint SA": "JSA", "GA+LP": "GA+LP", "GA-warm": "GA-W", "Plain-RL": "P-RL",
        "JointPlace": "JP", "JointPlace+Search": "JP+S"}


def tex(n):
    return NAME_TEX.get(n, n)


def ld(res, name):
    p = os.path.join(res, "jobs", name + ".pkl")
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None


def ms(vals):
    """Mean and SAMPLE standard deviation (ddof = 1; review comment 30)."""
    v = np.asarray(vals, float)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else 0.0)


def boot_ci(d, n_boot=10000, level=0.95, seed=0):
    """Percentile bootstrap CI of the mean of paired differences d (resampling the pairs).
    With n = 5 seeds the interval is coarse; it is reported as a descriptive interval."""
    d = np.asarray(d, float)
    if len(d) < 2:
        return float("nan"), float("nan")
    r = np.random.default_rng(seed)
    m = d[r.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    a = (1 - level) / 2
    return float(np.quantile(m, a)), float(np.quantile(m, 1 - a))


def fmt(m, s, d=3, bold=False):
    t = f"{m:.{d}f} $\\pm$ {s:.{d}f}"
    return f"\\textbf{{{t}}}" if bold else t


def write(path, txt):
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)


def save(fig, fdir, name):
    fig.tight_layout(); fig.savefig(os.path.join(fdir, name), bbox_inches="tight"); plt.close(fig)


def wil(a, b):
    a, b = np.asarray(a), np.asarray(b)
    d = a - b
    if len(d) < 2 or np.allclose(d, 0):
        return float("nan")
    try:
        return float(wilcoxon(a, b, alternative="two-sided").pvalue)
    except ValueError:
        return float("nan")


def holm(ps):
    """Holm-Bonferroni adjusted p-values (NaN entries are ignored and kept as NaN)."""
    ps = np.asarray(ps, float)
    out = np.full(len(ps), np.nan)
    idx = [i for i in np.argsort(ps) if np.isfinite(ps[i])]
    m, run = len(idx), 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (m - r) * ps[i]))
        out[i] = run
    return out.tolist()


def pfmt(p):
    return "--" if not np.isfinite(p) else (f"{p:.3f}" if p >= 0.001 else "$<$0.001")


# ------------------------------------------------------------------ main comparison
def main_city(res, fdir, city, seeds, RAW):
    per_seed = []
    for s in range(seeds):
        r = {}
        for part in ("core", "mlp", "noalpha"):
            o = ld(res, f"main_{city}_{s}_{part}")
            if o:
                r.update(o["res"])
        if r:
            per_seed.append(r)
    if not per_seed:
        return
    names = [n for n in dict.fromkeys(MAIN + ABL) if all(n in r for r in per_seed)]
    A = {n: {k: ms([r[n][k] for r in per_seed]) for k in
             ("cost", "lat", "sla", "cloud", "route", "swap", "fit_time_s", "n_sims", "b_sla", "util_std",
              "one_time_s", "per_use_s")}
         for n in names}
    for n in names:
        A[n]["per_seed_cost"] = [r[n]["cost"] for r in per_seed]
        A[n]["ep_cost_seedavg"] = np.mean([r[n]["ep_cost"] for r in per_seed], 0).tolist()
        A[n]["per_type_lat_s0"] = per_seed[0][n]["per_type_lat"]
        A[n]["spread_km"] = ms([r[n]["spread_km"] for r in per_seed])
        if "updates_done" in per_seed[0][n]:
            A[n]["updates_done"] = [r[n]["updates_done"] for r in per_seed]
        if "p95" in per_seed[0][n]:
            A[n]["p95_s0"] = per_seed[0][n]["p95"]
    RAW[f"main_{city}"] = A
    RAW[f"main_{city}_seeds"] = len(per_seed)
    rows = [n for n in MAIN if n in A]
    best = {k: min(A[n][k][0] for n in rows) for k in ("cost", "lat", "sla", "cloud", "route")}
    # v2 review layout: panel (a) solution quality, panel (b) computation; same numbers as before.
    L = ["\\textit{(a) Solution quality}\\par\\smallskip", "\\begin{tabular}{lccccc}", "\\toprule",
         "Method & Cost $J$ & Latency (ms) & SLA viol. & Cloud frac. & Traffic \\\\",
         "\\midrule"]
    for n in rows:
        a = A[n]
        L.append(" & ".join([tex(n)] + [fmt(*a[k], d=(1 if k == "lat" else 3), bold=abs(a[k][0] - best[k]) < 1e-12)
                                         for k in ("cost", "lat", "sla", "cloud", "route")]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\par\\medskip", "\\textit{(b) Computation}\\par\\smallskip",
          "\\begin{tabular}{lcccc}", "\\toprule", WT_HEAD[0], WT_HEAD[1],
          "Method & Sims ($10^3$) & " + WT_HEAD[2] + " \\\\", "\\midrule"]
    for n in rows:
        a = A[n]
        L.append(" & ".join([tex(n), f"{a['n_sims'][0] / 1e3:.0f}", wt_cells(a)]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(os.path.join(res, f"table_main_{city}.tex"), "\n".join(L))
    # ablation
    rows = [n for n in ABL if n in A]
    L = ["\\begin{tabular}{lccccccc}", "\\toprule",
         " & & & & & \\multicolumn{3}{c}{Wall time (s)} \\\\", "\\cmidrule(lr){6-8}",
         "Variant & Cost $J$ & Latency (ms) & SLA viol. & Sims ($10^3$) & " + WT_HEAD[2] + " \\\\",
         "\\midrule"]
    for n in rows:
        a = A[n]
        L.append(f"{tex(n)} & {fmt(*a['cost'])} & {fmt(*a['lat'], d=1)} & {fmt(*a['sla'])} & "
                 f"{a['n_sims'][0] / 1e3:.0f} & {wt_cells(a)} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(os.path.join(res, f"table_ablation_{city}.tex"), "\n".join(L))
    # statistics
    pairs = [("JointPlace+Search", "Joint SA"), ("JointPlace+Search", "GA+SA-static"),
             ("JointPlace+Search", "GA"), ("JointPlace+Search", "JointPlace"),
             ("JointPlace+Search", "Plain-RL+Search"), ("JointPlace+Search", "Joint-MLP+Search"),
             ("JointPlace", "GA"), ("JointPlace", "Plain-RL"), ("JointPlace", "Joint-MLP"),
             ("GA+LP", "GA+SA-static"), ("GA-warm", "GA"), ("GA-matched", "GA")]
    st = []
    for a, b in pairs:
        if a not in A or b not in A:
            continue
        d = A[a]["cost"][0] - A[b]["cost"][0]
        pe = wil(A[a]["ep_cost_seedavg"], A[b]["ep_cost_seedavg"])
        ps = wil(A[a]["per_seed_cost"], A[b]["per_seed_cost"])
        wins = int(sum(x < y for x, y in zip(A[a]["per_seed_cost"], A[b]["per_seed_cost"])))
        dseed = np.asarray(A[a]["per_seed_cost"]) - np.asarray(A[b]["per_seed_cost"])
        lo, hi = boot_ci(dseed)
        st.append(dict(a=a, b=b, diff=d, ci_lo=lo, ci_hi=hi, p_ep=pe, p_seed=ps, wins=wins))
    # Holm-Bonferroni correction over the comparisons of this city, separately per test level.
    for key in ("p_ep", "p_seed"):
        for x, ph in zip(st, holm([x[key] for x in st])):
            x[key + "_holm"] = ph
    ne, nsd = len(A[rows[0]]['ep_cost_seedavg']), len(per_seed)
    # Review comment 29: the seed level (independent training/search runs) is the primary unit.
    # The episode-level test is kept as a secondary column; it pairs episodes that share the
    # same trained policies and is therefore optimistic.
    L = ["\\begin{tabular}{lcccccc}", "\\toprule",
         " & \\multicolumn{5}{c}{Primary: seeds ($n=" + str(nsd) + "$)} & Secondary \\\\",
         "\\cmidrule(lr){2-6}",
         " & Mean & 95\\% bootstrap & Seeds & \\multicolumn{2}{c}{$p$ (Wilcoxon)} & $p$, episodes \\\\",
         "\\cmidrule(lr){5-6}",
         "Comparison (A vs.\\ B) & $J_A-J_B$ & interval & A better & raw & Holm & ($n=" + str(ne) + "$), Holm \\\\",
         "\\midrule"]
    for x in st:
        L.append(f"{SHORT.get(x['a'], x['a'])} vs.\\ {SHORT.get(x['b'], x['b'])} & {x['diff']:+.3f} & "
                 f"[{x['ci_lo']:+.3f}, {x['ci_hi']:+.3f}] & {x['wins']}/{nsd} & "
                 f"{pfmt(x['p_seed'])} & {pfmt(x['p_seed_holm'])} & {pfmt(x['p_ep_holm'])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(os.path.join(res, f"table_stats_{city}.tex"), "\n".join(L))
    RAW[f"stats_{city}"] = st
    # figures
    show = [n for n in MAIN if n in A]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for ax, k, lab in zip(axs, ("cost", "lat", "sla"), ("Cost $J$", "Mean latency (ms)", "SLA violation rate")):
        ax.bar(range(len(show)), [A[n][k][0] for n in show], yerr=[A[n][k][1] for n in show],
               color=[COL[n] for n in show], capsize=2,
               edgecolor=["k" if n == "JointPlace+Search" else "none" for n in show], linewidth=0.8)
        ax.set_xticks(range(len(show))); ax.set_xticklabels([ABBR[n] for n in show], rotation=90, fontsize=6.5)
        ax.set_title(lab)
    save(fig, fdir, f"fig_main_bars_{city}.pdf")
    s0 = per_seed[0]
    if "cdf_q" in s0.get("GA", {}):
        fig, ax = plt.subplots(figsize=(3.5, 2.5))
        q = np.linspace(0, 1, 101)
        for n in [x for x in ("Top-K", "GA", "GA+SA-static", "Joint SA", "Plain-RL", "JointPlace", "JointPlace+Search") if x in s0 and "cdf_q" in s0[x]]:
            ax.plot(s0[n]["cdf_q"], q, label=tex(n), color=COL[n])
        ax.set_xscale("log"); ax.set_xlabel("Request latency (ms)"); ax.set_ylabel("CDF"); ax.legend(fontsize=6)
        save(fig, fdir, f"fig_cdf_{city}.pdf")
    if "val_log" in s0.get("JointPlace", {}):
        # Review comment 43: one panel per method, one line per seed, selected checkpoint marked.
        meths = [x for x in ("JointPlace", "Joint-MLP", "Plain-RL") if x in s0]
        seed_cols = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
        fig, axs = plt.subplots(1, len(meths), figsize=(2.4 * len(meths), 2.3), sharey=True)
        for ax, n in zip(np.atleast_1d(axs), meths):
            for k, r in enumerate(per_seed):
                if n in r and r[n].get("val_log"):
                    x, y = zip(*r[n]["val_log"])
                    ax.plot(x, y, color=seed_cols[k % 5], lw=1, label=f"seed {k}")
                    j = int(np.argmin(y))          # restored checkpoint = lowest validation cost
                    ax.plot([x[j]], [y[j]], marker="*", ms=8, color=seed_cols[k % 5], mec="k", mew=0.5)
            ax.set_title(SHORT.get(n, n).replace("JP-PPO", "JointPlace-PPO"), fontsize=7)
            ax.set_xlabel("PPO update")
        np.atleast_1d(axs)[0].set_ylabel("Validation cost $J$")
        np.atleast_1d(axs)[0].legend(fontsize=5.5)
        save(fig, fdir, f"fig_val_{city}.pdf")


def tfmt(x):
    """Wall time in seconds: 3 significant digits below 100 s, integers above."""
    return f"{x:.3g}" if x < 100 else f"{x:.0f}"


# One wall-time column order everywhere (review comment 44): one-time, per use, total; unit in header.
WT_HEAD = (" & & \\multicolumn{3}{c}{Wall time (s)} \\\\", "\\cmidrule(lr){3-5}",
           "One-time & Per use & Total")


def wt_cells(a):
    return f"{tfmt(a['one_time_s'][0])} & {tfmt(a['per_use_s'][0])} & {tfmt(a['fit_time_s'][0])}"


def site_map(res, fdir, city_obj, city, RAW):
    o = ld(res, f"main_{city}_0_core")
    if not o or city_obj is None:
        return
    show = [n for n in ("GA", "Joint SA", "JointPlace+Search") if n in o["res"]]
    fig, axs = plt.subplots(1, len(show), figsize=(2.4 * len(show), 2.7), sharey=True)
    short = {"GA": "GA", "Joint SA": "Joint SA", "JointPlace+Search": "JointPlace-PPO + search"}
    w = city_obj.base_demand.sum(0); w = 30 * w / w.max() + 1
    for ax, n in zip(np.atleast_1d(axs), show):
        c = city_obj.coords
        ax.scatter(c[:, 1], c[:, 0], s=w, c="#bdbdbd")
        s = o["res"][n]["sites"]
        ax.scatter(c[s, 1], c[s, 0], marker="^", s=25, c=COL[n], edgecolor="k", lw=0.4)
        ax.set_title(f"{short[n]}\nspread {o['res'][n]['spread_km']:.1f} km", fontsize=7)
        ax.tick_params(axis="x", labelsize=6, labelrotation=30)
        ax.set_xlabel("Longitude")
    np.atleast_1d(axs)[0].set_ylabel("Latitude")
    save(fig, fdir, f"fig_map_{city}.pdf")


# ------------------------------------------------------------------ other experiments
def burst(res, fdir, RAW):
    outs = [o for o in (ld(res, f"burst_{s}") for s in range(3)) if o]
    if not outs:
        return
    names = [n for n in MAIN if all(n in o["res"] for o in outs)]
    keys = ("cost", "lat", "sla", "b_lat", "b_sla", "nb_lat", "nb_sla", "b_share", "n_sims", "fit_time_s",
            "change_frac")
    A = {n: {k: ms([o["res"][n][k] for o in outs]) for k in keys} for n in names}
    RAW["burst"] = dict(seeds=len(outs), res=A)
    # v2 review layout: two panels; same numbers as before.
    L = ["\\textit{(a) Cost and service quality}\\par\\smallskip", "\\begin{tabular}{lccccc}", "\\toprule",
         " & & \\multicolumn{2}{c}{Burst-affected} & \\multicolumn{2}{c}{Not affected} \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
         "Method & Cost $J$ & Lat. (ms) & SLA viol. & Lat. (ms) & SLA viol. \\\\", "\\midrule"]
    for n in names:
        a = A[n]
        L.append(f"{tex(n)} & {fmt(*a['cost'])} & {fmt(*a['b_lat'], d=1)} & {fmt(*a['b_sla'])} & "
                 f"{fmt(*a['nb_lat'], d=1)} & {fmt(*a['nb_sla'])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\par\\medskip",
          "\\textit{(b) Overall SLA, adaptivity and computation}\\par\\smallskip",
          "\\begin{tabular}{lcccc}", "\\toprule",
          "Method & Overall SLA viol. & Changed slots & Sims ($10^3$) & Wall time (s) \\\\", "\\midrule"]
    for n in names:
        a = A[n]
        L.append(f"{tex(n)} & {fmt(*a['sla'])} & {100 * a['change_frac'][0]:.0f}\\% & {a['n_sims'][0] / 1e3:.0f} & "
                 f"{tfmt(a['fit_time_s'][0])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(os.path.join(res, "table_burst.tex"), "\n".join(L))
    fig, axs = plt.subplots(1, 2, figsize=(6, 2.4))
    x = np.arange(len(names))
    for ax, (k1, k2, lab) in zip(axs, (("b_sla", "nb_sla", "SLA violation rate"), ("b_lat", "nb_lat", "Mean latency (ms)"))):
        ax.bar(x - 0.2, [A[n][k1][0] for n in names], 0.4, yerr=[A[n][k1][1] for n in names], label="burst-affected",
               color="#e57373", capsize=2)
        ax.bar(x + 0.2, [A[n][k2][0] for n in names], 0.4, yerr=[A[n][k2][1] for n in names], label="not affected",
               color="#90a4ae", capsize=2)
        ax.set_xticks(x); ax.set_xticklabels([tex(n) for n in names], rotation=45, ha="right", fontsize=6)
        ax.set_title(lab); ax.legend(fontsize=6)
    save(fig, fdir, "fig_burst.pdf")


def adapt(res, fdir, RAW):
    outs = [o for o in (ld(res, f"adapt_{s}") for s in range(3)) if o]
    if not outs:
        return
    rows = [r for o in outs for r in o["rows"]]
    names = [k for k in rows[0] if isinstance(rows[0][k], dict)]
    A = {}
    for n in names:
        A[n] = {k: ms([r[n].get(k, 0.0) for r in rows]) for k in ("cost", "lat", "sla", "b_sla", "decision_s",
                                                                   "one_time_s")}
        A[n]["ep_cost"] = [c for r in rows for c in r[n]["ep_cost"]]
    ref = "GA (re-run)"
    for n in names:
        A[n]["p_vs_ga_rerun"] = wil(A[n]["ep_cost"], A[ref]["ep_cost"]) if n != ref else float("nan")
    # Review comment 36: Holm correction over the comparisons against GA (re-run)
    others = [n for n in names if n != ref]
    for n, ph in zip(others, holm([A[n]["p_vs_ga_rerun"] for n in others])):
        A[n]["p_vs_ga_rerun_holm"] = ph
    A[ref]["p_vs_ga_rerun_holm"] = float("nan")
    # Review comment 36: the comparison that matters, reported directly with an interval.
    pa, pb = "JointPlace+Search (re-run, policy reused)", "Joint SA (re-run, B)"
    pair = None
    if pa in names and pb in names:
        d_chg = np.array([r[pa]["cost"] - r[pb]["cost"] for r in rows])
        per_seed_d = [float(np.mean([r[pa]["cost"] - r[pb]["cost"] for r in o["rows"]])) for o in outs]
        lo, hi = boot_ci(d_chg)
        pair = dict(a=pa, b=pb, n_changes=len(rows), mean_diff=float(d_chg.mean()), ci_lo=lo, ci_hi=hi,
                    a_better=int((d_chg < 0).sum()), per_seed_diff=per_seed_d,
                    time_a=A[pa]["decision_s"][0], time_b=A[pb]["decision_s"][0])
    RAW["adapt"] = dict(changes=len(rows), seeds=len(outs), res=A, pair=pair)
    L = ["\\begin{tabular}{>{\\raggedright\\arraybackslash}p{3.7cm}cccccc}", "\\toprule",
         " & & & Burst-area & \\multicolumn{2}{c}{Wall time (s)} & $p$ vs.\\ GA \\\\", "\\cmidrule(lr){5-6}",
         "Method & Cost $J$ & SLA viol. & SLA viol. & One-time & Per change & (re-run), Holm \\\\", "\\midrule"]
    for n in names:
        a = A[n]
        L.append(f"{n} & {fmt(*a['cost'])} & {fmt(*a['sla'])} & {fmt(*a['b_sla'])} & {tfmt(a['one_time_s'][0])} & "
                 f"{tfmt(a['decision_s'][0])} & {pfmt(a['p_vs_ga_rerun_holm'])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(os.path.join(res, "table_adapt.tex"), "\n".join(L))
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for n in names:
        ax.scatter(max(A[n]["decision_s"][0], 1e-3), A[n]["cost"][0], label=n, s=20)
    ax.set_xscale("log"); ax.set_xlabel("Decision time per change (s)"); ax.set_ylabel("Cost $J$"); ax.legend(fontsize=5)
    save(fig, fdir, "fig_adapt.pdf")


def ksweep(res, fdir, RAW, klist):
    outs = [o for o in (ld(res, f"k_{K}") for K in klist) if o]
    if not outs:
        return
    names = [n for n in MAIN if all(n in o["res"] for o in outs)]
    RAW["k"] = {str(o["K"]): {n: {k: o["res"][n][k] for k in ("cost", "lat", "sla")} for n in names} for o in outs}
    Ks = [o["K"] for o in outs]
    fig, axs = plt.subplots(1, 2, figsize=(6, 2.4))
    for n in names:
        axs[0].plot(Ks, [o["res"][n]["cost"] for o in outs], "o-", label=tex(n), color=COL[n], ms=3)
        axs[1].plot(Ks, [o["res"][n]["sla"] for o in outs], "o-", color=COL[n], ms=3)
    axs[0].set_xlabel("Number of servers $K$"); axs[0].set_ylabel("Cost $J$"); axs[0].legend(fontsize=6)
    axs[1].set_xlabel("Number of servers $K$"); axs[1].set_ylabel("SLA violation rate")
    save(fig, fdir, "fig_k.pdf")


def scale(res, fdir, RAW, nlist):
    outs = [o for o in (ld(res, f"scale_{N}") for N in nlist) if o]
    if not outs:
        return
    names = [n for n in MAIN if all(n in o["res"] for o in outs)]
    RAW["scale"] = [dict(N=o["N"], K=o["K"], res={n: {k: o["res"][n].get(k) for k in ("cost", "lat", "sla", "fit_time_s",
                                                                                       "n_sims", "slot_time_ms")}
                                                    for n in names}) for o in outs]
    Ns = [o["N"] for o in outs]
    fig, axs = plt.subplots(1, 2, figsize=(6, 2.4))
    for n in [x for x in names if x not in ("Top-K",)]:
        axs[0].plot(Ns, [max(o["res"][n]["fit_time_s"], 0.05) for o in outs], "o-", label=tex(n), color=COL[n], ms=3)
    for n in names:
        axs[1].plot(Ns, [o["res"][n]["cost"] for o in outs], "o-", label=tex(n), color=COL[n], ms=3)
    axs[0].set_yscale("log"); axs[0].set_xlabel("Candidate sites $N$"); axs[0].set_ylabel("Fit / train time (s)")
    axs[0].legend(fontsize=6); axs[1].set_xlabel("Candidate sites $N$"); axs[1].set_ylabel("Cost $J$")
    save(fig, fdir, "fig_scale.pdf")


def small(res, RAW):
    o = ld(res, "small")
    if not o:
        return
    ex = o["exact"]["cost"]
    ref = o["res"]["Exhaustive sites + best baseline placer"]["cost"]
    names = ["Exhaustive sites + best baseline placer"] + [n for n in MAIN if n in o["res"]]
    RAW["small"] = dict(exact=o["exact"], res={n: {k: o["res"][n][k] for k in ("cost", "lat", "sla", "route", "swap")}
                                               for n in names}, n=o["n"], K=o["K"], H=o["H"])
    L = ["\\begin{tabular}{lccc}", "\\toprule",
         "Method & Cost $J$ & Gap to exact joint optimum & Gap to exhaustive sites + greedy \\\\", "\\midrule",
         f"Exact joint optimum (clairvoyant) & {ex:.3f} & +0.0\\% & {100 * (ex / ref - 1):+.1f}\\% \\\\"]
    for n in names:
        c = o["res"][n]["cost"]
        L.append(f"{tex(n)} & {c:.3f} & {100 * (c / ex - 1):+.1f}\\% & {100 * (c / ref - 1):+.1f}\\% \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(os.path.join(res, "table_small.tex"), "\n".join(L))


def dev_table(res, RAW):
    files = sorted(glob.glob(os.path.join(res, "dev", "*.json")))
    if not files:
        return
    ladder = {}
    lp = os.path.join(res, "ladder.json")
    if os.path.exists(lp):
        ladder = json.load(open(lp))
    runs = {}
    for f in files:
        d = json.load(open(f))
        if os.path.basename(f).startswith("BASE_"):
            for n, r in d.items():
                runs.setdefault((f"[baseline] {n}", d[n].get("city", "shanghai")), []).append(r)
            continue
        if "name" not in d:            # HYB_* / stageB_controls: reported separately
            continue
        runs.setdefault((d["name"], d.get("city", "shanghai")), []).append(d)
    out = {}
    for (n, c), rs in runs.items():
        out[f"{n}|{c}"] = dict(cost=ms([r["cost"] for r in rs]), lat=ms([r["lat"] for r in rs]),
                               sla=ms([r["sla"] for r in rs]), spread=ms([r.get("spread_km", np.nan) for r in rs]),
                               seeds=[r.get("seed") for r in rs], per_seed=[r["cost"] for r in rs],
                               updates=[r.get("updates_done") for r in rs], time=[r.get("train_time_s") for r in rs])
    RAW["dev"] = out
    order = ladder.get("order", sorted(out))
    # Review comments 3 and 45: one row per variant, no internal run labels, short decisions.
    L = ["\\begin{tabular}{clccl}", "\\toprule",
         "Round & Variant (validation only) & Val.\\ cost $J$ & SLA viol. & Decision \\\\", "\\midrule"]
    for key in order:
        if key not in out or key.split("|")[0] not in DEV_ROWS:
            continue
        a = out[key]
        rnd, desc, dec = DEV_ROWS[key.split("|")[0]]
        L.append(f"{rnd} & {desc} & {fmt(*a['cost'])} & {fmt(*a['sla'])} & {dec} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(os.path.join(res, "table_dev.tex"), "\n".join(L))


# Table A1 rows: (round, short description, short decision); run labels are not shown.
DEV_ROWS = {
    "V0_base": (1, "Joint policy, sequence-level PPO", "reference"),
    "V1_catch": (1, "+ catchment features", "dropped"),
    "V2_sitecredit": (1, "+ separate site-step advantage", "dropped"),
    "V4_bc": (1, "+ behaviour-cloning warm start", "dropped"),
    "V5_rnorm": (1, "+ reward normalization", "dropped"),
    "P0_plain": (1, "Plain-RL", "reference"),
    "P2_plain_sitecredit": (1, "Plain-RL + separate site-step advantage", "dropped"),
    "A1_tok": (2, "+ token-level PPO ratio", "no gain alone"),
    "A2_tok_kl": (2, "+ token-level ratio + KL early stop", "\\textbf{kept}"),
    "A3_tok_kl_sv": (2, "+ separate value heads", "dropped"),
    "PA3_tok_kl_sv": (2, "Plain-RL + token ratio, KL stop, value heads", "dropped"),
    "D1_fixGA": (2, "Diagnostic: learned placement on GA sites", "diagnostic"),
    "D2_fixGA_bc": (2, "Diagnostic: as above + behaviour cloning", "diagnostic"),
    "R3_A2ref": (3, "Kept variant, repeated run", "identical"),
    "R3_long1000": (3, "1000 instead of 300 updates", "dropped"),
    "R3_rnorm": (3, "Kept variant + reward normalization", "dropped"),
    "R3_bc": (3, "Kept variant + behaviour cloning", "dropped"),
    "R3_catch": (3, "Kept variant + catchment features", "dropped"),
    "R3_ema": (3, "Weight averaging for checkpoint choice", "dropped"),
    "R3_val12": (3, "12 instead of 6 early-stopping episodes", "no change"),
    "PA2": (3, "Plain-RL + token ratio, KL stop", "dropped"),
    "PA2_static": (3, "As above, static greedy placer", "dropped"),
    "D3_burst": (3, "Diagnostic: learned placement, bursts", "diagnostic"),
    "SA_burst": (3, "SA placement on GA sites, bursts", "baseline"),
    "S_lr1e4": (5, "Learning rate $10^{-4}$", "dropped"),
    "S_ep16": (5, "16 episodes per update", "dropped"),
}


def report(res, fdir, jobs, smoke=False):
    os.makedirs(fdir, exist_ok=True)
    RAW = {}
    seeds = max([int(j[0].split("_")[2]) for j in jobs if j[0].startswith("main_")] + [0]) + 1
    from run_v2 import get_city  # noqa
    for c in ("shanghai", "eua"):
        main_city(res, fdir, c, seeds, RAW)
        try:
            site_map(res, fdir, get_city(c, smoke), c, RAW)
        except Exception as e:  # map is cosmetic
            print("map failed", c, e)
    burst(res, fdir, RAW)
    adapt(res, fdir, RAW)
    ksweep(res, fdir, RAW, sorted(int(j[0].split("_")[1]) for j in jobs if j[0].startswith("k_")))
    scale(res, fdir, RAW, sorted(int(j[0].split("_")[1]) for j in jobs if j[0].startswith("scale_")))
    small(res, RAW)
    dev_table(res, RAW)
    fz = os.path.join(res, "FROZEN_CONFIG.json")
    if os.path.exists(fz):
        RAW["frozen_config"] = json.load(open(fz))
    RAW["job_time_h"] = sum((ld(res, j[0]) or {}).get("job_time_s", 0) for j in jobs) / 3600
    json.dump(RAW, open(os.path.join(res, "raw_v2.json"), "w"), indent=1, default=float)
    print("report written to", res)
