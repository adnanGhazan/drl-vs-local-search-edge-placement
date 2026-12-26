"""report_v3.py - every table, figure and number of paper v3, from the stored outputs of the
final run (paper/results_v3/jobs/*.pkl).  Nothing is entered by hand and nothing is re-run.

  * Checks FREEZE_MANIFEST.sha256 first and refuses to report if any frozen file changed.
  * Wall times (comment 37):
      - timing claims use the solo re-timing run (retime_shanghaib_0, run alone, no pause, no sleep);
      - in the other jobs, a job whose run overlapped a logged sleep or pause (SLEEP_LOG.md) has its
        wall times left out of every wall-time mean; the job-level total is reported with the logged
        interval subtracted.  Simulation counts and costs are unaffected by sleeps and pauses.
  * Statistics: the seed is the unit (20 seeds Shanghai-B, 10 Milan); mean per-seed difference with a
    95% percentile bootstrap interval, seeds on which A is better, Wilcoxon signed-rank over seeds
    (raw and Holm-adjusted over the comparisons of the table).
    python report_v3.py
"""
import datetime as dt
import hashlib
import json
import os
import pickle
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr, wilcoxon  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "paper", "results_v3")
JOBS = os.path.join(RES, "jobs")
TAB = os.path.join(RES, "tables")
FIG = os.path.join(ROOT, "paper", "figures_v3")
plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3})
TYPES = ["triage", "ASR", "vision", "traffic", "LLM"]

MAIN = ["Random", "Top-K", "K-means", "GA-B", "GA", "GA+SA-static", "Joint SA", "GA+LP", "GA-warm",
        "Plain-RL", "JointPlace", "JointPlace+Search"]
CONTROLS = ["JointPlace+Search", "Untrained+Search", "DemandRandom+Search", "TopKPerturb+Search"]
HYBRIDS = ["Joint SA", "Sample+JointSA", "JointSA-from-policy"]
ABL = ["JointPlace+Search", "JointPlace", "Joint-MLP+Search", "Joint-MLP", "Joint w/o traffic+Search",
       "Joint w/o traffic", "Plain-RL+Search", "Plain-RL"]
TOP = ["GA", "GA+SA-static", "Joint SA", "JointPlace", "JointPlace+Search"]
NAME = {"JointPlace+Search": "JointPlace-PPO + search", "JointPlace": "JointPlace-PPO, no search",
        "GA+LP": "GA+LP (hybrid)", "GA-warm": "GA-warm (hybrid)", "Joint SA": "Joint SA (recommended)",
        "GA-B": "GA-B (budget $B$)", "Untrained+Search": "Untrained policy + search",
        "DemandRandom+Search": "Demand-random sets + search", "TopKPerturb+Search": "Perturbed Top-K + search",
        "Sample+JointSA": "Policy samples, then joint SA", "JointSA-from-policy": "Joint SA from the policy",
        "Joint-MLP+Search": "Joint-MLP + search", "Joint-MLP": "Joint-MLP, no search",
        "Joint w/o traffic+Search": "Joint w/o traffic + search", "Joint w/o traffic": "Joint w/o traffic, no search",
        "Plain-RL+Search": "Plain-RL + search", "JointPlace-W": "JointPlace-W, no search",
        "JointPlace-W+Search": "JointPlace-W + search"}
SHORT = {"JointPlace+Search": "JP-PPO + search", "JointPlace": "JP-PPO, no search", "Joint SA": "Joint SA",
         "Untrained+Search": "Untrained + search", "DemandRandom+Search": "Demand-random + search",
         "TopKPerturb+Search": "Perturbed Top-K + search", "Sample+JointSA": "Samples, then joint SA",
         "JointSA-from-policy": "Joint SA from policy", "Plain-RL+Search": "Plain-RL + search",
         "Joint-MLP+Search": "Joint-MLP + search", "Joint-MLP": "Joint-MLP, no search",
         "Joint w/o traffic+Search": "w/o traffic + search", "GA-B": "GA-B"}
ABBR = {"Random": "Rand", "Top-K": "TopK", "K-means": "KM", "GA-B": "GA-B", "GA": "GA", "GA+SA-static": "GA+SA",
        "Joint SA": "JSA", "GA+LP": "GA+LP", "GA-warm": "GA-W", "Plain-RL": "P-RL", "JointPlace": "JP",
        "JointPlace+Search": "JP+S"}
COL = {"Random": "#9e9e9e", "Top-K": "#5c6bc0", "K-means": "#8d6e63", "GA": "#26a69a", "GA-B": "#00695c",
       "Plain-RL": "#ffa726", "JointPlace": "#d32f2f", "GA+LP": "#7b1fa2", "GA-warm": "#ec407a",
       "GA+SA-static": "#004d40", "JointPlace+Search": "#b71c1c", "Joint SA": "#1b5e20"}


# ------------------------------------------------------------------ helpers
def nm(n):
    return NAME.get(n, n)


def sh(n):
    return SHORT.get(n, n)


def ld(name):
    p = os.path.join(JOBS, name + ".pkl")
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None


def ms(v):
    v = np.asarray(v, float)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else 0.0)


def fmt(m, s, d=3, bold=False):
    t = f"{m:.{d}f} $\\pm$ {s:.{d}f}"
    return f"\\textbf{{{t}}}" if bold else t


def tfmt(x):
    if x is None or not np.isfinite(x):
        return "--"
    return f"{x:.3g}" if x < 100 else f"{x:.0f}"


def pfmt(p):
    return "--" if not np.isfinite(p) else (f"{p:.3f}" if p >= 0.001 else "$<$0.001")


def boot_ci(d, n_boot=10000, seed=0):
    d = np.asarray(d, float)
    if len(d) < 2:
        return float("nan"), float("nan")
    m = d[np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def wil(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) < 2 or np.allclose(d, 0):
        return float("nan")
    try:
        return float(wilcoxon(d, alternative="two-sided").pvalue)
    except ValueError:
        return float("nan")


def holm(ps):
    ps = np.asarray(ps, float); out = np.full(len(ps), np.nan)
    idx = [i for i in np.argsort(ps) if np.isfinite(ps[i])]
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (len(idx) - r) * ps[i])); out[i] = run
    return out.tolist()


def write(name, lines):
    with open(os.path.join(TAB, name), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(FIG, name), bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------------------------ freeze check
def check_manifest():
    man = os.path.join(RES, "FREEZE_MANIFEST.sha256")
    bad = []
    for line in open(man, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        h, f = line.split(None, 1); f = f.lstrip("*")
        p = os.path.normpath(os.path.join(HERE, f))
        if not os.path.exists(p) or hashlib.sha256(open(p, "rb").read()).hexdigest() != h:
            bad.append(f)
    if bad:
        raise SystemExit(f"FREEZE MANIFEST MISMATCH: {bad} -- refusing to report")
    print("freeze manifest: all files match")


# ------------------------------------------------------------------ sleeps and pauses (SLEEP_LOG.md)
T = dt.datetime
INTERVALS = [            # local time; sleeps outside a pause, and every pause (sleeps inside a pause add nothing)
    (T(2026, 11, 16, 11, 17, 7), T(2026, 11, 16, 19, 9, 37)),     # sleep
    (T(2026, 11, 16, 23, 52, 41), T(2026, 11, 17, 11, 21, 57)),   # pause (sleep inside)
    (T(2026, 11, 17, 16, 12, 17), T(2026, 11, 17, 16, 51, 9)),    # sleep
    (T(2026, 11, 17, 23, 21, 53), T(2026, 11, 18, 0, 33, 14)),    # pause
    (T(2026, 11, 18, 8, 53, 2), T(2026, 11, 18, 9, 24, 28)),      # sleep
    (T(2026, 11, 18, 9, 30, 31), T(2026, 11, 19, 1, 17, 23)),     # pause (sleeps inside)
    (T(2026, 11, 19, 8, 33, 14), T(2026, 11, 20, 0, 26, 33)),     # pause (sleeps inside)
    (T(2026, 11, 20, 8, 44, 35), T(2026, 11, 20, 10, 11, 32)),    # pause (sleep inside)
    (T(2026, 11, 20, 10, 45, 39), T(2026, 11, 21, 1, 56, 10)),    # pause (sleeps inside)
    (T(2026, 11, 23, 10, 0, 5), T(2026, 11, 23, 16, 54, 23)),     # pause (sleeps inside)
]


def job_windows():
    """(start, end) of every job of the restarted launcher (2026-11-16 10:29).  The launcher clock t0
    is anchored on the re-timing job, whose start the guard logged at 17:01:46 (launcher minute 10472.0;
    the guard polls every 30 s, so t0 is known to within about 40 s)."""
    txt = open(os.path.join(RES, "launcher.log"), encoding="utf-8").read()
    txt = txt.split("=== restart", 1)[1]
    t0 = T(2026, 11, 23, 17, 1, 46) - dt.timedelta(minutes=10472.0)
    st, en = {}, {}
    for m in re.finditer(r"\[\s*([\d.]+) min\] (START|DONE)\s+(\S+)", txt):
        t = t0 + dt.timedelta(minutes=float(m.group(1)))
        (st if m.group(2) == "START" else en)[m.group(3)] = t
    return {j: (st[j], en[j]) for j in en if j in st}, t0


def overlap_s(a, b):
    tot = 0.0
    for lo, hi in INTERVALS:
        x = (min(b, hi) - max(a, lo)).total_seconds()
        if x > 0:
            tot += x
    return tot


# ------------------------------------------------------------------ main comparison
def load_city(city, seeds):
    per, clean = [], []
    for s in range(seeds):
        r = {}
        ok = True
        for part in ("core", "mlp", "noalpha"):
            o = ld(f"main_{city}_{s}_{part}")
            if o:
                r.update({k: v for k, v in o["res"].items() if not k.startswith("_")})
                if part == "core":
                    r["_B"] = o["res"]["_budget_B"]; r["_placer"] = o["res"]["_placer_choice"]
                if AFFECTED.get(f"main_{city}_{s}_{part}", 0) > 60:
                    ok = False
        if r:
            per.append(r); clean.append(ok)
    return per, clean


def agg(per, clean, n):
    a = {k: ms([r[n][k] for r in per]) for k in ("cost", "lat", "sla", "cloud", "route", "swap", "n_sims",
                                                   "b_sla", "change_frac", "spread_km")}
    a["per_seed"] = [r[n]["cost"] for r in per]
    a["per_type_cloud"] = np.mean([r[n]["per_type_cloud"] for r in per], 0).tolist()
    a["per_type_lat"] = np.mean([r[n]["per_type_lat"] for r in per], 0).tolist()
    cl = [r for r, c in zip(per, clean) if c]
    for k in ("one_time_s", "per_use_s", "fit_time_s"):
        a[k] = float(np.mean([r[n][k] for r in cl])) if cl else float("nan")
    a["n_clean"] = len(cl)
    if "updates_done" in per[0][n]:
        a["updates_done"] = [r[n]["updates_done"] for r in per]
    return a


def stats(A, pairs, ns):
    st = []
    for a, b in pairs:
        if a not in A or b not in A:
            continue
        d = np.asarray(A[a]["per_seed"]) - np.asarray(A[b]["per_seed"])
        lo, hi = boot_ci(d)
        st.append(dict(a=a, b=b, diff=float(d.mean()), rel=float(d.mean() / np.mean(A[b]["per_seed"])),
                       lo=lo, hi=hi, wins=int((d < 0).sum()), n=len(d), p=wil(A[a]["per_seed"], A[b]["per_seed"])))
    for x, ph in zip(st, holm([x["p"] for x in st])):
        x["p_holm"] = ph
    return st


def stats_table(name, st):
    n = st[0]["n"] if st else 0
    L = ["\\begin{tabular}{lccccc}", "\\toprule",
         " & Mean & 95\\% bootstrap & Seeds & \\multicolumn{2}{c}{$p$ (Wilcoxon, seeds)} \\\\",
         "\\cmidrule(lr){5-6}",
         f"Comparison (A vs.\\ B) & $J_A-J_B$ & interval & A better & raw & Holm \\\\", "\\midrule"]
    for x in st:
        L.append(f"{sh(x['a'])} vs.\\ {sh(x['b'])} & {x['diff']:+.3f} & [{x['lo']:+.3f}, {x['hi']:+.3f}] & "
                 f"{x['wins']}/{x['n']} & {pfmt(x['p'])} & {pfmt(x['p_holm'])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(name, L)


PAIRS_MAIN = [("JointPlace+Search", "Joint SA"), ("JointPlace+Search", "GA+SA-static"), ("Joint SA", "GA+SA-static"),
              ("JointPlace+Search", "GA"), ("Joint SA", "GA"), ("GA", "GA-B"), ("JointPlace+Search", "JointPlace"),
              ("JointPlace", "Top-K"), ("JointPlace", "Plain-RL"), ("JointPlace+Search", "Plain-RL+Search"),
              ("GA+LP", "GA+SA-static"), ("GA-warm", "GA")]
PAIRS_CTRL = [("JointPlace+Search", "Untrained+Search"), ("JointPlace+Search", "DemandRandom+Search"),
              ("JointPlace+Search", "TopKPerturb+Search"), ("Sample+JointSA", "Joint SA"),
              ("JointSA-from-policy", "Joint SA"), ("Sample+JointSA", "JointPlace+Search")]
PAIRS_ABL = [("JointPlace+Search", "Joint-MLP+Search"), ("JointPlace", "Joint-MLP"),
             ("JointPlace+Search", "Joint w/o traffic+Search"), ("JointPlace", "Joint w/o traffic")]


def main_city(city, seeds, RAW, retime=None):
    per, clean = load_city(city, seeds)
    if not per:
        return None
    names = [n for n in dict.fromkeys(MAIN + CONTROLS + HYBRIDS + ABL + ["JointPlace-W", "JointPlace-W+Search"])
             if all(n in r for r in per)]
    A = {n: agg(per, clean, n) for n in names}
    rows = [n for n in MAIN if n in A]
    best = {k: min(A[n][k][0] for n in rows) for k in ("cost", "lat", "sla", "cloud", "route")}
    L = ["\\textit{(a) Solution quality}\\par\\smallskip", "\\begin{tabular}{lcccccc}", "\\toprule",
         " & & & & \\multicolumn{2}{c}{Cloud fraction} & \\\\", "\\cmidrule(lr){5-6}",
         "Method & Cost $J$ & Latency (s) & SLA viol. & LLM & Small models & Traffic \\\\", "\\midrule"]
    for n in rows:
        a = A[n]
        small_cloud = float(np.dot(a["per_type_cloud"][:4], [1, 1, 1, 1]) / 4)
        L.append(" & ".join([nm(n), fmt(*a["cost"], bold=abs(a["cost"][0] - best["cost"]) < 1e-12),
                             fmt(a["lat"][0] / 1e3, a["lat"][1] / 1e3, d=2, bold=abs(a["lat"][0] - best["lat"]) < 1e-9),
                             fmt(*a["sla"], bold=abs(a["sla"][0] - best["sla"]) < 1e-12),
                             f"{a['per_type_cloud'][4]:.3f}", f"{max(a['per_type_cloud'][:4]):.3f}",
                             fmt(*a["route"], bold=abs(a["route"][0] - best["route"]) < 1e-12)]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\par\\medskip"]
    if retime is not None:
        L += ["\\textit{(b) Computation: simulations (mean over seeds) and wall time of the solo re-timing run "
              "(seed 0, one job alone on the machine)}\\par\\smallskip"]
    else:
        n_cl = A[rows[0]]["n_clean"]
        L += [f"\\textit{{(b) Computation: simulations (mean over seeds) and wall time (mean over the {n_cl} seeds "
              f"not interrupted; four jobs in parallel, indicative)}}\\par\\smallskip"]
    L += ["\\begin{tabular}{lcccc}", "\\toprule", " & & \\multicolumn{3}{c}{Wall time (s)} \\\\", "\\cmidrule(lr){3-5}",
          "Method & Sims ($10^3$) & One-time & Per use & Total \\\\", "\\midrule"]
    for n in rows:
        a = A[n]
        if retime is not None and n in retime:
            w = retime[n]; cells = [tfmt(w["one_time_s"]), tfmt(w["per_use_s"]), tfmt(w["fit_time_s"])]
        else:
            cells = [tfmt(a["one_time_s"]), tfmt(a["per_use_s"]), tfmt(a["fit_time_s"])]
        L.append(" & ".join([nm(n), f"{a['n_sims'][0] / 1e3:.0f}"] + cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(f"table_main_{city}.tex", L)
    # per-type cloud fraction (comment 16)
    L = ["\\begin{tabular}{lccccc}", "\\toprule", "Method & " + " & ".join(TYPES) + " \\\\", "\\midrule"]
    for n in rows:
        L.append(nm(n) + " & " + " & ".join(f"{x:.3f}" for x in A[n]["per_type_cloud"]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(f"table_cloud_types_{city}.tex", L)
    st_main = stats(A, PAIRS_MAIN, len(per)); stats_table(f"table_stats_{city}.tex", st_main)
    st_ctrl = stats(A, PAIRS_CTRL, len(per))
    # controls and hybrids (comments 8, 23)
    crow = [n for n in CONTROLS + HYBRIDS[1:] if n in A]
    L = ["\\begin{tabular}{lcccc}", "\\toprule", "Method & Sims ($10^3$) & Cost $J$ & SLA viol. & LLM cloud frac. \\\\",
         "\\midrule"]
    for n in crow:
        a = A[n]
        L.append(f"{nm(n)} & {a['n_sims'][0] / 1e3:.0f} & {fmt(*a['cost'])} & {fmt(*a['sla'])} & "
                 f"{a['per_type_cloud'][4]:.3f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(f"table_controls_{city}.tex", L)
    stats_table(f"table_stats_controls_{city}.tex", st_ctrl)
    st_abl = []
    if "Joint-MLP" in A:
        arow = [n for n in ABL if n in A]
        L = ["\\begin{tabular}{lccccc}", "\\toprule",
             "Variant & Cost $J$ & SLA viol. & LLM cloud frac. & Sims ($10^3$) & Train (s) \\\\", "\\midrule"]
        for n in arow:
            a = A[n]
            L.append(f"{nm(n)} & {fmt(*a['cost'])} & {fmt(*a['sla'])} & {a['per_type_cloud'][4]:.3f} & "
                     f"{a['n_sims'][0] / 1e3:.0f} & {tfmt(a['one_time_s'])} \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        write(f"table_ablation_{city}.tex", L)
        st_abl = stats(A, PAIRS_ABL, len(per)); stats_table(f"table_stats_ablation_{city}.tex", st_abl)
    # per-seed table
    sh_names = [n for n in ("Top-K", "GA", "GA+SA-static", "Joint SA", "JointPlace", "JointPlace+Search") if n in A]
    L = ["\\begin{tabular}{c" + "c" * len(sh_names) + "c}", "\\toprule",
         "Seed & " + " & ".join(ABBR.get(n, n) for n in sh_names) + " & Selected ckpt \\\\", "\\midrule"]
    for s, r in enumerate(per):
        sel = int(min(r["JointPlace"]["val_log"], key=lambda x: x[1])[0]) if r["JointPlace"].get("val_log") else -1
        L.append(f"{s} & " + " & ".join(f"{r[n]['cost']:.3f}" for n in sh_names) + f" & {sel} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(f"table_seeds_{city}.tex", L)
    # training failures: policy alone worse than Top-K
    fail = [s for s, r in enumerate(per) if r["JointPlace"]["cost"] > r["Top-K"]["cost"]]
    fail_plain = [s for s, r in enumerate(per) if r["Plain-RL"]["cost"] > r["Top-K"]["cost"]]
    # checkpoint selection on test (comment 22)
    ck = []
    for s, r in enumerate(per):
        c = r["JointPlace"].get("ckpt_eval")
        if not c:
            continue
        v = np.array([x["val"] for x in c]); t = np.array([x["test"] for x in c])
        j = int(np.argmin(v))
        rho = spearmanr(v, t).correlation if len(v) > 2 else float("nan")
        ck.append(dict(seed=s, n=len(c), sel_update=int(c[j]["update"]), sel_test=float(t[j]), best_test=float(t.min()),
                       best_update=int(c[int(np.argmin(t))]["update"]), worst_test=float(t.max()), rho=float(rho),
                       rank=int((t < t[j]).sum()) + 1, val=v.tolist(), test=t.tolist(),
                       updates=[int(x["update"]) for x in c]))
    RAW[f"main_{city}"] = dict(seeds=len(per), clean_seeds=int(sum(clean)), B=[r["_B"] for r in per],
                               placer=[r["_placer"] for r in per], res=A, stats=st_main, stats_controls=st_ctrl,
                               stats_ablation=st_abl, training_failures=fail, plain_failures=fail_plain, ckpt=ck)
    # figures
    show = [n for n in MAIN if n in A]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for ax, k, lab, sc in zip(axs, ("cost", "lat", "sla"), ("Cost $J$", "Mean latency (s)", "SLA violation rate"), (1, 1e-3, 1)):
        ax.bar(range(len(show)), [A[n][k][0] * sc for n in show], yerr=[A[n][k][1] * sc for n in show],
               color=[COL[n] for n in show], capsize=2,
               edgecolor=["k" if n == "JointPlace+Search" else "none" for n in show], linewidth=0.8)
        ax.set_xticks(range(len(show))); ax.set_xticklabels([ABBR[n] for n in show], rotation=90, fontsize=6.5)
        ax.set_title(lab)
    save(fig, f"fig_main_bars_{city}.pdf")
    if ck:
        fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
        for c in ck:
            axs[0].plot(c["updates"], c["val"], lw=0.7, alpha=0.7)
        axs[0].set_xlabel("PPO update"); axs[0].set_ylabel("Validation cost $J$"); axs[0].set_title("Validation cost per checkpoint")
        axs[0].set_yscale("log")
        for c in ck:
            axs[1].scatter(c["val"], c["test"], s=4, alpha=0.5)
            axs[1].scatter([c["val"][int(np.argmin(c["val"]))]], [c["sel_test"]], marker="*", s=30, c="k")
        axs[1].set_xscale("log"); axs[1].set_yscale("log")
        axs[1].set_xlabel("Validation cost"); axs[1].set_ylabel("Test cost"); axs[1].set_title("Every checkpoint (star: selected)")
        save(fig, f"fig_ckpt_{city}.pdf")
    s0 = per[0]
    if "cdf_q" in s0.get("Joint SA", {}):
        fig, ax = plt.subplots(figsize=(3.5, 2.5)); q = np.linspace(0, 1, 101)
        for n in ("Top-K", "GA", "GA+SA-static", "Joint SA", "JointPlace", "JointPlace+Search"):
            if "cdf_q" in s0.get(n, {}):
                ax.plot(np.asarray(s0[n]["cdf_q"]) / 1e3, q, label=nm(n), color=COL[n])
        ax.set_xscale("log"); ax.set_xlabel("Latency per service unit (s)"); ax.set_ylabel("CDF"); ax.legend(fontsize=5.5)
        save(fig, f"fig_cdf_{city}.pdf")
    return A


# ------------------------------------------------------------------ other experiments
def retime_table(RAW):
    o = ld("retime_shanghaib_0"); m = ld("main_shanghaib_0_core")
    if not o:
        return None
    r = {k: v for k, v in o["res"].items() if not k.startswith("_")}
    same = {n: abs(r[n]["cost"] - m["res"][n]["cost"]) for n in r if n in m["res"]}
    rows = [n for n in MAIN + ["Untrained+Search", "DemandRandom+Search", "TopKPerturb+Search", "Sample+JointSA",
                               "JointSA-from-policy", "JointPlace-W", "JointPlace-W+Search"] if n in r]
    L = ["\\begin{tabular}{lccccc}", "\\toprule", " & & \\multicolumn{3}{c}{Wall time (s), alone} & Parallel run \\\\",
         "\\cmidrule(lr){3-5}", "Method & Sims ($10^3$) & One-time & Per use & Total & total (s) \\\\", "\\midrule"]
    for n in rows:
        a = r[n]
        L.append(f"{nm(n)} & {a['n_sims'] / 1e3:.0f} & {tfmt(a['one_time_s'])} & {tfmt(a['per_use_s'])} & "
                 f"{tfmt(a['fit_time_s'])} & {tfmt(m['res'][n]['fit_time_s'])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("table_retime.tex", L)
    RAW["retime"] = dict(job_time_s=o["job_time_s"], max_cost_diff_vs_main_s0=float(max(same.values())),
                         res={n: {k: r[n][k] for k in ("cost", "n_sims", "one_time_s", "per_use_s", "fit_time_s")} for n in rows},
                         parallel_s0={n: m["res"][n]["fit_time_s"] for n in rows},
                         slot_time_ms={n: r[n]["slot_time_ms"] for n in rows})
    return {n: r[n] for n in rows}


def budget(RAW):
    outs = [o for o in (ld(f"budget_{s}") for s in range(3)) if o]
    if not outs:
        return
    meths = ["Joint SA", "GA+SA-static", "JointPlace+Search"]
    rows = []
    for i, m in enumerate(outs[0]["mults"]):
        row = dict(mult=m, X=outs[0]["rows"][i]["X"])
        for n in meths:
            v = [o["rows"][i][n]["cost"] for o in outs if n in o["rows"][i]]
            row[n] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, per_seed=v) if v else None
        rows.append(row)
    RAW["budget"] = dict(B=[o["B"] for o in outs], rows=rows)
    L = ["\\begin{tabular}{rr" + "c" * len(meths) + "}", "\\toprule",
         "$X/B$ & $X$ ($10^3$) & " + " & ".join(nm(n) for n in meths) + " \\\\", "\\midrule"]
    for row in rows:
        cells = []
        best = min(row[n]["mean"] for n in meths if row[n])
        for n in meths:
            cells.append("--" if not row[n] else fmt(row[n]["mean"], row[n]["sd"], bold=abs(row[n]["mean"] - best) < 1e-12))
        L.append(f"{row['mult']:g} & {row['X'] / 1e3:.0f} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("table_budget.tex", L)
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    for n in meths:
        xs = [r["mult"] for r in rows if r[n]]; ys = [r[n]["mean"] for r in rows if r[n]]; es = [r[n]["sd"] for r in rows if r[n]]
        ax.errorbar(xs, ys, yerr=es, marker="o", ms=3, capsize=2, label=nm(n), color=COL[n])
    ax.set_xscale("log", base=2); ax.set_xlabel("Total budget $X/B$ (slot simulations)"); ax.set_ylabel("Test cost $J$")
    ax.axvline(2, color="grey", lw=0.6, ls="--"); ax.legend(fontsize=6)
    save(fig, "fig_budget.pdf")


def sens(RAW):
    """Weights (comment 17), kappa (comment 13), cloud model (comment 16): TOP methods, 5 seeds, Shanghai-B."""
    cases = [("Main model", [f"main_shanghaib_{s}_core" for s in range(5)])]
    cases += [(f"Weights {w}", [f"weights_{w}_{s}" for s in range(5)]) for w in ("W1", "W2", "W3")]
    cases += [(f"$\\kappa$ {k}", [f"kappa_{k}_{s}" for s in range(5)]) for k in ("lo", "hi")]
    cases += [("Cloud: API price", [f"cloud_price_{s}" for s in range(5)]), ("Cloud: A100", [f"cloud_a100_{s}" for s in range(5)])]
    out = []
    for lab, jobs in cases:
        outs = [ld(j) for j in jobs]; outs = [o for o in outs if o]
        if not outs:
            continue
        A = {n: dict(per_seed=[o["res"][n]["cost"] for o in outs],
                     llm_cloud=float(np.mean([o["res"][n]["per_type_cloud"][4] for o in outs])),
                     small_cloud=float(np.mean([max(o["res"][n]["per_type_cloud"][:4]) for o in outs])))
             for n in TOP}
        for n in A:
            A[n]["mean"] = float(np.mean(A[n]["per_seed"]))
        rank = sorted(TOP, key=lambda n: A[n]["mean"])
        d = np.asarray(A["JointPlace+Search"]["per_seed"]) - np.asarray(A["Joint SA"]["per_seed"])
        lo, hi = boot_ci(d)
        out.append(dict(case=lab, seeds=len(outs), res=A, rank=rank, jp_minus_jsa=float(d.mean()), lo=lo, hi=hi,
                        jp_better=int((d < 0).sum()),
                        llm_cloud_range=[min(A[n]["llm_cloud"] for n in TOP), max(A[n]["llm_cloud"] for n in TOP)],
                        small_cloud_max=max(A[n]["small_cloud"] for n in TOP)))
    RAW["sensitivity"] = out
    L = ["\\begin{tabular}{l" + "c" * len(TOP) + "ccc}", "\\toprule",
         " & \\multicolumn{" + str(len(TOP)) + "}{c}{Mean cost $J$ (5 seeds)} & JP-PPO + search & Seeds JP & LLM cloud \\\\",
         "\\cmidrule(lr){2-" + str(len(TOP) + 1) + "}",
         "Case & " + " & ".join(ABBR[n] for n in TOP) + " & $-$ Joint SA & better & fraction \\\\", "\\midrule"]
    for c in out:
        best = c["rank"][0]
        cells = [(f"\\textbf{{{c['res'][n]['mean']:.3f}}}" if n == best else f"{c['res'][n]['mean']:.3f}") for n in TOP]
        L.append(f"{c['case']} & " + " & ".join(cells) + f" & {c['jp_minus_jsa']:+.3f} & {c['jp_better']}/{c['seeds']} & "
                 f"{c['llm_cloud_range'][0]:.2f}--{c['llm_cloud_range'][1]:.2f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("table_sensitivity.tex", L)


def sweep(RAW, prefix, vals, key):
    out = {}
    for v in vals:
        outs = [o for o in (ld(f"{prefix}_{v}_{s}") for s in range(3)) if o]
        if outs:
            out[v] = {n: dict(cost=ms([o["res"][n]["cost"] for o in outs]), sla=ms([o["res"][n]["sla"] for o in outs]),
                              llm_cloud=float(np.mean([o["res"][n]["per_type_cloud"][4] for o in outs])),
                              per_seed=[o["res"][n]["cost"] for o in outs],
                              time=float(np.mean([o["res"][n]["fit_time_s"] for o in outs])),
                              sims=float(np.mean([o["res"][n]["n_sims"] for o in outs])))
                      for n in TOP}
            out[v]["_seeds"] = len(outs)
            if prefix == "scale":
                out[v]["_K"] = outs[0]["K"]
    RAW[prefix] = out
    return out


def sweeps(RAW):
    k = sweep(RAW, "k", [10, 30], "K"); s = sweep(RAW, "scale", [100, 400], "N")
    L = ["\\begin{tabular}{l" + "c" * len(TOP) + "}", "\\toprule", "Setting & " + " & ".join(ABBR[n] for n in TOP) + " \\\\", "\\midrule"]
    for lab, d in [(f"$K={v}$", k[v]) for v in k] + [(f"$N={v}$, $K={s[v]['_K']}$", s[v]) for v in s]:
        best = min(d[n]["cost"][0] for n in TOP)
        L.append(lab + " & " + " & ".join(fmt(*d[n]["cost"], bold=abs(d[n]["cost"][0] - best) < 1e-12) for n in TOP) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("table_sweeps.tex", L)


def exact(RAW):
    outs = [o for o in (ld(f"exact_{i}") for i in range(10)) if o]
    if not outs:
        return
    meths = ["Top-K", "GA", "GA+SA-static", "Joint SA", "JointPlace", "JointPlace+Search"]
    gaps = {n: [100 * (o["res"][n]["cost"] / o["exact"]["cost"] - 1) for o in outs] for n in meths}
    RAW["exact"] = dict(n=len(outs), opt=[o["exact"]["cost"] for o in outs], gaps=gaps,
                        time_s=[o["exact"]["time_s"] for o in outs],
                        res={n: [o["res"][n]["cost"] for o in outs] for n in meths})
    L = ["\\begin{tabular}{lcccc}", "\\toprule",
         "Method & Mean gap & Median gap & Max gap & Optimum found \\\\", "\\midrule"]
    for n in meths:
        g = np.asarray(gaps[n])
        L.append(f"{nm(n)} & {g.mean():+.1f}\\% & {np.median(g):+.1f}\\% & {g.max():+.1f}\\% & {int((g < 0.05).sum())}/{len(g)} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("table_exact.tex", L)


def burst(RAW):
    outs = [o for o in (ld(f"burst_{s}") for s in range(3)) if o]
    if not outs:
        return
    names = [n for n in ("Top-K", "K-means", "GA", "GA+SA-static", "Joint SA", "JointPlace", "JointPlace+Search")
             if all(n in o["res"] for o in outs)]
    A = {n: {k: ms([o["res"][n][k] for o in outs]) for k in ("cost", "sla", "b_sla", "nb_sla", "b_share", "change_frac", "n_sims")}
         for n in names}
    RAW["burst"] = dict(seeds=len(outs), res=A)
    best = min(A[n]["cost"][0] for n in names)
    L = ["\\begin{tabular}{lccccc}", "\\toprule", " & & \\multicolumn{3}{c}{SLA violation rate} & \\\\", "\\cmidrule(lr){3-5}",
         "Method & Cost $J$ & Overall & Burst-affected & Not affected & Changed slots \\\\", "\\midrule"]
    for n in names:
        a = A[n]
        L.append(f"{nm(n)} & {fmt(*a['cost'], bold=abs(a['cost'][0] - best) < 1e-12)} & {fmt(*a['sla'])} & {fmt(*a['b_sla'])} & "
                 f"{fmt(*a['nb_sla'])} & {100 * a['change_frac'][0]:.0f}\\% \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("table_burst.tex", L)


def adapt(RAW):
    outs = [o for o in (ld(f"adapt_{s}") for s in range(3)) if o]
    if not outs:
        return
    rows = [r for o in outs for r in o["rows"]]
    names = [k for k in rows[0] if isinstance(rows[0][k], dict)]
    A = {n: dict(cost=ms([r[n]["cost"] for r in rows]), sla=ms([r[n]["sla"] for r in rows]),
                 b_sla=ms([r[n]["b_sla"] for r in rows]), decision_s=float(np.median([r[n]["decision_s"] for r in rows])),
                 one_time_s=float(np.mean([r[n]["one_time_s"] for r in rows]))) for n in names}
    pa, pb = "JointPlace+Search (re-run, policy reused)", "Joint SA (re-run, B)"
    d = np.array([r[pa]["cost"] - r[pb]["cost"] for r in rows]); lo, hi = boot_ci(d)
    pair = dict(n=len(rows), mean=float(d.mean()), lo=lo, hi=hi, a_better=int((d < 0).sum()),
                per_seed=[float(np.mean([r[pa]["cost"] - r[pb]["cost"] for r in o["rows"]])) for o in outs])
    d2 = np.array([r["Joint SA (re-run, 2B)"]["cost"] - r[pa]["cost"] for r in rows]); lo2, hi2 = boot_ci(d2)
    pair2 = dict(mean=float(d2.mean()), lo=lo2, hi=hi2, better=int((d2 < 0).sum()))
    RAW["adapt"] = dict(changes=len(rows), seeds=len(outs), res=A, pair=pair, pair_2B=pair2)
    L = ["\\begin{tabular}{lccccc}", "\\toprule",
         " & & & Burst-area & \\multicolumn{2}{c}{Wall time (s)} \\\\", "\\cmidrule(lr){5-6}",
         "Method & Cost $J$ & SLA viol. & SLA viol. & One-time & Per change \\\\", "\\midrule"]
    for n in names:
        a = A[n]
        L.append(f"{n} & {fmt(*a['cost'])} & {fmt(*a['sla'])} & {fmt(*a['b_sla'])} & {tfmt(a['one_time_s'])} & {tfmt(a['decision_s'])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("table_adapt.tex", L)


def jpw(RAW):
    rs = [ld(f"main_shanghaib_{s}_core") for s in range(3)]
    rs = [o["res"] for o in rs if o and "JointPlace-W" in o["res"]]
    if not rs:
        return
    out = {}
    for n in ("JointPlace", "JointPlace-W", "JointPlace+Search", "JointPlace-W+Search"):
        out[n] = dict(per_seed=[r[n]["cost"] for r in rs], cost=ms([r[n]["cost"] for r in rs]),
                      train_s=[r[n]["one_time_s"] for r in rs], sims=float(np.mean([r[n]["n_sims"] for r in rs])))
    RAW["jointplace_w"] = out
    L = ["\\begin{tabular}{lccc}", "\\toprule", "Variant & Cost $J$ & Per-seed cost & Sims ($10^3$) \\\\", "\\midrule"]
    for n, a in out.items():
        L.append(f"{nm(n)} & {fmt(*a['cost'])} & " + ", ".join(f"{x:.3f}" for x in a["per_seed"]) + f" & {a['sims'] / 1e3:.0f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("table_jpw.tex", L)


def eua_and_maps(RAW):
    try:
        sys.path.insert(0, HERE)
        from run_v3 import get_city
        c = get_city("shanghai_b", False); o = ld("main_shanghaib_0_core")
        show = ["GA", "Joint SA", "JointPlace+Search"]
        fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
        w = c.base_demand.sum(0); w = 30 * w / w.max() + 1
        for ax, n in zip(axs, show):
            ax.scatter(c.coords[:, 1], c.coords[:, 0], s=w, c="#bdbdbd")
            s = o["res"][n]["sites"]
            ax.scatter(c.coords[s, 1], c.coords[s, 0], marker="^", s=25, c=COL[n], edgecolor="k", lw=0.4)
            ax.set_title(f"{nm(n)}\nspread {o['res'][n]['spread_km']:.1f} km", fontsize=7)
            ax.tick_params(axis="x", labelsize=6, labelrotation=30); ax.set_xlabel("Longitude")
        axs[0].set_ylabel("Latitude")
        save(fig, "fig_map_shanghaib.pdf")
        RAW["datasets"] = {}
        for name in ("shanghai_b", "milan", "eua"):
            cc = get_city(name, False); Tn = cc.base_demand.shape[0]
            sp = int(Tn * 0.6); ve = int(Tn * 0.75)
            RAW["datasets"][name] = dict(N=int(cc.N), T=int(Tn), train=sp, val=ve - sp, test=Tn - ve,
                                         max_km=float(cc.dist_km.max()), start_hour=float(cc.start_hour))
    except Exception as e:      # cosmetic parts
        print("map/datasets failed:", e)


AFFECTED = {}


def main():
    check_manifest()
    os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    win, t0 = job_windows()
    for j, (a, b) in win.items():
        AFFECTED[j] = overlap_s(a, b)
    RAW = dict(launcher_t0=str(t0), affected_jobs={j: v for j, v in AFFECTED.items() if v > 60},
               job_hours_raw=sum((ld(j) or {}).get("job_time_s", 0) for j in win) / 3600,
               job_hours_minus_intervals=sum(max(0.0, (ld(j) or {}).get("job_time_s", 0) - AFFECTED[j]) for j in win) / 3600)
    rt = retime_table(RAW)
    main_city("shanghaib", 20, RAW, retime=rt)
    main_city("milan", 10, RAW)
    main_city("eua", 3, RAW)
    budget(RAW); sens(RAW); sweeps(RAW); exact(RAW); burst(RAW); adapt(RAW); jpw(RAW); eua_and_maps(RAW)
    json.dump(RAW, open(os.path.join(RES, "raw_v3.json"), "w"), indent=1, default=float)
    print("affected jobs (overlap > 60 s):", {j: round(v) for j, v in RAW["affected_jobs"].items()})
    print("report written to", TAB, "and", FIG)


if __name__ == "__main__":
    main()
