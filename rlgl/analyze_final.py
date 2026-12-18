"""Analysis of the final grid (results_final/). Uses only whole seeds, so it can run while
the grid is still going.

    .venv/bin/python -m rlgl.analyze_final                 # results_final/
    .venv/bin/python -m rlgl.analyze_final --out some/dir

Every score is an exam score: frozen tables, no exploration, the same fixed light in every
exam of every run (training.exam). Writes into <out>/analysis/:
  scores.csv     one row per seed x map x mode x team x measure
  cross.csv      cached cross exams (tables trained on one map, tested on another)
  report.txt     every comparison below, mean over seeds with a paired sign-flip p-value
  fig_*.png      exam curves, transfer gain, adaptation, kept vs forgotten model

Comparisons (all paired by seed):
  base         final base exam, Q-learning vs Dyna-Q
  transfer     ft minus scratch: start (exam 0), whole phase (mean of exams 250..3000), end (last 3)
  adaptation   trained on map X minus trained on CONTROL, both tested on X (40 exam episodes):
               did training on X teach anything the unchanged game didn't?
  model        Dyna-Q ft minus forget: does keeping the old model help or hurt? (H2)
               Q-learning in the same pair of runs is a control: identical on maps where agents
               never touch, so any Dyna-Q difference there is the model's
  learner      Dyna-Q minus Q-learning on each map (H1)
  recovery     the proposal's measure: episodes until the exam score reaches 90% of the team's
               own final base score (scripted agent scored on the same exam, scripted_exam.csv)
  bridge       outer-lane finish rate (the four lanes that must strafe)
"""

import argparse
import csv
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import VARIANT_BY_NAME, config_from_dict
from .final_grid import MAPS, MODES
from .run_all import ROOT
from .agents import ScriptedAgent
from .training import exam, load_tables, make_env, make_team_agents

TEAMS = {"blue": "Q-learning", "orange": "Dyna-Q"}
COLORS = {"blue": "#2f6fe4", "orange": "#ff8a1f"}
MODE_STYLE = {"ft": "-", "forget": ":", "scratch": "--"}
MODE_LABEL = {"ft": "transfer", "forget": "transfer, model forgotten", "scratch": "from scratch"}
TOUCHING = ("BRIDGE-wide", "BRIDGE")            # maps where agents can bump into each other
CROSS_EPISODES = 40
SCRIPTED_EPISODES = 100
RECOVER_FRAC = 0.9                              # proposal: back to 90% of base performance
NEVER = 3250                                    # "not recovered by 3,000" in paired tests


# --------------------------------------------------------------------- loading
def runs_of(seed_dir):
    return [os.path.join(seed_dir, "base")] + [os.path.join(seed_dir, v, m)
                                               for v in MAPS for m in MODES]


def whole_seeds(out):
    seeds = []
    for name in os.listdir(out):
        if name.startswith("seed") and name[4:].isdigit():
            d = os.path.join(out, name)
            if all(os.path.exists(os.path.join(r, "exam.csv")) for r in runs_of(d)):
                seeds.append(int(name[4:]))
    return sorted(seeds)


def read_exam(path):
    """{team: {measure: array over exams}}, plus the exam episodes."""
    rows = list(csv.DictReader(open(path)))
    out, eps = {}, sorted({int(r["episode"]) for r in rows})
    for t in TEAMS:
        rr = [r for r in rows if r["team"] == t]
        out[t] = {k: np.array([float(r[k]) for r in rr]) for k in rr[0] if k not in ("team", "episode")}
    return out, np.array(eps)


def load(out, seeds):
    data, eps = {}, None
    for s in seeds:
        for r in runs_of(os.path.join(out, f"seed{s}")):
            key = os.path.relpath(r, os.path.join(out, f"seed{s}"))
            data[s, key], eps = read_exam(os.path.join(r, "exam.csv"))
    return data, eps


# ---------------------------------------------------------------- cross exams
def _cross(args):
    out, s, src, v = args
    import json
    cfg = config_from_dict(json.load(open(os.path.join(out, "config.json")))["config"])
    t = json.load(open(os.path.join(out, "config.json")))["T_script"]
    cfg = cfg.with_protocol(exam_episodes=CROSS_EPISODES)
    var = VARIANT_BY_NAME[v]
    agents = make_team_agents(cfg, s, var)
    load_tables(agents, os.path.join(out, f"seed{s}", src), with_model=False)
    return [dict(seed=s, src=src, map=v, **r) for r in exam(cfg, var, t, agents)]


def cross_exams(out, seeds, workers):
    """Final tables of X/ft and CONTROL/ft, both tested on X. Cached in cross.csv."""
    path = os.path.join(out, "analysis", "cross.csv")
    rows = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    have = {(int(r["seed"]), r["src"], r["map"]) for r in rows}
    todo = [(out, s, src, v) for s in seeds for v in MAPS if v != "CONTROL"
            for src in (f"{v}/ft", "CONTROL/ft") if (s, src, v) not in have]
    if todo:
        print(f"cross exams: {len(todo)} to run", flush=True)
        with ProcessPoolExecutor(workers) as pool:
            for new in pool.map(_cross, todo):
                rows += [{k: str(x) for k, x in r.items()} for r in new]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    X = {}
    for r in rows:
        X[int(r["seed"]), r["src"], r["map"], r["team"]] = float(r["finish_rate"])
    return X


# ------------------------------------------------------------- scripted exams
def _scripted(args):
    out, v = args
    import json
    meta = json.load(open(os.path.join(out, "config.json")))
    cfg = config_from_dict(meta["config"]).with_protocol(exam_episodes=SCRIPTED_EPISODES)
    var = VARIANT_BY_NAME[v]
    env = make_env(cfg, var, meta["T_script"], 0, "walls")
    agents = [ScriptedAgent(meta["scripted_threshold"], walls=env.rects,
                            half_width=cfg.physics.half_width, size=cfg.physics.agent_size)
              for _ in range(env.n)]
    r = exam(cfg, var, meta["T_script"], agents)
    k = lambda key: (r[0][key] + r[1][key]) / 2          # both "teams" are scripted
    return dict(map=v, finish_rate=k("finish_rate"), caught=k("caught"),
                timeout=k("timeout"), outer_finish=k("outer_finish"))


def scripted_exams(out, workers):
    """The scripted agent on the exam light (the learners' test), one row per map.
    Deterministic: the exam light and yaw noise are the same for every exam."""
    path = os.path.join(out, "analysis", "scripted_exam.csv")
    if not os.path.exists(path):
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(_scripted, [(out, v) for v in ("base",) + MAPS]))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return {r["map"]: {k: float(x) for k, x in r.items() if k != "map"}
            for r in csv.DictReader(open(path))}


# -------------------------------------------------------------------- recovery
def recovery(data, eps, seeds, key, team):
    """Episodes until the exam score first reaches RECOVER_FRAC x the agent team's own
    final base score (last 3 base exams). 0 = already there with the base tables;
    NaN = not within 3,000 episodes. Resolution: one exam, 250 episodes."""
    out = []
    for s in seeds:
        target = RECOVER_FRAC * end(data[s, "base"][team]["finish_rate"])
        hit = np.nonzero(data[s, key][team]["finish_rate"] >= target)[0]
        out.append(float(eps[hit[0]]) if len(hit) else np.nan)
    return np.array(out)


def rec_text(x):
    ok = ~np.isnan(x)
    med = np.median(np.where(ok, x, NEVER))
    return f"{ok.mean():4.0%} recover, median {'>3000' if med > 3000 else f'{med:5.0f}'}"


# ------------------------------------------------------------------ statistics
def perm(d, n_draws=200_000):
    """Mean of paired differences and two-sided sign-flip p-value (exact up to 16 seeds)."""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return float("nan"), float("nan")
    m = d.mean()
    if len(d) <= 16:
        s = np.array(list(itertools.product([-1, 1], repeat=len(d))))
    else:
        s = np.random.default_rng(0).choice([-1, 1], size=(n_draws, len(d)))
    return m, float(np.mean(np.abs((s * d).mean(1)) >= abs(m) - 1e-12))


def fmt(d):
    m, p = perm(d)
    star = "*" if p < 0.05 else " "
    return f"{m:+.3f} (p {p:.3f}){star}"


# --------------------------------------------------------------------- measures
def phase(x):  return x[1:].mean()           # mean of exams 250..3000
def early(x):  return x[1:4].mean()          # exams 250, 500, 750
def end(x):    return x[-3:].mean()          # last three exams


def scores(data, seeds):
    rows = []
    for (s, key), d in data.items():
        v, m = ("base", "base") if key == "base" else key.split(os.sep)
        for t in TEAMS:
            for meas, x in (("start", d[t]["finish_rate"][0]), ("phase", phase(d[t]["finish_rate"])),
                            ("end", end(d[t]["finish_rate"])), ("end_caught", end(d[t]["caught"])),
                            ("end_timeout", end(d[t]["timeout"])),
                            ("end_outer", end(d[t]["outer_finish"]))):
                rows.append(dict(seed=s, map=v, mode=m, team=t, measure=meas, value=float(x)))
    return rows


def get(data, seeds, key, team, f, k="finish_rate"):
    return np.array([f(data[s, key][team][k]) for s in seeds])


# ----------------------------------------------------------------------- report
def report(data, X, seeds, S=None, eps=None):
    L = [f"Final grid, {len(seeds)} whole seeds: {seeds}",
         "Scores are exam finish rates. Each line: mean over seeds of the paired difference, "
         "sign-flip p, * = p < 0.05.", ""]
    g = lambda key, t, f=end, k="finish_rate": get(data, seeds, key, t, f, k)

    L.append("BASE GAME (last 3 exams)")
    for t in TEAMS:
        x = g("base", t)
        L.append(f"  {TEAMS[t]:11s} {x.mean():.2f} (seeds below 0.3: {int((x < 0.3).sum())})")
    L.append(f"  Dyna-Q minus Q-learning {fmt(g('base', 'orange') - g('base', 'blue'))}")
    L.append(f"  caught: Q {g('base', 'blue', k='caught').mean():.2f}, "
             f"D {g('base', 'orange', k='caught').mean():.2f}")
    L.append("")

    L.append("TRANSFER vs FROM SCRATCH (ft minus scratch)")
    L.append(f"  {'map':16s}{'team':12s}{'ft start':>9s}{'scr start':>10s}  "
             f"{'start gain':22s}{'whole-phase gain':22s}{'end gain':22s}")
    for v in MAPS:
        for t in TEAMS:
            ft, sc = f"{v}/ft", f"{v}/scratch"
            L.append(f"  {v:16s}{TEAMS[t]:12s}{g(ft, t, lambda x: x[0]).mean():9.2f}"
                     f"{g(sc, t, lambda x: x[0]).mean():10.2f}  "
                     f"{fmt(g(ft, t, lambda x: x[0]) - g(sc, t, lambda x: x[0])):22s}"
                     f"{fmt(g(ft, t, phase) - g(sc, t, phase)):22s}{fmt(g(ft, t) - g(sc, t)):22s}")
    L.append("")

    L.append(f"ADAPTATION: trained on the map minus trained on CONTROL, tested on the map "
             f"({CROSS_EPISODES} exam episodes)")
    for v in MAPS[1:]:
        for t in TEAMS:
            a = np.array([X[s, f"{v}/ft", v, t] for s in seeds])
            b = np.array([X[s, "CONTROL/ft", v, t] for s in seeds])
            L.append(f"  {v:16s}{TEAMS[t]:12s}{a.mean():.2f} vs {b.mean():.2f}: {fmt(a - b)}")
    L.append("  Dyna-Q minus Q-learning in adaptation:")
    for v in MAPS[1:]:
        ad = {t: np.array([X[s, f"{v}/ft", v, t] - X[s, "CONTROL/ft", v, t] for s in seeds])
              for t in TEAMS}
        L.append(f"  {v:16s}{fmt(ad['orange'] - ad['blue'])}")
    L.append("")

    L.append("DYNA-Q MODEL KEPT minus FORGOTTEN (H2: an outdated model should hurt)")
    L.append(f"  {'map':16s}{'exams 250-750':22s}{'whole phase':22s}{'last 3':22s}"
             f"Q-learning, whole phase (control)")
    for v in MAPS:
        k, f = f"{v}/ft", f"{v}/forget"
        q = g(k, "blue", phase) - g(f, "blue", phase)
        note = "" if v in TOUCHING else (" identical" if np.allclose(q, 0) else " NOT identical")
        L.append(f"  {v:16s}{fmt(g(k, 'orange', early) - g(f, 'orange', early)):22s}"
                 f"{fmt(g(k, 'orange', phase) - g(f, 'orange', phase)):22s}"
                 f"{fmt(g(k, 'orange') - g(f, 'orange')):22s}{fmt(q)}{note}")
    L.append("")

    L.append("DYNA-Q minus Q-LEARNING (H1), transfer runs")
    L.append(f"  {'map':16s}{'start':22s}{'whole phase':22s}{'last 3':22s}caught Q / D (last 3)")
    for v in ("base",) + MAPS:
        k = "base" if v == "base" else f"{v}/ft"
        L.append(f"  {v:16s}{fmt(g(k, 'orange', lambda x: x[0]) - g(k, 'blue', lambda x: x[0])):22s}"
                 f"{fmt(g(k, 'orange', phase) - g(k, 'blue', phase)):22s}"
                 f"{fmt(g(k, 'orange') - g(k, 'blue')):22s}"
                 f"{g(k, 'blue', k='caught').mean():.2f} / {g(k, 'orange', k='caught').mean():.2f}")
    L.append("")

    if eps is not None:
        L.append(f"RECOVERY SPEED (proposal's measure): episodes until the exam score reaches "
                 f"{RECOVER_FRAC:.0%} of the team's own final base score")
        L.append("  exams every 250 episodes; D minus Q uses 3,250 for 'not by 3,000' "
                 "(negative = Dyna-Q faster)")
        for v in MAPS:
            r = {t: recovery(data, eps, seeds, f"{v}/ft", t) for t in TEAMS}
            c = {t: np.where(np.isnan(r[t]), NEVER, r[t]) for t in TEAMS}
            m, p = perm(c["orange"] - c["blue"])
            sc = recovery(data, eps, seeds, f"{v}/scratch", "blue")
            sd = recovery(data, eps, seeds, f"{v}/scratch", "orange")
            L.append(f"  {v:16s}Q {rec_text(r['blue'])} | D {rec_text(r['orange'])} | "
                     f"D minus Q {m:+6.0f} (p {p:.3f}){'*' if p < 0.05 else ' '} | "
                     f"scratch: Q {np.mean(~np.isnan(sc)):.0%}, D {np.mean(~np.isnan(sd)):.0%} recover")
        L.append("")

    if S is not None:
        L.append(f"SCRIPTED AGENT ON THE EXAM LIGHT ({SCRIPTED_EPISODES} episodes) vs the learners' "
                 "final exams (last 3)")
        for v in ("base",) + MAPS:
            k = "base" if v == "base" else f"{v}/ft"
            q, d = g(k, "blue").mean(), g(k, "orange").mean()
            sc = S[v]["finish_rate"]
            best = "learners" if max(q, d) > sc else "scripted"
            L.append(f"  {v:16s}scripted {sc:.2f} (caught {S[v]['caught']:.2f}) | "
                     f"Q {q:.2f}  D {d:.2f} | higher: {best}")
        L.append("")

    L.append("BRIDGES: outer-lane finish rate, last 3 exams")
    for v in TOUCHING:
        for m in MODES:
            q, d = (g(f"{v}/{m}", t, k="outer_finish") for t in TEAMS)
            L.append(f"  {v:12s}{MODE_LABEL[m]:27s}Q {q.mean():.2f}  D {d.mean():.2f}  "
                     f"Q minus D {fmt(q - d)}")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------- figures
def fig_curves(data, eps, seeds, path):
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharex=True, sharey=True)
    for ax, v in zip(axes.flat, MAPS):
        for t in TEAMS:
            for m in MODES:
                Y = np.array([data[s, f"{v}/{m}"][t]["finish_rate"] for s in seeds])
                mu, se = Y.mean(0), Y.std(0) / np.sqrt(len(seeds))
                ax.plot(eps, mu, color=COLORS[t], ls=MODE_STYLE[m], lw=1.6,
                        label=f"{TEAMS[t]}, {MODE_LABEL[m]}")
                if m != "forget":
                    ax.fill_between(eps, mu - se, mu + se, color=COLORS[t], alpha=0.12, lw=0)
        ax.set_title(v)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("fine-tune episode")
    for ax in axes[:, 0]:
        ax.set_ylabel("exam finish rate")
    axes[0, 0].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"Exam scores during fine-tuning (mean ± s.e., {len(seeds)} seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _bars(ax, labels, groups, title, ylabel):
    """groups: {team: list of per-seed difference arrays}, one array per label."""
    x = np.arange(len(labels))
    for j, t in enumerate(TEAMS):
        ds = groups[t]
        m = [np.nanmean(d) for d in ds]
        se = [np.nanstd(d) / np.sqrt(np.sum(~np.isnan(d))) for d in ds]
        b = ax.bar(x + (j - 0.5) * 0.38, m, 0.38, yerr=se, color=COLORS[t], label=TEAMS[t],
                   capsize=2)
        for rect, d in zip(b, ds):
            if perm(d)[1] < 0.05:
                ax.text(rect.get_x() + rect.get_width() / 2, 0, "*", ha="center",
                        va="bottom" if rect.get_height() < 0 else "top", fontsize=12)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)


def fig_bars(data, X, seeds, out):
    g = lambda key, t, f: get(data, seeds, key, t, f)
    fig, ax = plt.subplots(figsize=(9, 4))
    _bars(ax, MAPS, {t: [g(f"{v}/ft", t, phase) - g(f"{v}/scratch", t, phase) for v in MAPS]
                     for t in TEAMS},
          "Transfer gain: transfer minus from scratch, whole phase", "exam finish rate difference")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_transfer_gain.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    _bars(ax, MAPS[1:], {t: [np.array([X[s, f"{v}/ft", v, t] - X[s, "CONTROL/ft", v, t]
                                       for s in seeds]) for v in MAPS[1:]] for t in TEAMS},
          "Adaptation: trained on the map minus trained on CONTROL, tested on the map",
          "exam finish rate difference")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_adaptation.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    _bars(ax, MAPS, {t: [g(f"{v}/ft", t, phase) - g(f"{v}/forget", t, phase) for v in MAPS]
                     for t in TEAMS},
          "Dyna-Q model kept minus forgotten, whole phase (Q-learning = control)",
          "exam finish rate difference")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_model_kept.png"), dpi=150); plt.close(fig)


# ------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "results_final"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    seeds = whole_seeds(a.out)
    if not seeds:
        raise SystemExit("no whole seeds yet")
    adir = os.path.join(a.out, "analysis")
    os.makedirs(adir, exist_ok=True)
    data, eps = load(a.out, seeds)
    X = cross_exams(a.out, seeds, a.workers)
    rows = scores(data, seeds)
    with open(os.path.join(adir, "scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    S = scripted_exams(a.out, a.workers)
    text = report(data, X, seeds, S, eps)
    open(os.path.join(adir, "report.txt"), "w").write(text)
    fig_curves(data, eps, seeds, os.path.join(adir, "fig_exam_curves.png"))
    fig_bars(data, X, seeds, adir)
    print(text)


if __name__ == "__main__":
    main()
