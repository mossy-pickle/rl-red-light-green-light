"""Summarise the horizon pilot. PYTHONPATH=. .venv/bin/python results/pilot_horizon/compare.py"""
import csv, os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "results/pilot_horizon")
from pilot import ARMS, OUT, SEEDS, base_dir, load
from rlgl.config import VARIANT_BY_NAME
from rlgl.training import load_tables, make_env, make_team_agents, run_episode

def log(d, team):
    r = [x for x in csv.DictReader(open(d + "/log.csv")) if x["team"] == team]
    return {k: np.array([float(x[k]) for x in r]) for k in ("finish_rate", "elim_timeout", "mean_finish_time")}

def ft_dir(arm, s, v):
    p = f"{OUT}/{arm}/seed{s}/{v}/ft"
    return p if os.path.exists(p + "/log.csv") else f"results/seed{s}/{v}/ft"

def lanes(a):
    """Final tables, learning off, eps 0.02: finish rate of outer (|x0| > 4.5) and inner lanes per team."""
    arm, s, v = a
    cfg, T = load(); cfg = cfg.with_agent(**ARMS[arm]); var = VARIANT_BY_NAME[v.split("+")[0]]
    env = make_env(cfg, var, T, s, "lane-eval"); ag = make_team_agents(cfg, s, var)
    load_tables(ag, ft_dir(arm, s, v), with_model=False)
    f = np.zeros(env.n); n = 40
    env.reset(); outer = np.array([abs(env.b.x[i]) > 4.5 for i in range(env.n)])
    for _ in range(n):
        run_episode(env, ag, 0.02, learn=False, act_every=cfg.agent.act_every)
        f += np.array([st == 1 for st in env.status])
    f /= n; team = np.array([env.team[i] for i in range(env.n)])
    return arm, v, s, [[f[(team == t) & (outer == o)].mean() for o in (True, False)] for t in (0, 1)]

if __name__ == "__main__":
    L = {}
    print("BASE, last 100 episodes        finish Q / D    timeouts Q / D   seeds<0.2 Q / D  finish time Q / D")
    for arm in ARMS:
        R = {t: [log(base_dir(arm, s), t) for s in SEEDS] for t in ("blue", "orange")}
        g = lambda t, k: np.array([np.nanmean(r[k][-100:]) if np.isfinite(r[k][-100:]).any() else np.nan for r in R[t]])
        fb, fo = g("blue", "finish_rate"), g("orange", "finish_rate")
        print(f"  {arm:26s} {fb.mean():.2f} / {fo.mean():.2f}     {g('blue','elim_timeout').mean():.2f} / {g('orange','elim_timeout').mean():.2f}"
              f"      {(fb<.2).sum()} / {(fo<.2).sum()}            {np.nanmean(g('blue','mean_finish_time')):.0f} / {np.nanmean(g('orange','mean_finish_time')):.0f}"
              f"    per seed Q {fb.round(2).tolist()} D {fo.round(2).tolist()}")
    jobs = [(a, s, v) for a in ARMS for v in ("BRIDGE-wide", "BRIDGE-wide+walkinit") for s in SEEDS]
    with ProcessPoolExecutor(9) as ex:
        for arm, v, s, x in ex.map(lanes, jobs):
            L.setdefault((arm, v), []).append(x)
    for v in ("CONTROL", "BRIDGE-wide", "BRIDGE-wide+walkinit"):
        print(f"\n{v}, fine-tuned: final Q / D | 800-ep average Q / D | timeouts (last 100) Q / D | outer lanes Q / D | inner lanes Q / D")
        for arm in ARMS:
            R = {t: [log(ft_dir(arm, s, v), t) for s in SEEDS] for t in ("blue", "orange")}
            m = lambda t, k, sl: np.mean([r[k][sl].mean() for r in R[t]])
            z = slice(-100, None); al = slice(None)
            line = f"  {arm:16s} {m('blue','finish_rate',z):.2f} / {m('orange','finish_rate',z):.2f} | {m('blue','finish_rate',al):.2f} / {m('orange','finish_rate',al):.2f} | {m('blue','elim_timeout',z):.2f} / {m('orange','elim_timeout',z):.2f}"
            if (arm, v) in L:
                x = np.array(L[(arm, v)]).mean(0)
                line += f" | {x[0,0]:.2f} / {x[1,0]:.2f} | {x[0,1]:.2f} / {x[1,1]:.2f}"
            print(line)
