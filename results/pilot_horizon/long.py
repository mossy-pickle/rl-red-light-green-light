"""Long-training pilot: 3,000 base + 3,000 BRIDGE-wide episodes, seeds 0-7, current learner.
Bridge arms: original reward (is it just time?) and path reward + STRAFE started at WALK values.
PYTHONPATH=. .venv/bin/python results/pilot_horizon/long.py"""
import os, sys, time
import numpy as np
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
sys.path.insert(0, "results/pilot_horizon")
from pilot import OUT, SEEDS, load
from compare import log
from rlgl.config import BASE, VARIANT_BY_NAME
from rlgl.training import load_tables, make_env, make_team_agents, run_episode, train_phase
V, N = VARIANT_BY_NAME["BRIDGE-wide"], 3000
ARMS = {"y_reward": ("y", False), "path_walkstart": ("path", True)}
root = lambda s: f"{OUT}/long/seed{s}"

def cfg_for(arm):
    cfg, T = load(); prog, sw = ARMS[arm]
    return cfg.with_agent(strafe_from_walk=sw).with_physics(progress=prog), T

def base(s):
    cfg, T = load()
    train_phase(cfg, BASE, T, s, f"{root(s)}/base", N, cfg.agent.eps_base, tag="base")
    return s, "base"

def ft(s, arm):
    cfg, T = cfg_for(arm)
    train_phase(cfg, V, T, s, f"{root(s)}/{arm}", N, cfg.agent.eps_ft, init_from=f"{root(s)}/base", tag="ft-BRIDGE-wide")
    return s, arm

def lanes(a):
    s, arm = a; cfg, T = cfg_for(arm)
    env = make_env(cfg, V, T, s, "lane-eval"); ag = make_team_agents(cfg, s, V)
    load_tables(ag, f"{root(s)}/{arm}", with_model=False); rows = []
    for _ in range(40):
        run_episode(env, ag, 0.02, learn=False)
        for i in range(env.n):
            st, y = env.status[i], env.b.y[i]
            rows.append((env.team[i], i in (0, 1, 8, 9), i in (0, 9), st == 1, st == 2 and y < 12.9, st == 2 and y >= 12.9, st == 3))
    return arm, s, np.array(rows, float)

def report():
    print("BASE, 3,000 episodes: finish rate by block, mean of 8 seeds")
    for t, l in (("blue", "Q"), ("orange", "D")):
        F = [log(f"{root(s)}/base", t) for s in SEEDS]
        print(f"  {l}", {b: round(float(np.mean([f["finish_rate"][b-200:b].mean() for f in F])), 2) for b in range(400, N + 1, 400) if b <= N} ,
              "| last 100 per seed", [round(float(f["finish_rate"][-100:].mean()), 2) for f in F], "| timeouts last 100 %.2f" % np.mean([f["elim_timeout"][-100:].mean() for f in F]))
    R = {}
    with ProcessPoolExecutor(9) as ex:
        for arm, s, r in ex.map(lanes, [(s, a) for a in ARMS for s in SEEDS]): R.setdefault(arm, []).append(r)
    print("BRIDGE-wide, 3,000 episodes from the long base")
    for arm in ARMS:
        for tm, t, l in ((0, "blue", "Q"), (1, "orange", "D")):
            F = [log(f"{root(s)}/{arm}", t)["finish_rate"] for s in SEEDS]
            q = np.concatenate(R[arm]); q = q[q[:, 0] == tm]; o, i = q[q[:, 1] == 1], q[q[:, 1] == 0]
            print(f"  {arm:15s} {l}: team", {b: round(float(np.mean([f[b-100:b].mean() for f in F])), 2) for b in (100, 800, 1600, 2400, 3000)},
                  f"| outer finish {o[:,3].mean():.2f} (2nd lane {o[o[:,2]==0][:,3].mean():.2f}, edge {o[o[:,2]==1][:,3].mean():.2f}), out before wall {o[:,4].mean():.2f}, at/after {o[:,5].mean():.2f}, timeout {o[:,6].mean():.2f} | inner finish {i[:,3].mean():.2f}",
                  "| outer per seed", [round(float(x[(x[:,0]==tm)&(x[:,1]==1)][:,3].mean()), 2) for x in R[arm]])

if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(9) as pool:
        pend = {pool.submit(base, s) for s in SEEDS}
        while pend:
            done, pend = wait(pend, return_when=FIRST_COMPLETED)
            for f in done:
                s, what = f.result(); print(f"[{time.time()-t0:6.0f}s] seed{s} {what}", flush=True)
                if what == "base": pend |= {pool.submit(ft, s, a) for a in ARMS}
    print(f"finished in {(time.time()-t0)/60:.1f} min", flush=True)
    report()
