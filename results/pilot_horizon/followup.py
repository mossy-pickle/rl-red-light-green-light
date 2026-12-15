"""Follow-up: what do outer-lane agents do on BRIDGE-wide, and does path-progress reward fix it?
PYTHONPATH=. .venv/bin/python results/pilot_horizon/followup.py"""
import os, sys, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "results/pilot_horizon")
from pilot import OUT, SEEDS, base_dir, load
from compare import log
from rlgl.config import VARIANT_BY_NAME
from rlgl.training import load_tables, make_env, make_team_agents, run_episode, train_phase
V = VARIANT_BY_NAME["BRIDGE-wide"]
RUNS = {"y reward": ("y", False), "y reward + walk start": ("y", True),
        "path reward": ("path", False), "path reward + walk start": ("path", True)}

def where(name, s):
    if name == "y reward": return f"results/seed{s}/BRIDGE-wide/ft"
    if name == "y reward + walk start": return f"{OUT}/current/seed{s}/BRIDGE-wide+walkinit/ft"
    return f"{OUT}/{name.replace(' ', '_')}/seed{s}/BRIDGE-wide/ft"

def job(a):
    name, s = a
    prog, sw = RUNS[name]
    cfg, T = load(); cfg = cfg.with_agent(strafe_from_walk=sw).with_physics(progress=prog)
    train_phase(cfg, V, T, s, where(name, s), 800, cfg.agent.eps_ft, init_from=base_dir("current", s), tag="ft-BRIDGE-wide")
    env = make_env(cfg, V, T, s, "lane-eval"); ag = make_team_agents(cfg, s, V)
    load_tables(ag, where(name, s), with_model=False)
    rows = []                              # outer agents: team, finished, died before wall, died at wall, stuck at timeout, |x| moved inward
    for _ in range(40):
        env.reset(); x0 = None
        # run_episode resets again; start lanes are fixed
        run_episode(env, ag, 0.02, learn=False)
        for i in (0, 1, 8, 9):
            y, x, st = env.b.y[i], env.b.x[i], env.status[i]
            start = 6.75 if i in (0, 9) else 5.25
            rows.append((env.team[i], st == 1, st == 2 and y < 12.9, st == 2 and y >= 12.9, st == 3, start - abs(x), y))
    return name, s, np.array(rows, float)

if __name__ == "__main__":
    t = time.time(); R = {}
    with ProcessPoolExecutor(9) as ex:
        for n, s, r in ex.map(job, [(n, s) for n in RUNS for s in SEEDS]): R.setdefault(n, []).append(r)
    print(f"BRIDGE-wide, outer lanes after fine-tuning, 8 seeds x 40 evaluation episodes ({(time.time()-t)/60:.1f} min)")
    for n in RUNS:
        r = np.concatenate(R[n])
        for tm, lab in ((0, "Q"), (1, "D")):
            q = r[r[:, 0] == tm]
            f = np.mean([log(where(n, s), ("blue", "orange")[tm])["finish_rate"][-100:].mean() for s in SEEDS])
            per = [x[x[:, 0] == tm][:, 1].mean().round(2) for x in R[n]]
            print(f"  {n:26s} {lab}: team final {f:.2f} | outer: finish {q[:,1].mean():.2f}, out before wall {q[:,2].mean():.2f}, out at/after wall {q[:,3].mean():.2f}, timeout {q[:,4].mean():.2f}, moved inward {q[:,5].mean():+.2f} m | per seed {[float(p) for p in per]}")
