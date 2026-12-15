"""Does light-timing drift explain failed seeds? PYTHONPATH=. python results/pilot_horizon/drift.py"""
import csv, itertools, json, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from rlgl.agents import ScriptedAgent
from rlgl.config import BASE, config_from_dict
from rlgl.training import make_env, run_episode
m = json.load(open("results/config.json")); CFG, T = config_from_dict(m["config"]), m["T_script"]
def L(d, t):
    r = [x for x in csv.DictReader(open(d + "/log.csv")) if x["team"] == t]
    return {k: np.array([float(x[k]) for x in r]) for k in ("finish_rate", "mu_green", "mu_red", "elim_timeout")}
def scripted(mu):
    """Scripted finish rate and median time with the light means frozen at mu."""
    cfg = CFG.with_physics(green_mu0=mu[0], red_mu0=mu[1])
    env = make_env(cfg, BASE, T, 0, "drift-eval", drift=False); ag = [ScriptedAgent(m["scripted_threshold"]) for _ in range(10)]
    f = []
    for _ in range(40):
        run_episode(env, ag, 0, learn=False); f.append(np.mean([s == 1 for s in env.status]))
    return float(np.mean(f))
if __name__ == "__main__":
    for lab, dirs in (("main grid, 800 base episodes, 30 seeds", [f"results/seed{s}/base" for s in range(30)]),
                      ("long pilot, 3,000 base episodes, 8 seeds", [f"results/pilot_horizon/long/seed{s}/base" for s in range(8)])):
        Q, D = [L(d, "blue") for d in dirs], [L(d, "orange") for d in dirs]
        mu = [(q["mu_green"][-100:].mean(), q["mu_red"][-100:].mean()) for q in Q]
        with ProcessPoolExecutor(9) as ex: sc = list(ex.map(scripted, mu))
        fq, fd = (np.array([x["finish_rate"][-100:].mean() for x in X]) for X in (Q, D))
        g = np.array([a / (a + b) for a, b in mu])
        print(f"\n{lab}\n  correlation of final finish rate with share of time green: Q {np.corrcoef(g, fq)[0,1]:+.2f}, D {np.corrcoef(g, fd)[0,1]:+.2f}")
        for s in np.argsort(g):
            pk = lambda x: max(np.convolve(x["finish_rate"], np.ones(100) / 100, "valid"))
            print(f"  seed{s:2d} green {mu[s][0]:.1f}s red {mu[s][1]:.1f}s  green share {g[s]:.2f}  scripted {sc[s]:.2f} | Q final {fq[s]:.2f} (peak {pk(Q[s]):.2f}, timeouts {Q[s]['elim_timeout'][-100:].mean():.2f}) | D final {fd[s]:.2f} (peak {pk(D[s]):.2f})")
