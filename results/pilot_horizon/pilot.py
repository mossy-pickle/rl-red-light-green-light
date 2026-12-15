"""Horizon / planning pilot. Same seeds and light schedules as the main grid, so
results/seed{s} is the "current" arm. Run from the project root:
    PYTHONPATH=. .venv/bin/python results/pilot_horizon/pilot.py
Arms change only the learner. q_init = (value of standing still forever) - 1, as in the main grid.
"""
import json, os, sys, time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from rlgl.config import BASE, VARIANT_BY_NAME, config_from_dict
from rlgl.training import train_phase

OUT = "results/pilot_horizon"
SEEDS = range(8)
ARMS = {
    "current": {},                                                     # 1.7 s horizon
    "gamma995": dict(gamma=0.995, q_init=-21.0),                       # 6.7 s
    "every2_gamma99": dict(act_every=2, gamma=0.99, q_init=-21.0),     # 6.7 s, 15 decisions/s
    "plan50": dict(n_plan=50),                                         # 1.7 s, 5x planning
}
FT = [("CONTROL", False), ("BRIDGE-wide", False), ("BRIDGE-wide", True)]   # (variant, strafe_from_walk)

def load():
    m = json.load(open("results/config.json"))
    return config_from_dict(m["config"]), m["T_script"]

def base_dir(arm, s):
    return f"results/seed{s}/base" if arm == "current" else f"{OUT}/{arm}/seed{s}/base"

def base(arm, s):
    cfg, T = load(); cfg = cfg.with_agent(**ARMS[arm])
    train_phase(cfg, BASE, T, s, base_dir(arm, s), 800, cfg.agent.eps_base, tag="base")
    return arm, s, "base"

def ft(arm, s, v, sw):
    cfg, T = load(); cfg = cfg.with_agent(strafe_from_walk=sw, **ARMS[arm])
    d = f"{OUT}/{arm}/seed{s}/{v}{'+walkinit' if sw else ''}/ft"
    train_phase(cfg, VARIANT_BY_NAME[v], T, s, d, 800, cfg.agent.eps_ft,
                init_from=base_dir(arm, s), tag=f"ft-{v}")
    return arm, s, v + ("+walkinit" if sw else "")

if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(9) as pool:
        pend = {pool.submit(base, a, s) for a in ARMS if a != "current" for s in SEEDS}
        pend |= {pool.submit(ft, "current", s, "BRIDGE-wide", True) for s in SEEDS}
        while pend:
            done, pend = wait(pend, return_when=FIRST_COMPLETED)
            for f in done:
                a, s, what = f.result()
                print(f"[{time.time()-t0:6.0f}s] {a} seed{s} {what}", flush=True)
                if what == "base":
                    pend |= {pool.submit(ft, a, s, v, sw) for v, sw in FT}
    print(f"pilot finished in {(time.time()-t0)/60:.1f} min", flush=True)
