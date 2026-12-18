"""Shared pieces of the second-grid pilot (seeds 0-7, 3,000 + 3,000 episodes, matched light,
path reward, exams every 250 episodes). Figures of merit come from exams: frozen tables,
no exploration, the same fixed light for every run."""
import csv, itertools, json, os, sys, time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import numpy as np
from rlgl.config import BASE, VARIANT_BY_NAME, config_from_dict
from rlgl.training import exam, load_tables, make_team_agents, train_phase

OUT, SEEDS, N = "results/pilot_v2", range(8), 3000
META = json.load(open("results/config.json"))
T = META["T_script"]
# arm -> physics options on top of matched light + path reward
ARMS = {"none": {},                                                   # time-outs cost nothing
        "penalty": dict(r_timeout=-100.0),                            # a time-out is a loss
        "penalty_late": dict(r_timeout=-100.0, late_pace=30.0 / T)}   # ... and one "behind" bit

def cfg_for(arm):
    return config_from_dict(META["config"]).with_physics(
        matched_light=True, progress="path", **ARMS[arm]).with_protocol(exam_every=250)

def folder(arm, s, what): return f"{OUT}/{arm}/seed{s}/{what}"

def base(arm, s):
    c = cfg_for(arm)
    train_phase(c, BASE, T, s, folder(arm, s, "base"), N, c.agent.eps_base, tag="base")
    return arm, s, "base"

def ft(arm, s, v, keep_model=True, scratch=False):
    """Transfer (or from-scratch) run on map v, on lights N, N+1, ... of this seed."""
    c = cfg_for(arm)
    name = v + ("/scratch" if scratch else "/ft" if keep_model else "/forget")
    train_phase(c, VARIANT_BY_NAME[v], T, s, folder(arm, s, name), N,
                c.agent.eps_scratch if scratch else c.agent.eps_ft,
                init_from=None if scratch else folder(arm, s, "base"),
                tag=name, keep_model=keep_model, light_start=N)
    return arm, s, name

def cross(a):
    """Exam of tables trained on `src`, taken on map v (40 episodes)."""
    arm, s, src, v = a
    c = cfg_for(arm).with_protocol(exam_episodes=40); v = VARIANT_BY_NAME[v]
    ag = make_team_agents(c, s, v); load_tables(ag, folder(arm, s, src), with_model=False)
    return a, exam(c, v, T, ag)

def log(d, team, k="finish_rate", f="log.csv"):
    return np.array([float(r[k]) for r in csv.DictReader(open(f"{d}/{f}")) if r["team"] == team])

def perm(d):
    d = np.array(d, float); d = d[~np.isnan(d)]
    s = np.array(list(itertools.product([-1, 1], repeat=len(d))))
    return d.mean(), float(np.mean(np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12))

def run(first, then):
    """first: list of (fn, *args); then(result) -> list of follow-up jobs."""
    t0 = time.time()
    with ProcessPoolExecutor(9) as pool:
        pend = {pool.submit(*j) for j in first}
        while pend:
            done, pend = wait(pend, return_when=FIRST_COMPLETED)
            for f in done:
                r = f.result(); print(f"[{time.time()-t0:6.0f}s] {r}", flush=True)
                pend |= {pool.submit(*j) for j in then(r)}
    print(f"finished in {(time.time()-t0)/60:.1f} min", flush=True)
