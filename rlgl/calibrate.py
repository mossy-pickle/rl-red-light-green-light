"""Tune the scripted agent once, then measure T_script (handoff 2.6 and 6).

1. Threshold: the scripted rule is WALK if yaw_obs > theta else BRAKE. With
   theta = 90 it notices the doll only when it is already watching, so it
   always dies; the proposal says it is "tuned once on the initial light
   distribution". We sweep theta on the base game with no drift and keep the
   FASTEST threshold (lowest median finish time) whose finish rate is >= 95%.
   (Maximising finish rate alone picks theta = 175, which brakes on almost
   every noisy reading and crawls: median ~94 s instead of ~50 s.)
2. T_script = median finish time of that agent over 200 episodes on the base
   game, initial light distribution, generous time limit.
3. Check: at 2.0 x T_script the scripted agent finishes >= 95% (pitfall 2).
"""

import numpy as np

from .config import BASE
from .training import run_scripted

CAL_SEED = 12345
THRESHOLDS = (90, 120, 140, 150, 155, 160, 162, 164, 166, 168, 170, 175)
MIN_FINISH = 0.95


def tune_threshold(cfg, n_episodes=60, max_time=300.0):
    results = []
    for th in THRESHOLDS:
        rows, ft = run_scripted(cfg, BASE, None, CAL_SEED, n_episodes, th, "cal-theta",
                                drift=False, max_time=max_time)
        fr = float(np.mean([r["finish_rate"] for r in rows]))
        med = float(np.median(ft)) if ft else float("inf")
        results.append(dict(threshold=th, finish_rate=fr, median_finish=med))
    ok = [d for d in results if d["finish_rate"] >= MIN_FINISH]
    best = min(ok, key=lambda d: d["median_finish"]) if ok else \
        max(results, key=lambda d: d["finish_rate"])
    return best["threshold"], results


def measure_t_script(cfg, threshold, n_episodes=200, max_time=300.0):
    rows, ft = run_scripted(cfg, BASE, None, CAL_SEED + 1, n_episodes, threshold,
                            "cal-tscript", drift=False, max_time=max_time)
    return float(np.median(ft)), float(np.mean([r["finish_rate"] for r in rows]))


def check_t_script(cfg, threshold, t_script, n_episodes=200):
    rows, _ = run_scripted(cfg, BASE, None, CAL_SEED + 2, n_episodes, threshold,
                           "cal-check", drift=False, max_time=2.0 * t_script)
    return float(np.mean([r["finish_rate"] for r in rows]))


def calibrate(cfg, verbose=True):
    th, sweep = tune_threshold(cfg)
    if verbose:
        for d in sweep:
            print(f"  theta={d['threshold']:>3}  finish={d['finish_rate']:.3f}  "
                  f"median={d['median_finish']:.2f}s")
        print(f"  -> scripted threshold = {th}")
    t_script, fr_long = measure_t_script(cfg, th)
    fr2 = check_t_script(cfg, th, t_script)
    if verbose:
        print(f"  T_script = {t_script:.2f}s  (finish with long limit {fr_long:.3f}, "
              f"at 2.0x {fr2:.3f})")
    return dict(scripted_threshold=th, T_script=t_script, scripted_sweep=sweep,
                scripted_finish_long=fr_long, scripted_finish_at_2x=fr2)
