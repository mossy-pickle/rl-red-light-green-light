"""Final grid (NOTES section 7 decided its design; the first grid in results/ is kept as is).

    caffeinate -i .venv/bin/python final_grid.py --seeds 30          # results_final/
    .venv/bin/python final_grid.py --seeds 1 --episodes 40 --out /tmp/x   # smoke test

Game, changed from the first grid:
  - light matched by seed and episode: every run of seed s sees the same light, base on
    lights 0..N-1, every fine-tune / from-scratch / forgot-model run on lights N..2N-1
  - path-progress reward, time-out = -100 and terminal, one "behind" bit in the state
  - 3,000 + 3,000 episodes, frozen exams (no learning, fixed light) every 250 episodes
  - on bridges, transferred tables start STRAFE at their WALK values (head start)

Jobs per seed s (outputs under <out>/seed{s}/):
  base             3,000 episodes on the base game
  <map>/ft         base tables (and Dyna-Q model) -> 3,000 episodes on <map>
  <map>/forget     the same, but Dyna-Q starts with an empty model (Q-learning unchanged)
  <map>/scratch    fresh tables, 3,000 episodes on <map>
  <map>/scripted.csv  100 scripted episodes, same light as the fine-tunes

Jobs are scheduled lowest seed first, so an interrupted run leaves whole seeds.
Everything resumes: finished jobs are skipped, running ones restart from their checkpoint.
"""

import argparse
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

from .config import BASE, VARIANT_BY_NAME, config_from_dict
from .run_all import ROOT, git_hash
from .training import run_scripted, train_phase, write_log

MAPS = ("CONTROL", "T1.0", "T1.5", "ICE-mid-0.6", "ICE-mid", "HIDDEN-ICE-0.6",
        "HIDDEN-ICE-0.9", "BRIDGE-wide", "BRIDGE")
MODES = ("ft", "forget", "scratch")
N = 3000
REPLAY_BASE = (1, 25, 100, 250, 500, 1000, 2000, 3000)
REPLAY_FT = (1, 2, 10, 25, 50, 100, 250, 500, 1000, 2000, 3000)
REPLAY_SCRATCH = (1, 100, 500, 1500, 3000)


def final_config(episodes=N):
    """First-grid config and calibration (T_script, scripted threshold) + the new game."""
    old = json.load(open(os.path.join(ROOT, "results", "config.json")))
    t = old["T_script"]
    cfg = config_from_dict(old["config"]).with_physics(
        matched_light=True, progress="path", r_timeout=-100.0, late_pace=30.0 / t
    ).with_agent(strafe_from_walk=True).with_protocol(
        episodes_base=episodes, episodes_ft=episodes, exam_every=min(250, episodes),
        exam_episodes=20, replay_base=REPLAY_BASE, replay_ft=REPLAY_FT,
        replay_scratch=REPLAY_SCRATCH)
    meta = dict(T_script=t, scripted_threshold=old["scripted_threshold"],
                calibrated_in="results/config.json", maps=list(MAPS), modes=list(MODES),
                variants={v: VARIANT_BY_NAME[v].__dict__ for v in ("base",) + MAPS},
                time_limits={v: VARIANT_BY_NAME[v].time_mult * t for v in ("base",) + MAPS})
    return cfg, meta


def setup(out, cfg, meta):
    path = os.path.join(out, "config.json")
    if os.path.exists(path):
        stored = json.load(open(path))
        if stored["config"] != json.loads(json.dumps(cfg.to_dict(), default=list)):
            raise SystemExit(f"{path} was made with different settings; use another --out")
        return
    os.makedirs(out, exist_ok=True)
    with open(path, "w") as f:
        json.dump(dict(config=cfg.to_dict(), git_hash=git_hash(), **meta), f, indent=2,
                  default=list)


# --------------------------------------------------------------------- jobs
def job(cfg, meta, out, seed, kind, vname):
    p, t = cfg.protocol, meta["T_script"]
    rec = seed == p.replay_seed
    if kind == "base":
        train_phase(cfg, BASE, t, seed, os.path.join(out, f"seed{seed}", "base"), p.episodes_base,
                    cfg.agent.eps_base, tag="base", label=f"seed{seed} base",
                    replay_eps=p.replay_base if rec else ())
    elif kind == "scripted":
        d = os.path.join(out, f"seed{seed}", vname)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "scripted.csv")
        if not os.path.exists(path):
            rows, _ = run_scripted(cfg, VARIANT_BY_NAME[vname], t, seed, p.scripted_episodes,
                                   meta["scripted_threshold"], f"scripted-{vname}",
                                   replay_path=os.path.join(d, "scripted_ep0001.npz") if rec else None,
                                   light_start=p.episodes_base)
            write_log(path, rows)
    else:
        scratch = kind == "scratch"
        train_phase(cfg, VARIANT_BY_NAME[vname], t, seed,
                    os.path.join(out, f"seed{seed}", vname, kind), p.episodes_ft,
                    cfg.agent.eps_scratch if scratch else cfg.agent.eps_ft,
                    init_from=None if scratch else os.path.join(out, f"seed{seed}", "base"),
                    tag=f"{vname}/{kind}", label=f"seed{seed} {vname} {kind}",
                    keep_model=kind != "forget", light_start=p.episodes_base,
                    replay_eps=(p.replay_scratch if scratch else p.replay_ft)
                    if rec and kind != "forget" else ())
    return seed, kind, vname


def run(cfg, meta, out, seeds, workers):
    """Lowest seed first; a seed's transfer runs wait for its base run."""
    todo = []
    for s in seeds:
        todo.append((s, "base", None))
        todo += [(s, "scripted", v) for v in MAPS]
        todo += [(s, m, v) for v in MAPS for m in MODES]
    done_base, n, t0 = set(), len(todo), time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        running = {}

        def fill():
            while len(running) < workers:
                ready = next((j for j in todo
                              if j[1] in ("base", "scripted", "scratch") or j[0] in done_base), None)
                if ready is None:
                    return
                todo.remove(ready)
                running[pool.submit(job, cfg, meta, out, *ready)] = ready

        fill()
        k = 0
        while running:
            fin, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in fin:
                s, kind, v = running.pop(f)
                f.result()
                k += 1
                if kind == "base":
                    done_base.add(s)
                el = time.time() - t0
                print(f"[{el / 3600:5.2f} h] {k}/{n} seed{s} {kind} {v or ''}", flush=True)
            fill()
    print(f"final grid finished in {(time.time() - t0) / 3600:.2f} h", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--episodes", type=int, default=N)
    ap.add_argument("--out", default=os.path.join(ROOT, "results_final"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    cfg, meta = final_config(a.episodes)
    cfg = cfg.with_protocol(seeds=a.seeds)
    setup(a.out, cfg.with_protocol(seeds=0), meta)    # seed count may grow on resume
    print(f"T_script = {meta['T_script']:.2f}s, {a.seeds} seeds x {len(MAPS)} maps x "
          f"{len(MODES)} modes, {a.episodes} episodes, out {a.out}", flush=True)
    run(cfg, meta, a.out, range(a.seeds), a.workers)


if __name__ == "__main__":
    main()
