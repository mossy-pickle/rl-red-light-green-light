"""Protocol runner (handoff section 8).

    python run_all.py --seeds 5 --episodes_base 800 --episodes_ft 800 --n_plan 10 --out results/
    python run_all.py --pilot          # 1 seed, 200 base episodes, exploration check (handoff 7)

Jobs per seed s:
  base     800 episodes on the base game                  -> results/seed{s}/base/
  ft       load base tables, 800 episodes on variant v    -> results/seed{s}/{v}/ft/
  scratch  fresh tables, 800 episodes on variant v        -> results/seed{s}/{v}/scratch/
  scripted 100 episodes on base and every variant         -> results/seed{s}/{v}/scripted.csv

Every job is skipped if its output exists, and training jobs resume from
their last checkpoint, so the whole grid can be killed and restarted. Jobs
run in a process pool; a seed's fine-tune jobs start as soon as its base
run is done.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

from .calibrate import calibrate
from .config import (BASE, GRID_VARIANTS, VARIANT_BY_NAME, AgentConfig, Config, ProtocolConfig,
                     config_from_dict)
from .training import run_scripted, train_phase, write_log

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------- config
def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "not-a-git-repo"


def load_or_make_config(out, cfg):
    """config.json holds every hyperparameter, T_script and the scripted
    threshold. Computed once; later runs reuse it (seed-independent)."""
    path = os.path.join(out, "config.json")
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        stored = config_from_dict(d["config"])
        if stored.to_dict() != cfg.to_dict():                  # never resume with a silent mismatch
            diff = [f"{g}.{k}: stored {v!r} vs now {cfg.to_dict()[g][k]!r}"
                    for g, kv in stored.to_dict().items() for k, v in kv.items()
                    if cfg.to_dict()[g][k] != v and (g, k) != ("protocol", "seeds")]
            if diff:
                raise SystemExit(f"{path} was made with a different config:\n  " + "\n  ".join(diff)
                                 + "\nDelete it (and the runs it describes) or match the settings.")
        return stored.with_protocol(seeds=cfg.protocol.seeds), d
    os.makedirs(out, exist_ok=True)
    print("Calibrating scripted agent and T_script ...", flush=True)
    cal = calibrate(cfg)
    assert cal["scripted_finish_at_2x"] >= 0.95, \
        f"scripted agent finishes only {cal['scripted_finish_at_2x']:.2f} at 2x T_script"
    d = dict(config=cfg.to_dict(), git_hash=git_hash(),
             variants={v.name: v.__dict__ for v in (BASE,) + GRID_VARIANTS}, **cal)
    d["time_limits"] = {v.name: v.time_mult * cal["T_script"] for v in (BASE,) + GRID_VARIANTS}
    with open(path, "w") as f:
        json.dump(d, f, indent=2, default=list)
    return cfg, d


# --------------------------------------------------------------------- jobs
def job_base(cfg, meta, seed, out):
    p = cfg.protocol
    d = os.path.join(out, f"seed{seed}", "base")
    train_phase(cfg, BASE, meta["T_script"], seed, d, p.episodes_base, cfg.agent.eps_base,
                tag="base", label=f"seed{seed} base",
                replay_eps=p.replay_base if seed == p.replay_seed else ())
    return ("base", seed, None)


def job_ft(cfg, meta, seed, vname, out):
    p = cfg.protocol
    v = VARIANT_BY_NAME[vname]
    d = os.path.join(out, f"seed{seed}", vname, "ft")
    train_phase(cfg, v, meta["T_script"], seed, d, p.episodes_ft, cfg.agent.eps_ft,
                init_from=os.path.join(out, f"seed{seed}", "base"), tag=f"ft-{vname}",
                label=f"seed{seed} {vname} ft",
                replay_eps=p.replay_ft if seed == p.replay_seed else ())
    return ("ft", seed, vname)


def job_scratch(cfg, meta, seed, vname, out):
    p = cfg.protocol
    v = VARIANT_BY_NAME[vname]
    d = os.path.join(out, f"seed{seed}", vname, "scratch")
    train_phase(cfg, v, meta["T_script"], seed, d, p.episodes_ft, cfg.agent.eps_scratch,
                tag=f"scratch-{vname}", label=f"seed{seed} {vname} scratch",
                replay_eps=p.replay_scratch if seed == p.replay_seed else ())
    return ("scratch", seed, vname)


def job_scripted(cfg, meta, seed, vname, out):
    v = VARIANT_BY_NAME[vname]
    d = os.path.join(out, f"seed{seed}", vname)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "scripted.csv")
    if not os.path.exists(path):
        rp = os.path.join(d, "scripted_ep0001.npz") if seed == cfg.protocol.replay_seed else None
        rows, _ = run_scripted(cfg, v, meta["T_script"], seed, cfg.protocol.scripted_episodes,
                               meta["scripted_threshold"], f"scripted-{vname}", replay_path=rp)
        write_log(path, rows)
    return ("scripted", seed, vname)


def run_grid(cfg, meta, seeds, out, workers, variants):
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = set()

        def submit(fn, *a):
            pending.add(pool.submit(fn, cfg, meta, *a, out))

        for s in seeds:
            submit(job_base, s)
        for s in seeds:
            for v in variants:
                submit(job_scratch, s, v)
        for s in seeds:
            for v in ("base",) + tuple(variants):
                submit(job_scripted, s, v)
        n_done = 0
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                kind, s, v = fut.result()
                n_done += 1
                print(f"[{time.time() - t0:7.0f}s] done {kind:8s} seed{s} {v or ''}",
                      flush=True)
                if kind == "base":
                    for vv in variants:
                        pending.add(pool.submit(job_ft, cfg, meta, s, vv, out))
    print(f"grid finished in {(time.time() - t0) / 60:.1f} min")


# --------------------------------------------------------------------- pilot
def _pilot_job(cfg, meta, out, name, episodes, exploration, tol, sched, init_from=None,
               variant="base"):
    c = cfg.with_agent(exploration=exploration)
    d = os.path.join(out, "pilot", name)
    v = BASE if variant == "base" else VARIANT_BY_NAME[variant]
    rows = train_phase(c, v, meta["T_script"], 0, d, episodes, sched, tag="pilot-" + name,
                       init_from=init_from, elim_tol=tol, label="pilot " + name)
    res = {}
    for team in ("blue", "orange"):
        fr = [float(r["finish_rate"]) for r in rows if r["team"] == team]
        res[team] = (np.mean(fr[:50]), np.mean(fr[-100:]))
    return name, res


def pilot(cfg, meta, out):
    """handoff 7, run step by step. Seed 0. Each line of the printed table is
    one decision in the chain documented in NOTES.md:
      1 uniform   proposal as written: uniform epsilon-greedy, tol 0.1
      2 fb1       fallback 1 (observation-conditioned exploration), tol 0.1
      3 fb1-3000  same, 3000 episodes (is 0.1 learnable at all?)
      4 fb2       fallback 2: base training at tol 0.3
      5 fb2-ft01  fine-tune (4) on the UNCHANGED base game at tol 0.1, as the
                  handoff prescribes -> does the curriculum transfer?
      6 fb2-ft03  fine-tune (4) on the unchanged base game at tol 0.3
    """
    strict, loose = cfg.physics.proposal_move_tol, 0.3
    base_sched = cfg.agent.eps_base
    p = os.path.join(out, "pilot")
    first = [("1-uniform", 200, "uniform", strict, (0.3, 0.2, 1.0)),
             ("2-fb1", 800, "obs_conditioned", strict, base_sched),
             ("3-fb1-3000", 3000, "obs_conditioned", strict, base_sched),
             ("4-fb2", 800, "obs_conditioned", loose, base_sched)]
    results = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_pilot_job, cfg, meta, out, *j) for j in first]
        for f in futs:
            name, res = f.result()
            results[name] = res
        src = os.path.join(p, "4-fb2")
        second = [("5-fb2-ft01", 400, "obs_conditioned", strict, cfg.agent.eps_ft, src, "CONTROL"),
                  ("6-fb2-ft03", 400, "obs_conditioned", loose, cfg.agent.eps_ft, src, "CONTROL")]
        for f in [pool.submit(_pilot_job, cfg, meta, out, *j) for j in second]:
            name, res = f.result()
            results[name] = res
    lines = ["run          blue first50  blue last100  orange first50  orange last100"]
    for name in sorted(results):
        r = results[name]
        lines.append(f"{name:12s} {r['blue'][0]:12.3f} {r['blue'][1]:13.3f} "
                     f"{r['orange'][0]:15.3f} {r['orange'][1]:15.3f}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(p, "summary.txt"), "w") as f:
        f.write(pilot.__doc__ + "\n" + text + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    _p, _a = ProtocolConfig(), AgentConfig()           # CLI defaults come from config.py
    ap.add_argument("--episodes_base", type=int, default=_p.episodes_base)
    ap.add_argument("--episodes_ft", type=int, default=_p.episodes_ft)
    ap.add_argument("--n_plan", type=int, default=_a.n_plan)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--variants", default="all",
                    help="comma list of variant names, or 'all'")
    ap.add_argument("--pilot", action="store_true", help="run the handoff 7 pilot only")
    args = ap.parse_args(argv)

    cfg = Config().with_protocol(seeds=args.seeds, episodes_base=args.episodes_base,
                                 episodes_ft=args.episodes_ft).with_agent(n_plan=args.n_plan)
    cfg, meta = load_or_make_config(args.out, cfg)
    print(f"T_script = {meta['T_script']:.2f}s, scripted threshold = "
          f"{meta['scripted_threshold']}, exploration = {cfg.agent.exploration}")
    if args.pilot:
        pilot(cfg, meta, args.out)
        return
    variants = tuple(v.name for v in GRID_VARIANTS) if args.variants == "all" \
        else tuple(args.variants.split(","))
    run_grid(cfg, meta, range(cfg.protocol.seeds), args.out, args.workers, variants)


if __name__ == "__main__":
    main()
