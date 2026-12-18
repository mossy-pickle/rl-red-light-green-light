"""Episode loop, one training phase (base / fine-tune / scratch), scripted runs.

A *phase* is one row of the protocol: N episodes of 10 agents (5 Q, 5 Dyna)
on one variant, with an epsilon schedule, optionally starting from saved
tables. It writes   log.csv, Q_blue.npy, Q_orange.npy, model_orange.pkl
into its directory, checkpoints every 100 episodes, and resumes from the
checkpoint if it was interrupted.
"""

import csv
import math
import os
import pickle
import time

import numpy as np

from .agents import (BASE_ACTIONS, BRIDGE_ACTIONS, ScriptedAgent, discretize,
                     make_learner)
from .config import EpsSchedule, agent_seed, env_seed
from .doll import LightSchedule
from .env import ELIMINATED, FINISHED, TIMED_OUT, RLGLEnv
from .physics import STILL, STRAFE_L, STRAFE_R, WALK
from .replay import Recorder

TEAMS = ("blue", "orange")            # team 0 = Q-learning, team 1 = Dyna-Q
TEAM_KIND = ("q", "dyna")
EXAM_SEED = 900_001                   # every exam of every run uses the same light
LOG_COLUMNS = ("episode", "eps", "mu_green", "mu_red", "team", "finish_rate",
               "mean_return", "elim_moved_on_red", "elim_bumped", "elim_timeout",
               "mean_finish_time", "model_error")


def make_env(cfg, variant, t_script, seed, tag, drift=True, elim_tol=None, max_time=None,
             light_start=0):
    phys = cfg.physics
    if max_time is None:
        max_time = variant.time_mult * t_script
    obs_seeds = [agent_seed(seed, i) for i in range(phys.n_agents)]
    return RLGLEnv(phys, variant, max_time, env_seed(seed, tag), obs_seeds,
                   drift=drift, elim_tol=elim_tol, light_start=light_start,
                   schedule=LightSchedule(phys, [int(seed), 8_000_009]) if phys.matched_light and drift else None)


def exam(cfg, variant, t_script, agents):
    """Test frozen tables: no learning, no exploration, no drift, and the same light
    and yaw noise in every exam of every run. Returns one dict per team. Training is
    not affected (agent RNGs are restored)."""
    rng = [a.rng.getstate() if hasattr(a, "rng") else None for a in agents]
    env = make_env(cfg, variant, t_script, EXAM_SEED, "exam", drift=False)
    env.schedule = LightSchedule(cfg.physics, [EXAM_SEED], drift=False)
    n, per = cfg.protocol.exam_episodes, [[], []]
    for _ in range(n):
        run_episode(env, agents, 0.0, learn=False, act_every=cfg.agent.act_every)
        for i in range(env.n):
            per[env.team[i]].append((i, env.status[i], env.cause[i], env.finish_time[i]))
    for a, r in zip(agents, rng):
        if r is not None:
            a.rng.setstate(r)
    out = []
    for t, rows in enumerate(per):
        k = len(rows)
        ft = [x[3] for x in rows if x[1] == FINISHED]
        outer = [x for x in rows if x[0] in (0, 1, env.n - 2, env.n - 1)]
        out.append(dict(team=TEAMS[t], finish_rate=len(ft) / k,
                        timeout=sum(x[1] == TIMED_OUT for x in rows) / k,
                        caught=sum(x[1] == ELIMINATED for x in rows) / k,
                        outer_finish=sum(x[1] == FINISHED for x in outer) / len(outer),
                        mean_finish_time=float(np.mean(ft)) if ft else float("nan")))
    return out


def make_team_agents(cfg, seed, variant):
    strafe = bool(cfg.physics.chicane) or variant.strafe_enabled
    actions = BRIDGE_ACTIONS if strafe else BASE_ACTIONS
    layers = 2 if cfg.physics.late_pace else 1
    return [make_learner(TEAM_KIND[i % 2], agent_seed(seed, i), cfg.agent, actions, layers)
            for i in range(cfg.physics.n_agents)]


# ------------------------------------------------------------- one episode
def run_episode(env, agents, eps, learn=True, act_every=1):
    """Play one episode. agents[i] is a learner (QAgent/DynaQAgent) or a
    ScriptedAgent. Returns per-agent returns and per-agent mean model error.

    act_every > 1 holds each action for that many physics steps; the learner
    then sees one transition per decision, with the rewards summed."""
    obs = env.reset()
    n = env.n
    scripted = [isinstance(a, ScriptedAgent) for a in agents]
    states = [discretize(o) if o is not None else 0 for o in obs]
    returns = [0.0] * n
    actions = [STILL] * n
    pending = [0.0] * n                   # reward since the last decision
    k = 0
    while not env.done:
        for i in range(n):
            o = obs[i]
            if k % act_every and o is not None and env.status[i] == 0:
                continue                  # hold the current action
            if o is None or env.status[i] != 0:
                actions[i] = STILL
            elif scripted[i]:
                actions[i] = agents[i].act_obs(o)
            else:
                actions[i] = agents[i].act(states[i], eps, o.yaw_obs)
        was_active = [env.status[i] == 0 for i in range(n)]
        res = env.step(actions)
        obs = res.obs
        k += 1
        for i in range(n):
            if not was_active[i]:
                continue
            returns[i] += res.rewards[i]
            pending[i] += res.rewards[i]
            if k % act_every and env.status[i] == 0 and not env.done:
                continue                  # decision still running
            r = pending[i] if act_every == 1 else round(pending[i], 6)
            pending[i] = 0.0
            o = obs[i]
            s2 = discretize(o) if o is not None else 0
            if learn and not scripted[i]:
                agents[i].update(states[i], actions[i], r, s2, res.terminal[i])
            states[i] = s2
    errs = [a.end_episode() if not scripted[i] else float("nan")
            for i, a in enumerate(agents)]
    return returns, errs


def team_rows(env, ep, eps, returns, errs, teams=(0, 1), team_names=TEAMS):
    rows = []
    for t in teams:
        idx = [i for i in range(env.n) if env.team[i] == t] if len(teams) > 1 \
            else list(range(env.n))
        k = len(idx)
        fin = [i for i in idx if env.status[i] == FINISHED]
        causes = [env.cause[i] for i in idx]
        ft = [env.finish_time[i] for i in fin]
        e = [errs[i] for i in idx if not math.isnan(errs[i])]
        rows.append(dict(
            episode=ep, eps=round(eps, 5), mu_green=round(env.doll.mu_green, 5),
            mu_red=round(env.doll.mu_red, 5), team=team_names[t],
            finish_rate=len(fin) / k, mean_return=float(np.mean([returns[i] for i in idx])),
            elim_moved_on_red=causes.count("moved_on_red") / k,
            elim_bumped=causes.count("bumped") / k,
            elim_timeout=causes.count("timeout") / k,
            mean_finish_time=float(np.mean(ft)) if ft else float("nan"),
            model_error=float(np.mean(e)) if e else float("nan")))
    return rows


def write_log(path, rows, columns=LOG_COLUMNS):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def read_log(path):
    with open(path) as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------- saving / loading
def save_tables(agents, out_dir):
    blue = np.stack([a.q_array() for a in agents if a.kind == "q"])
    orange = np.stack([a.q_array() for a in agents if a.kind == "dyna"])
    np.save(os.path.join(out_dir, "Q_blue.npy"), blue)
    np.save(os.path.join(out_dir, "Q_orange.npy"), orange)
    models = [a.model_dict() for a in agents if a.kind == "dyna"]
    with open(os.path.join(out_dir, "model_orange.pkl"), "wb") as f:
        pickle.dump(models, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_tables(agents, src_dir, with_model=True):
    blue = np.load(os.path.join(src_dir, "Q_blue.npy"))
    orange = np.load(os.path.join(src_dir, "Q_orange.npy"))
    models = None
    if with_model:
        with open(os.path.join(src_dir, "model_orange.pkl"), "rb") as f:
            models = pickle.load(f)
    bi = oi = 0
    for a in agents:
        if a.kind == "q":
            a.load_q(blue[bi]); bi += 1
        else:
            a.load_q(orange[oi])
            if models is not None:
                a.load_model(models[oi])
            oi += 1


# ------------------------------------------------------------------- a phase
def train_phase(cfg, variant, t_script, seed, out_dir, n_episodes, eps_sched,
                init_from=None, tag=None, replay_eps=(), label="", elim_tol=None,
                verbose=False, keep_model=True, light_start=0):
    """Run one training phase. Resumable. Returns the list of log rows.

    keep_model=False loads the Q-tables but starts Dyna-Q with an empty model.
    light_start is the first light number of this phase (matched_light only)."""
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "log.csv")
    if os.path.exists(log_path):
        return read_log(log_path)
    ckpt = os.path.join(out_dir, "checkpoint.pkl")
    sched = EpsSchedule(*eps_sched, n_episodes)
    if os.path.exists(ckpt):
        with open(ckpt, "rb") as f:
            start, env, agents, rows, exams = pickle.load(f)
    else:
        env = make_env(cfg, variant, t_script, seed, tag or variant.name, elim_tol=elim_tol,
                       light_start=light_start)
        agents = make_team_agents(cfg, seed, variant)
        if init_from is not None:
            load_tables(agents, init_from, with_model=keep_model)
            if cfg.agent.strafe_from_walk and variant.strafe_enabled:
                for a in agents:
                    for row in a.Q:
                        row[STRAFE_L] = row[STRAFE_R] = row[WALK]
        start, rows, exams = 0, [], []
    replay_dir = os.path.join(out_dir, "replays")
    t0 = time.time()
    every = cfg.protocol.exam_every

    def take_exam(ep):
        exams.extend(dict(episode=ep, **r) for r in exam(cfg, variant, t_script, agents))

    if every and start == 0:
        take_exam(0)
    for ep in range(start, n_episodes):
        eps = sched(ep)
        if (ep + 1) in replay_eps:
            env.recorder = Recorder(label=label, episode=ep + 1, eps=eps, seed=seed,
                                    team_names=list(TEAMS))
        returns, errs = run_episode(env, agents, eps, act_every=cfg.agent.act_every)
        if env.recorder is not None:
            os.makedirs(replay_dir, exist_ok=True)
            env.recorder.save(os.path.join(replay_dir, f"ep{ep + 1:04d}.npz"))
            env.recorder = None
        rows.extend(team_rows(env, ep + 1, eps, returns, errs))
        if every and (ep + 1) % every == 0:
            take_exam(ep + 1)
        if verbose and (ep + 1) % 25 == 0:
            fr = [r["finish_rate"] for r in rows[-50:]]
            print(f"  [{label}] ep {ep + 1}/{n_episodes} eps={eps:.3f} "
                  f"finish(last25)={np.mean(fr):.2f} {time.time() - t0:.0f}s", flush=True)
        if (ep + 1) % cfg.protocol.checkpoint_every == 0 and ep + 1 < n_episodes:
            save_tables(agents, out_dir)
            with open(ckpt + ".tmp", "wb") as f:
                pickle.dump((ep + 1, env, agents, rows, exams), f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(ckpt + ".tmp", ckpt)
    save_tables(agents, out_dir)
    if exams:
        write_log(os.path.join(out_dir, "exam.csv"), exams, tuple(exams[0]))
    write_log(log_path, rows)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    return rows


# ------------------------------------------------------------------ scripted
def run_scripted(cfg, variant, t_script, seed, n_episodes, threshold, tag,
                 drift=True, max_time=None, replay_path=None, light_start=0):
    """All 10 agents scripted. Returns one row per episode (team='scripted')
    plus the list of every finisher's finish time."""
    env = make_env(cfg, variant, t_script, seed, tag, drift=drift, max_time=max_time,
                   light_start=light_start)
    agents = [ScriptedAgent(threshold, walls=env.rects, half_width=cfg.physics.half_width,
                            size=cfg.physics.agent_size) for _ in range(env.n)]
    rows, finish_times = [], []
    for ep in range(n_episodes):
        if replay_path and ep == 0:
            env.recorder = Recorder(label=f"scripted {variant.name}", episode=1, eps=0.0,
                                    seed=seed, team_names=["scripted", "scripted"])
        returns, errs = run_episode(env, agents, 0.0, learn=False)
        if env.recorder is not None:
            env.recorder.save(replay_path)
            env.recorder = None
        rows.extend(team_rows(env, ep + 1, 0.0, returns, errs, teams=(0,),
                              team_names=("scripted",)))
        finish_times += [env.finish_time[i] for i in range(env.n)
                         if env.status[i] == FINISHED]
    return rows, finish_times
