"""Fast unit tests (handoff section 10). Run: pytest -q"""

import json
import math
import os

import numpy as np
import pytest

from rlgl import training
from rlgl.agents import (BASE_ACTIONS, N_STATES, STATE_SHAPE, DynaQAgent, QAgent,
                         discretize)
from rlgl.config import BASE, VARIANT_BY_NAME, Config
from rlgl.doll import GREEN, RED
from rlgl.env import ELIMINATED, RLGLEnv
from rlgl.physics import BRAKE, RUN, STILL, STRAFE_R, WALK
from rlgl.training import load_tables, make_team_agents, run_scripted, save_tables

CFG = Config()
P = CFG.physics
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_env(variant=BASE, max_time=100.0):
    return RLGLEnv(P, variant, max_time, 0, list(range(P.n_agents)), drift=False)


def force_red(env):
    """Put the doll mid-red: facing the field, light timer far away."""
    env.doll.light = RED
    env.doll.yaw = 0.0
    env.doll.phase_left = 10_000


def force_green(env):
    env.doll.light = GREEN
    env.doll.yaw = 180.0
    env.doll.phase_left = 10_000


def single(env, i, a):
    acts = [STILL] * env.n
    acts[i] = a
    return env.step(acts)


# ----------------------------------------------------------------- the doll
def test_doll_turn_gives_four_safe_steps():
    env = make_env()
    env.reset()
    env.doll.phase_left = 1                       # red starts on the next step
    yaws = []
    for _ in range(10):
        env.step([STILL] * env.n)
        yaws.append(env.doll.yaw)
    assert yaws[:6] == [160, 140, 120, 100, 80, 60]
    assert not any(y < 90 for y in yaws[:4])      # 4 steps of grace
    assert env.doll.time_since_moved == pytest.approx(P.dt)   # turn done at step 9


def test_walk_during_watched_red_is_eliminated_in_one_step():
    # a walking agent that keeps walking when the doll watches: out in 1 step
    env = make_env()
    env.reset()
    force_red(env)
    env.b.vy[0] = P.walk_top
    res = single(env, 0, WALK)
    assert env.status[0] == ELIMINATED
    assert res.events[0] == "eliminated" and res.terminal[0]
    assert res.rewards[0] == pytest.approx(P.r_step + P.r_eliminated)
    assert env.cause[0] == "moved_on_red"
    assert all(env.status[i] == 0 for i in range(1, env.n))


def test_moving_from_rest_during_watched_red():
    # from rest, RUN is fatal at once; WALK within two steps (tolerance 0.3)
    env = make_env()
    env.reset()
    force_red(env)
    single(env, 0, RUN)
    assert env.status[0] == ELIMINATED
    single(env, 2, WALK)
    single(env, 2, WALK)
    assert env.status[2] == ELIMINATED
    assert env.status[4] == 0                      # STILL agents survive


def steps_to_stop(variant, v0, y0=5.0):
    env = make_env(variant)
    env.reset()
    force_green(env)
    env.b.y[0], env.b.vy[0] = y0, v0
    for k in range(1, 200):
        single(env, 0, BRAKE)
        if env.b.speed(0) < P.move_tol:
            return k
    return None


def test_brake_stopping_steps():
    # drag (x 5/6) and BRAKE apply every step; BRAKE x0.8 above walk speed,
    # x0.5 below. Below the 0.3 stillness threshold:
    assert steps_to_stop(BASE, 1.3) == 2          # walk: 0.07 s
    assert steps_to_stop(BASE, 2.6) == 4          # run:  0.13 s (needs an instant reaction)


def test_ice_band_changes_stopping_steps():
    ice = VARIANT_BY_NAME["ICE-mid"]
    normal = steps_to_stop(ice, 1.3, y0=5.0)
    on_ice = steps_to_stop(ice, 1.3, y0=13.0)
    assert normal == 2
    assert on_ice > 4 * normal                    # 11 steps (0.37 s) on ice


def test_top_speeds():
    for a, top in ((WALK, P.walk_top), (RUN, P.run_top)):
        env = make_env()
        env.reset()
        force_green(env)
        for _ in range(60):
            single(env, 0, a)
        assert env.b.speed(0) == pytest.approx(top, abs=1e-9)


def test_bridge_walls_block_forward_and_lateral_motion():
    bridge = VARIANT_BY_NAME["BRIDGE"]
    env = make_env(bridge)
    env.reset()
    force_green(env)
    # forward into the wall at x = 4: stopped at y = 13.5, not eliminated
    env.b.x[0], env.b.y[0] = 4.0, 12.0
    for _ in range(120):
        single(env, 0, WALK)
    assert env.b.y[0] == pytest.approx(13.5)
    assert env.b.vy[0] == 0.0 and env.status[0] == 0
    # lateral: inside the gap, strafing right stops at the gap edge x = 1.0
    env.b.x[0], env.b.y[0], env.b.vy[0] = 0.0, 15.0, 0.0
    for _ in range(120):
        single(env, 0, STRAFE_R)
    assert env.b.x[0] == pytest.approx(1.0)
    # through the gap: walking from the centre crosses the bridge
    env.b.x[0], env.b.y[0], env.b.vx[0] = 0.0, 12.0, 0.0
    for _ in range(200):
        single(env, 0, WALK)
    assert env.b.y[0] > 16.5


def test_spawn_spacing():
    env = make_env()
    env.reset()
    xs = sorted(env.b.x)
    assert min(np.diff(xs)) >= 1.2


def test_collision_exchanges_momentum():
    env = make_env()
    env.reset()
    force_green(env)
    env.b.x[0], env.b.y[0], env.b.vy[0] = -6.75, 5.0, 0.0
    env.b.x[1], env.b.y[1], env.b.vy[1] = -6.75, 4.05, 1.3
    env.b.x[1] = -6.75
    single(env, 1, STILL)
    assert env.b.vy[0] > 0.3                      # the stationary one got pushed
    assert env.last_contact[0] == env.t - 1


def test_drift_is_clipped_and_logged():
    env = RLGLEnv(P.__class__(mu_drift_sigma=3.0), BASE, 10.0, 0, list(range(10)))
    for _ in range(50):
        env.reset()
        assert 1.0 <= env.doll.mu_green <= 6.0 and 1.0 <= env.doll.mu_red <= 6.0


# ----------------------------------------------------------- discretization
def test_discretize_range_and_shape():
    assert N_STATES == 21_600 and STATE_SHAPE == (12, 5, 6, 6, 5, 2)
    env = make_env()
    obs = env.reset()
    s = discretize(obs[0])
    assert 0 <= s < N_STATES
    o = obs[0]._replace(y=29.99, x=7.99, vy=3.0, yaw_obs=180.0, since_moved=9.0, surface=1)
    assert discretize(o) == N_STATES - 1


# ------------------------------------------------------------------- agents
def test_q_tables_save_load(tmp_path):
    agents = make_team_agents(CFG, 0, BASE)
    rng = np.random.default_rng(0)
    for a in agents:
        a.load_q(rng.standard_normal(STATE_SHAPE + (6,)))
        if a.kind == "dyna":
            a.update(5, 1, -0.1, 6, False)
            a.update(5, 1, 0.9, 7, False)
    save_tables(agents, tmp_path)
    fresh = make_team_agents(CFG, 0, BASE)
    load_tables(fresh, tmp_path)
    for a, b in zip(agents, fresh):
        assert a.q_array().shape == b.q_array().shape == STATE_SHAPE + (6,)
        assert np.array_equal(a.q_array(), b.q_array())
        if a.kind == "dyna":
            assert a.model_dict() == b.model_dict()


def test_dyna_model_is_a_list_per_state_action():
    ag = DynaQAgent(0, n_plan=5)
    ag.update(3, WALK, -0.1, 4, False)
    ag.update(3, WALK, 0.9, 9, False)
    ag.update(3, WALK, -0.1, 4, False)
    outcomes = ag.model_dict()[(3, WALK)]
    assert isinstance(outcomes, list) and len(outcomes) == 2
    assert sum(c for *_, c in outcomes) == 3       # every observation counted
    err = ag.update(3, WALK, -0.1, 4, False)
    assert err is not None and err >= 0


def test_q_update_matches_eq_6_8():
    ag = QAgent(0, alpha=0.5, gamma=0.9)
    ag.Q[7][RUN] = 2.0
    ag.update(1, WALK, 1.0, 7, False)
    assert ag.Q[1][WALK] == pytest.approx(0.5 * (1.0 + 0.9 * 2.0))
    ag.update(1, WALK, -100.0, 7, True)
    assert ag.Q[1][WALK] == pytest.approx(1.4 + 0.5 * (-100.0 - 1.4))


CHICANE = ((-8.0, -1.6, 6.5, 7.5), (1.6, 8.0, 21.5, 22.5))     # piloted option, off by default


def test_strafe_only_where_walls_need_it():
    assert make_team_agents(CFG, 0, BASE)[0].actions == BASE_ACTIONS
    assert make_team_agents(CFG, 0, VARIANT_BY_NAME["ICE-mid"])[0].actions == BASE_ACTIONS
    for v in ("BRIDGE", "BRIDGE-wide", "ICE+BRIDGE"):
        assert len(make_team_agents(CFG, 0, VARIANT_BY_NAME[v])[0].actions) == 6
    chic = CFG.with_physics(chicane=CHICANE)
    assert len(make_team_agents(chic, 0, BASE)[0].actions) == 6


def test_wide_bridge_lets_inner_lanes_through():
    env = make_env(VARIANT_BY_NAME["BRIDGE-wide"])
    env.reset()
    force_green(env)
    for x, through in ((3.75, True), (5.25, False)):
        env.b.x[0], env.b.y[0], env.b.vx[0], env.b.vy[0] = x, 12.0, 0.0, 0.0
        for _ in range(200):
            single(env, 0, WALK)
        assert (env.b.y[0] > 16.5) == through


def test_chicane_blocks_side_lanes_not_the_centre():
    env = RLGLEnv(CFG.with_physics(chicane=CHICANE).physics, BASE, 100.0, 0,
                  list(range(P.n_agents)), drift=False)
    env.reset()
    force_green(env)
    # left lane: first wall (x <= -1.6, y 6.5-7.5) stops the agent at y = 6.0
    env.b.x[0], env.b.y[0] = -5.0, 3.0
    for _ in range(150):
        single(env, 0, WALK)
    assert env.b.y[0] == pytest.approx(6.0) and env.status[0] == 0
    # right lane passes the first wall but the second (x >= 1.6, y 21.5-22.5) stops it
    env.b.x[0], env.b.y[0], env.b.vy[0] = 5.0, 3.0, 0.0
    for _ in range(600):
        single(env, 0, WALK)
    assert env.b.y[0] == pytest.approx(21.0)
    # the centre lane goes straight through both
    env.b.x[0], env.b.y[0], env.b.vy[0] = 0.0, 3.0, 0.0
    for _ in range(650):                                         # 21.7 s at 1.3 m/s
        single(env, 0, WALK)
    assert env.b.y[0] > 23.0


def test_scripted_strafes_to_the_opening():
    from rlgl.agents import ScriptedAgent
    from rlgl.physics import wall_rects
    sc = ScriptedAgent(150, walls=CHICANE)
    assert sc.target_x(-6.0, 1.0) == pytest.approx(-0.85)       # left lane -> right of wall 1
    assert sc.target_x(0.0, 1.0) is None                         # centre lane is open
    assert sc.target_x(5.0, 18.0) == pytest.approx(0.85)        # right lane -> left of wall 2
    assert sc.target_x(5.0, 10.0) is None                        # wall 2 still > 6 m ahead
    bsc = ScriptedAgent(150, walls=wall_rects(P, VARIANT_BY_NAME["BRIDGE"]))
    assert bsc.target_x(3.0, 10.0) == pytest.approx(0.75)       # bridge gap |x| < 1.5
    assert ScriptedAgent(150, walls=wall_rects(P, BASE)).target_x(5.0, 10.0) is None


def test_obs_conditioned_exploration_never_explores_when_doll_seems_to_watch():
    ag = QAgent(0, exploration="obs_conditioned")
    ag.Q[0][STILL] = 1.0
    assert all(ag.act(0, 1.0, 10.0) == STILL for _ in range(200))
    assert any(ag.act(0, 1.0, 170.0) != STILL for _ in range(200))


# ---------------------------------------------------------------- scripted
def test_scripted_finishes_95_percent_at_2x():
    path = os.path.join(ROOT, "results", "config.json")
    if os.path.exists(path):
        meta = json.load(open(path))
        th, t_script = meta["scripted_threshold"], meta["T_script"]
    else:
        th, t_script = 150, 48.0
    rows, _ = run_scripted(CFG, BASE, t_script, 99, 30, th, "test", drift=False)
    assert np.mean([r["finish_rate"] for r in rows]) >= 0.95


# ------------------------------------------------------- second-grid options
NEW = CFG.with_physics(matched_light=True, progress="path", r_timeout=-100.0, late_pace=0.7)


def _lights(cfg, variant, tag, n=4, start=0, seed=3):
    """(means, first green steps) of n episodes cut short after different lengths."""
    env = training.make_env(cfg, variant, 40.0, seed, tag, light_start=start)
    out = []
    for e in range(n):
        env.reset()
        out.append((env.doll.mu_green, env.doll.mu_red, env.doll.phase_left))
        for _ in range(50 * (len(tag) + e)):
            if not env.done:
                env.step([0] * env.n)
    return out


def test_matched_light_ignores_map_and_tag_and_continues():
    a = _lights(NEW, BASE, "base", n=6)
    assert a == _lights(NEW, VARIANT_BY_NAME["BRIDGE-wide"], "another-tag", n=6)
    assert a[4:] == _lights(NEW, BASE, "x", n=2, start=4)         # phase 2 carries on
    assert a != _lights(NEW, BASE, "base", n=6, seed=4)
    assert len({m[0] for m in a}) == 6                            # and it does drift


def test_timeout_penalty_is_terminal_and_off_by_default():
    for cfg, r, term in ((CFG, -0.1, False), (NEW, -100.1, True)):
        env = training.make_env(cfg, BASE, 1.0, 0, "t")
        env.reset()
        while not env.done:
            res = env.step([0] * env.n)
        assert res.rewards[0] == pytest.approx(r) and res.terminal[0] is term


def test_late_bit_and_table_size():
    env = training.make_env(NEW, BASE, 40.0, 0, "t")               # limit 80 s
    obs = env.reset()
    assert obs[0].late == 0
    while env.t < 1200:                                            # 40 s left: needs 0.75 m/s
        obs = env.step([0] * env.n).obs
    assert obs[0].late == 1 and N_STATES <= discretize(obs[0]) < 2 * N_STATES
    a = make_team_agents(NEW, 0, BASE)[0]
    assert a.q_array().shape == (2,) + STATE_SHAPE + (6,)


def test_hidden_ice_is_the_same_ice_without_the_flag():
    seen = {}
    for name in ("ICE-mid-0.6", "HIDDEN-ICE-0.6"):
        env = training.make_env(CFG, VARIANT_BY_NAME[name], 40.0, 0, "t")
        env.reset()
        env.b.y[0], env.b.vy[0] = 14.0, 1.0
        o = env.step([0] * env.n).obs[0]
        seen[name] = (o.y, o.vy), o.surface
    assert seen["ICE-mid-0.6"][0] == seen["HIDDEN-ICE-0.6"][0]
    assert (seen["ICE-mid-0.6"][1], seen["HIDDEN-ICE-0.6"][1]) == (1, 0)


def test_exam_is_repeatable_and_does_not_touch_training(tmp_path):
    cfg = NEW.with_protocol(exam_episodes=2)
    agents = make_team_agents(cfg, 0, BASE)
    assert str(training.exam(cfg, BASE, 5.0, agents)) == str(training.exam(cfg, BASE, 5.0, agents))
    rows = [training.train_phase(c, BASE, 5.0, 0, str(tmp_path / n), 4, (0.3, 0.1, 1.0))
            for n, c in (("a", cfg), ("b", cfg.with_protocol(exam_every=2)))]
    strip = lambda rs: [{k: str(v) for k, v in r.items()} for r in rs]
    assert strip(rows[0]) == strip(rows[1]) and (tmp_path / "b" / "exam.csv").exists()


def test_forgotten_model_keeps_q(tmp_path):
    cfg = NEW.with_protocol(exam_episodes=1)
    training.train_phase(cfg, BASE, 5.0, 0, str(tmp_path / "base"), 2, (0.3, 0.1, 1.0))
    fresh = make_team_agents(cfg, 0, BASE)
    load_tables(fresh, tmp_path / "base", with_model=False)
    assert fresh[1].model == {} and np.array_equal(
        fresh[1].q_array(), np.load(tmp_path / "base" / "Q_orange.npy")[0])
