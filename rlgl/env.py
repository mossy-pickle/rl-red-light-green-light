"""Red Light, Green Light: 10 cube agents, one doll, one field.

    env = RLGLEnv(phys, variant, max_time, seed)
    obs = env.reset()                          # list of Obs (None if inactive)
    step = env.step(actions)                   # StepResult

Order of one step (dt = 1/30 s):
  1. every active agent's action changes its velocity (drag, then thrust)
  2. positions integrate, then agent-agent and wall collisions
  3. the doll advances (light timer, rotation)
  4. finish check (y >= 30)  ->  +100, removed from the field
  5. elimination check (true yaw < 90 and |v| > 0.1)  ->  -100, removed
  6. time limit  ->  every remaining agent times out (truncation, not terminal)
  7. new observations: noisy yaw drawn from each agent's own RNG

Agents never see the light. Everything they get is in `Obs`.
"""

import math
from collections import namedtuple

import numpy as np

from .doll import Doll, GREEN, RED
from .physics import (Bodies, MOVING_ACTIONS, STILL, apply_action, collide_agents,
                      collide_walls, integrate, nearest_open_x, on_ice, openings, path_remaining,
                      wall_rects)

ACTIVE, FINISHED, ELIMINATED, TIMED_OUT = 0, 1, 2, 3
STATUS_NAMES = ("active", "finished", "eliminated", "timeout")

Obs = namedtuple("Obs", "x y vx vy yaw_obs since_moved surface mate_dx mate_dy gap_dx late",
                 defaults=(0.0, 0))
GAP_LOOKAHEAD = 8.0     # metres: the next wall band counts once it is this close
StepResult = namedtuple("StepResult", "obs rewards terminal events done")


class NormalStream:
    """Buffered N(0,1) draws from one numpy Generator (fast scalar draws)."""

    def __init__(self, rng, size=4096):
        self.rng, self.size = rng, size
        self.buf, self.i = rng.standard_normal(size).tolist(), 0

    def __call__(self):
        if self.i == self.size:
            self.buf, self.i = self.rng.standard_normal(self.size).tolist(), 0
        z = self.buf[self.i]
        self.i += 1
        return z


class RLGLEnv:
    def __init__(self, phys, variant, max_time, env_seed, obs_seeds,
                 drift=True, elim_tol=None, schedule=None, light_start=0):
        """
        phys, variant : config.PhysicsConfig, config.Variant
        max_time      : episode time limit in seconds
        env_seed      : seed for the env RNG (light durations and drift)
        obs_seeds     : one seed per agent for its private yaw noise
        drift         : per-episode random walk on light means (off for T_script)
        schedule      : doll.LightSchedule; episode e (from 0) then uses its light
                        number light_start + e, and drift / env_seed are unused
        elim_tol      : override of the stillness threshold (handoff 7, fallback 2)
        """
        self.p = phys
        self.variant = variant
        self.n = phys.n_agents
        self.team = [i % 2 for i in range(self.n)]        # alternate lanes
        self.spawn_x = list(np.linspace(-phys.spawn_half_span,
                                        phys.spawn_half_span, self.n))
        self.max_steps = int(round(max_time / phys.dt))
        self.drift = drift
        self.elim_tol = phys.move_tol if elim_tol is None else elim_tol
        self.rng = np.random.default_rng(env_seed)
        self.noise = [NormalStream(np.random.default_rng([s, 1])) for s in obs_seeds]
        self.doll = Doll(phys, self.rng)
        self.schedule, self.light_start = schedule, light_start
        self.rects = wall_rects(phys, variant)
        self._margin = 0.5 * phys.agent_size
        self._bands = openings(self.rects, phys.half_width, self._margin)
        self._gap_bands = openings(self.rects, phys.half_width, self._margin + 0.25)
        self.window = int(round(phys.cause_window / phys.dt))
        self.recorder = None
        self.episode = 0

    # ---------------------------------------------------------------- reset
    def gap_dx(self, i):
        """Signed sideways distance to the nearest opening of the next wall band
        ahead (0 if the lane is open or no band is within GAP_LOOKAHEAD)."""
        x, y, m = self.b.x[i], self.b.y[i], self._margin + 0.25
        for (y0, y1), opens in self._gap_bands:
            if y > y1 + self._margin:
                continue
            if y0 - y > GAP_LOOKAHEAD or not opens:
                return 0.0
            return nearest_open_x(x, opens) - x
        return 0.0

    def progress(self, i):
        """Distance made good toward the finish (see PhysicsConfig.progress)."""
        if self.p.progress == "path" and self.rects:
            L = self.p.field_length
            return L - path_remaining(self.b.x[i], self.b.y[i], self._bands, L, self._margin)
        return self.b.y[i]

    def reset(self):
        p = self.p
        if self.schedule is not None:
            k = self.light_start + self.episode
            self.doll.mu_green, self.doll.mu_red = self.schedule.means(k)
            self.doll.rng = self.schedule.durations_rng(k)
        elif self.drift and self.episode > 0:
            self.doll.drift_means()
        self.episode += 1
        self.doll.reset()
        self.b = Bodies(self.n)
        for i in range(self.n):
            self.b.x[i] = float(self.spawn_x[i])
            self.b.z[i] = p.ground_z
        self.status = [ACTIVE] * self.n
        self.best_cell = [int(math.floor(self.progress(i))) for i in range(self.n)]
        self.finish_time = [None] * self.n
        self.cause = [None] * self.n
        self.last_move = [-10 ** 9] * self.n
        self.last_contact = [-10 ** 9] * self.n
        self.t = 0
        self.done = False
        self.last_obs = self._observe()
        if self.recorder is not None:
            self.recorder.start(self)
        return self.last_obs

    @property
    def active(self):
        return [i for i in range(self.n) if self.status[i] == ACTIVE]

    # ----------------------------------------------------------------- step
    def step(self, actions):
        if self.done:
            raise RuntimeError("step() after the episode ended; call reset()")
        p, b = self.p, self.b
        active = self.active
        t = self.t

        # 1-2: actions, integration, collisions
        for i in active:
            a = actions[i]
            if a in MOVING_ACTIONS:
                self.last_move[i] = t
            apply_action(p, self.variant, b, i, a)
        integrate(p, b, active)
        contacts = []

        def touch(i, j):
            self.last_contact[i] = t
            self.last_contact[j] = t
            contacts.append((i, j))

        collide_agents(p, b, active, p.restitution, touch)
        collide_walls(p, b, active, self.rects)

        # 3: doll
        self.doll.step()
        self.t = t = t + 1
        watching = self.doll.watching

        # 4-6: rewards and events
        rewards = [0.0] * self.n
        terminal = [False] * self.n
        events = [None] * self.n
        for i in active:
            r = p.r_step
            cell = int(math.floor(min(self.progress(i), p.field_length)))
            if cell > self.best_cell[i]:
                r += p.r_cell * (cell - self.best_cell[i])
                self.best_cell[i] = cell
            if b.y[i] >= p.field_length:
                r += p.r_finish
                self.status[i] = FINISHED
                self.finish_time[i] = t * p.dt
                terminal[i] = True
                events[i] = "finish"
            elif watching and b.speed(i) > self.elim_tol:
                r += p.r_eliminated
                self.status[i] = ELIMINATED
                self.cause[i] = self._cause(i, t)
                terminal[i] = True
                events[i] = "eliminated"
            rewards[i] = r
        if t >= self.max_steps:
            for i in range(self.n):
                if self.status[i] == ACTIVE:
                    self.status[i] = TIMED_OUT
                    self.cause[i] = "timeout"
                    events[i] = "timeout"          # truncation: terminal stays False
                    if p.r_timeout:                # optional: running out of time is a loss
                        rewards[i] += p.r_timeout
                        terminal[i] = True
        self.done = all(s != ACTIVE for s in self.status)

        # 7: observations (inactive agents get None, except at truncation where
        # the learner still needs s' to bootstrap)
        self.last_obs = self._observe(include_timed_out=True)
        if self.recorder is not None:
            self.recorder.record(self, actions, events, contacts)
        return StepResult(self.last_obs, rewards, terminal, events, self.done)

    def late(self, i):
        """1 if the agent must now average more than late_pace to finish in time."""
        left = (self.max_steps - self.t) * self.p.dt
        return int(self.p.field_length - self.b.y[i] > self.p.late_pace * left + 1e-9)

    def _cause(self, i, t):
        if t - self.last_move[i] <= self.window:
            return "moved_on_red"
        if t - self.last_contact[i] <= self.window:
            return "bumped"
        return "moved_on_red"        # residual own momentum (e.g. sliding on ice)

    # ---------------------------------------------------------- observation
    def _observe(self, include_timed_out=False):
        b, p, doll = self.b, self.p, self.doll
        ok = (ACTIVE, TIMED_OUT) if include_timed_out else (ACTIVE,)
        obs = [None] * self.n
        live = [i for i in range(self.n) if self.status[i] in ok]
        since = doll.time_since_moved
        for i in live:
            yaw = doll.yaw + p.yaw_noise_deg * self.noise[i]()
            yaw = 0.0 if yaw < 0.0 else (180.0 if yaw > 180.0 else yaw)
            mdx = mdy = 0.0
            best = None
            for j in live:
                if j != i and self.team[j] == self.team[i]:
                    dx, dy = b.x[j] - b.x[i], b.y[j] - b.y[i]
                    d = dx * dx + dy * dy
                    if best is None or d < best:
                        best, mdx, mdy = d, dx, dy
            obs[i] = Obs(b.x[i], b.y[i], b.vx[i], b.vy[i], yaw, since,
                         1 if on_ice(self.variant, b.y[i]) and not self.variant.ice_hidden else 0,
                         mdx, mdy, self.gap_dx(i), self.late(i) if p.late_pace else 0)
        return obs

    # -------------------------------------------------------------- helpers
    @property
    def light(self):
        return self.doll.light

    def summary(self):
        """Per-agent outcome of the finished episode."""
        return [dict(team=self.team[i], status=STATUS_NAMES[self.status[i]],
                     cause=self.cause[i], finish_time=self.finish_time[i])
                for i in range(self.n)]


__all__ = ["RLGLEnv", "Obs", "StepResult", "GREEN", "RED", "STILL",
           "ACTIVE", "FINISHED", "ELIMINATED", "TIMED_OUT"]
