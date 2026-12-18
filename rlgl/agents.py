"""Tabular learners and the scripted baseline (Sutton & Barto ch. 6 and 8).

discretize(obs) -> int state in [0, N_STATES)     (handoff section 5)
QAgent          -> one-step Q-learning, eq. 6.8
DynaQAgent      -> Q-learning + sample model + n planning updates (Tabular Dyna-Q, S&B 8.2)
ScriptedAgent   -> WALK while noisy yaw > threshold, else BRAKE

The Q-table is a list of lists internally (fast scalar access in pure Python)
and is converted to / from a numpy array of shape STATE_SHAPE + (6,) on save.
"""

import pickle
import random
from bisect import bisect_right

import math

import numpy as np

from .physics import (BRAKE, N_LEARNER_ACTIONS, RUN, STILL, STRAFE_L, STRAFE_R, WALK,
                      nearest_open_x, openings)

# ------------------------------------------------------------ discretization
Y_BINS, X_BINS, VY_BINS, YAW_BINS, SINCE_BINS, SURF_BINS = 12, 5, 6, 6, 5, 2
STATE_SHAPE = (Y_BINS, X_BINS, VY_BINS, YAW_BINS, SINCE_BINS, SURF_BINS)
N_STATES = int(np.prod(STATE_SHAPE))                     # 21,600
VY_EDGES = (-0.1, 0.1, 0.4, 0.8, 1.5)
# Speed feature (configure_state). "vy" is the handoff's forward velocity. "speed"
# is |v_xy|: with STRAFE available, vy alone hides sideways drift, so an agent
# sliding sideways looks "still" to itself and is caught when the doll turns.
SPEED_EDGES = (0.1, 0.3, 0.6, 1.0, 1.5)
# Lateral feature. "x" is the handoff's absolute position (5 bins of 3.2 m).
# "gap" is the signed distance to the next wall opening ahead (Obs.gap_dx):
# far left / left / aligned / right / far right. With "x", every lane is a
# separate part of the table, so an agent that strafes spreads its experience
# over 5 lanes; with "gap", every open lane shares the "aligned" bin.
GAP_EDGES = (-2.0, -0.3, 0.3, 2.0)
_STATE = {"speed_feature": "vy", "edges": VY_EDGES, "lateral": "x"}


def configure_state(speed_feature="vy", edges=None, lateral="x"):
    """Pick the speed and lateral features for discretize() (process-wide)."""
    _STATE["speed_feature"] = speed_feature
    _STATE["edges"] = tuple(edges) if edges else (SPEED_EDGES if speed_feature == "speed" else VY_EDGES)
    _STATE["lateral"] = lateral
SINCE_EDGES = (0.3, 1.0, 2.0, 3.5)
BASE_ACTIONS = (STILL, WALK, RUN, BRAKE)
BRIDGE_ACTIONS = BASE_ACTIONS + (STRAFE_L, STRAFE_R)


def discretize(o):
    """Obs -> flat state index. Bins are fixed forever so tables transfer."""
    yb = int(o.y / 2.5)
    yb = 0 if yb < 0 else (11 if yb > 11 else yb)
    if _STATE["lateral"] == "gap":
        xb = bisect_right(GAP_EDGES, o.gap_dx)
    else:
        xb = int((o.x + 8.0) / 3.2)
        xb = 0 if xb < 0 else (4 if xb > 4 else xb)
    v = math.hypot(o.vx, o.vy) if _STATE["speed_feature"] == "speed" else o.vy
    vb = bisect_right(_STATE["edges"], v)
    ab = int(o.yaw_obs / 30.0)
    ab = 5 if ab > 5 else ab
    tb = bisect_right(SINCE_EDGES, o.since_moved)
    return ((((yb * X_BINS + xb) * VY_BINS + vb) * YAW_BINS + ab) * SINCE_BINS + tb) \
        * SURF_BINS + o.surface + (N_STATES if o.late else 0)


def unflatten(s):
    return np.unravel_index(s, STATE_SHAPE)


# ------------------------------------------------------------------ Q-learning
class QAgent:
    kind = "q"

    def __init__(self, seed, alpha=0.1, gamma=0.98, exploration="uniform",
                 explore_yaw_min=120.0, actions=BASE_ACTIONS, q_init=0.0, layers=1):
        self.seed = seed
        self.rng = random.Random(seed)
        self.alpha, self.gamma = alpha, gamma
        self.exploration = exploration
        self.explore_yaw_min = explore_yaw_min
        self.Q = [[float(q_init)] * N_LEARNER_ACTIONS for _ in range(N_STATES * layers)]
        self.set_actions(actions)

    def set_actions(self, actions):
        """Variant-dependent action mask (STRAFE only exists on the bridge)."""
        self.actions = tuple(actions)

    # ---- acting
    def greedy(self, s):
        q = self.Q[s]
        best, ties = None, []
        for a in self.actions:
            v = q[a]
            if best is None or v > best:
                best, ties = v, [a]
            elif v == best:
                ties.append(a)
        return ties[0] if len(ties) == 1 else ties[int(self.rng.random() * len(ties))]

    def act(self, s, eps, yaw_obs):
        may_explore = self.exploration == "uniform" or yaw_obs > self.explore_yaw_min
        if may_explore and self.rng.random() < eps:
            return self.actions[int(self.rng.random() * len(self.actions))]
        return self.greedy(s)

    # ---- learning
    def target(self, r, s2, terminal):
        if terminal:
            return r
        q = self.Q[s2]
        return r + self.gamma * max(q[a] for a in self.actions)

    def _q_update(self, s, a, r, s2, terminal):
        row = self.Q[s]
        row[a] += self.alpha * (self.target(r, s2, terminal) - row[a])

    def update(self, s, a, r, s2, terminal):
        self._q_update(s, a, r, s2, terminal)
        return None                       # no model error for Q-learning

    def end_episode(self):
        return float("nan")

    # ---- persistence
    def q_array(self):
        lead = () if len(self.Q) == N_STATES else (-1,)        # extra layer: the "late" bit
        return np.asarray(self.Q, dtype=np.float64).reshape(lead + STATE_SHAPE + (N_LEARNER_ACTIONS,))

    def load_q(self, arr):
        arr = np.asarray(arr, dtype=np.float64).reshape(len(self.Q), N_LEARNER_ACTIONS)
        self.Q = arr.tolist()


# ---------------------------------------------------------------------- Dyna-Q
class DynaQAgent(QAgent):
    """Sample model: model[(s,a)] holds EVERY observed (r, s', terminal).

    Stored as a multiset (distinct outcome -> count), which is the same
    distribution as a list with repeats ("pick a random stored outcome") but
    keeps memory bounded over 800 episodes. Planning: pick a uniformly random
    previously-visited (s,a), draw an outcome in proportion to how often it
    was observed, apply the Q-learning update. n_plan updates per real step.
    """
    kind = "dyna"

    def __init__(self, seed, n_plan=10, sample_model=True, **kw):
        super().__init__(seed, **kw)
        self.n_plan = n_plan
        self.sample_model = sample_model
        self.model = {}                   # key s*6+a -> [outcomes, counts, total, index]
        self.visited = []                 # keys, for O(1) uniform sampling
        self._err_sum, self._err_n = 0.0, 0

    def _sample(self, entry):
        outcomes, counts, total, _ = entry
        if not self.sample_model:
            return outcomes[-1]
        u = self.rng.random() * total
        for o, c in zip(outcomes, counts):
            u -= c
            if u < 0:
                return o
        return outcomes[-1]

    def _remember(self, key, outcome):
        entry = self.model.get(key)
        if entry is None:
            self.model[key] = [[outcome], [1], 1, {outcome: 0}]
            self.visited.append(key)
            return
        k = entry[3].get(outcome)
        if k is None:
            entry[3][outcome] = len(entry[0])
            entry[0].append(outcome)
            entry[1].append(1)
        else:
            entry[1][k] += 1
        entry[2] += 1

    def update(self, s, a, r, s2, terminal):
        key = s * N_LEARNER_ACTIONS + a
        err = None
        entry = self.model.get(key)
        if entry is not None:             # model error: planning vs real target
            rm, s2m, tm = self._sample(entry)
            err = abs(self.target(rm, s2m, tm) - self.target(r, s2, terminal))
            self._err_sum += err
            self._err_n += 1
        self._q_update(s, a, r, s2, terminal)
        self._remember(key, (r, s2, terminal))
        visited, rng, n = self.visited, self.rng, len(self.visited)
        for _ in range(self.n_plan):
            k = visited[int(rng.random() * n)]
            rm, s2m, tm = self._sample(self.model[k])
            ps, pa = divmod(k, N_LEARNER_ACTIONS)
            self._q_update(ps, pa, rm, s2m, tm)
        return err

    def end_episode(self):
        m = self._err_sum / self._err_n if self._err_n else float("nan")
        self._err_sum, self._err_n = 0.0, 0
        return m

    def model_dict(self):
        """Plain picklable form: {(s, a): [(r, s', terminal, count), ...]}."""
        out = {}
        for key, (outcomes, counts, _, _) in self.model.items():
            s, a = divmod(key, N_LEARNER_ACTIONS)
            out[(s, a)] = [(r, s2, t, c) for (r, s2, t), c in zip(outcomes, counts)]
        return out

    def load_model(self, d):
        self.model, self.visited = {}, []
        for (s, a), lst in d.items():
            key = s * N_LEARNER_ACTIONS + a
            outcomes = [(r, s2, t) for r, s2, t, _ in lst]
            counts = [c for *_, c in lst]
            self.model[key] = [outcomes, counts, sum(counts),
                               {o: k for k, o in enumerate(outcomes)}]
            self.visited.append(key)

    def save_model(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.model_dict(), f, protocol=pickle.HIGHEST_PROTOCOL)


# ---------------------------------------------------------------- scripted
class ScriptedAgent:
    """'Read the doll and go': WALK while the noisy yaw says the doll faces
    away (yaw_obs > threshold), else BRAKE. Threshold tuned once on the base
    game at the initial light distribution, then frozen (see calibrate.py).

    With inner walls (chicane, bridge) it also knows the map: when the next wall
    band is within `lookahead` metres and its own lane is blocked, it STRAFEs
    (doll facing away only) toward the nearest opening before walking on."""
    kind = "scripted"

    def __init__(self, threshold=90.0, walls=(), half_width=8.0, size=1.0, lookahead=6.0):
        self.threshold = threshold
        self.half_width, self.lookahead = half_width, lookahead
        self.margin = 0.5 * size + 0.25
        self.bands = openings(walls, half_width, self.margin)

    def target_x(self, x, y):
        """x to strafe to before the next wall band, or None if the lane is open."""
        for (y0, y1), opens in self.bands:
            if y > y1 + self.margin:
                continue                                   # already past this band
            if y0 - y > self.lookahead or not opens:
                return None
            tx = nearest_open_x(x, opens)
            return None if tx == x else tx
        return None

    def act_obs(self, o):
        if o.yaw_obs <= self.threshold:
            return BRAKE
        tx = self.target_x(o.x, o.y)
        if tx is not None and abs(o.x - tx) > 0.1:
            return STRAFE_R if tx > o.x else STRAFE_L
        return WALK


def make_learner(kind, seed, agent_cfg, actions=BASE_ACTIONS, layers=1):
    kw = dict(alpha=agent_cfg.alpha, gamma=agent_cfg.gamma,
              exploration=agent_cfg.exploration,
              explore_yaw_min=agent_cfg.explore_yaw_min, actions=actions,
              q_init=agent_cfg.q_init, layers=layers)
    if kind == "q":
        return QAgent(seed, **kw)
    if kind == "dyna":
        return DynaQAgent(seed, n_plan=agent_cfg.n_plan, **kw)
    raise ValueError(kind)


__all__ = ["discretize", "QAgent", "DynaQAgent", "ScriptedAgent", "make_learner",
           "N_STATES", "STATE_SHAPE", "BASE_ACTIONS", "BRIDGE_ACTIONS"]
