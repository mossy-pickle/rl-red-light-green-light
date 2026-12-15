"""Record an episode step by step so it can be re-rendered later (video, GIFs).

A replay is an .npz with one row per frame (frame 0 = after reset):
  pos (T, n, 3), vel (T, n, 3), status (T, n), action (T, n), yaw_obs (T, n)
  yaw (T,), light (T,), since (T,), t (T,)
plus `events` (k, 4): frame, agent, kind (1 finish, 2 eliminated, 3 timeout),
cause (0 none, 1 moved_on_red, 2 bumped, 3 timeout), `contacts` (m, 3) and a
JSON `meta` string (variant, team of each agent, max_time, label, ...).
"""

import json

import numpy as np

EVENT_CODES = {"finish": 1, "eliminated": 2, "timeout": 3}
CAUSE_CODES = {None: 0, "moved_on_red": 1, "bumped": 2, "timeout": 3}


class Recorder:
    def __init__(self, **meta):
        self.meta = meta

    def start(self, env):
        self.rows = []
        self.events = []
        self.contacts = []
        self.meta.update(variant=env.variant.name, n=env.n, team=env.team,
                         max_steps=env.max_steps, dt=env.p.dt,
                         ice_band=env.variant.ice_band, bridge=env.variant.bridge,
                         walls=[list(w) for w in env.rects], ice_brake=env.variant.ice_brake,
                         mu_green=env.doll.mu_green, mu_red=env.doll.mu_red)
        self._snap(env, [0] * env.n)

    def _snap(self, env, actions):
        b, d = env.b, env.doll
        yaw_obs = [o.yaw_obs if o is not None else np.nan for o in env.last_obs]
        self.rows.append((
            [(b.x[i], b.y[i], b.z[i]) for i in range(env.n)],
            [(b.vx[i], b.vy[i], b.vz[i]) for i in range(env.n)],
            list(env.status), list(actions), yaw_obs,
            d.yaw, d.light, d.time_since_moved, env.t * env.p.dt))

    def record(self, env, actions, events, contacts):
        self._snap(env, actions)
        f = len(self.rows) - 1
        for i, e in enumerate(events):
            if e is not None:
                self.events.append((f, i, EVENT_CODES[e], CAUSE_CODES[env.cause[i]]))
        for i, j in contacts:
            self.contacts.append((f, i, j))

    def save(self, path):
        cols = list(zip(*self.rows))
        np.savez_compressed(
            path,
            pos=np.asarray(cols[0], np.float32), vel=np.asarray(cols[1], np.float32),
            status=np.asarray(cols[2], np.int8), action=np.asarray(cols[3], np.int8),
            yaw_obs=np.asarray(cols[4], np.float32), yaw=np.asarray(cols[5], np.float32),
            light=np.asarray(cols[6], np.int8), since=np.asarray(cols[7], np.float32),
            t=np.asarray(cols[8], np.float32),
            events=np.asarray(self.events, np.int32).reshape(-1, 4),
            contacts=np.asarray(self.contacts, np.int32).reshape(-1, 3),
            meta=np.asarray(json.dumps(self.meta)))


def load_replay(path):
    z = np.load(path, allow_pickle=False)
    out = {k: z[k] for k in z.files if k != "meta"}
    out["meta"] = json.loads(str(z["meta"]))
    return out
