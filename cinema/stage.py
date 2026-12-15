"""Stage: plays a recorded episode (rlgl.replay) in the 3D world.

    stage = Stage(replay)
    stage.advance(frame)                  # frame may be fractional (slow motion)
    frame = stage.frame(camera, look)     # engine.Frame for the current moment
    stage.events_fired                    # (kind, agent, video_time) for audio / HUD

Visual-only embellishments (never fed back to the experiment): walk bob,
lean, fear eyes, laser shots, explosions, corpses, finish celebrations.
"""

import math

import numpy as np

from rlgl.env import ACTIVE, ELIMINATED, FINISHED
from rlgl.replay import CAUSE_CODES, EVENT_CODES

from . import world
from .effects import Effects
from .engine import Frame, Item, Look
from .meshes import compose, rot_z, scale, translate

CAUSE_NAMES = {v: k for k, v in CAUSE_CODES.items()}
LASER_LEAD = 0.10           # seconds between the shot and the explosion


class Stage:
    def __init__(self, replay, seed=0, show_walls=True):
        self.r = replay
        m = replay["meta"]
        self.meta = m
        self.n = m["n"]
        self.team = m["team"]
        self.dt = m["dt"]
        self.T = len(replay["t"])
        self.variant_info = dict(ice_band=m.get("ice_band"), bridge=m.get("bridge"), walls=m.get("walls"))
        self.static = world.arena_items(self.variant_info, with_walls=show_walls)
        self.fx = Effects(seed)
        self.rng = np.random.default_rng(seed)
        self.f = 0.0
        self.video_t = 0.0
        self.events = {}            # frame -> [(agent, kind, cause)]
        for fr, i, kind, cause in replay["events"]:
            self.events.setdefault(int(fr), []).append((int(i), int(kind), int(cause)))
        self.dead_at = {}           # agent -> (frame, pos, tilt)
        self.finished_at = {}       # agent -> (frame, pos, vel)
        self.hit_pending = []       # (video_time_due, agent)
        self.events_fired = []      # (kind, agent, video_t, cause)
        self.odometer = np.zeros(self.n)
        self.prev_v = np.zeros((self.n, 2))
        self.lean = np.zeros(self.n)
        self.shake = True           # explosion camera shake (off for the plain director)

    # ------------------------------------------------------------- sampling
    def _lerp(self, key, f):
        a = int(math.floor(f))
        a = min(max(a, 0), self.T - 1)
        b = min(a + 1, self.T - 1)
        u = f - math.floor(f)
        x = self.r[key]
        return x[a] * (1 - u) + x[b] * u

    def yaw(self, f=None):
        return float(self._lerp("yaw", self.f if f is None else f))

    def time(self):
        return float(self._lerp("t", self.f))

    def light(self):
        return int(self.r["light"][min(int(self.f), self.T - 1)])

    def status(self):
        return self.r["status"][min(int(self.f), self.T - 1)]

    def done(self):
        return self.f >= self.T - 1

    # ------------------------------------------------------------- advance
    def advance(self, f_new, dt_video):
        """Move playback to frame f_new, firing every event passed on the way."""
        f_new = min(f_new, self.T - 1 + 2.5 / self.dt)
        f_old = self.f
        for fr in range(int(math.floor(f_old)) + 1, int(math.floor(f_new)) + 1):
            for (i, kind, cause) in self.events.get(fr, ()):
                self._fire(fr, i, kind, cause)
        self.f = f_new
        self.video_t += dt_video
        # explosions due now
        due = [h for h in self.hit_pending if h[0] <= self.video_t]
        self.hit_pending = [h for h in self.hit_pending if h[0] > self.video_t]
        for _, i in due:
            pos = self.dead_at[i][1]
            self.fx.explosion(pos + np.array([0, 0, 0.1], np.float32), world.TEAM_COLORS[self.team[i]])
            self.events_fired.append(("explosion", i, self.video_t, None))
        # dust from fast or braking agents
        if dt_video > 0:
            fi = min(int(self.f), self.T - 1)
            vel = self.r["vel"][fi]
            pos = self.r["pos"][fi]
            st = self.r["status"][fi]
            sim_dt = max(f_new - f_old, 0) * self.dt
            for i in range(self.n):
                if st[i] != ACTIVE:
                    continue
                sp = float(np.hypot(*vel[i, :2]))
                acc = float(np.hypot(*(vel[i, :2] - self.prev_v[i]))) / max(sim_dt, 1e-6)
                if (sp > 1.9 or acc > 9.0) and self.rng.random() < 0.6:
                    self.fx.dust(pos[i] - np.array([0, 0.45, 0.45]), 1.0 if sp > 1.9 else 0.6)
                self.odometer[i] += sp * sim_dt
                target_lean = np.clip((vel[i, 1] - self.prev_v[i, 1]) / max(sim_dt, 1e-6) * 0.9
                                      + vel[i, 1] * 2.0, -10, 14)
                self.lean[i] += (target_lean - self.lean[i]) * min(1.0, dt_video * 10)
            self.prev_v = vel[:, :2].copy()
            if self.variant_info.get("ice_band") and self.rng.random() < 0.5:
                self.fx.ice_glint(self.variant_info["ice_band"], 1)
        self.fx.update(dt_video)

    def _fire(self, fr, i, kind, cause):
        pos = self.r["pos"][fr, i].astype(np.float32)
        if kind == EVENT_CODES["eliminated"]:
            tilt = (self.rng.uniform(-25, 25), self.rng.uniform(-25, 25), self.rng.uniform(0, 360))
            self.dead_at[i] = (fr, pos, tilt)
            eyes = world.doll_eye_positions(float(self.r["yaw"][fr]))
            self.fx.laser(eyes, pos + np.array([0, 0, 0.1], np.float32))
            self.hit_pending.append((self.video_t + LASER_LEAD, i))
            self.events_fired.append(("shot", i, self.video_t, CAUSE_NAMES.get(cause)))
        elif kind == EVENT_CODES["finish"]:
            vel = self.r["vel"][max(fr - 1, 0), i].astype(np.float32)
            self.finished_at[i] = (fr, pos, vel)
            self.fx.confetti(pos + np.array([0, 0.6, 0.6], np.float32), world.TEAM_COLORS[self.team[i]])
            self.events_fired.append(("finish", i, self.video_t, None))
        elif kind == EVENT_CODES["timeout"]:
            self.events_fired.append(("timeout", i, self.video_t, None))

    # -------------------------------------------------------------- render
    def agent_items(self):
        items = []
        f = self.f
        fi = min(int(f), self.T - 1)
        pos = self._lerp("pos", min(f, self.T - 1))
        yaw = self.yaw(min(f, self.T - 1))
        fear = float(np.clip((150.0 - yaw) / 90.0, 0, 1))
        for i in range(self.n):
            col = world.TEAM_COLORS[self.team[i]]
            if i in self.dead_at:
                fr, p, tilt = self.dead_at[i]
                hit_t = None
                for (due, j) in self.hit_pending:
                    if j == i:
                        hit_t = due
                if hit_t is not None:          # shot fired, not exploded yet: flash white
                    M = world.agent_matrix(p[0], p[1], p[2])
                    items += world.cube_with_face(M, col, fear=1.0, emissive=(3, 3, 3))
                else:
                    M = compose(translate(p[0], p[1], 0.36), rot_z(tilt[2]),
                                world.agent_matrix(0, 0, 0, tilt=tilt[:2], squash=0.75))
                    items += world.cube_with_face(M, world.CHAR, char=True)
                continue
            if i in self.finished_at:
                fr, p, v = self.finished_at[i]
                ts = max(0.0, (f - fr) * self.dt)
                vy = max(float(v[1]), 0.8)
                travel = vy * (1 - math.exp(-ts * 1.5)) / 1.5
                hop = abs(math.sin(ts * 7.0)) * 0.45 * math.exp(-ts * 0.6) if ts > 0.3 else 0.0
                M = world.agent_matrix(p[0], min(p[1] + travel, 32.0 - 1.2 * abs(p[0]) / 8),
                                       0.5 + hop, squash=1.0 + 0.1 * math.sin(ts * 14) * math.exp(-ts))
                items += world.cube_with_face(M, col, fear=0.0, emissive=tuple(c * 0.25 for c in col))
                continue
            x, y, z = pos[i]
            bob = abs(math.sin(self.odometer[i] * math.pi * 1.3)) * 0.06
            M = world.agent_matrix(x, y, z + bob, lean=float(self.lean[i]))
            items += world.cube_with_face(M, col, fear=fear)
        return items

    def doll_glow(self):
        return float(np.clip((100.0 - self.yaw()) / 60.0, 0, 1))

    def frame(self, camera, look=None, vision_cone=True, extra_items=(), time=None):
        look = look or Look()
        yaw = self.yaw(min(self.f, self.T - 1))
        glow = self.doll_glow()
        items = list(self.static) + world.doll_items(yaw, glow) + self.agent_items()
        fx_op, fx_tr = self.fx.items()
        items += fx_op + list(extra_items)
        trans = list(fx_tr)
        if vision_cone and glow > 0.05:
            eyes = world.doll_eye_positions(yaw)
            apex = (eyes[0] + eyes[1]) / 2
            M = compose(translate(*apex), rot_z(yaw), _cone_toward_field())
            trans.append(Item("cone", M, color=(0, 0, 0), emissive=(0.35 * glow, 0.015 * glow, 0.01),
                              material=-1, alpha=0.18 * glow, shadow=False))
        pl, pc = self.fx.point_light()
        if pl[3] < 1.0 and glow > 0:
            eyes = world.doll_eye_positions(yaw)
            pl, pc = (float(eyes[0][0]), float(eyes[0][1]) - 1.0, float(eyes[0][2]), 6.0 * glow), \
                (1.0, 0.12, 0.08)
        look.point_light, look.point_col = pl, pc
        if glow > 0:
            k = glow
            look.tint = tuple(a * b for a, b in zip(look.tint, (1 + 0.06 * k, 1 - 0.07 * k, 1 - 0.07 * k)))
        sh = self.fx.shake_offset(self.video_t) if self.shake else np.zeros(3)
        cam = camera
        if np.any(sh):
            from .engine import Camera
            cam = Camera(tuple(np.add(camera.eye, sh)), tuple(np.add(camera.target, sh * 0.5)),
                         camera.fov, camera.up, camera.near, camera.far)
        return Frame(camera=cam, items=items, transparent=trans, particles=self.fx.particles(),
                     look=look, time=self.video_t if time is None else time)


def _cone_toward_field():
    """'cone' is apex at z=1 (radius 0), base at z=0 (radius 1). Put the apex at
    the origin and the base 34 units away toward -y, 11 units wide, tipped
    down so it lands on the field."""
    from .meshes import rot_x
    return compose(rot_x(-80), translate(0, 0, -34), scale(11, 5.5, 34))
