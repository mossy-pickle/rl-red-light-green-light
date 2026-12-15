"""Visual effects: particles (fire, sparks, smoke, confetti, dust), laser shots
from the doll's eyes, flying debris, shockwave rings, scorch marks.

Effects run on their own clock (`update(dt)`), so slow motion just means
calling update with a smaller dt.
"""

import math

import numpy as np

from .engine import Item, Particles
from .meshes import compose, rot_x, rot_y, rot_z, scale, translate


def _rand_dirs(rng, n, up_bias=0.0):
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    v[:, 2] = np.abs(v[:, 2]) * (1 - up_bias) + up_bias
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def align_z(p0, p1, radius):
    """Model matrix for the unit cylinder ('cyl', z in [0,1]) from p0 to p1."""
    p0, p1 = np.asarray(p0, np.float32), np.asarray(p1, np.float32)
    d = p1 - p0
    L = float(np.linalg.norm(d)) + 1e-9
    d /= L
    yaw = math.degrees(math.atan2(d[1], d[0]))
    pitch = math.degrees(math.acos(np.clip(d[2], -1, 1)))
    return compose(translate(*p0), rot_z(yaw), rot_y(pitch), scale(radius, radius, L))


class ParticleSet:
    FIELDS = ("pos", "vel", "age", "life", "s0", "s1", "c0", "c1", "drag", "grav", "rot", "spin")

    def __init__(self, kind):
        self.kind = kind
        self.pos = np.zeros((0, 3), np.float32)
        self.vel = np.zeros((0, 3), np.float32)
        self.age = np.zeros(0, np.float32)
        self.life = np.zeros(0, np.float32)
        self.s0 = np.zeros(0, np.float32)
        self.s1 = np.zeros(0, np.float32)
        self.c0 = np.zeros((0, 4), np.float32)
        self.c1 = np.zeros((0, 4), np.float32)
        self.drag = np.zeros(0, np.float32)
        self.grav = np.zeros(0, np.float32)
        self.rot = np.zeros(0, np.float32)
        self.spin = np.zeros(0, np.float32)

    def add(self, pos, vel, life, s0, s1, c0, c1, drag=0.0, grav=0.0, delay=None, rng=None):
        n = len(pos)
        rng = rng or np.random.default_rng()
        new = dict(pos=pos, vel=vel, age=-(delay if delay is not None else np.zeros(n)),
                   life=life, s0=np.broadcast_to(s0, n), s1=np.broadcast_to(s1, n),
                   c0=np.broadcast_to(c0, (n, 4)), c1=np.broadcast_to(c1, (n, 4)),
                   drag=np.broadcast_to(drag, n), grav=np.broadcast_to(grav, n),
                   rot=rng.uniform(0, 6.28, n), spin=rng.uniform(-3, 3, n))
        for k, v in new.items():
            setattr(self, k, np.concatenate([getattr(self, k), np.asarray(v, np.float32)]))

    def update(self, dt):
        if len(self.age) == 0:
            return
        live = self.age >= 0
        self.age += dt
        k = np.where(live, 1.0 - self.drag * dt, 1.0)[:, None]
        self.vel *= np.clip(k, 0, 1)
        self.vel[:, 2] += np.where(live, self.grav * dt, 0.0)
        self.pos += self.vel * dt * live[:, None]
        under = self.pos[:, 2] < 0.03
        self.pos[under, 2] = 0.03
        self.vel[under, 2] *= -0.3
        self.rot += self.spin * dt
        keep = self.age < self.life
        for f in self.FIELDS:
            setattr(self, f, getattr(self, f)[keep])

    def data(self):
        vis = self.age >= 0
        if not vis.any():
            return np.zeros((0, 9), np.float32)
        u = np.clip(self.age[vis] / self.life[vis], 0, 1)[:, None]
        size = self.s0[vis] + (self.s1[vis] - self.s0[vis]) * u[:, 0]
        col = self.c0[vis] + (self.c1[vis] - self.c0[vis]) * u
        return np.hstack([self.pos[vis], size[:, None], col, self.rot[vis][:, None]]).astype(np.float32)


class Effects:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.glow = ParticleSet(0)
        self.smoke = ParticleSet(1)
        self.spark = ParticleSet(2)
        self.beams = []        # [p0, p1, age, life, color]
        self.debris = []       # dict(pos, vel, rot, spin, age, life, color, size)
        self.rings = []        # [pos, age, life, color]
        self.scorch = []       # [pos, age, size]
        self.flashes = []      # [pos, age, life, intensity, color]
        self.shake = 0.0
        self.time = 0.0

    # --------------------------------------------------------------- spawners
    def laser(self, eyes, target, delay=0.0):
        for e in eyes:
            self.beams.append([np.asarray(e, np.float32), np.asarray(target, np.float32),
                               -delay, 0.16, (9.0, 0.6, 0.35)])
            self.glow.add(np.asarray([e]), np.zeros((1, 3)), np.array([0.22]), 0.9, 0.2,
                          (8, 1.2, 0.6, 1), (3, 0.2, 0.1, 0), delay=np.array([delay]))
        self.flashes.append([np.asarray(eyes[0], np.float32), -delay, 0.15, 25.0, (1, 0.15, 0.1)])

    def explosion(self, pos, team_color, delay=0.0, scale_k=1.0):
        r = self.rng
        p = np.asarray(pos, np.float32)
        d = np.full(1, delay)
        # white-hot core flash
        self.glow.add(p[None], np.zeros((1, 3)), np.array([0.16]), 2.5 * scale_k,
                      6.0 * scale_k, (9, 8, 6, 1), (6, 2, 0.5, 0), delay=d)
        # fireball
        n = 46
        v = _rand_dirs(r, n, 0.25) * r.uniform(1.2, 4.5, (n, 1)) * scale_k
        self.glow.add(p + v * 0.08, v, r.uniform(0.35, 0.8, n), r.uniform(0.5, 0.9, n) * scale_k,
                      r.uniform(1.4, 2.4, n) * scale_k, (5.0, 2.4, 0.6, 1.0), (1.6, 0.25, 0.05, 0.0),
                      drag=2.5, grav=1.5, delay=np.full(n, delay), rng=r)
        # sparks
        n = 70
        v = _rand_dirs(r, n, 0.35) * r.uniform(3, 11, (n, 1))
        self.spark.add(np.repeat(p[None], n, 0), v, r.uniform(0.5, 1.3, n), 0.11, 0.05,
                       (6, 3.5, 1.2, 1), (2.5, 0.6, 0.1, 0), drag=0.6, grav=-12.0,
                       delay=np.full(n, delay), rng=r)
        # smoke (starts a bit later, rises)
        n = 28
        v = _rand_dirs(r, n, 0.7) * r.uniform(0.4, 1.4, (n, 1)) + np.array([0, 0, 0.9])
        self.smoke.add(p + _rand_dirs(r, n) * 0.4, v, r.uniform(2.0, 3.8, n), 0.7, r.uniform(2.2, 3.4, n),
                       (0.16, 0.14, 0.13, 0.75), (0.45, 0.44, 0.43, 0.0), drag=0.8, grav=0.25,
                       delay=delay + r.uniform(0.05, 0.25, n), rng=r)
        # debris chunks in the agent's color, charred
        for k in range(9):
            dv = _rand_dirs(r, 1, 0.5)[0] * r.uniform(3, 7.5)
            c = np.asarray(team_color) * r.uniform(0.25, 0.7)
            self.debris.append(dict(pos=p.copy(), vel=dv.astype(np.float32), rot=r.uniform(0, 360, 3),
                                    spin=r.uniform(-720, 720, 3), age=-delay, life=r.uniform(2.5, 4.0),
                                    color=tuple(c), size=r.uniform(0.12, 0.26)))
        self.rings.append([p.copy(), -delay, 0.45, (4.0, 1.6, 0.4)])
        self.scorch.append([p.copy(), -delay, r.uniform(1.6, 2.2)])
        self.flashes.append([p.copy() + np.array([0, 0, 1.0], np.float32), -delay, 0.5, 60.0,
                             (1.0, 0.55, 0.2)])
        self.shake = max(self.shake, 0.35 * scale_k)

    def confetti(self, pos, team_color):
        r = self.rng
        p = np.asarray(pos, np.float32)
        n = 60
        v = _rand_dirs(r, n, 0.75) * r.uniform(2.5, 6.5, (n, 1))
        cols = r.choice(np.array([[2.5, 0.4, 0.4, 1], [0.4, 2.2, 0.6, 1], [0.5, 0.8, 2.6, 1],
                                  [2.6, 2.2, 0.3, 1], [2.4, 0.6, 2.2, 1]]), n)
        self.spark.add(np.repeat(p[None], n, 0), v, r.uniform(1.4, 2.4, n), 0.16, 0.12, cols,
                       cols * np.array([1, 1, 1, 0]), drag=1.6, grav=-6.0, rng=r)
        tc = np.r_[np.asarray(team_color) * 4, 1.0]
        self.glow.add(p[None], np.zeros((1, 3)), np.array([0.5]), 1.0, 3.0, tc, tc * [1, 1, 1, 0])

    def dust(self, pos, amount=1.0):
        r = self.rng
        n = max(1, int(3 * amount))
        p = np.asarray(pos, np.float32) + np.c_[r.uniform(-0.4, 0.4, (n, 2)), np.zeros(n)]
        v = np.c_[r.normal(0, 0.3, (n, 2)), r.uniform(0.2, 0.6, n)]
        self.smoke.add(p, v, r.uniform(0.6, 1.1, n), 0.25, r.uniform(0.6, 1.0, n),
                       (0.62, 0.53, 0.40, 0.35), (0.62, 0.53, 0.40, 0.0), drag=2.0, rng=r)

    def ice_glint(self, band, k=2):
        r = self.rng
        p = np.c_[r.uniform(-7.5, 7.5, k), r.uniform(band[0], band[1], k), np.full(k, 0.04)]
        self.glow.add(p, np.zeros((k, 3)), r.uniform(0.15, 0.4, k), 0.05, 0.25,
                      (2.5, 3.0, 3.5, 1), (2.5, 3.0, 3.5, 0), rng=r)

    # ------------------------------------------------------------------ tick
    def update(self, dt):
        self.time += dt
        for ps in (self.glow, self.smoke, self.spark):
            ps.update(dt)
        for b in self.beams:
            b[2] += dt
        self.beams = [b for b in self.beams if b[2] < b[3]]
        for d in self.debris:
            d["age"] += dt
            if d["age"] < 0:
                continue
            d["vel"][2] -= 15.0 * dt
            d["pos"] += d["vel"] * dt
            d["rot"] += d["spin"] * dt
            if d["pos"][2] < d["size"] / 2:
                d["pos"][2] = d["size"] / 2
                d["vel"] *= np.array([0.6, 0.6, -0.35], np.float32)
                d["spin"] *= 0.6
        self.debris = [d for d in self.debris if d["age"] < d["life"]]
        for g in self.rings:
            g[1] += dt
        self.rings = [g for g in self.rings if g[1] < g[2]]
        for s in self.scorch:
            s[1] += dt
        for f in self.flashes:
            f[1] += dt
        self.flashes = [f for f in self.flashes if f[1] < f[2]]
        self.shake *= math.exp(-6.0 * dt)

    # ---------------------------------------------------------------- output
    def items(self):
        """(opaque items, transparent items)."""
        opaque, trans = [], []
        for d in self.debris:
            if d["age"] < 0:
                continue
            fade = 1.0 - max(0.0, d["age"] - d["life"] + 0.6) / 0.6
            s = d["size"] * max(fade, 0.01)
            M = compose(translate(*d["pos"]), rot_z(d["rot"][0]), rot_x(d["rot"][1]),
                        rot_y(d["rot"][2]), scale(s, s, s))
            hot = max(0.0, 1.0 - d["age"] / 0.8)
            opaque.append(Item("cube", M, color=d["color"],
                               emissive=(2.5 * hot, 0.8 * hot, 0.2 * hot), spec=0.3))
        for s in self.scorch:
            if s[1] < 0:
                continue
            a = min(1.0, s[1] / 0.3)
            M = compose(translate(s[0][0], s[0][1], 0.012), scale(s[2], s[2], 1))
            trans.append(Item("plane", M, material=9, alpha=0.85 * a, shadow=False))
        for b in self.beams:
            if b[2] < 0:
                continue
            k = 1.0 - b[2] / b[3]
            trans.append(Item("cyl", align_z(b[0], b[1], 0.05 + 0.03 * k), color=(0, 0, 0),
                              emissive=tuple(c * k for c in b[4]), material=-1, alpha=1.0,
                              shadow=False))
            trans.append(Item("cyl", align_z(b[0], b[1], 0.16), color=(0, 0, 0),
                              emissive=(1.5 * k, 0.05 * k, 0.02 * k), material=-1, alpha=0.6,
                              shadow=False))
        for g in self.rings:
            if g[1] < 0:
                continue
            u = g[1] / g[2]
            rad = 0.4 + 4.2 * u
            M = compose(translate(g[0][0], g[0][1], 0.08), scale(rad, rad, 0.06))
            trans.append(Item("ring", M, color=(0, 0, 0),
                              emissive=tuple(c * (1 - u) for c in g[3]), material=-1,
                              alpha=1.0, shadow=False))
        return opaque, trans

    def particles(self):
        return [Particles(1, self.smoke.data()), Particles(0, self.glow.data()),
                Particles(2, self.spark.data())]

    def point_light(self):
        """Strongest active flash -> (x, y, z, intensity), color."""
        best, col = (0, 0, 0, 0.0), (1, 1, 1)
        for f in self.flashes:
            if f[1] < 0:
                continue
            k = f[3] * (1 - f[1] / f[2]) ** 2
            if k > best[3]:
                best, col = (float(f[0][0]), float(f[0][1]), float(f[0][2]), k), f[4]
        return best, col

    def shake_offset(self, t):
        a = self.shake
        return np.array([math.sin(t * 61.0) * a, math.sin(t * 47.0 + 1.3) * a * 0.6,
                         math.sin(t * 53.0 + 2.1) * a * 0.8], np.float32)
