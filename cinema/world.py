"""Scene content: the arena, the doll, the cube agents.

register_meshes(engine)           build + upload every mesh once
arena_items(variant)              static Items for a variant (ice band, bridge, ...)
doll_items(yaw, eye_glow)         the doll, rotated to its true yaw
agent_items(state, ...)           cubes (alive, finished, charred corpses)
"""

import math

import numpy as np

from . import meshes as mz
from .engine import Item
from .meshes import compose, rot_x, rot_y, rot_z, scale, translate

# palette ------------------------------------------------------------------
BLUE = (0.16, 0.42, 0.95)
ORANGE = (1.00, 0.50, 0.10)
CHAR = (0.17, 0.17, 0.18)
SKIN = (0.93, 0.68, 0.52)
HAIR = (0.16, 0.10, 0.07)
DRESS = (0.06, 0.48, 0.50)
BLOUSE = (0.97, 0.93, 0.82)
RIBBON = (0.85, 0.12, 0.20)
TEAM_COLORS = (BLUE, ORANGE)

DOLL_Y = 32.5
PLATFORM_H = 0.45


# ------------------------------------------------------------------ meshes
def _doll_body():
    """The doll (minus its eyes) in local coords; front faces -y."""
    S, C, P = mz.sphere, mz.cylinder, []

    def part(m, M, col):
        P.append(m.transformed(M).colored(col))

    for sx in (-1, 1):
        part(mz.rounded_box(1.0, 0.2), compose(translate(sx * 0.38, -0.12, 0.17),
                                                scale(0.52, 0.8, 0.32)), (0.12, 0.08, 0.07))
        part(C(0.2, 0.19, 1.95, 20), translate(sx * 0.38, 0, 0.3), SKIN)
        part(C(0.215, 0.21, 0.6, 20), translate(sx * 0.38, 0, 0.3), (0.98, 0.98, 0.98))
        # arms hang slightly outward
        arm = compose(translate(sx * 0.80, 0, 4.72), rot_y(sx * 168), )
        part(C(0.17, 0.15, 1.5, 18), arm, SKIN)
        part(S(0.21, 16, 10), translate(sx * 1.09, 0, 3.22), SKIN)
        part(S(0.34, 18, 12), compose(translate(sx * 0.78, 0, 4.72), scale(1, 1, 0.85)), BLOUSE)
        # hair buns + ribbons
        part(S(0.44, 20, 12), translate(sx * 0.98, 0.12, 6.62), HAIR)
        part(S(0.17, 12, 8), compose(translate(sx * 0.74, -0.05, 7.0), scale(1.4, 0.6, 1)), RIBBON)
        # cheeks
        part(S(0.17, 14, 8), compose(translate(sx * 0.58, -0.86, 5.88), scale(1, 0.35, 0.7)),
             (1.0, 0.62, 0.62))
    part(C(1.38, 1.37, 0.16, 40), translate(0, 0, 1.88), (0.98, 0.98, 0.98))     # hem
    part(C(1.36, 0.70, 2.25, 40), translate(0, 0, 1.92), DRESS)                   # dress
    part(C(0.69, 0.66, 0.95, 32), translate(0, 0, 4.02), BLOUSE)                  # blouse
    part(C(0.92, 0.45, 0.16, 32), translate(0, 0, 4.88), (1, 1, 1))                # collar
    part(C(0.22, 0.22, 0.4, 16), translate(0, 0, 4.95), SKIN)                     # neck
    # head: hair everywhere except the face
    head = S(1.05, 48, 32)
    n = head.nrm
    face = np.clip(((-n[:, 1]) - 0.15) * 3.0, 0, 1) * np.clip((0.55 - n[:, 2]) * 4.0, 0, 1)
    head.col = (np.outer(face, SKIN) + np.outer(1 - face, HAIR)).astype(np.float32)
    P.append(head.transformed(translate(0, 0, 6.1)))
    part(S(1.0, 32, 16), compose(translate(0, -0.40, 6.86), scale(0.99, 0.64, 0.40)), HAIR)  # bangs
    part(S(0.07, 10, 6), translate(0, -1.04, 6.0), (0.93, 0.70, 0.58))                      # nose
    part(S(0.12, 14, 8), compose(translate(0, -0.99, 5.70), scale(1.6, 0.4, 0.55)),
         (0.70, 0.12, 0.16))                                                               # mouth
    return mz.Mesh.merge(P)


def _tree():
    trunk = [mz.cylinder(0.55, 0.32, 6.5, 24).colored((1, 1, 1))]
    for ang, h, l in ((35, 3.8, 2.6), (-50, 4.6, 2.2), (150, 4.2, 2.0)):
        trunk.append(mz.cylinder(0.2, 0.08, l, 12)
                     .transformed(compose(translate(0, 0, h), rot_z(ang), rot_x(-55))))
    leaves = []
    rng = np.random.default_rng(3)
    for k in range(11):
        r = rng.uniform(1.4, 2.3)
        p = (rng.uniform(-2.2, 2.2), rng.uniform(-2.0, 2.0), rng.uniform(6.0, 8.8))
        shade = rng.uniform(0.8, 1.1)
        leaves.append(mz.sphere(r, 20, 12).transformed(translate(*p)).colored((shade,) * 3))
    return mz.Mesh.merge(trunk), mz.Mesh.merge(leaves)


def register_meshes(eng):
    eng.add_mesh("cube", mz.rounded_box(1.0, 0.14, 5))
    eng.add_mesh("box", mz.box())
    eng.add_mesh("sphere", mz.sphere(1.0, 24, 14))
    eng.add_mesh("sphere_hi", mz.sphere(1.0, 40, 24))
    eng.add_mesh("cyl", mz.cylinder(1.0, 1.0, 1.0, 24))
    eng.add_mesh("cone", mz.cylinder(1.0, 0.0, 1.0, 40, caps=False))
    eng.add_mesh("plane", mz.plane(1.0, 1.0, 0.0, 8, 8))
    eng.add_mesh("ring", mz.cylinder(1.0, 1.0, 1.0, 48, caps=False))
    eng.add_mesh("ground", mz.plane(400.0, 400.0, -0.02, 40, 40))
    eng.add_mesh("doll", _doll_body())
    trunk, leaves = _tree()
    eng.add_mesh("trunk", trunk)
    eng.add_mesh("leaves", leaves)


# ------------------------------------------------------------------- arena
def arena_items(variant_info, with_walls=True):
    """variant_info: dict with keys ice_band (None or [y0, y1]) and bridge (bool)."""
    it = [Item("ground", np.eye(4, dtype=np.float32), material=1, spec=0.05, shadow=False),
          Item("plane", compose(translate(0, 14.5, 0.0), scale(16.0, 33.0, 1)), material=2,
               spec=0.08, shadow=False),
          # start line and finish strip
          Item("plane", compose(translate(0, -0.05, 0.004), scale(16.0, 0.16, 1)),
               color=(1, 1, 1), spec=0.1, shadow=False),
          Item("plane", compose(translate(0, 30.35, 0.004), scale(16.0, 0.7, 1)), material=7,
               shadow=False),
          # doll platform
          Item("cyl", compose(translate(0, DOLL_Y, 0), scale(1.9, 1.9, PLATFORM_H)),
               color=(0.55, 0.53, 0.52), spec=0.2),
          # tree behind the doll
          Item("trunk", translate(6.2, 37.6, 0), material=5, spec=0.05),
          Item("leaves", translate(6.2, 37.6, 0), material=6, spec=0.05)]
    # finish arch: two posts and a black bar (the proposal's "black bar")
    for sx in (-1, 1):
        it.append(Item("box", compose(translate(sx * 7.75, 30.35, 2.0), scale(0.3, 0.3, 4.0)),
                       color=(0.08, 0.08, 0.09), spec=0.6, shine=60))
    it.append(Item("box", compose(translate(0, 30.35, 4.1), scale(15.8, 0.35, 0.45)),
                   color=(0.07, 0.07, 0.08), spec=0.6, shine=60))
    if with_walls:
        for sx in (-1, 1):
            it.append(Item("box", compose(translate(sx * 8.45, 16.5, 3.5), scale(0.5, 45.0, 7.0)),
                           material=4, spec=0.05))
            it.append(Item("box", compose(translate(sx * 8.45, 16.5, 7.1), scale(0.8, 45.0, 0.25)),
                           color=(0.95, 0.93, 0.88)))
        it.append(Item("box", compose(translate(0, 39.2, 3.5), scale(17.4, 0.5, 7.0)),
                       material=4, spec=0.05))
    # distant scenery outside the walls
    rng = np.random.default_rng(11)
    for k in range(16):
        side = -1 if k % 2 else 1
        x = side * rng.uniform(13, 40)
        y = rng.uniform(-30, 70)
        s = rng.uniform(0.8, 1.4)
        M = compose(translate(x, y, 0), scale(s, s, s), rot_z(rng.uniform(0, 360)))
        it.append(Item("trunk", M, material=5, spec=0.05))
        it.append(Item("leaves", M, material=6, spec=0.05))
    ice = variant_info.get("ice_band")
    if ice:
        y0, y1 = ice
        it.append(Item("plane", compose(translate(0, (y0 + y1) / 2, 0.006),
                                        scale(16.0, y1 - y0, 1)),
                       material=3, spec=1.2, shine=140, shadow=False))
    walls = variant_info.get("walls")
    if walls is None and variant_info.get("bridge"):            # replays from before walls were recorded
        walls = [(-8.0, -1.5, 14.0, 16.0), (1.5, 8.0, 14.0, 16.0)]
    for (x0, x1, y0, y1) in walls or ():                         # chicane + bridge walls
        it.append(Item("box", compose(translate((x0 + x1) / 2, (y0 + y1) / 2, 0.6),
                                      scale(x1 - x0, y1 - y0, 1.2)),
                       material=8, spec=0.15))
    return it


# -------------------------------------------------------------------- doll
def doll_items(yaw_deg, eye_glow=0.0, scan=0.0):
    """True yaw convention: 180 = facing away (+y), 0 = facing the field (-y)."""
    M = compose(translate(0, DOLL_Y, PLATFORM_H), rot_z(yaw_deg))
    items = [Item("doll", M, spec=0.35, shine=24)]
    for sx in (-1, 1):
        # dark almond eye sitting on the face surface
        E = compose(M, translate(sx * 0.36, -0.955, 6.18), rot_z(sx * 18), scale(0.19, 0.08, 0.23))
        items.append(Item("sphere", E, color=(0.03, 0.02, 0.02), spec=1.5, shine=90))
        # iris: glows red while the doll watches
        I = compose(M, translate(sx * 0.36, -1.005, 6.17), rot_z(sx * 18), scale(0.11, 0.04, 0.13))
        items.append(Item("sphere", I, color=(0.25, 0.08, 0.05),
                          emissive=(3.5 * eye_glow, 0.12 * eye_glow, 0.05 * eye_glow),
                          spec=1.5, shine=90, shadow=False))
        # specular highlight dot
        H = compose(M, translate(sx * 0.36 + 0.06, -1.035, 6.27), scale(0.04, 0.015, 0.04))
        items.append(Item("sphere", H, color=(1, 1, 1), emissive=(1.2, 1.2, 1.2), shadow=False))
    return items


def doll_eye_positions(yaw_deg):
    M = compose(translate(0, DOLL_Y, PLATFORM_H), rot_z(yaw_deg))
    return [(M @ np.array([sx * 0.37, -1.0, 6.2, 1.0]))[:3] for sx in (-1, 1)]


# ------------------------------------------------------------------ agents
def agent_matrix(x, y, z, lean=0.0, yaw=0.0, squash=1.0, tilt=(0, 0)):
    return compose(translate(x, y, z), rot_z(yaw), rot_x(-lean + tilt[0]), rot_y(tilt[1]),
                   scale(0.94 / math.sqrt(squash), 0.94 / math.sqrt(squash), 0.94 * squash))


def cube_with_face(M, color, fear=0.0, emissive=(0, 0, 0), look_up=0.6, char=False):
    """A cube agent: rounded body + two eyes on the front (+y) face."""
    items = [Item("cube", M, color=color, emissive=emissive, spec=0.55, shine=48)]
    if char:
        return items
    ew = 0.13 * (1.0 + 0.35 * fear)
    for sx in (-1, 1):
        E = compose(M, translate(sx * 0.2, 0.47, 0.14), scale(ew, 0.06, ew * 1.15))
        items.append(Item("sphere", E, color=(1, 1, 1), spec=0.4, shadow=False))
        pr = 0.06 * (1.0 - 0.35 * fear)
        Pp = compose(M, translate(sx * 0.2, 0.52, 0.14 + 0.035 * look_up), scale(pr, 0.03, pr))
        items.append(Item("sphere", Pp, color=(0.02, 0.02, 0.03), spec=1.0, shine=80,
                          shadow=False))
    return items
