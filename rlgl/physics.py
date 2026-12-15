"""Cube physics: actions, drag, gravity, walls, bridge walls, push-apart collisions.

Agents are stored as a `Bodies` struct of plain Python lists (10 agents is
too few for numpy to pay off). Collisions between agents treat each cube as
a disc of diameter `agent_size` in the xy-plane.
"""

import math

# Action indices. The learner uses 0..5; JUMP and ROT exist only in the env.
STILL, WALK, RUN, BRAKE, STRAFE_L, STRAFE_R, JUMP = range(7)
ACTION_NAMES = ("STILL", "WALK", "RUN", "BRAKE", "STRAFE_L", "STRAFE_R", "JUMP")
N_LEARNER_ACTIONS = 6
MOVING_ACTIONS = frozenset((WALK, RUN, STRAFE_L, STRAFE_R, JUMP))


class Bodies:
    def __init__(self, n):
        self.n = n
        self.x = [0.0] * n
        self.y = [0.0] * n
        self.z = [0.0] * n
        self.vx = [0.0] * n
        self.vy = [0.0] * n
        self.vz = [0.0] * n

    def speed(self, i):
        return math.sqrt(self.vx[i] ** 2 + self.vy[i] ** 2 + self.vz[i] ** 2)


def wall_rects(phys, variant):
    """Inner walls as (x0, x1, y0, y1) rectangles: the chicane, plus the bridge."""
    rects = tuple(tuple(w) for w in phys.chicane)
    if variant.bridge:
        y0, y1 = variant.bridge_y
        g, hw = variant.bridge_gap_half, phys.half_width
        rects += ((-hw, -g, y0, y1), (g, hw, y0, y1))
    return rects


def openings(rects, half_width, margin):
    """Group walls into horizontal bands: [((y0, y1), [(xa, xb), ...open x ranges])],
    sorted by y. Open ranges are shrunk by `margin` (where an agent centre fits)."""
    bands = {}
    for (x0, x1, y0, y1) in rects:
        bands.setdefault((y0, y1), []).append((x0, x1))
    out = []
    for (y0, y1), xs in sorted(bands.items()):
        opens, cur = [], -half_width
        for x0, x1 in sorted(xs):
            if x0 > cur:
                opens.append((cur, x0))
            cur = max(cur, x1)
        if cur < half_width:
            opens.append((cur, half_width))
        out.append(((y0, y1), [(a + margin, b - margin) for a, b in opens if b - a > 2 * margin]))
    return out


def nearest_open_x(x, opens):
    """x itself if inside an open range, else the closest point of one."""
    if any(a <= x <= b for a, b in opens):
        return x
    return min((min(max(x, a), b) for a, b in opens), key=lambda t: abs(t - x))


def path_remaining(x, y, bands, length, margin):
    """Length of the shortest walk to the finish line around the wall bands
    (waypoints at each band's nearest opening). Used for path-progress reward."""
    d, cx, cy = 0.0, x, y
    for (y0, y1), opens in bands:
        if cy > y1 + margin or not opens:
            continue
        tx = nearest_open_x(cx, opens)
        ty = max(cy, y0 - margin)
        d += math.hypot(tx - cx, ty - cy)
        cx, cy = tx, ty
        d += max(0.0, y1 + margin - cy)
        cy = y1 + margin
    return d + max(0.0, length - cy)


def on_ice(variant, y):
    band = variant.ice_band
    return band is not None and band[0] <= y <= band[1]


def _cap_speed(b, i, top, before):
    """An action may not push |v_xy| above `top`; it never slows you down
    by itself either (a runner who WALKs coasts down under drag)."""
    s = math.hypot(b.vx[i], b.vy[i])
    cap = max(top, before)
    if s > cap:
        k = cap / s
        b.vx[i] *= k
        b.vy[i] *= k


def apply_action(phys, variant, b, i, a):
    """Drag then thrust for one agent, one step (velocity only)."""
    dt = phys.dt
    grounded = b.z[i] <= phys.ground_z + 1e-9
    ice = on_ice(variant, b.y[i])
    if grounded:
        k = 1.0 - (variant.ice_drag if ice else phys.drag) * dt
        b.vx[i] *= k
        b.vy[i] *= k
    if not grounded or a == STILL:
        return
    before = math.hypot(b.vx[i], b.vy[i])
    if a == WALK:
        b.vy[i] += phys.walk_accel * dt
        _cap_speed(b, i, phys.walk_top, before)
    elif a == RUN:
        b.vy[i] += phys.run_accel * dt
        _cap_speed(b, i, phys.run_top, before)
    elif a == BRAKE:
        if ice:
            f = variant.ice_brake
        else:
            f = phys.brake_slow if before <= phys.walk_top + 1e-9 else phys.brake_fast
        b.vx[i] *= f
        b.vy[i] *= f
    elif a == STRAFE_L or a == STRAFE_R:
        b.vx[i] += (-1.0 if a == STRAFE_L else 1.0) * phys.strafe_accel * dt
        _cap_speed(b, i, phys.strafe_top, before)
    elif a == JUMP:
        b.vz[i] = phys.jump_speed


def integrate(phys, b, active):
    dt, g0 = phys.dt, phys.ground_z
    for i in active:
        b.vz[i] += phys.gravity * dt
        b.x[i] += b.vx[i] * dt
        b.y[i] += b.vy[i] * dt
        b.z[i] += b.vz[i] * dt
        if b.z[i] <= g0:
            b.z[i] = g0
            b.vz[i] = 0.0


def collide_agents(phys, b, active, restitution, on_contact):
    """Disc push-apart with momentum exchange along the contact normal.
    Equal masses. on_contact(i, j) is called for every touching pair."""
    d0 = phys.agent_size
    d0sq = d0 * d0
    for ii in range(len(active)):
        i = active[ii]
        for jj in range(ii + 1, len(active)):
            j = active[jj]
            dx = b.x[j] - b.x[i]
            dy = b.y[j] - b.y[i]
            dsq = dx * dx + dy * dy
            if dsq >= d0sq:
                continue
            d = math.sqrt(dsq)
            if d < 1e-9:
                nx, ny, d = 1.0, 0.0, 0.0
            else:
                nx, ny = dx / d, dy / d
            push = 0.5 * (d0 - d)
            b.x[i] -= nx * push
            b.y[i] -= ny * push
            b.x[j] += nx * push
            b.y[j] += ny * push
            vn = (b.vx[j] - b.vx[i]) * nx + (b.vy[j] - b.vy[i]) * ny
            if vn < 0.0:
                jimp = -(1.0 + restitution) * vn * 0.5
                b.vx[i] -= jimp * nx
                b.vy[i] -= jimp * ny
                b.vx[j] += jimp * nx
                b.vy[j] += jimp * ny
            on_contact(i, j)


def collide_walls(phys, b, active, rects):
    """Side walls, start line, and bridge walls. Hitting a wall zeroes the
    velocity component into it; it never eliminates."""
    h = 0.5 * phys.agent_size
    xmax = phys.half_width - h
    for i in active:
        if b.x[i] < -xmax:
            b.x[i] = -xmax
            b.vx[i] = max(0.0, b.vx[i])
        elif b.x[i] > xmax:
            b.x[i] = xmax
            b.vx[i] = min(0.0, b.vx[i])
        if b.y[i] < 0.0:
            b.y[i] = 0.0
            b.vy[i] = max(0.0, b.vy[i])
        for (x0, x1, y0, y1) in rects:
            ex0, ex1, ey0, ey1 = x0 - h, x1 + h, y0 - h, y1 + h
            x, y = b.x[i], b.y[i]
            if not (ex0 < x < ex1 and ey0 < y < ey1):
                continue
            # push out along the axis of least penetration
            pen = ((x - ex0, 0), (ex1 - x, 1), (y - ey0, 2), (ey1 - y, 3))
            depth, side = min(pen)
            if side == 0:
                b.x[i] = ex0
                b.vx[i] = min(0.0, b.vx[i])
            elif side == 1:
                b.x[i] = ex1
                b.vx[i] = max(0.0, b.vx[i])
            elif side == 2:
                b.y[i] = ey0
                b.vy[i] = min(0.0, b.vy[i])
            else:
                b.y[i] = ey1
                b.vy[i] = max(0.0, b.vy[i])
