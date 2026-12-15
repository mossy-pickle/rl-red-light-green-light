"""Procedural triangle meshes (numpy). Every builder returns a Mesh with
interleaved per-vertex position (3), normal (3), color (3).

Convention: world x = right, y = down the field (toward the doll), z = up.
"""

import numpy as np


class Mesh:
    def __init__(self, pos, nrm, col=None):
        self.pos = np.asarray(pos, np.float32).reshape(-1, 3)
        self.nrm = np.asarray(nrm, np.float32).reshape(-1, 3)
        if col is None:
            col = np.ones_like(self.pos)
        self.col = np.broadcast_to(np.asarray(col, np.float32), self.pos.shape).copy()

    def interleaved(self):
        return np.hstack([self.pos, self.nrm, self.col]).astype(np.float32).ravel()

    # transforms -------------------------------------------------------
    def transformed(self, M):
        M = np.asarray(M, np.float32)
        p = self.pos @ M[:3, :3].T + M[:3, 3]
        n = self.nrm @ np.linalg.inv(M[:3, :3]).T
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        return Mesh(p, n, self.col)

    def colored(self, rgb):
        return Mesh(self.pos, self.nrm, np.broadcast_to(np.asarray(rgb, np.float32),
                                                        self.pos.shape))

    @staticmethod
    def merge(meshes):
        return Mesh(np.vstack([m.pos for m in meshes]), np.vstack([m.nrm for m in meshes]),
                    np.vstack([m.col for m in meshes]))


# ----------------------------------------------------------- matrices
def translate(x, y, z):
    M = np.eye(4, dtype=np.float32)
    M[:3, 3] = (x, y, z)
    return M


def scale(sx, sy=None, sz=None):
    sy = sx if sy is None else sy
    sz = sx if sz is None else sz
    return np.diag([sx, sy, sz, 1.0]).astype(np.float32)


def rot_z(deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    M = np.eye(4, dtype=np.float32)
    M[:2, :2] = ((c, -s), (s, c))
    return M


def rot_x(deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    M = np.eye(4, dtype=np.float32)
    M[1:3, 1:3] = ((c, -s), (s, c))
    return M


def rot_y(deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    M = np.eye(4, dtype=np.float32)
    M[0, 0], M[0, 2], M[2, 0], M[2, 2] = c, s, -s, c
    return M


def compose(*Ms):
    out = np.eye(4, dtype=np.float32)
    for M in Ms:
        out = out @ M
    return out


# ------------------------------------------------------------- shapes
def _grid_tris(P, N, nu, nv):
    """P, N of shape (nu+1, nv+1, 3) -> triangle soup."""
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    a = np.stack([i, j], -1).reshape(-1, 2)
    quads = []
    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)):
        quads.append(a + (di, dj))
    idx = np.stack(quads, 1).reshape(-1, 2)
    return Mesh(P[idx[:, 0], idx[:, 1]], N[idx[:, 0], idx[:, 1]])


def sphere(r=1.0, nu=32, nv=16):
    th = np.linspace(0, 2 * np.pi, nu + 1)
    ph = np.linspace(0, np.pi, nv + 1)
    T, Ph = np.meshgrid(th, ph, indexing="ij")
    N = np.stack([np.sin(Ph) * np.cos(T), np.sin(Ph) * np.sin(T), np.cos(Ph)], -1)
    m = _grid_tris(N * r, N, nu, nv)
    # fix winding (outward = counter-clockwise)
    m.pos = m.pos.reshape(-1, 3, 3)[:, ::-1].reshape(-1, 3)
    m.nrm = m.nrm.reshape(-1, 3, 3)[:, ::-1].reshape(-1, 3)
    m.col = m.col.reshape(-1, 3, 3)[:, ::-1].reshape(-1, 3)
    return m


def cylinder(r0=1.0, r1=None, h=1.0, nu=32, caps=True):
    """Frustum along +z from z=0 (radius r0) to z=h (radius r1)."""
    r1 = r0 if r1 is None else r1
    th = np.linspace(0, 2 * np.pi, nu + 1)
    zs = np.array([0.0, h])
    T, Z = np.meshgrid(th, zs, indexing="ij")
    R = np.where(Z == 0, r0, r1)
    P = np.stack([R * np.cos(T), R * np.sin(T), Z], -1)
    slope = (r0 - r1) / h
    N = np.stack([np.cos(T), np.sin(T), np.full_like(T, slope)], -1)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    side = _grid_tris(P, N, nu, 1)
    parts = [side]
    if caps:
        for z, r, nz in ((0.0, r0, -1.0), (h, r1, 1.0)):
            if r <= 0:
                continue
            c = np.array([0, 0, z])
            ring = np.stack([r * np.cos(th), r * np.sin(th), np.full_like(th, z)], -1)
            tris = []
            for k in range(nu):
                a, b = ring[k], ring[k + 1]
                tris += [c, a, b] if nz > 0 else [c, b, a]
            parts.append(Mesh(np.array(tris), np.tile([0, 0, nz], (len(tris), 1))))
    return Mesh.merge(parts)


def box(sx=1.0, sy=1.0, sz=1.0):
    """Axis-aligned box centred at the origin."""
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    faces = []
    for axis in range(3):
        for sign in (-1, 1):
            n = np.zeros(3)
            n[axis] = sign
            u = np.zeros(3)
            u[(axis + 1) % 3] = 1
            v = np.cross(n, u)
            h = np.array([hx, hy, hz])
            c = n * h
            du, dv = u * h, v * h
            q = [c - du - dv, c + du - dv, c + du + dv, c - du + dv]
            faces.append(Mesh([q[0], q[1], q[2], q[0], q[2], q[3]], np.tile(n, (6, 1))))
    return Mesh.merge(faces)


def rounded_box(size=1.0, radius=0.12, seg=6):
    """Cube with rounded edges: each face is a grid pushed onto a rounded
    shell around an inner box of half-size (size/2 - radius)."""
    h = size / 2
    inner = h - radius
    n = 2 * seg + 2
    parts = []
    for axis in range(3):
        for sign in (-1, 1):
            u_ax, v_ax = (axis + 1) % 3, (axis + 2) % 3
            g = np.linspace(-h, h, n + 1)
            U, V = np.meshgrid(g, g, indexing="ij")
            P = np.zeros(U.shape + (3,))
            P[..., axis] = sign * h
            P[..., u_ax] = U
            P[..., v_ax] = V
            C = np.clip(P, -inner, inner)
            D = P - C
            L = np.linalg.norm(D, axis=-1, keepdims=True)
            Nn = D / np.maximum(L, 1e-9)
            Pp = C + Nn * radius
            m = _grid_tris(Pp, Nn, n, n)
            # make winding outward
            tri = m.pos.reshape(-1, 3, 3)
            fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            flip = (fn * m.nrm.reshape(-1, 3, 3).mean(1)).sum(1) < 0
            for arr in (m.pos, m.nrm, m.col):
                a3 = arr.reshape(-1, 3, 3)
                a3[flip] = a3[flip][:, ::-1]
            parts.append(m)
    return Mesh.merge(parts)


def plane(sx, sy, z=0.0, nx=1, ny=1):
    g1 = np.linspace(-sx / 2, sx / 2, nx + 1)
    g2 = np.linspace(-sy / 2, sy / 2, ny + 1)
    X, Y = np.meshgrid(g1, g2, indexing="ij")
    P = np.stack([X, Y, np.full_like(X, z)], -1)
    N = np.zeros_like(P)
    N[..., 2] = 1
    return _grid_tris(P, N, nx, ny)


def quad():
    """Unit quad in [-0.5,0.5]^2 for billboards (pos only)."""
    return np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, -.5], [.5, .5], [-.5, .5]],
                    np.float32)
