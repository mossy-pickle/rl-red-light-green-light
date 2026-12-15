"""Camera rigs. Each returns an engine.Camera for time t (seconds into the shot)."""

import math

import numpy as np

from .engine import Camera
from .world import DOLL_Y


def ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def lerp_cam(a, b, u):
    u = ease(u)
    mix = lambda p, q: tuple(np.add(np.multiply(p, 1 - u), np.multiply(q, u)))
    return Camera(mix(a.eye, b.eye), mix(a.target, b.target), a.fov * (1 - u) + b.fov * u)


def handheld(cam, t, amp=0.05):
    n = np.array([math.sin(t * 1.3) + 0.5 * math.sin(t * 3.1), math.sin(t * 1.7 + 1),
                  math.sin(t * 1.1 + 2) * 0.6]) * amp
    return Camera(tuple(np.add(cam.eye, n)), tuple(np.add(cam.target, n * 0.3)), cam.fov)


# ------------------------------------------------------------------ rigs
def broadcast(t, drift=0.15):
    """High, wide, behind the start line; slow push-in."""
    y = -15 + drift * t
    return handheld(Camera((math.sin(t * 0.08) * 2.5, y, 13.5 - 0.03 * t), (0, 15.5, 0), 40), t, 0.04)


def wide(t=0.0):
    """Static, high and behind the start line: the whole field, every agent and the doll."""
    return Camera((0.0, -13.0, 17.0), (0.0, 14.0, 0.0), 44)


def corner(t=0.0, side=-1.0):
    """High three-quarter view from a back corner, above the walls; slow drift."""
    return Camera((side * (7.0 - 0.1 * t), -7.0 + 0.15 * t, 19.0), (side * -0.5, 15.0, 0.0), 46)


def overhead(t=0.0):
    return Camera((0.0, 15.0, 46.0), (0.0, 16.5, 0.0), 42, up=(0, 1, 0))


def doll_shoulder(t, side=-1.0):
    """Over the doll's shoulder, looking down the field at the players."""
    return handheld(Camera((side * 4.6, DOLL_Y + 5.5, 12.5), (side * -1.0, 9.0, 0.0), 46), t, 0.03)


def doll_face(t, dist=8.5):
    """Close on the doll's face (field side), slow push."""
    d = dist - 0.35 * t
    return handheld(Camera((0.6, DOLL_Y - d, 5.6), (0, DOLL_Y, 6.0), 34), t, 0.02)


def low_start(t):
    """Low, from behind the agents at the start line."""
    return handheld(Camera((math.sin(t * 0.2) * 1.5, -5.0 + 0.4 * t, 1.6), (0, 20, 2.2), 50), t, 0.05)


def side_track(y, t, side=-1.0):
    """From the side wall, following a y position."""
    return handheld(Camera((side * 7.0, y - 5.5, 4.5), (0, y + 2, 0.4), 52), t, 0.04)


def chase(pos, t, back=5.0, up=2.6):
    """Behind an agent."""
    x, y, z = pos
    return handheld(Camera((x * 0.7, y - back, up), (x * 0.9, y + 6, 0.6), 50), t, 0.05)


def orbit(t, center=(0, 15, 0), radius=30.0, height=14.0, speed=0.06, phase=-1.5708, fov=42):
    a = phase + speed * t
    cx, cy, cz = center
    return Camera((cx + radius * math.cos(a), cy + radius * math.sin(a), height), center, fov)


def zone(y0, y1, t, side=1.0):
    """Frame a band of the field (ice band, bridge) from a raised side angle."""
    yc = (y0 + y1) / 2
    return handheld(Camera((side * 9.5, yc - 11.0, 8.5), (0, yc + 0.5, 0), 46), t, 0.03)
