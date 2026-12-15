"""Find interesting moments in a replay (for cutting the video)."""

import numpy as np

FPS = 30


def red_onsets(r):
    L = r["light"]
    return [f for f in range(1, len(L)) if L[f] == 1 and L[f - 1] == 0]


def eliminations(r):
    return [int(e[0]) for e in r["events"] if e[2] == 2]


def finishes(r):
    return [int(e[0]) for e in r["events"] if e[2] == 1]


def busiest_window(r, seconds, kind="elim", lead=1.5, after=None):
    """Start frame of the window of `seconds` with the most events of `kind`,
    starting `lead` seconds before the first of them."""
    ev = eliminations(r) if kind == "elim" else finishes(r)
    if after is not None:
        ev = [e for e in ev if e >= after]
    T = len(r["t"])
    n = int(seconds * FPS)
    if not ev:
        return 0
    best, best_s = 0, ev[0]
    for e in ev:
        s = max(0, e - int(lead * FPS))
        k = sum(1 for x in ev if s <= x < s + n)
        if k > best:
            best, best_s = k, s
    return min(best_s, max(0, T - n))


def first_kill_slowmo(r, start, end, pad_before=8, pad_after=40, factor=0.25):
    """Slow-motion range around the first elimination in [start, end)."""
    ev = [e for e in eliminations(r) if start <= e < end]
    if not ev:
        return []
    e = ev[0]
    return [(e - pad_before, e + pad_after, factor)]


def counts(r):
    st = r["status"][-1]
    team = np.asarray(r["meta"]["team"])
    out = {}
    for t, name in ((0, "blue"), (1, "orange")):
        out[name] = dict(finished=int(np.sum((st == 1) & (team == t))),
                         eliminated=int(np.sum((st == 2) & (team == t))),
                         timeout=int(np.sum((st == 3) & (team == t))))
    return out
