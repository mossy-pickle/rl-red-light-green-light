"""The doll: light cycle, rotation, and the 'time since the doll moved' clock.

All timing is in integer steps of dt so the cycle is exact and reproducible.

Convention (handoff 2.1): yaw = 180 deg means the doll faces away (GREEN),
yaw = 0 deg means it faces the field (RED). It turns at a constant rate,
180 deg in turn_time (0.3 s = 9 steps of 20 deg). It is WATCHING while its
true yaw is below 90 deg, so the first ~0.15 s of every red light is safe.
"""

import numpy as np

GREEN, RED = 0, 1


class LightSchedule:
    """The light as a fixed function of (seed, episode number).

    Without it, the doll draws from one stream shared by the whole phase, so the
    light depends on the phase tag and on how long earlier episodes lasted. With it,
    episode k of a seed has the same light on every map and in every mode. drift=False
    keeps the means at their start values (the exams)."""

    def __init__(self, phys, key, drift=True):
        self.p, self.key, self.drift = phys, list(key), drift
        self.walk = np.random.default_rng(self.key + [1])
        self.mus = [(phys.green_mu0, phys.red_mu0)]

    def means(self, k):
        if not self.drift:
            return self.mus[0]
        (lo, hi), s = self.p.mu_clip, self.p.mu_drift_sigma
        while len(self.mus) <= k:
            self.mus.append(tuple(min(hi, max(lo, m + s * self.walk.standard_normal()))
                                  for m in self.mus[-1]))
        return self.mus[k]

    def durations_rng(self, k):
        return np.random.default_rng(self.key + [2, k])


class Doll:
    def __init__(self, phys, rng):
        self.p = phys
        self.rng = rng                       # env RNG (shared by all agents)
        self.dt = phys.dt
        self.turn_steps = max(1, int(round(phys.turn_time / phys.dt)))
        self.deg_per_step = 180.0 / self.turn_steps
        self.mu_green = phys.green_mu0
        self.mu_red = phys.red_mu0

    # ------------------------------------------------------------ drift
    def drift_means(self):
        """Per-episode random walk on the mean light durations (handoff 2.4)."""
        lo, hi = self.p.mu_clip
        s = self.p.mu_drift_sigma
        self.mu_green = min(hi, max(lo, self.mu_green + s * self.rng.standard_normal()))
        self.mu_red = min(hi, max(lo, self.mu_red + s * self.rng.standard_normal()))

    def _sample_steps(self, light):
        p = self.p
        mu, w = (self.mu_green, p.green_halfwidth) if light == GREEN \
            else (self.mu_red, p.red_halfwidth)
        d = self.rng.uniform(mu - w, mu + w)
        d = min(p.duration_clip[1], max(p.duration_clip[0], d))
        return max(1, int(round(d / self.dt)))

    # ------------------------------------------------------------ cycle
    def reset(self):
        """Start of an episode: green light, doll facing away, clock at 0."""
        self.light = GREEN
        self.yaw = 180.0
        self.phase_left = self._sample_steps(GREEN)
        self.still_steps = 0                 # steps since the yaw last changed
        self.just_switched = False

    def step(self):
        """Advance one dt: count down the phase, rotate toward the target."""
        self.just_switched = False
        self.phase_left -= 1
        if self.phase_left <= 0:
            self.light = RED if self.light == GREEN else GREEN
            self.phase_left = self._sample_steps(self.light)
            self.just_switched = True
        target = 0.0 if self.light == RED else 180.0
        if self.yaw != target:
            if target < self.yaw:
                self.yaw = max(target, self.yaw - self.deg_per_step)
            else:
                self.yaw = min(target, self.yaw + self.deg_per_step)
            self.still_steps = 0             # mid-rotation (or just finished)
        else:
            self.still_steps += 1

    @property
    def watching(self):
        return self.yaw < self.p.watch_yaw_deg

    @property
    def time_since_moved(self):
        return self.still_steps * self.dt
