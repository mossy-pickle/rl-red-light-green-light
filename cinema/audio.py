"""Procedural sound design (numpy only): every sound is synthesised, nothing sampled.

    mix = Mixer(duration)
    mix.add(sfx.gunshot(), t=3.2, gain=0.8, pan=-0.3)
    mix.write("audio.wav")
"""

import wave

import numpy as np

SR = 44100
_rng = np.random.default_rng(7)


def _t(d):
    return np.arange(int(d * SR)) / SR


def _env(n, a=0.002, r=0.2, shape=4.0):
    t = np.arange(n) / SR
    att = np.clip(t / max(a, 1e-4), 0, 1)
    return att * np.exp(-t / max(r, 1e-4) * shape / 4)


def _lowpass(x, cutoff):
    """One-pole low-pass (cutoff may be an array)."""
    a = np.exp(-2 * np.pi * np.broadcast_to(cutoff, x.shape) / SR)
    y = np.empty_like(x)
    acc = 0.0
    for i in range(len(x)):          # short sounds only
        acc = (1 - a[i]) * x[i] + a[i] * acc
        y[i] = acc
    return y


def _lp_fast(x, cutoff):
    """FFT brick-ish low-pass for long signals."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    X *= 1 / (1 + (f / cutoff) ** 4)
    return np.fft.irfft(X, len(x))


def _hp_fast(x, cutoff):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    X *= (f / cutoff) ** 2 / (1 + (f / cutoff) ** 2)
    return np.fft.irfft(X, len(x))


def _reverb(x, decay=1.2, mix=0.25):
    n = int(decay * SR)
    ir = _rng.normal(size=n) * np.exp(-np.arange(n) / SR * 6.9 / decay)
    ir = _lp_fast(ir, 5000)
    ir /= np.sqrt(np.sum(ir ** 2))
    L = len(x) + n
    wet = np.fft.irfft(np.fft.rfft(x, L) * np.fft.rfft(ir, L), L)
    out = np.zeros(L)
    out[:len(x)] += x * (1 - mix)
    out += wet * mix
    return out


def _norm(x, peak=0.9):
    m = np.max(np.abs(x)) + 1e-9
    return x / m * peak


# ------------------------------------------------------------------ sfx
def gunshot():
    n = int(0.9 * SR)
    noise = _rng.normal(size=n)
    crack = _hp_fast(noise, 1800) * _env(n, 0.0005, 0.03)
    body = _lp_fast(noise, 900) * _env(n, 0.001, 0.12)
    t = _t(0.9)
    thump = np.sin(2 * np.pi * (70 * t - 40 * t ** 2)) * _env(n, 0.001, 0.15)
    return _norm(_reverb(crack * 1.4 + body * 0.9 + thump * 0.8, 1.4, 0.3))


def laser_zap():
    t = _t(0.28)
    f = 2600 * np.exp(-t * 14) + 180
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = (np.sign(np.sin(ph)) * 0.35 + np.sin(ph * 1.01)) * _env(len(t), 0.002, 0.12)
    return _norm(_reverb(x, 0.6, 0.2), 0.7)


def explosion():
    d = 2.6
    n = int(d * SR)
    noise = _rng.normal(size=n)
    t = _t(d)
    rumble = _lp_fast(noise, 160) * np.exp(-t * 1.6)
    mid = _lp_fast(noise, 1200) * np.exp(-t * 4.0)
    crack = _hp_fast(noise, 2500) * np.exp(-t * 30)
    boom = np.sin(2 * np.pi * (48 * t - 10 * t ** 2)) * np.exp(-t * 2.2)
    x = rumble * 2.2 + mid * 0.8 + crack * 0.5 + boom * 1.1
    x[:int(0.004 * SR)] *= np.linspace(0, 1, int(0.004 * SR))
    return _norm(np.tanh(_reverb(x, 1.8, 0.3) * 1.5))


def debris_patter():
    d = 1.6
    out = np.zeros(int(d * SR))
    for k in range(14):
        t0 = int(_rng.uniform(0.15, 1.4) * SR)
        m = int(0.05 * SR)
        click = _hp_fast(_rng.normal(size=m), 1500) * _env(m, 0.0005, 0.012) * _rng.uniform(0.2, 0.6)
        out[t0:t0 + m] += click[:len(out) - t0]
    return _norm(out, 0.5)


def red_alarm():
    """Two-tone descending alarm + metallic bell for RED LIGHT."""
    t = _t(0.75)
    f = np.where(t < 0.35, 880, 660)
    ph = 2 * np.pi * np.cumsum(f) / SR
    tone = (np.sign(np.sin(ph)) * 0.3 + np.sin(ph)) * (np.clip(t / 0.01, 0, 1)
                                                       * np.clip((0.75 - t) / 0.05, 0, 1))
    bell = sum(np.sin(2 * np.pi * fr * t) * np.exp(-t * k) * g for fr, k, g in
               ((523, 3, 0.4), (1247, 5, 0.25), (2093, 8, 0.15)))
    return _norm(_reverb(tone * 0.7 + bell, 0.8, 0.25), 0.6)


def green_chime():
    t = _t(0.9)
    x = np.zeros_like(t)
    for k, fr in enumerate((523.25, 659.25, 783.99)):
        s = int(k * 0.09 * SR)
        tt = t[: len(t) - s]
        x[s:] += np.sin(2 * np.pi * fr * tt) * np.exp(-tt * 4) * 0.5
        x[s:] += np.sin(4 * np.pi * fr * tt) * np.exp(-tt * 7) * 0.15
    return _norm(_reverb(x, 0.9, 0.3), 0.5)


def servo(duration=0.32, up=True):
    t = _t(duration + 0.1)
    f = np.interp(t, [0, duration], [140, 260] if up else [260, 140])
    ph = 2 * np.pi * np.cumsum(f) / SR
    whine = (np.sin(ph) + 0.4 * np.sin(2.01 * ph) + 0.2 * np.sign(np.sin(3 * ph)))
    grind = _lp_fast(_rng.normal(size=len(t)), 2500) * 0.3
    env = np.clip(t / 0.03, 0, 1) * np.clip((duration + 0.05 - t) / 0.05, 0, 1)
    return _norm((whine + grind) * env, 0.45)


def finish_ding():
    t = _t(1.2)
    x = sum(np.sin(2 * np.pi * fr * t) * np.exp(-t * k) * g for fr, k, g in
            ((1046.5, 3, 0.6), (1568, 4, 0.35), (2093, 6, 0.2)))
    return _norm(_reverb(x, 1.0, 0.25), 0.45)


def whoosh(d=0.8):
    t = _t(d)
    n = _rng.normal(size=len(t))
    cut = np.interp(t, [0, d * 0.6, d], [300, 3500, 600])
    x = _lowpass(n, cut) * np.sin(np.pi * t / d) ** 2
    return _norm(x, 0.5)


def impact():
    """Title-card hit: sub drop + noise burst + long tail."""
    d = 3.0
    t = _t(d)
    sub = np.sin(2 * np.pi * (55 * t - 6 * t ** 2)) * np.exp(-t * 1.4)
    burst = _lp_fast(_rng.normal(size=len(t)), 3000) * np.exp(-t * 9)
    return _norm(np.tanh(_reverb(sub * 1.4 + burst * 0.6, 2.5, 0.35) * 1.3), 0.85)


def riser(d=2.0):
    t = _t(d)
    f = 200 * (2 ** (t / d * 3))
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = (np.sin(ph) + 0.5 * np.sin(1.5 * ph)) * (t / d) ** 2
    x += _hp_fast(_rng.normal(size=len(t)), 2000) * (t / d) ** 3 * 0.4
    return _norm(x, 0.5)


# ----------------------------------------------------------------- music
def _note(f, d, kind="pad"):
    t = _t(d)
    if kind == "pad":
        x = sum(np.sin(2 * np.pi * f * (1 + det) * t) for det in (-0.004, 0, 0.005))
        x += 0.3 * sum(np.sin(4 * np.pi * f * (1 + det) * t) for det in (-0.003, 0.003))
        env = np.clip(t / 0.6, 0, 1) * np.clip((d - t) / 0.8, 0, 1)
    elif kind == "pluck":
        x = np.sin(2 * np.pi * f * t) + 0.5 * np.sin(4 * np.pi * f * t) + 0.25 * np.sin(6 * np.pi * f * t)
        env = np.exp(-t * 6) * np.clip(t / 0.003, 0, 1)
    else:  # bass
        x = np.tanh(2 * np.sin(2 * np.pi * f * t))
        env = np.exp(-t * 3) * np.clip(t / 0.005, 0, 1)
    return x * env


def music_bed(duration, bpm=96, mood="tense", seed=0):
    """A simple procedural score: minor pad chords, plucked ostinato, soft kick."""
    rng = np.random.default_rng(seed)
    n = int(duration * SR)
    out = np.zeros(n + SR * 4)
    beat = 60 / bpm
    A = 110.0
    semis = lambda s: A * 2 ** (s / 12)
    if mood == "tense":
        prog = [(0, 3, 7), (-4, 0, 3), (-2, 1, 5), (-5, -1, 2)]     # i  VI  VII  v (A minor-ish)
    else:
        prog = [(0, 4, 7), (-3, 0, 4), (-7, -3, 0), (-5, -1, 2)]    # brighter
    bar = 4 * beat
    nbars = int(np.ceil(duration / bar))
    for b in range(nbars):
        ch = prog[b % len(prog)]
        t0 = int(b * bar * SR)
        for s in ch:
            x = _note(semis(s + 12), bar + 0.6, "pad") * 0.10
            out[t0:t0 + len(x)] += x
        x = _note(semis(ch[0] - 12), bar, "bass") * 0.22
        out[t0:t0 + len(x)] += x
        for k in range(8):                                           # eighth-note ostinato
            s = ch[[0, 1, 2, 1, 0, 2, 1, 2][k]] + 24
            tt = t0 + int(k * beat / 2 * SR)
            x = _note(semis(s), beat, "pluck") * (0.07 if k % 2 else 0.1)
            out[tt:tt + len(x)] += x
        if mood == "tense":
            for k in range(4):                                       # heartbeat kick
                tt = t0 + int(k * beat * SR)
                d = _t(0.3)
                kick = np.sin(2 * np.pi * (90 * d - 120 * d ** 2)) * np.exp(-d * 18) * 0.35
                out[tt:tt + len(kick)] += kick
    out = _lp_fast(out[:n], 6000)
    return out


# ----------------------------------------------------------------- mixer
class Mixer:
    def __init__(self, duration):
        self.L = np.zeros(int((duration + 4) * SR))
        self.R = np.zeros_like(self.L)
        self.duration = duration

    def add(self, x, t, gain=1.0, pan=0.0):
        i = int(t * SR)
        if i >= len(self.L) or i < 0:
            return
        x = x[: len(self.L) - i] * gain
        gl, gr = np.sqrt((1 - pan) / 2), np.sqrt((1 + pan) / 2)
        self.L[i:i + len(x)] += x * gl * 1.41
        self.R[i:i + len(x)] += x * gr * 1.41

    def add_bed(self, x, t, gain=1.0, fade_in=1.0, fade_out=1.5):
        x = x.copy()
        fi, fo = int(fade_in * SR), int(fade_out * SR)
        if fi:
            x[:fi] *= np.linspace(0, 1, fi)
        if fo:
            x[-fo:] *= np.linspace(1, 0, fo)
        self.add(x, t, gain)

    def write(self, path):
        n = int(self.duration * SR)
        st = np.stack([self.L[:n], self.R[:n]], 1)
        st = np.tanh(st * 0.9) * 0.95                                   # gentle limiter
        pcm = (st * 32767).astype("<i2")
        with wave.open(path, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(pcm.tobytes())
