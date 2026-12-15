"""Shots: render a recorded episode with a camera program, HUD, captions and sound.

    shot = EpisodeShot(replay_path, title=..., cams="auto")
    shot.render(engine, writer, mixer, t0)       # appends frames + schedules sfx

The automatic director cuts on the game's beats: wide while the light is
green, a close-up of the doll's face when it turns, and over the doll's
shoulder while it watches.
"""

import math

import numpy as np

from rlgl.replay import load_replay

from . import audio, camera, hud
from .engine import Engine, Look
from .stage import Stage
from .video import VideoWriter
from .world import register_meshes

FPS = 30


def auto_cameras(r, start=0, end=None, style="drama"):
    """List of (frame, rig) cuts for frames [start, end)."""
    light = r["light"]
    end = len(light) if end is None else end
    cuts = [(start, "broadcast")]
    for f in range(max(start, 1), min(end, len(light))):
        if light[f] != light[f - 1]:
            if light[f] == 1:                                   # red begins
                cuts.append((max(start, f - 6), "doll_face"))
                cuts.append((f + 14, "doll_shoulder"))
            else:                                               # green begins
                cuts.append((f + 4, "broadcast" if (f // 7) % 2 else "low_start"))
    return [c for c in cuts if c[0] < end]


def simple_cameras(r, start=0, end=None, every=2, lead=0.6, min_len=2.5):
    """Plain director: a static wide shot of the whole field, with an occasional cut to
    another angle during a long green light. It is always back on the wide shot `lead`
    seconds before the light turns red, so every agent is in view while the doll turns
    and watches."""
    light = r["light"]
    T = len(light)
    end = T if end is None else end
    alts = ["corner", "overhead", "corner_r", "side"]
    greens, g0 = [], 0                                      # [start, end) of each green phase
    for f in range(1, T):
        if light[f] != light[f - 1]:
            if light[f] == 1:
                greens.append((g0, f))
            else:
                g0 = f
    if light[-1] == 0:
        greens.append((g0, T + int(3 * FPS)))
    cuts, k = [(start, "wide")], 0
    for i, (a, b) in enumerate(greens):
        a2, b2 = max(a + FPS, start), b - int(lead * FPS)    # settle in, leave before red
        if i % every != every - 1 or b2 - a2 < min_len * FPS:
            continue
        cuts.append((a2, alts[k % len(alts)]))
        cuts.append((b2, "wide"))
        k += 1
    return sorted(c for c in cuts if start <= c[0] < end)


def rig(name, t, stage, agent=None):
    if name == "wide":
        return camera.wide(t)
    if name in ("corner", "corner_r"):
        return camera.corner(t, side=-1.0 if name == "corner" else 1.0)
    if name == "broadcast":
        return camera.broadcast(t)
    if name == "doll_face":
        return camera.doll_face(t)
    if name == "doll_shoulder":
        return camera.doll_shoulder(t, side=-1.0)
    if name == "low_start":
        return camera.low_start(t)
    if name == "overhead":
        return camera.overhead(t)
    if name == "orbit":
        return camera.orbit(t)
    if name.startswith("zone"):
        y0, y1 = stage.variant_info.get("ice_band") or (13.0, 17.0)
        if stage.variant_info.get("bridge") and not stage.variant_info.get("ice_band"):
            y0, y1 = 13.0, 17.0
        return camera.zone(y0, y1, t, side=1.0 if name == "zone" else -1.0)
    if name == "chase":
        alive = [i for i in range(stage.n) if stage.status()[i] == 0] or list(range(stage.n))
        i = agent if agent is not None and agent in alive else alive[len(alive) // 2]
        p = stage._lerp("pos", min(stage.f, stage.T - 1))[i]
        return camera.chase(p, t)
    if name == "side":
        st = stage.status()
        ys = [stage._lerp("pos", min(stage.f, stage.T - 1))[i][1] for i in range(stage.n) if st[i] == 0]
        return camera.side_track(float(np.mean(ys)) if ys else 15.0, t)
    raise ValueError(name)


class EpisodeShot:
    def __init__(self, replay, title="", subtitle="", cams="auto", start_frame=0, end_frame=None,
                 max_seconds=None, captions=(), slowmo=(), obs_agent=None, hud_on=True,
                 fade_in=0.4, fade_out=0.4, speed=1.0, music_duck=True, seed=0, tail=1.5,
                 tags=()):
        self.r = load_replay(replay) if isinstance(replay, str) else replay
        self.title, self.subtitle = title, subtitle
        T = len(self.r["t"])
        self.start = start_frame
        self.end = T - 1 + int(tail * FPS) if end_frame is None else end_frame
        self.plain = cams == "simple"
        if cams == "auto":
            self.cams = auto_cameras(self.r, start_frame, self.end)
        elif cams == "simple":
            self.cams = simple_cameras(self.r, start_frame, self.end)
        else:
            self.cams = list(cams)
        self.captions = list(captions)        # (t0, t1, text) in shot seconds
        self.tags = list(tags)                # (t0, t1, text, color) upper-left tags
        self.slowmo = list(slowmo)            # (frame0, frame1, factor)
        self.obs_agent = obs_agent
        self.hud_on = hud_on
        self.fade_in, self.fade_out = fade_in, fade_out
        self.speed = speed
        self.max_seconds = max_seconds
        self.seed = seed

    def _speed_at(self, f):
        for f0, f1, k in self.slowmo:
            if f0 <= f < f1:
                return k
        return self.speed

    def plan(self):
        """Frame index for every video frame."""
        fs, f = [], float(self.start)
        while f < self.end:
            fs.append(f)
            f += self._speed_at(f)
            if self.max_seconds and len(fs) >= self.max_seconds * FPS:
                break
        return fs

    def duration(self):
        return len(self.plan()) / FPS

    def render(self, eng, writer, mixer=None, t0=0.0, progress=None):
        stage = Stage(self.r, seed=self.seed)
        stage.shake = not self.plain
        stage.f = float(self.start)
        # skip events before the start (agents already dead stay dead silently)
        for fr in range(0, self.start + 1):
            for (i, kind, cause) in stage.events.get(fr, ()):
                stage._fire(fr, i, kind, cause)
        stage.fx = type(stage.fx)(self.seed)
        stage.hit_pending = []
        stage.events_fired = []
        H = hud.GameHUD(self.title, self.subtitle, show_obs_agent=self.obs_agent)
        frames = self.plan()
        n = len(frames)
        cut_i = 0
        cut_t0 = 0.0
        prev_light = int(self.r["light"][min(self.start, stage.T - 1)])
        fired = 0
        for k, f in enumerate(frames):
            t = k / FPS
            dt = 1.0 / FPS
            stage.advance(f, dt * min(1.0, self._speed_at(f) * 1.0) if self._speed_at(f) < 1 else dt)
            while cut_i + 1 < len(self.cams) and f >= self.cams[cut_i + 1][0]:
                cut_i += 1
                cut_t0 = t
            name = self.cams[cut_i][1]
            cam = rig(name, t - cut_t0 + 0.0, stage)
            look = Look()
            fade = min(1.0, t / self.fade_in if self.fade_in else 1.0,
                       (n / FPS - t) / self.fade_out if self.fade_out else 1.0)
            look.fade = max(0.0, fade)
            slow = self._speed_at(f) < 0.99
            if slow:
                look.desat = 0.25
                look.aberration = 0.004
            img = eng.render(stage.frame(cam, look, vision_cone=name in ("wide", "corner", "corner_r", "broadcast", "overhead",
                                                                         "orbit", "low_start", "side",
                                                                         "zone", "zone2")))
            ov = hud.blank(eng.W, eng.H) if (eng.W, eng.H) != (1920, 1080) else hud.blank()
            if self.hud_on and (eng.W, eng.H) == (1920, 1080):
                H.draw(stage, ov, alpha=max(0.0, fade))
            for (a, b, text) in self.captions:
                if a <= t < b:
                    al = min(1.0, (t - a) / 0.3, (b - t) / 0.3)
                    hud.caption(ov, text, al * max(0, fade))
            for (a, b, text, color) in self.tags:
                if a <= t < b:
                    al = min(1.0, (t - a) / 0.3, (b - t) / 0.3)
                    hud.lower_tag(ov, text, color, al * max(0, fade), xy=(50, 130))
            if slow:
                hud.lower_tag(ov, "SLOW MOTION", (255, 220, 80), 0.9 * fade, xy=(48, 880), size=28)
            if ov.size != (eng.W, eng.H):
                ov = ov.resize((eng.W, eng.H))
            if (eng.W, eng.H) != (1920, 1080) and self.hud_on:
                small = hud.blank()
                H.draw(stage, small, alpha=max(0.0, fade))
                ov.alpha_composite(small.resize((eng.W, eng.H)))
            writer.write(hud.composite(img, ov))
            # ---------------------------------------------------------- sound
            if mixer is not None:
                now = t0 + t
                lt = stage.light()
                if lt != prev_light and f < stage.T - 1:
                    if lt == 1:
                        mixer.add(SFX["alarm"], now, 0.5)
                        mixer.add(SFX["servo_down"], now, 0.35)
                    else:
                        mixer.add(SFX["chime"], now, 0.35)
                        mixer.add(SFX["servo_up"], now, 0.3)
                    prev_light = lt
                for kind, i, vt, cause in stage.events_fired[fired:]:
                    pan = float(np.clip(stage.r["pos"][min(int(f), stage.T - 1), i, 0] / 8, -1, 1)) * 0.6
                    if kind == "shot":
                        mixer.add(SFX["laser"], now, 0.45, pan)
                        mixer.add(SFX["gun"], now, 0.55, pan)
                    elif kind == "explosion":
                        g = 0.75 if not slow else 0.9
                        mixer.add(SFX["boom"] if not slow else SFX["boom_slow"], now, g, pan)
                        mixer.add(SFX["debris"], now + 0.1, 0.35, pan)
                    elif kind == "finish":
                        mixer.add(SFX["ding"], now, 0.35, pan)
                fired = len(stage.events_fired)
            if progress:
                progress(k, n)
        return n / FPS


def _slow(x, k=0.6):
    idx = np.arange(0, len(x) - 1, k)
    return np.interp(idx, np.arange(len(x)), x)


class _SFX(dict):
    def __missing__(self, key):
        make = {"alarm": audio.red_alarm, "chime": audio.green_chime,
                "servo_down": lambda: audio.servo(0.32, False), "servo_up": lambda: audio.servo(0.32, True),
                "laser": audio.laser_zap, "gun": audio.gunshot, "boom": audio.explosion,
                "boom_slow": lambda: _slow(audio.explosion(), 0.55), "debris": audio.debris_patter,
                "ding": audio.finish_ding, "impact": audio.impact, "whoosh": audio.whoosh,
                "riser": audio.riser}[key]
        self[key] = make()
        return self[key]


SFX = _SFX()


def render_episode_clip(replay_path, out_mp4, title="", subtitle="", size=(1920, 1080), audio_out=None):
    eng = Engine(*size)
    register_meshes(eng)
    shot = EpisodeShot(replay_path, title=title, subtitle=subtitle)
    w = VideoWriter(out_mp4, *size)
    mix = audio.Mixer(shot.duration() + 1) if audio_out else None
    shot.render(eng, w, mix)
    w.close()
    if mix is not None:
        mix.write(audio_out)
    return out_mp4
