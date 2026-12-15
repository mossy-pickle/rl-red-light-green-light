"""Non-simulation segments: title cards, text cards, figure cards, thumbnail grids.

Each slide has .duration and .frame(t) -> (H, W, 3) uint8, plus optional
.cues = [(t, sfx_name, gain)] for the sound track.
"""

import math

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from . import hud
from .hud import font, text_w

W, H = 1920, 1080
ACCENT = (255, 70, 90)


def ease(u):
    u = min(max(u, 0.0), 1.0)
    return 1 - (1 - u) ** 3


def backdrop(img, blur=14, dim=0.35):
    """Blurred, darkened still used behind cards."""
    im = Image.fromarray(img) if isinstance(img, np.ndarray) else img
    im = im.resize((W, H)).filter(ImageFilter.GaussianBlur(blur))
    im = ImageEnhance.Brightness(im).enhance(dim)
    return im.convert("RGBA")


def _fade(t, dur, a=0.5, b=0.5):
    return max(0.0, min(1.0, t / a if a else 1, (dur - t) / b if b else 1))


class Slide:
    duration = 4.0
    cues = ()

    def frame(self, t):
        raise NotImplementedError


class TitleCard(Slide):
    def __init__(self, bg, title, subtitle="", names="", course="", duration=7.0):
        self.bg = backdrop(bg, 10, 0.45)
        self.title, self.subtitle, self.names, self.course = title, subtitle, names, course
        self.duration = duration
        self.cues = [(0.0, "impact", 0.8)]

    def frame(self, t):
        im = self.bg.copy()
        d = ImageDraw.Draw(im)
        a = _fade(t, self.duration, 0.6, 0.8)
        u = ease(t / 1.2)
        f = font(int(118 + 10 * (1 - u)), "heavy")
        y = 380 - 20 * (1 - u)
        # red/green split title
        parts = self.title.split("|")
        cols = [(255, 75, 85), (60, 225, 120)] if len(parts) == 2 else [(255, 255, 255)]
        tw = sum(text_w(d, p, f) for p in parts) + 30 * (len(parts) - 1)
        x = W / 2 - tw / 2
        for p, c in zip(parts, cols):
            hud.shadow_text(im, (x, y), p, f, fill=c, anchor="lm", alpha=int(255 * a), shadow=12)
            x += text_w(d, p, f) + 30
        d = ImageDraw.Draw(im)
        a2 = a * ease((t - 0.8) / 0.8)
        if self.subtitle:
            for k, line in enumerate(self.subtitle.split("\n")):
                hud.shadow_text(im, (W / 2, 500 + k * 54), line, font(40, "medium"),
                                anchor="mm", alpha=int(255 * a2))
        a3 = a * ease((t - 1.6) / 0.8)
        if self.names:
            d.line((W / 2 - 260, 640, W / 2 + 260, 640), fill=(255, 255, 255, int(120 * a3)), width=2)
            hud.shadow_text(im, (W / 2, 690), self.names, font(36, "demi"), anchor="mm", alpha=int(255 * a3))
        if self.course:
            hud.shadow_text(im, (W / 2, 745), self.course, font(28, "medium"), fill=(200, 200, 210),
                            anchor="mm", alpha=int(255 * a3))
        return np.asarray(im.convert("RGB"))


class TextCard(Slide):
    """Heading + bullets revealed one by one. bullets: list of str or (str, color)."""

    def __init__(self, bg, heading, bullets, duration=8.0, kicker="", reveal=1.1, size=40):
        self.bg = backdrop(bg, 16, 0.28)
        self.heading, self.bullets, self.kicker = heading, bullets, kicker
        self.duration, self.reveal, self.size = duration, reveal, size
        self.cues = [(0.0, "whoosh", 0.35)]

    def frame(self, t):
        im = self.bg.copy()
        d = ImageDraw.Draw(im)
        a = _fade(t, self.duration, 0.4, 0.5)
        if self.kicker:
            hud.shadow_text(im, (160, 150), self.kicker.upper(), font(28, "bold"), fill=ACCENT,
                            alpha=int(255 * a))
        hud.shadow_text(im, (160, 190), self.heading, font(66, "heavy"), alpha=int(255 * a))
        d.rectangle((160, 288, 160 + int(220 * ease(t / 0.8)), 294), fill=ACCENT + (int(255 * a),))
        y = 350
        for k, b in enumerate(self.bullets):
            text, col = (b, (240, 240, 245)) if isinstance(b, str) else b
            u = ease((t - 0.5 - k * self.reveal) / 0.5)
            if u <= 0:
                continue
            x = 160 + 30 * (1 - u)
            al = int(255 * a * u)
            d.ellipse((x, y + 14, x + 14, y + 28), fill=ACCENT + (al,))
            lines = text.split("\n")
            for j, line in enumerate(lines):
                d.text((x + 40, y + j * (self.size + 10)), line, font=font(self.size, "medium"),
                       fill=tuple(col) + (al,))
            y += len(lines) * (self.size + 10) + 26
        return np.asarray(im.convert("RGB"))


class FigureCard(Slide):
    """A figure (PNG) with a heading and timed callouts; slow Ken Burns zoom."""

    def __init__(self, png, heading, callouts=(), duration=10.0, kicker="", zoom=(1.0, 1.06),
                 focus=(0.5, 0.5), bg_color=(13, 16, 23), box=(110, 175, 1810, 900)):
        self.fig = Image.open(png).convert("RGB")
        self.heading, self.callouts, self.kicker = heading, list(callouts), kicker
        self.duration, self.zoom, self.focus = duration, zoom, focus
        self.bg_color, self.box = bg_color, box
        self.cues = [(0.0, "whoosh", 0.3)]
        bw, bh = box[2] - box[0], box[3] - box[1]
        s = min(bw / self.fig.width, bh / self.fig.height)
        self.base = self.fig.resize((int(self.fig.width * s), int(self.fig.height * s)), Image.LANCZOS)

    def frame(self, t):
        im = Image.new("RGBA", (W, H), self.bg_color + (255,))
        a = _fade(t, self.duration, 0.45, 0.5)
        z = self.zoom[0] + (self.zoom[1] - self.zoom[0]) * (t / self.duration)
        fw, fh = self.base.size
        zw, zh = int(fw * z), int(fh * z)
        fig = self.base.resize((zw, zh), Image.BILINEAR)
        cx = self.box[0] + (self.box[2] - self.box[0]) / 2
        cy = self.box[1] + (self.box[3] - self.box[1]) / 2
        ox = int(cx - zw * self.focus[0] - (fw / 2 - fw * self.focus[0]))
        oy = int(cy - zh * self.focus[1] - (fh / 2 - fh * self.focus[1]))
        u = ease(t / 0.7)
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        layer.paste(fig, (ox, oy + int(25 * (1 - u))))
        im.alpha_composite(Image.blend(Image.new("RGBA", (W, H), self.bg_color + (255,)), layer, 1.0)
                           if False else layer)
        if self.kicker:
            hud.shadow_text(im, (110, 52), self.kicker.upper(), font(26, "bold"), fill=ACCENT)
        hud.shadow_text(im, (110, 88), self.heading, font(50, "heavy"))
        for (t0, t1, text) in self.callouts:
            if t0 <= t < t1:
                al = min(1.0, (t - t0) / 0.3, (t1 - t) / 0.3)
                hud.caption(im, text, al, y=H - 28, size=34)
        out = np.asarray(im.convert("RGB")).astype(np.float32) * a
        return out.astype(np.uint8)


class ThumbGrid(Slide):
    """Labelled thumbnails popping in (e.g. the 9 variants)."""

    def __init__(self, bg, heading, thumbs, labels, sublabels=(), cols=5, duration=8.0, kicker=""):
        self.bg = backdrop(bg, 16, 0.25)
        self.heading, self.kicker = heading, kicker
        self.labels, self.sublabels = labels, list(sublabels) or [""] * len(labels)
        self.cols = cols
        self.duration = duration
        rows = math.ceil(len(thumbs) / cols)
        self.tw = int((W - 220 - (cols - 1) * 26) / cols)
        self.th = int(self.tw * 9 / 16)
        self.thumbs = [Image.fromarray(t).resize((self.tw, self.th), Image.LANCZOS) for t in thumbs]
        self.top = 300 if rows <= 2 else 250
        self.cues = [(0.0, "whoosh", 0.3)]

    def frame(self, t):
        im = self.bg.copy()
        d = ImageDraw.Draw(im)
        a = _fade(t, self.duration, 0.4, 0.5)
        if self.kicker:
            hud.shadow_text(im, (110, 70), self.kicker.upper(), font(28, "bold"), fill=ACCENT,
                            alpha=int(255 * a))
        hud.shadow_text(im, (110, 108), self.heading, font(58, "heavy"), alpha=int(255 * a))
        for k, th in enumerate(self.thumbs):
            u = ease((t - 0.4 - k * 0.18) / 0.4)
            if u <= 0:
                continue
            r, c = divmod(k, self.cols)
            x = 110 + c * (self.tw + 26)
            y = self.top + r * (self.th + 120) + int(30 * (1 - u))
            al = int(255 * a * u)
            mask = Image.new("L", th.size, 0)
            ImageDraw.Draw(mask).rounded_rectangle((0, 0, th.width, th.height), 16, fill=al)
            im.paste(th, (x, y), mask)
            d.rounded_rectangle((x, y, x + self.tw, y + self.th), 16, outline=(255, 255, 255, al // 3),
                                width=2)
            d.text((x + 6, y + self.th + 12), self.labels[k], font=font(30, "bold"),
                   fill=(255, 255, 255, al))
            if self.sublabels[k]:
                d.text((x + 6, y + self.th + 50), self.sublabels[k], font=font(22, "medium"),
                       fill=(200, 200, 210, al))
        return np.asarray(im.convert("RGB"))


class StillShot(Slide):
    """A pre-rendered RGB frame sequence or a single image held with zoom."""

    def __init__(self, img, duration=3.0, caption="", zoom=(1.0, 1.04)):
        self.img = Image.fromarray(img)
        self.duration, self.caption, self.zoom = duration, caption, zoom

    def frame(self, t):
        z = self.zoom[0] + (self.zoom[1] - self.zoom[0]) * t / self.duration
        w, h = int(W * z), int(H * z)
        im = self.img.resize((w, h), Image.BILINEAR).crop(((w - W) // 2, (h - H) // 2,
                                                           (w - W) // 2 + W, (h - H) // 2 + H))
        im = im.convert("RGBA")
        if self.caption:
            hud.caption(im, self.caption, _fade(t, self.duration, 0.3, 0.3))
        a = _fade(t, self.duration, 0.4, 0.4)
        return (np.asarray(im.convert("RGB")).astype(np.float32) * a).astype(np.uint8)
