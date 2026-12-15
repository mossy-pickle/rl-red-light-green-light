"""2D overlays drawn with PIL and alpha-composited onto rendered frames.

Everything is drawn at 1920x1080 coordinates and scaled if the frame differs.
"""

import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

_AVENIR = "/System/Library/Fonts/Avenir Next.ttc"
_AVENIR_C = "/System/Library/Fonts/Avenir Next Condensed.ttc"
_FACES = {"bold": 0, "demi": 2, "medium": 5, "regular": 7, "heavy": 8, "light": 10}
_cache = {}

BLUE = (66, 133, 255)
ORANGE = (255, 140, 30)
RED = (235, 40, 45)
GREEN = (40, 210, 110)
WHITE = (245, 245, 245)
GRAY = (150, 150, 155)
TEAM_RGB = (BLUE, ORANGE)


def font(size, weight="demi", condensed=False):
    key = (size, weight, condensed)
    if key not in _cache:
        path = _AVENIR_C if condensed else _AVENIR
        try:
            _cache[key] = ImageFont.truetype(path, size, index=_FACES[weight])
        except Exception:
            import matplotlib
            dv = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf",
                              "DejaVuSans-Bold.ttf" if weight in ("bold", "heavy", "demi")
                              else "DejaVuSans.ttf")
            _cache[key] = ImageFont.truetype(dv, size)
    return _cache[key]


def composite(frame, overlay):
    """frame (H,W,3) uint8, overlay PIL RGBA same size -> new uint8 array."""
    base = Image.fromarray(frame).convert("RGBA")
    base.alpha_composite(overlay)
    return np.asarray(base.convert("RGB"))


def blank(w=1920, h=1080):
    return Image.new("RGBA", (w, h), (0, 0, 0, 0))


def text_w(d, s, f):
    b = d.textbbox((0, 0), s, font=f)
    return b[2] - b[0]


def shadow_text(img, xy, s, f, fill=WHITE, anchor="la", shadow=6, alpha=255, stroke=0):
    """Text with a soft drop shadow (blurred on a small crop, not the full frame)."""
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = d.textbbox(xy, s, font=f, anchor=anchor, stroke_width=stroke)
    pad = shadow * 2 + 4
    w, h = int(x1 - x0) + 2 * pad, int(y1 - y0) + 2 * pad
    layer = Image.new("RGBA", (max(w, 1), max(h, 1)), (0, 0, 0, 0))
    ImageDraw.Draw(layer).text((xy[0] - x0 + pad + 2, xy[1] - y0 + pad + 3), s, font=f,
                               fill=(0, 0, 0, int(alpha * 0.8)), anchor=anchor, stroke_width=stroke)
    layer = layer.filter(ImageFilter.GaussianBlur(shadow / 2))
    img.alpha_composite(layer, (int(x0) - pad, int(y0) - pad))
    d.text(xy, s, font=f, fill=tuple(fill[:3]) + (alpha,), anchor=anchor, stroke_width=stroke,
           stroke_fill=(0, 0, 0, alpha))


def glow_box(img, box, radius, color, blur=14):
    """Soft coloured glow behind a rounded box (blurred on a crop)."""
    x0, y0, x1, y1 = [int(v) for v in box]
    pad = blur * 3
    layer = Image.new("RGBA", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), (0, 0, 0, 0))
    ImageDraw.Draw(layer).rounded_rectangle((pad, pad, pad + x1 - x0, pad + y1 - y0), radius,
                                            fill=color)
    img.alpha_composite(layer.filter(ImageFilter.GaussianBlur(blur)), (x0 - pad, y0 - pad))


def panel(img, box, radius=18, fill=(12, 14, 20, 170), outline=None):
    d = ImageDraw.Draw(img)
    d.rounded_rectangle(box, radius, fill=fill, outline=outline, width=2 if outline else 0)


# ------------------------------------------------------------- game HUD
class GameHUD:
    """Draws the in-game overlay for a Stage at its current moment."""

    def __init__(self, title="", subtitle="", show_obs_agent=None, compact=False):
        self.title = title
        self.subtitle = subtitle
        self.obs_agent = show_obs_agent
        self.compact = compact
        self.feed = []              # (text, color, t0)
        self._seen = 0

    def _ingest(self, stage, team_names):
        new = stage.events_fired[self._seen:]
        self._seen = len(stage.events_fired)
        for kind, i, t, cause in new:
            if kind == "shot":
                why = {"moved_on_red": "moved on red", "bumped": "got bumped"}.get(cause, "moved")
                self.feed.append((f"{team_names[stage.team[i]]} #{i // 2 + 1}  ELIMINATED - {why}",
                                  RED, t))
            elif kind == "finish":
                self.feed.append((f"{team_names[stage.team[i]]} #{i // 2 + 1}  crossed the line",
                                  GREEN, t))

    def draw(self, stage, img=None, alpha=1.0, team_names=("Q-learning", "Dyna-Q")):
        img = img or blank()
        self._ingest(stage, team_names)
        a = int(255 * alpha)
        d = ImageDraw.Draw(img)
        yaw = stage.yaw(min(stage.f, stage.T - 1))
        watching = yaw < 90
        light = stage.light()

        # ---- light banner (top centre)
        red = light == 1
        col = RED if red else GREEN
        label = "RED LIGHT" if red else "GREEN LIGHT"
        f = font(46, "heavy")
        w = text_w(d, label, f) + 90
        x0 = 960 - w // 2
        glow_box(img, (x0 - 8, 22, x0 + w + 8, 104), 40, col + (int(110 * alpha),))
        d.rounded_rectangle((x0, 30, x0 + w, 96), 33, fill=(15, 15, 18, int(215 * alpha)),
                            outline=col + (a,), width=4)
        d.ellipse((x0 + 22, 47, x0 + 54, 79), fill=col + (a,))
        d.text((x0 + 70, 63), label, font=f, fill=WHITE + (a,), anchor="lm")
        # doll yaw gauge under the banner
        self._gauge(img, 960, 152, yaw, watching, alpha)

        # ---- title (top left)
        if self.title:
            shadow_text(img, (48, 34), self.title, font(40, "bold"), alpha=a)
        if self.subtitle:
            shadow_text(img, (50, 84), self.subtitle, font(27, "medium"), fill=(220, 220, 225), alpha=a)

        # ---- clock (top right)
        t = stage.time()
        lim = stage.meta["max_steps"] * stage.dt
        s = f"{t:5.1f}s"
        shadow_text(img, (1872, 30), s, font(48, "bold"), anchor="ra", alpha=a)
        shadow_text(img, (1872, 88), f"time limit {lim:.0f}s", font(22, "medium"),
                    fill=(210, 210, 215), anchor="ra", alpha=a)
        bx0, bx1 = 1632, 1872
        d.rounded_rectangle((bx0, 122, bx1, 132), 5, fill=(255, 255, 255, int(60 * alpha)))
        frac = min(1.0, t / lim)
        d.rounded_rectangle((bx0, 122, bx0 + max(10, int((bx1 - bx0) * frac)), 132), 5,
                            fill=((255, 90, 70) if frac > 0.8 else (255, 255, 255)) + (a,))

        # ---- team boards (bottom left)
        st = stage.status()
        y0 = 1080 - 150
        panel(img, (36, y0 - 16, 520, 1080 - 30), fill=(10, 12, 18, int(170 * alpha)))
        for t_i, name in enumerate(team_names):
            yy = y0 + t_i * 52
            idx = [i for i in range(stage.n) if stage.team[i] == t_i]
            d.text((60, yy + 16), name, font=font(28, "bold"), fill=TEAM_RGB[t_i] + (a,), anchor="lm")
            for k, i in enumerate(idx):
                cx = 270 + k * 46
                box = (cx - 17, yy - 1, cx + 17, yy + 33)
                if i in stage.dead_at:
                    d.rounded_rectangle(box, 6, fill=(60, 60, 64, a))
                    d.line((cx - 9, yy + 7, cx + 9, yy + 25), fill=RED + (a,), width=4)
                    d.line((cx - 9, yy + 25, cx + 9, yy + 7), fill=RED + (a,), width=4)
                elif i in stage.finished_at:
                    d.rounded_rectangle(box, 6, fill=TEAM_RGB[t_i] + (a,))
                    d.line((cx - 9, yy + 17, cx - 2, yy + 25, cx + 10, yy + 8), fill=WHITE + (a,),
                           width=4)
                else:
                    d.rounded_rectangle(box, 6, fill=TEAM_RGB[t_i] + (int(a * 0.45),),
                                        outline=TEAM_RGB[t_i] + (a,), width=3)

        # ---- kill feed (right)
        now = stage.video_t
        self.feed = [e for e in self.feed if now - e[2] < 4.0]
        for k, (msg, c, t0) in enumerate(self.feed[-6:]):
            fade = min(1.0, (4.0 - (now - t0)) / 0.6) * min(1.0, (now - t0) / 0.15)
            yy = 220 + k * 50
            fnt = font(24, "demi")
            w = text_w(d, msg, fnt) + 36
            panel(img, (1880 - w, yy, 1880, yy + 40), radius=10,
                  fill=(10, 10, 14, int(170 * fade * alpha)))
            d.rectangle((1880 - w, yy, 1880 - w + 6, yy + 40), fill=c + (int(255 * fade * alpha),))
            d.text((1880 - 16, yy + 20), msg, font=fnt, fill=WHITE + (int(255 * fade * alpha),),
                   anchor="rm")

        if self.obs_agent is not None:
            self._obs_panel(img, stage, self.obs_agent, alpha)
        return img

    def _gauge(self, img, cx, cy, yaw, watching, alpha):
        d = ImageDraw.Draw(img)
        a = int(255 * alpha)
        r = 38
        d.pieslice((cx - r, cy - r, cx + r, cy + r), 180, 270, fill=(235, 40, 45, int(120 * alpha)))
        d.pieslice((cx - r, cy - r, cx + r, cy + r), 270, 360, fill=(40, 210, 110, int(120 * alpha)))
        d.arc((cx - r, cy - r, cx + r, cy + r), 180, 360, fill=WHITE + (a,), width=3)
        ang = math.radians(180 + yaw)
        d.line((cx, cy, cx + r * math.cos(ang), cy + r * math.sin(ang)), fill=WHITE + (a,), width=5)
        d.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), fill=WHITE + (a,))
        d.text((cx, cy + 16), f"doll yaw {yaw:5.0f}\N{DEGREE SIGN}", font=font(20, "demi"),
               fill=WHITE + (a,), anchor="mt")

    def _obs_panel(self, img, stage, i, alpha):
        """What agent i actually sees: noisy yaw and time since the doll moved."""
        d = ImageDraw.Draw(img)
        a = int(255 * alpha)
        fi = min(int(stage.f), stage.T - 1)
        yo = float(stage.r["yaw_obs"][fi, i])
        since = float(stage.r["since"][fi])
        x0, y0 = 1460, 1080 - 250
        panel(img, (x0, y0, 1884, 1080 - 30), fill=(10, 12, 18, int(185 * alpha)),
              outline=TEAM_RGB[stage.team[i]] + (a,))
        d.text((x0 + 22, y0 + 18), f"WHAT AGENT #{i // 2 + 1} SEES", font=font(24, "bold"),
               fill=TEAM_RGB[stage.team[i]] + (a,))
        d.text((x0 + 22, y0 + 58), "noisy doll yaw (σ = 10\N{DEGREE SIGN})", font=font(21, "medium"),
               fill=(210, 210, 215, a))
        bx0, bx1, by = x0 + 22, 1860, y0 + 98
        d.rounded_rectangle((bx0, by, bx1, by + 16), 8, fill=(255, 255, 255, int(40 * alpha)))
        mid = bx0 + (bx1 - bx0) * 0.5
        d.line((mid, by - 6, mid, by + 22), fill=(255, 255, 255, int(140 * alpha)), width=2)
        if not math.isnan(yo):
            px = bx0 + (bx1 - bx0) * yo / 180
            tx = bx0 + (bx1 - bx0) * stage.yaw() / 180
            d.ellipse((tx - 7, by + 1, tx + 7, by + 15), outline=WHITE + (a,), width=2)
            d.ellipse((px - 9, by - 1, px + 9, by + 17), fill=(255, 220, 60, a))
            d.text((bx1, by + 26), f"sees {yo:5.0f}\N{DEGREE SIGN}  (true {stage.yaw():.0f}\N{DEGREE SIGN})",
                   font=font(20, "demi"), fill=WHITE + (a,), anchor="ra")
        d.text((x0 + 22, by + 58), "time since doll moved", font=font(21, "medium"),
               fill=(210, 210, 215, a))
        frac = min(since / 5.0, 1.0)
        d.rounded_rectangle((bx0, by + 92, bx1, by + 108), 8, fill=(255, 255, 255, int(40 * alpha)))
        d.rounded_rectangle((bx0, by + 92, bx0 + max(16, int((bx1 - bx0) * frac)), by + 108), 8,
                            fill=(120, 200, 255, a))
        d.text((bx1, by + 116), f"{since:4.1f}s", font=font(20, "demi"), fill=WHITE + (a,), anchor="ra")


# --------------------------------------------------------------- captions
def caption(img, text, alpha=1.0, y=1080 - 70, size=34):
    """Lower-third subtitle with a dark backing bar."""
    if not text or alpha <= 0:
        return img
    d = ImageDraw.Draw(img)
    f = font(size, "demi")
    lines = text.split("\n")
    widths = [text_w(d, l, f) for l in lines]
    h = len(lines) * (size + 12) + 22
    w = max(widths) + 60
    x0 = 960 - w // 2
    y0 = y - h
    panel(img, (x0, y0, x0 + w, y0 + h), radius=14, fill=(8, 8, 12, int(175 * alpha)))
    for k, l in enumerate(lines):
        d.text((960, y0 + 14 + k * (size + 12)), l, font=f, fill=WHITE + (int(255 * alpha),),
               anchor="ma")
    return img


def lower_tag(img, text, color=WHITE, alpha=1.0, xy=(60, 160), size=30):
    shadow_text(img, xy, text, font(size, "bold"), fill=color, alpha=int(255 * alpha))
    return img
