"""Pull a visualization of a specific run: one episode clip, or a training timelapse.

Recorded replays live under results_final/seed<S>/... (the final grid, the default) or
results/seed<S>/... (the first grid: pass --results results). Only seed 0 records them:

    base:        seed0/base/replays/ep0001.npz ... ep3000.npz   (first grid: ... ep0800)
    fine-tune:   seed0/<VARIANT>/ft/replays/ep0001.npz ... ep3000.npz
    scratch:     seed0/<VARIANT>/scratch/replays/ep0001.npz ... ep3000.npz
    scripted:    seed0/<VARIANT>/scripted_ep0001.npz

Examples
    # what is there to render?
    python -m cinema.render_run list
    python -m cinema.render_run list --variant ICE-mid

    # one episode: static wide shot with a few cuts (add --cam auto for the cinematic director)
    python -m cinema.render_run clip --variant ICE-mid --mode ft --episode 1 --audio

    # just the interesting part, slow motion on every elimination, as a GIF too
    python -m cinema.render_run clip --variant HIDDEN-ICE-0.9 --mode ft --episode 10 \\
        --start 14 --end 20 --slowmo-kills --gif

    # 4x timelapse of a whole episode from a fixed overhead camera, no HUD
    python -m cinema.render_run clip --variant base --episode 3000 --speed 4 --cam overhead --no-hud

    # training timelapse: the same run at several episodes, back to back
    python -m cinema.render_run timelapse --variant base --episodes 1,100,500,1000,3000 --speed 3
    python -m cinema.render_run timelapse --variant BRIDGE --mode ft --max-seconds 12

    # a fresh greedy episode from the saved Q-tables (any seed, no recording needed)
    python -m cinema.render_run clip --variant T1.0 --mode ft --seed 3 --greedy

Outputs go to results/clips/ unless --out is given. Rendering is offline (moderngl,
headless OpenGL); nothing here touches the experiment's data or learning.
"""

import argparse
import glob
import os
import re
import tempfile

import numpy as np

from rlgl.replay import load_replay

from . import audio, moments
from .clips import FPS, SFX, EpisodeShot
from .engine import Engine
from .video import VideoWriter, mux, to_gif
from .world import register_meshes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results_final")      # the final grid; --results results = first grid
CAMS = ("simple", "auto", "wide", "corner", "corner_r", "broadcast", "overhead", "orbit", "doll_face", "doll_shoulder", "low_start",
        "zone", "zone2", "side", "chase")
MODES = ("ft", "scratch", "scripted", "greedy")


# --------------------------------------------------------------- locating replays
def run_dir(results, seed, variant, mode):
    if variant == "base":
        return os.path.join(results, f"seed{seed}", "base")
    return os.path.join(results, f"seed{seed}", variant, mode)


def replay_path(results, seed, variant, mode, episode):
    if mode == "scripted":
        d = os.path.join(results, f"seed{seed}", variant)
        return os.path.join(d, "scripted_ep0001.npz")
    return os.path.join(run_dir(results, seed, variant, mode), "replays", f"ep{episode:04d}.npz")


def available_episodes(results, seed, variant, mode):
    d = os.path.join(run_dir(results, seed, variant, mode), "replays")
    eps = []
    for p in glob.glob(os.path.join(d, "ep*.npz")):
        m = re.search(r"ep(\d+)\.npz$", p)
        if m:
            eps.append(int(m.group(1)))
    return sorted(eps)


def describe(path):
    r = load_replay(path)
    c = moments.counts(r)
    el = [round(e / FPS, 1) for e in moments.eliminations(r)]
    fmt = lambda d: f"{d['finished']} fin / {d['eliminated']} elim / {d['timeout']} t-out"
    return (f"{len(r['t']) / FPS:5.1f}s  blue {fmt(c['blue'])}  |  orange {fmt(c['orange'])}"
            + (f"  | kills at {el[:8]}{'…' if len(el) > 8 else ''}" if el else ""))


def cmd_list(args):
    pats = [os.path.join(args.results, f"seed{args.seed}", "**", "*.npz")]
    paths = sorted(p for pat in pats for p in glob.glob(pat, recursive=True))
    if args.variant:
        key = os.sep + args.variant + os.sep
        paths = [p for p in paths if key in p]
    if not paths:
        print("no replays found under", os.path.join(args.results, f"seed{args.seed}"))
    for p in paths:
        print(f"{os.path.relpath(p, args.results):48s} {describe(p)}")


# ------------------------------------------------------------------- one shot
def slowmo_ranges(r, start, end, factor=0.25, before=10, after=45):
    """Merged slow-motion windows around every elimination in [start, end)."""
    out = []
    for e in sorted(set(moments.eliminations(r))):
        if not start <= e < end:
            continue
        a, b = e - before, e + after
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b), factor)
        else:
            out.append((a, b, factor))
    return out


def make_shot(path, args, title="", subtitle="", episode=None):
    r = load_replay(path)
    T = len(r["t"])
    start = int(round(args.start * FPS)) if args.start else 0
    end = min(int(round(args.end * FPS)), T - 1) if args.end else None
    end_frame = end if end is not None else T - 1 + int(1.5 * FPS)
    slow = slowmo_ranges(r, start, end_frame, args.slowmo) if args.slowmo_kills else []
    cams = args.cam if args.cam in ("simple", "auto") else [(start, args.cam)]
    tags = []
    speed = f"{args.speed:g}× SPEED" if args.speed != 1 else ""
    if episode is not None:                   # timelapse: name the episode, then keep the speed tag
        tags.append((0.0, 2.5, f"EPISODE {episode}" + (f"  ·  {speed}" if speed else ""), (255, 220, 80)))
        if speed:
            tags.append((2.5, 1e9, speed, (255, 255, 255)))
    elif speed:
        tags.append((0.0, 1e9, speed, (255, 255, 255)))
    return EpisodeShot(r, title=title, subtitle=args.subtitle or subtitle, cams=cams,
                       start_frame=start, end_frame=end, max_seconds=args.max_seconds,
                       slowmo=slow, obs_agent=args.obs_agent, hud_on=not args.no_hud,
                       speed=args.speed, tags=tags)


def default_title(variant, mode, episode, seed):
    """(title, subtitle) for the HUD: short title so it clears the light banner."""
    what = {"ft": "fine-tuning", "scratch": "from scratch", "scripted": "scripted baseline",
            "greedy": "greedy policy"}.get(mode, mode)
    if variant == "base":
        what = "scripted baseline" if mode == "scripted" else (
            "greedy policy" if mode == "greedy" else "base training")
    ep = "" if mode in ("scripted", "greedy") else f" · episode {episode}"
    return variant, f"{what}{ep} · seed {seed}"


def render_shots(shots, out, size, with_audio, gif):
    """Render shots back to back into one MP4 (optionally with sound and a GIF copy)."""
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    eng = Engine(*size)
    register_meshes(eng)
    total = sum(s.duration() for s in shots)
    print(f"rendering {len(shots)} shot(s), {total:.1f} s of video at {size[0]}x{size[1]} -> {out}")
    with tempfile.TemporaryDirectory() as td:
        silent = os.path.join(td, "video.mp4") if with_audio else out
        w = VideoWriter(silent, *size)
        mix = audio.Mixer(total + 0.5) if with_audio else None
        if mix is not None:
            mix.add_bed(audio.music_bed(total + 1, bpm=96, mood="tense"), 0.0, 0.35, 1.0, 2.0)
        t0 = 0.0
        for k, s in enumerate(shots):
            last = [-1]

            def progress(i, n, k=k):
                pct = int(100 * (i + 1) / n)
                if pct // 10 != last[0]:
                    last[0] = pct // 10
                    print(f"  shot {k + 1}/{len(shots)}: {pct:3d}%", flush=True)

            t0 += s.render(eng, w, mix, t0, progress=progress)
        w.close()
        if with_audio:
            wav = os.path.join(td, "audio.wav")
            mix.write(wav)
            mux(silent, wav, out)
    if gif:
        g = os.path.splitext(out)[0] + ".gif"
        to_gif(out, g, fps=10, width=min(480, size[0]))
        print("wrote", g)
    print("wrote", out)
    return out


def resolve(args, episode):
    """Path of the replay to render (recording a greedy episode if asked)."""
    if args.replay:
        return args.replay
    if args.mode == "greedy" or args.greedy:
        from rlgl.render import record_greedy
        tables = (os.path.join(args.results, f"seed{args.seed}", "base") if args.variant == "base"
                  else run_dir(args.results, args.seed, args.variant, args.mode if args.mode != "greedy"
                               else "ft"))
        out = os.path.join(args.results, "clips", f"greedy_{args.variant}_{os.path.basename(tables)}"
                                                  f"_seed{args.seed}.npz")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        return record_greedy(args.results, args.variant, tables, args.seed, out, eps=0.0)
    p = replay_path(args.results, args.seed, args.variant, args.mode, episode)
    if not os.path.exists(p):
        have = available_episodes(args.results, args.seed, args.variant, args.mode)
        raise SystemExit(f"no replay at {p}\nrecorded episodes for this run: {have or 'none'} "
                         f"(try `list`, another --episode, or --greedy)")
    return p


def out_path(args, stem):
    if args.out:
        return args.out
    return os.path.join(args.results, "clips", re.sub(r"[^A-Za-z0-9_.+-]", "_", stem) + ".mp4")


def cmd_clip(args):
    path = resolve(args, args.episode)
    mode = "greedy" if args.greedy else args.mode
    title, sub = default_title(args.variant, mode, args.episode, args.seed)
    shot = make_shot(path, args, title=args.title if args.title is not None else title, subtitle=sub)
    stem = (f"{args.variant}_{mode}_ep{args.episode:04d}_seed{args.seed}" if not args.replay
            else os.path.splitext(os.path.basename(args.replay))[0])
    if args.speed != 1:
        stem += f"_x{args.speed:g}"
    render_shots([shot], out_path(args, stem), args.size, args.audio, args.gif)


def cmd_timelapse(args):
    eps = ([int(e) for e in args.episodes.split(",")] if args.episodes
           else available_episodes(args.results, args.seed, args.variant, args.mode))
    if not eps:
        raise SystemExit("no recorded episodes for this run (try `list`)")
    shots = []
    for e in eps:
        path = resolve(args, e)
        title, sub = default_title(args.variant, args.mode, e, args.seed)
        shots.append(make_shot(path, args, title=args.title if args.title is not None else title,
                               subtitle=sub, episode=e))
    stem = f"timelapse_{args.variant}_{args.mode}_seed{args.seed}_x{args.speed:g}"
    render_shots(shots, out_path(args, stem), args.size, args.audio, args.gif)


# ----------------------------------------------------------------------- CLI
def parse_size(s):
    w, h = s.lower().split("x")
    return int(w), int(h)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m cinema.render_run",
                                 description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, episode=True):
        p.add_argument("--results", default=RESULTS)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--variant", default="base", help="base, CONTROL, T1.0, ICE-mid, BRIDGE, ...")
        p.add_argument("--mode", default="ft", choices=MODES,
                       help="ft / scratch / scripted / greedy (ignored for base except scripted/greedy)")
        if episode:
            p.add_argument("--episode", type=int, default=1)
        p.add_argument("--replay", default=None, help="render this .npz directly")
        p.add_argument("--greedy", action="store_true",
                       help="record a fresh greedy episode from the run's saved Q-tables")
        p.add_argument("--start", type=float, default=0.0, help="start at this sim second")
        p.add_argument("--end", type=float, default=None, help="stop at this sim second")
        p.add_argument("--max-seconds", type=float, default=None, help="cap video length per episode")
        p.add_argument("--speed", type=float, default=1.0, help="playback speed (timelapse > 1)")
        p.add_argument("--slowmo-kills", action="store_true", help="slow motion around eliminations")
        p.add_argument("--slowmo", type=float, default=0.25, help="slow-motion factor")
        p.add_argument("--cam", default="simple", choices=CAMS,
                       help="simple (default): static wide shot, a few cuts during green, always "
                            "wide while the doll turns; auto: cinematic director; or one fixed rig")
        p.add_argument("--no-hud", action="store_true")
        p.add_argument("--obs-agent", type=int, default=None, help="show what agent k observes")
        p.add_argument("--title", default=None)
        p.add_argument("--subtitle", default=None)
        p.add_argument("--size", type=parse_size, default=(1920, 1080), help="e.g. 1280x720")
        p.add_argument("--audio", action="store_true", help="add sound effects + music")
        p.add_argument("--gif", action="store_true", help="also write a GIF next to the MP4")
        p.add_argument("--out", default=None)

    p = sub.add_parser("list", help="list recorded replays with outcomes")
    p.add_argument("--results", default=RESULTS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--variant", default=None)
    p.set_defaults(fn=cmd_list)

    p = sub.add_parser("clip", help="render one episode")
    common(p)
    p.set_defaults(fn=cmd_clip)

    p = sub.add_parser("timelapse", help="several episodes of one run, back to back")
    common(p, episode=False)
    p.add_argument("--episodes", default=None, help="comma list; default: every recorded episode")
    p.set_defaults(fn=cmd_timelapse, speed=3.0)

    args = ap.parse_args(argv)
    if getattr(args, "variant", None) == "base" and getattr(args, "mode", None) in ("ft", "scratch"):
        args.mode = "ft"            # base has one run; the mode name is not used in its path
    args.fn(args)


if __name__ == "__main__":
    main()
