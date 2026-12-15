"""Render a greedy episode from saved tables to GIF (handoff section 9, item 8).

    python -m rlgl.render                    # base, ICE-mid, BRIDGE for seed 0
    python -m rlgl.render --variant BRIDGE --tables results/seed0/BRIDGE/ft --out bridge.gif

Uses the 3D cinema renderer when moderngl is installed (requirements-video.txt),
otherwise a lightweight matplotlib top-down view (numpy/matplotlib/pillow only).
"""

import argparse
import json
import os

import numpy as np

from .config import BASE, VARIANT_BY_NAME, config_from_dict
from .replay import Recorder, load_replay
from .training import load_tables, make_env, make_team_agents, run_episode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def record_greedy(results, variant_name, tables_dir, seed=0, out_npz=None, eps=0.0, tag="gif"):
    meta = json.load(open(os.path.join(results, "config.json")))
    cfg = config_from_dict(meta["config"])
    v = BASE if variant_name == "base" else VARIANT_BY_NAME[variant_name]
    env = make_env(cfg, v, meta["T_script"], seed, f"{tag}-{variant_name}")
    agents = make_team_agents(cfg, seed, v)
    load_tables(agents, tables_dir, with_model=False)
    env.recorder = Recorder(label=f"greedy {variant_name}", episode=0, eps=eps, seed=seed,
                            team_names=["blue", "orange"])
    run_episode(env, agents, eps, learn=False)
    out_npz = out_npz or os.path.join(tables_dir, f"greedy_{variant_name}.npz")
    env.recorder.save(out_npz)
    return out_npz


def gif_matplotlib(replay_path, out_gif, stride=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    r = load_replay(replay_path)
    m = r["meta"]
    frames = []
    for f in range(0, len(r["t"]), stride):
        fig, ax = plt.subplots(figsize=(3.2, 5.6), dpi=80)
        ax.add_patch(plt.Rectangle((-8, 0), 16, 30, fc="#efe3c8"))
        if m.get("ice_band"):
            y0, y1 = m["ice_band"]
            ax.add_patch(plt.Rectangle((-8, y0), 16, y1 - y0, fc="#a9d8f5"))
        walls = m.get("walls") or ([(-8, -1.5, 14, 16), (1.5, 8, 14, 16)] if m.get("bridge") else [])
        for x0, x1, y0, y1 in walls:
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#888"))
        ax.plot([-8, 8], [30, 30], "k", lw=4)
        watching = r["yaw"][f] < 90
        ax.add_patch(plt.Circle((0, 32.5), 1.0, fc="#d62728" if watching else "#2ca02c"))
        for i in range(m["n"]):
            st = r["status"][f, i]
            if st == 1:
                continue
            c = "#777" if st == 2 else ("#2f6fe4" if m["team"][i] == 0 else "#ff8a1f")
            x, y, _ = r["pos"][f, i]
            ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, fc=c, ec="k", lw=0.5))
        ax.set_xlim(-9, 9)
        ax.set_ylim(-1, 34)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{m['variant']}  t={r['t'][f]:.1f}s", fontsize=8)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=1000 * stride // 30,
                   loop=0)


def gif_cinema(replay_path, out_gif, title):
    import tempfile
    from cinema.clips import render_episode_clip
    from cinema.video import to_gif
    with tempfile.TemporaryDirectory() as td:
        mp4 = os.path.join(td, "clip.mp4")
        render_episode_clip(replay_path, mp4, title=title, size=(1280, 720))
        to_gif(mp4, out_gif, fps=10, width=480, speed=2.0)   # 2x: GIFs stay small
        mp4_keep = out_gif.replace(".gif", ".mp4")
        os.replace(mp4, mp4_keep)


def make_gif(replay_path, out_gif, title=""):
    try:
        import moderngl  # noqa: F401
        gif_cinema(replay_path, out_gif, title)
    except ImportError:
        gif_matplotlib(replay_path, out_gif)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--tables", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    gif_dir = os.path.join(args.results, "gifs")
    os.makedirs(gif_dir, exist_ok=True)
    sd = os.path.join(args.results, f"seed{args.seed}")
    jobs = [(args.variant, args.tables, args.out)] if args.variant else [
        ("base", os.path.join(sd, "base"), None),
        ("ICE-mid", os.path.join(sd, "ICE-mid", "ft"), None),
        ("BRIDGE", os.path.join(sd, "BRIDGE", "ft"), None)]
    for v, tables, out in jobs:
        npz = record_greedy(args.results, v, tables, args.seed,
                            os.path.join(gif_dir, f"greedy_{v}.npz"))
        out = out or os.path.join(gif_dir, f"greedy_{v}.gif")
        make_gif(npz, out, title=f"{v}: greedy policy after training")
        print("wrote", out)


if __name__ == "__main__":
    main()
