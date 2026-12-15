"""Metrics and figures from results/ (handoff section 9).

    python -m rlgl.analyze                 # -> results/summary.csv, results/figures/*.png
    python -m rlgl.analyze --dark          # dark-themed copies for the video (figures_dark/)

Metrics per (seed, variant, team, mode in {ft, scratch}):
  episodes_to_recover  first episode whose trailing 25-episode finish rate is
                       >= 0.9 * F_base[seed, team]  (NaN = did not recover in the fine-tune budget)
  immediate_drop       finish rate over the first 25 episodes
  final_level          finish rate over the last 100 episodes
  cause_*              elimination-cause fractions over the first 100 episodes
  model_error          Dyna only: mean model error over the first 100 episodes
  well_trained         1 if BOTH teams of this seed reach F_base >= WELL_TRAINED

Recovery figures (fig 3 ticks, fig 4, fig 5, fig 9 left) use only well-trained seeds: a seed
whose F_base is near 0 has a target near 0 and "recovers" at once, which would pull the
medians down. Every other metric and figure uses all seeds.
"""

import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from .config import GRID_VARIANTS, VARIANTS, config_from_dict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEAMS = ("blue", "orange")
TEAM_LABEL = {"blue": "Q-learning", "orange": "Dyna-Q"}
COLORS = {"blue": "#2f6fe4", "orange": "#ff8a1f", "scripted": "#888888", "scratch": "#000000"}
VAR_NAMES = [v.name for v in VARIANTS]
GRID_NAMES = [v.name for v in GRID_VARIANTS]
KIND = {v.name: v.kind for v in GRID_VARIANTS}
MAX_EP = 800        # fine-tune budget; set from config.json in main(); DNR is plotted here
WELL_TRAINED = 0.5  # base level both teams of a seed must reach to count in recovery figures


# ------------------------------------------------------------------ loading
def _read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        t = r["team"]
        d = out.setdefault(t, {k: [] for k in r if k != "team"})
        for k, v in r.items():
            if k != "team":
                d[k].append(float(v) if v not in ("", "nan") else np.nan)
    return {t: {k: np.asarray(v) for k, v in d.items()} for t, d in out.items()}


def load(results):
    meta = json.load(open(os.path.join(results, "config.json")))
    seeds = sorted(int(d[4:]) for d in os.listdir(results)
                   if d.startswith("seed") and os.path.isdir(os.path.join(results, d)))
    data = {"meta": meta, "seeds": seeds, "base": {}, "ft": {}, "scratch": {}, "scripted": {}}
    for s in seeds:
        sd = os.path.join(results, f"seed{s}")
        p = os.path.join(sd, "base", "log.csv")
        if os.path.exists(p):
            data["base"][s] = _read(p)
        for v in ["base"] + GRID_NAMES:
            for mode in ("ft", "scratch"):
                p = os.path.join(sd, v, mode, "log.csv")
                if v != "base" and os.path.exists(p):
                    data[mode][(s, v)] = _read(p)
            p = os.path.join(sd, v, "scripted.csv")
            if os.path.exists(p):
                data["scripted"][(s, v)] = _read(p)["scripted"]
    return data


# ------------------------------------------------------------------ metrics
def trailing(x, w=25):
    c = np.cumsum(np.r_[0.0, x])
    out = np.full(len(x), np.nan)
    out[w - 1:] = (c[w:] - c[:-w]) / w
    return out


def smooth(x, w=25):
    """Centred-ish running mean with partial windows at the ends (for plots)."""
    k = np.ones(w) / w
    num = np.convolve(np.nan_to_num(x), k, "same")
    den = np.convolve(np.ones_like(x), k, "same")
    return num / den


def f_base(data, s, team, last=100):
    return float(np.mean(data["base"][s][team]["finish_rate"][-last:]))


def recover_episode(fr, target, w=25):
    ma = trailing(fr, w)
    hit = np.where(ma >= target - 1e-12)[0]
    return float(hit[0] + 1) if len(hit) else np.nan


def metrics(data, frac=0.9, w=25):
    rows = []
    runs = [(mode, s, v, logs) for mode in ("ft", "scratch")
            for (s, v), logs in sorted(data[mode].items())]
    well = {s: int(all(f_base(data, s, t) >= WELL_TRAINED for t in TEAMS)) for s in data["base"]}
    for mode, s, v, logs in runs:
        for team in TEAMS:
            L = logs[team]
            fb = f_base(data, s, team)
            fr = L["finish_rate"]
            first = slice(0, 100)
            moved = np.nanmean(L["elim_moved_on_red"][first])
            bumped = np.nanmean(L["elim_bumped"][first])
            tout = np.nanmean(L["elim_timeout"][first])
            me = L["model_error"]
            rows.append(dict(
                seed=s, variant=v, kind=KIND.get(v, ""), team=team, algo=TEAM_LABEL[team], mode=mode,
                F_base=fb, target=frac * fb, episodes_to_recover=recover_episode(fr, frac * fb, w),
                immediate_drop=float(np.mean(fr[:w])), final_level=float(np.mean(fr[-100:])),
                auc=float(np.mean(fr)),
                cause_moved_on_red=moved, cause_bumped=bumped, cause_timeout=tout,
                cause_finished=float(np.mean(fr[first])),
                model_error_first100=float(np.nanmean(me[first])) if np.isfinite(me).any() else np.nan,
                model_error_last100=float(np.nanmean(me[-100:])) if np.isfinite(me).any() else np.nan,
                mean_finish_time=float(np.nanmean(L["mean_finish_time"])) if np.isfinite(
                    L["mean_finish_time"]).any() else np.nan,
                well_trained=well.get(s, 0)))
    for (s, v), L in sorted(data["scripted"].items()):
        rows.append(dict(seed=s, variant=v, kind=KIND.get(v, "base"), team="scripted",
                         algo="scripted", mode="scripted", final_level=float(np.mean(L["finish_rate"])),
                         immediate_drop=float(np.mean(L["finish_rate"][:w])),
                         mean_finish_time=float(np.nanmean(L["mean_finish_time"]))))
    return rows


def write_summary(rows, path):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def table(rows, variant, team, mode, key):
    return np.array([r[key] for r in rows if r["variant"] == variant and r["team"] == team
                     and r["mode"] == mode], float)


def well_seeds(rows):
    return sorted({r["seed"] for r in rows if r.get("well_trained") == 1})


def rec_table(rows, variant, team, mode):
    """episodes_to_recover over well-trained seeds only (see module docstring)."""
    return np.array([r["episodes_to_recover"] for r in rows if r["variant"] == variant
                     and r["team"] == team and r["mode"] == mode and r.get("well_trained") == 1], float)


def well_note(rows):
    return f"{len(well_seeds(rows))} seeds where both learners reach base level ≥ {WELL_TRAINED:g}"


def paired(rows, variant, team, key):
    """ft - scratch, paired by seed."""
    a = {r["seed"]: r[key] for r in rows if r["variant"] == variant and r["team"] == team
         and r["mode"] == "ft"}
    b = {r["seed"]: r[key] for r in rows if r["variant"] == variant and r["team"] == team
         and r["mode"] == "scratch"}
    return np.array([a[s] - b[s] for s in sorted(set(a) & set(b))], float)


# ------------------------------------------------------------------- styles
def set_style(dark):
    plt.rcdefaults()
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False})
    if dark:
        plt.rcParams.update({
            "figure.facecolor": "#0d1017", "axes.facecolor": "#0d1017", "savefig.facecolor": "#0d1017",
            "text.color": "#e8e8ec", "axes.labelcolor": "#e8e8ec", "xtick.color": "#c8c8d0",
            "ytick.color": "#c8c8d0", "axes.edgecolor": "#888", "grid.color": "#666",
            "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13})
        COLORS["scratch"] = "#e8e8ec"
        COLORS["scripted"] = "#aaaaaa"
    else:
        COLORS["scratch"] = "#000000"
        COLORS["scripted"] = "#888888"


# ------------------------------------------------------------------ figures
def fig1_field(out, meta):
    fig, ax = plt.subplots(figsize=(5.2, 8.0))
    ax.add_patch(Rectangle((-8, 0), 16, 30, fc="#efe3c8", ec="k", lw=1.2))
    for (y0, y1), lab in (((3, 9), "ICE-early"), ((12, 18), "ICE-mid (brake 0.5-0.9)"),
                          ((21, 27), "ICE-late")):
        ax.add_patch(Rectangle((-8, y0), 16, y1 - y0, fc="#a9d8f5", ec="#5aa9d6", alpha=0.55, hatch="//"))
        ax.text(7.6, (y0 + y1) / 2, lab, ha="right", va="center", fontsize=9, color="#1d5f86")
    for x0, x1 in ((-8, -1.5), (1.5, 8)):
        ax.add_patch(Rectangle((x0, 14), x1 - x0, 2, fc="#8a8a8a", ec="k", lw=0.8, alpha=0.6, hatch=".."))
    for x0, x1, y0, y1 in meta["config"]["physics"].get("chicane", ()):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#444", ec="k", lw=0.8))
    if meta["config"]["physics"].get("chicane"):
        ax.text(-7.6, 8.3, "chicane wall (all games)", fontsize=8, color="#222")
    for x0, x1 in ((-8, -4.5), (4.5, 8)):
        ax.add_patch(Rectangle((x0, 14), x1 - x0, 2, fc="none", ec="#555", lw=1.0, ls="--"))
    ax.annotate("BRIDGE gap |x| ≤ 1.5\n(BRIDGE-wide, dashed: |x| ≤ 4.5)", (0, 15), (0, 19.8),
                ha="center", fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.plot([-8, 8], [0, 0], color="w", lw=3)
    ax.plot([-8, 8], [0, 0], color="k", lw=0.8, ls="--")
    ax.plot([-8, 8], [30, 30], color="k", lw=5)
    ax.text(0, 30.6, "finish (y = 30)", ha="center", fontsize=9)
    ax.text(0, -1.3, "start (y = 0)", ha="center", fontsize=9)
    ax.add_patch(Circle((0, 32.5), 0.9, fc="#d62728", ec="k"))
    ax.text(1.3, 32.5, "doll", va="center", fontsize=9)
    xs = np.linspace(-6.75, 6.75, 10)
    for i, x in enumerate(xs):
        ax.add_patch(Rectangle((x - 0.5, 0.0), 1, 1, fc=COLORS["blue" if i % 2 == 0 else "orange"],
                               ec="k", lw=0.6))
    ax.set_xlim(-9, 9)
    ax.set_ylim(-2.5, 34)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y (toward the doll)")
    ax.set_title("Field: 16 × 30, 10 agents (blue = Q, orange = Dyna-Q)\n"
                 "dark walls = chicane (base map); grey dotted = BRIDGE variant", fontsize=10)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_field.png"))
    plt.close(fig)


def _band(ax, x, Y, color, label, ls="-", lw=1.8, alpha=0.18):
    m, sd = np.nanmean(Y, 0), np.nanstd(Y, 0)
    ax.plot(x, m, color=color, ls=ls, lw=lw, label=label)
    ax.fill_between(x, m - sd, m + sd, color=color, alpha=alpha, lw=0)


def fig2_base(out, data):
    seeds = sorted(data["base"])
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True,
                               gridspec_kw=dict(height_ratios=(2.2, 1)))
    x = None
    for team in TEAMS:
        Y = np.array([smooth(data["base"][s][team]["finish_rate"]) for s in seeds])
        x = np.arange(1, Y.shape[1] + 1)
        _band(a, x, Y, COLORS[team], TEAM_LABEL[team])
    sc = [np.mean(data["scripted"][(s, "base")]["finish_rate"]) for s in seeds
          if (s, "base") in data["scripted"]]
    if sc:
        a.axhspan(np.mean(sc) - np.std(sc), np.mean(sc) + np.std(sc), color=COLORS["scripted"], alpha=0.2)
        a.axhline(np.mean(sc), color=COLORS["scripted"], ls="--", lw=1.4, label="scripted baseline")
    a.set_ylabel("finish rate (25-ep mean)")
    a.set_ylim(-0.02, 1.02)
    a.set_title(f"Base training, mean ± std over {len(seeds)} seeds")
    a.legend(loc="upper left")
    for key, lab, c in (("mu_green", "μ green", "#2ca02c"), ("mu_red", "μ red", "#d62728")):
        Y = np.array([data["base"][s]["blue"][key] for s in seeds])
        for yy in Y:
            b.plot(x, yy, color=c, lw=0.6, alpha=0.35)
        b.plot(x, Y.mean(0), color=c, lw=2, label=lab)
    b.set_ylabel("mean light\nduration (s)")
    b.set_xlabel("episode")
    b.legend(loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_base_training.png"))
    plt.close(fig)


def fig3_grid(out, data, rows):
    seeds = data["seeds"]
    ncol = 3
    nrow = int(np.ceil(len(VAR_NAMES) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 3.15 * nrow + 0.5), sharex=True, sharey=True)
    for ax in axes.ravel()[len(VAR_NAMES):]:
        ax.set_visible(False)
    for ax, v in zip(axes.ravel(), VAR_NAMES):
        for team in TEAMS:
            for mode, ls in (("ft", "-"), ("scratch", ":")):
                Y = np.array([smooth(data[mode][(s, v)][team]["finish_rate"]) for s in seeds
                              if (s, v) in data[mode]])
                if len(Y) == 0:
                    continue
                x = np.arange(1, Y.shape[1] + 1)
                lab = f"{TEAM_LABEL[team]} {'transfer' if mode == 'ft' else 'scratch'}"
                if mode == "ft":
                    _band(ax, x, Y, COLORS[team], lab, alpha=0.12)
                else:
                    ax.plot(x, Y.mean(0), color=COLORS[team], ls=ls, lw=1.6, label=lab)
            tgt = np.mean([0.9 * f_base(data, s, team) for s in seeds if s in data["base"]])
            ax.axhline(tgt, color=COLORS[team], ls="--", lw=0.9, alpha=0.8)
            rec = rec_table(rows, v, team, "ft")
            if np.isfinite(rec).any():
                ax.plot([np.nanmedian(rec)] * 2, [0.0, 0.08], color=COLORS[team], lw=3)
        sc = [np.mean(data["scripted"][(s, v)]["finish_rate"]) for s in seeds if (s, v) in data["scripted"]]
        if sc:
            ax.axhline(np.mean(sc), color=COLORS["scripted"], ls="--", lw=1.0)
        ax.set_title(f"{v}  ({KIND[v]})")
        ax.set_ylim(-0.02, 1.02)
    for k, ax in enumerate(axes.ravel()[:len(VAR_NAMES)]):
        if k + ncol >= len(VAR_NAMES):
            ax.set_xlabel("fine-tune episode")
            ax.xaxis.set_tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel("finish rate")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("Fine-tuning (solid, ± std) vs from scratch (dotted); dashed = 0.9 × F_base; "
                 f"grey = scripted; ticks = median recovery ({well_note(rows)})", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(os.path.join(out, "fig3_finetune_grid.png"))
    plt.close(fig)


def _iqr_bars(ax, xs, vals, color, hatch=None, width=0.2, label=None, max_ep=None, alpha=1.0):
    max_ep = max_ep or MAX_EP
    for x, v in zip(xs, vals):
        n = len(v)
        ok = v[np.isfinite(v)]
        dnr = n - len(ok)
        filled = np.where(np.isfinite(v), v, max_ep)       # DNR plotted at the cap
        med = np.median(filled) if n else np.nan
        lo, hi = (np.percentile(filled, 25), np.percentile(filled, 75)) if n else (np.nan, np.nan)
        ax.bar(x, med, width, color=color if not hatch else "none", edgecolor=color, hatch=hatch,
               lw=1.4, label=label, alpha=alpha)
        ax.errorbar(x, med, yerr=[[med - lo], [hi - med]], color="k" if not plt.rcParams[
            "figure.facecolor"] == "#0d1017" else "#ddd", capsize=3, lw=1)
        if dnr:
            ax.text(x, max(hi, med) + 6, str(dnr), ha="center", fontsize=8, va="bottom",
                    color=color, fontweight="bold")
        label = None


def fig4_recovery(out, rows, names=None, fname="fig4_recovery_bars.png", title=None):
    names = names or GRID_NAMES
    fig, ax = plt.subplots(figsize=(17, 5.2))
    x = np.arange(len(names))
    for k, (team, mode) in enumerate((("blue", "ft"), ("orange", "ft"), ("blue", "scratch"),
                                      ("orange", "scratch"))):
        vals = [rec_table(rows, v, team, mode) for v in names]
        _iqr_bars(ax, x + (k - 1.5) * 0.2, vals, COLORS[team], hatch=None if mode == "ft" else "///",
                  label=f"{TEAM_LABEL[team]} {'transfer' if mode == 'ft' else 'scratch'}",
                  alpha=1.0 if mode == "ft" else 0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v}\n({KIND[v]})" for v in names], fontsize=9)
    ax.set_ylabel("episodes to recover (median, IQR)")
    ax.set_ylim(0, MAX_EP * 1.125)
    ax.axhline(MAX_EP, color="gray", lw=0.8, ls=":")
    ax.text(len(names) - 0.45, MAX_EP * 1.07, f"{MAX_EP} = did not recover; small numbers = seeds "
            f"(of {len(well_seeds(rows))}) that never recovered",
            ha="right", fontsize=8, color="gray")
    ax.set_title(title or "Episodes until the 25-episode finish rate reaches 0.9 × base-game level "
                 f"({well_note(rows)})")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, fname))
    plt.close(fig)


def fig5_time(out, rows):
    mults = (("T1.0", 1.0), ("T1.25", 1.25), ("T1.5", 1.5), ("CONTROL", 2.0), ("T3.0", 3.0))
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for team in TEAMS:
        for mode, ls, mk in (("ft", "-", "o"), ("scratch", ":", "s")):
            med, lo, hi = [], [], []
            for v, m in mults:
                r = rec_table(rows, v, team, mode)
                r = np.where(np.isfinite(r), r, MAX_EP)
                med.append(np.median(r))
                lo.append(np.percentile(r, 25))
                hi.append(np.percentile(r, 75))
            xs = [m for _, m in mults]
            ax.plot(xs, med, ls=ls, marker=mk, color=COLORS[team],
                    label=f"{TEAM_LABEL[team]} {'transfer' if mode == 'ft' else 'scratch'}")
            ax.fill_between(xs, lo, hi, color=COLORS[team], alpha=0.1 if mode == "ft" else 0.04)
    ax.set_xscale("log")
    ax.set_xticks([1, 1.25, 1.5, 2, 3])
    ax.set_xticklabels(["1.0", "1.25", "1.5", "2.0\n(base)", "3.0"])
    ax.set_xlabel("time limit (× T_script)")
    ax.set_ylabel(f"episodes to recover ({MAX_EP} = DNR)")
    ax.set_title(f"Time-limit sweep ({len(well_seeds(rows))} well-trained seeds; median, IQR)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig5_time_sweep.png"))
    plt.close(fig)


def fig6_model_error(out, data):
    seeds = data["seeds"]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    cols = {"ICE-mid": "#1f9bd6", "BRIDGE": "#8c564b", "T1.5": "#9467bd", "CONTROL": "#7f7f7f",
            "ICE+BRIDGE": "#17becf"}
    for v in ("CONTROL", "T1.5", "ICE-mid", "BRIDGE", "ICE+BRIDGE"):
        Y = np.array([smooth(data["ft"][(s, v)]["orange"]["model_error"], 15) for s in seeds
                      if (s, v) in data["ft"]])
        if len(Y) == 0:
            continue
        x = np.arange(1, Y.shape[1] + 1)
        _band(ax, x, Y, cols[v], v, lw=2.0 if v != "CONTROL" else 1.2, alpha=0.12)
    ax.set_xlabel("fine-tune episode")
    ax.set_ylabel("|planning target − real target|")
    ax.set_title("Dyna-Q model error during fine-tuning")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig6_model_error.png"))
    plt.close(fig)


def fig7_causes(out, rows):
    names = GRID_NAMES
    fig, ax = plt.subplots(figsize=(17, 4.8))
    parts = (("cause_finished", "finished", "#2ca02c"), ("cause_moved_on_red", "moved on red", "#d62728"),
             ("cause_bumped", "bumped", "#9467bd"), ("cause_timeout", "timeout", "#7f7f7f"))
    x = np.arange(len(names))
    for k, team in enumerate(TEAMS):
        bottom = np.zeros(len(names))
        for key, lab, c in parts:
            h = np.array([np.nanmean(table(rows, v, team, "ft", key)) for v in names])
            ax.bar(x + (k - 0.5) * 0.38, h, 0.36, bottom=bottom, color=c, edgecolor=COLORS[team], lw=1.6,
                   label=lab if k == 0 else None)
            bottom += np.nan_to_num(h)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v}\nQ | Dyna" for v in names], fontsize=9)
    ax.set_ylabel("fraction of agents, first 100 fine-tune episodes")
    ax.set_ylim(0, 1.05)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=lab) for _, lab, c in parts], ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.17), frameon=False)
    ax.set_title("How agents ended their episodes (left bar Q-learning, right bar Dyna-Q)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig7_elim_cause.png"))
    plt.close(fig)


def fig8_transfer(out, rows):
    """Extra: transfer advantage = AUC(ft) - AUC(scratch) per variant (H3)."""
    names = GRID_NAMES
    fig, ax = plt.subplots(figsize=(17, 4.4))
    x = np.arange(len(names))
    for k, team in enumerate(TEAMS):
        d = [paired(rows, v, team, "auc") for v in names]
        m = [np.mean(v) for v in d]
        s = [np.std(v) for v in d]
        ax.bar(x + (k - 0.5) * 0.38, m, 0.36, yerr=s, color=COLORS[team], capsize=3,
               label=TEAM_LABEL[team],
               error_kw=dict(ecolor="#ddd" if plt.rcParams["figure.facecolor"] == "#0d1017" else "k"))
    ax.axhline(0, color="gray", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("mean finish rate: transfer − scratch")
    ax.set_title(f"Transfer advantage over {MAX_EP} episodes (> 0: positive transfer, < 0: negative)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig8_transfer_gain.png"))
    plt.close(fig)


def fig9_ice(out, rows, meta):
    """Ice slipperiness sweep (middle band): recovery and final level vs BRAKE factor."""
    vs = {k: v for k, v in meta["variants"].items()
          if k in GRID_NAMES and v.get("ice_band") and not v.get("bridge")
          and tuple(v["ice_band"]) == (12.0, 18.0)}
    if len(vs) < 2:
        return
    names = sorted(vs, key=lambda k: vs[k]["ice_brake"])
    xs = [vs[k]["ice_brake"] for k in names]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4))
    for team in TEAMS:
        for mode, ls, mk in (("ft", "-", "o"), ("scratch", ":", "s")):
            lab = f"{TEAM_LABEL[team]} {'transfer' if mode == 'ft' else 'scratch'}"
            rec = [rec_table(rows, v, team, mode) for v in names]
            rec = [np.where(np.isfinite(r), r, MAX_EP) for r in rec]
            a.plot(xs, [np.median(r) for r in rec], ls=ls, marker=mk, color=COLORS[team], label=lab)
            fin = [table(rows, v, team, mode, "final_level") for v in names]
            m = [np.nanmean(f) for f in fin]
            sd = [np.nanstd(f) for f in fin]
            b.errorbar(xs, m, yerr=sd, ls=ls, marker=mk, color=COLORS[team], capsize=3, label=lab)
    sc = [np.nanmean(table(rows, v, "scripted", "scripted", "final_level")) for v in names]
    b.plot(xs, sc, ls="--", marker="^", color=COLORS["scripted"], label="scripted")
    for ax in (a, b):
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{x:g}\n({n})" for x, n in zip(xs, names)], fontsize=8)
        ax.set_xlabel("ice BRAKE factor (higher = more slippery)")
    a.set_ylabel(f"episodes to recover (median, {MAX_EP} = DNR)")
    a.set_title(f"Recovery vs slipperiness ({len(well_seeds(rows))} well-trained seeds)")
    b.set_ylabel("finish rate, last 100 episodes")
    b.set_ylim(-0.02, 1.02)
    b.set_title("Final level vs slipperiness")
    b.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig9_ice_sweep.png"))
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--dark", action="store_true")
    args = ap.parse_args(argv)
    data = load(args.results)
    global MAX_EP
    MAX_EP = int(data["meta"]["config"]["protocol"]["episodes_ft"])
    rows = metrics(data)
    write_summary(rows, os.path.join(args.results, "summary.csv"))
    set_style(args.dark)
    out = os.path.join(args.results, "figures_dark" if args.dark else "figures")
    os.makedirs(out, exist_ok=True)
    fig1_field(out, data["meta"])
    fig2_base(out, data)
    fig3_grid(out, data, rows)
    fig4_recovery(out, rows)
    fig5_time(out, rows)
    fig6_model_error(out, data)
    fig7_causes(out, rows)
    fig8_transfer(out, rows)
    fig9_ice(out, rows, data["meta"])
    print(f"wrote {out} and summary.csv ({len(rows)} rows)")
    return data, rows


if __name__ == "__main__":
    main()
