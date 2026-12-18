# Red Light, Green Light: transfer in tabular RL

CS 138 final project: Bradley Abbott, Owen Haber, Kodi Dotterer.

Ten cube agents (5 tabular Q-learning, blue; 5 tabular Dyna-Q, orange) learn to cross a
30 m field while a doll watches. When it turns around, anyone still moving is eliminated.
The agents first train on the base game, then keep learning on a changed game, and we
measure how each algorithm adapts compared with agents that start from scratch.

**The final grid** (`results_final/`, 30 seeds, 3,000 + 3,000 episodes) uses nine maps:

* **Control:** the unchanged game (CONTROL).
* **Reward changes:** the time limit cut to 1.0 × or 1.5 × the scripted policy's time
  (T1.0, T1.5). Running out of time costs −100, and agents see one "behind schedule" bit.
* **Dynamics changes:** an ice band in the middle of the field, braking 0.6 or 0.9, either
  visible to the agents (ICE-mid-0.6, ICE-mid) or hidden from them (HIDDEN-ICE-0.6 / 0.9),
  so that Dyna-Q's old model is wrong there.
* **Geometry changes:** a bridge with a 9 m gap (BRIDGE-wide) or a 3 m gap (BRIDGE).

Each map is run three ways: transfer from the base tables, transfer with Dyna-Q's model
wiped, and from scratch. Every run of a seed sees the same light sequence.

Our questions: does Dyna-Q's model help or hurt after the world changes, and does
transfer beat learning from scratch? The first grid (`results/`, 13 variants, 800 + 800
episodes) is kept for comparison; NOTES sections 3, 7 and 8 explain why it was replaced.

The proposal (`docs/CS138_Project_Proposal.pdf`; the implementation handoff is `docs/HANDOFF_RL_FINAL_PROJ.md`) is the source of truth. Every place we had to
depart from it is listed in **[NOTES.md](NOTES.md)**.

## Quick start

**Not in this repository:** the trained Q-tables and Dyna-Q models (about 13 GB for the first
grid, 18 GB for the final grid), the final grid's per-episode training logs (443 MB) and the
rendered clips. The exam scores, analysis report, figures, cross-exam cache, scripted runs,
recorded replays and the first grid's logs are included, so `rlgl.analyze_final` and
`rlgl.analyze` rerun and recorded episodes render without retraining. Anything that loads tables
(such as `--greedy` clips) needs a training run first. Runs already logged in `results/` are
skipped, so retrain into a fresh results folder. Start with `REPORT_GUIDE.md` for the findings
and `NOTES.md` for design choices and caveats.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt        # experiment + figures
.venv/bin/pip install -r requirements-video.txt                            # optional: 3D renderer
.venv/bin/python -m pytest -q tests                                        # 26 tests
.venv/bin/python run_all.py --seeds 5 --out results_new                   # full grid (~32 min, 10 cores)
.venv/bin/python -m rlgl.analyze                                           # figures + summary.csv
caffeinate -i .venv/bin/python final_grid.py --seeds 30                    # final grid (~16 h, 10 cores)
.venv/bin/python -m rlgl.analyze_final                                     # its report + figures
```

The final grid (`results_final/`, NOTES section 8) replaces the first grid's game with the one
the second pilot chose: matched light, path reward, a time-out penalty with a "behind" bit,
3,000 + 3,000 episodes and frozen exams. It writes to its own folder and leaves `results/` as is.

`run_all.py` resumes from its checkpoints if interrupted. Other options:

* `--pilot` runs the pilot chain from handoff §7 (see NOTES).
* `--variants T1.0,ICE-mid` runs only the variants you list.
* `--episodes_base`, `--episodes_ft`, `--n_plan` and `--workers` override the defaults.

Tested with Python 3.14, numpy 2.5, matplotlib 3.11, Pillow 13, moderngl 5.13 and
imageio-ffmpeg 0.8 on an Apple M5 (macOS).

## Layout

```
rlgl/                     the experiment (numpy only)
  config.py               every constant: physics, variants, agents, protocol, seeds
  doll.py                 light timing, rotation, drifting light means (non-stationary)
  physics.py              actions, drag/thrust, ice, collisions, bridge walls
  env.py                  10-agent environment, rewards, eliminations, noisy observations
  agents.py               state discretisation, Q-learning, Dyna-Q (sample model), scripted
  training.py             episode loop, logs, Q/model tables, checkpoints, replays
  calibrate.py            scripted threshold + T_script calibration
  run_all.py              the grid: base -> fine-tune x 9 (+CONTROL), scratch, scripted
  final_grid.py           the final grid: 9 maps x (transfer, model forgotten, scratch), exams
  analyze_final.py        its report, cross exams and figures (results_final/analysis/)
  analyze.py              metrics, summary.csv, figures 1-8 (--dark for dark theme)
  render.py               greedy-policy GIFs from saved tables
  replay.py               episode recorder (.npz) used by the renderer
cinema/                   offline 3D renderer (moderngl); never touches the experiment
  render_run.py           CLI: render any recorded run as a clip or a training timelapse
  engine.py shaders.py    forward OpenGL pipeline: shadows, MSAA, HDR, bloom, ACES
  world.py meshes.py      arena, doll, trees, agents with faces
  stage.py effects.py     replay playback, lasers, explosions, debris, confetti, dust
  hud.py camera.py        broadcast HUD, observation panel, camera rigs
  clips.py audio.py       shot director + procedural sound effects/music, ffmpeg output
tests/test_env.py         physics, doll timing, collisions, ice, bridge, agents, scripted
results_final/            the final grid (NOTES section 8)
results/                  config.json, seed*/..., summary.csv, figures/, pilot/, pilot_chicane/, clips/
results_v1_straight/      the first grid (9 variants, 400 fine-tune episodes), for comparison
```

## Visualizing a run

The training loop records full replays for seed 0 at fixed episodes. In the final grid
(`results_final/`, the renderer's default):

* base: 1, 25, 100, 250, 500, 1000, 2000 and 3000
* fine-tune: 1, 2, 10, 25, 50, 100, 250, 500, 1000, 2000 and 3000
* scratch: 1, 100, 500, 1500 and 3000
* scripted: one episode per map

The first grid's replays (episodes up to 800, 13 variants) are in `results/`: add
`--results results`. On hidden-ice maps the ice is drawn for the viewer; the agents are not
told they are on it. `cinema/render_run.py` renders any of these:

```bash
.venv/bin/python -m cinema.render_run list --variant ICE-mid               # what exists + outcomes
.venv/bin/python -m cinema.render_run clip --variant ICE-mid --mode ft --episode 1 --audio
.venv/bin/python -m cinema.render_run clip --variant HIDDEN-ICE-0.9 --mode ft --episode 10 \
    --start 14 --end 20 --slowmo-kills --gif                               # just the carnage
.venv/bin/python -m cinema.render_run clip --variant base --episode 3000 --speed 4 --cam overhead
.venv/bin/python -m cinema.render_run timelapse --variant base --episodes 1,100,500,1000,3000
.venv/bin/python -m cinema.render_run clip --variant T1.0 --seed 3 --greedy   # any seed, from tables
```

Options:

* `--cam` picks a camera: `auto` cuts on the light changes; the others are `broadcast`,
  `overhead`, `orbit`, `doll_face`, `doll_shoulder`, `low_start`, `zone`, `side` and
  `chase`.
* `--obs-agent k` shows what agent *k* actually observes.
* `--no-hud` hides the overlay.
* `--size 1280x720` sets the resolution.

Clips go to `results_final/clips/` (or `<--results>/clips/`). Rendering takes roughly real time (about 25 frames per second at 720p on an M5); a 1-minute episode at 1080p takes 1–2 minutes.

## Results: final grid (30 seeds, 3,000 base + 3,000 fine-tune episodes)

Every score is a frozen exam: learning and exploration off, the same fixed light for every
run, 20 episodes every 250 episodes (adaptation: 40 episodes; scripted: 100). Full report:
`results_final/analysis/report.txt`; figures in the same folder; notes in NOTES section 8.
Pairs are tested with a sign-flip permutation test over seeds; * = p < 0.05.

**Base game.** Last three exams: Q-learning 0.69, Dyna-Q 0.61 (difference p 0.06). Only 2
Q-learning seeds end below 0.3 (8 of 30 in the first grid). The scripted agent scores 1.00.

| map | start Q / D | end: transfer Q / D | end: scratch Q / D | adaptation Q / D | seeds recovered Q / D | Dyna − Q, whole phase | Dyna-Q model kept − wiped | scripted |
|---|---|---|---|---|---|---|---|---|
| CONTROL | 0.75 / 0.61 | 0.78 / 0.57 | 0.63 / 0.56 | — | 100% / 100% | −0.15* | +0.08* | 1.00 |
| T1.0 | 0.19 / 0.16 | 0.34 / 0.36 | 0.14 / 0.34 | +0.10* / +0.19* | 57% / 33% | −0.01 | +0.06* | 0.49 |
| T1.5 | 0.61 / 0.58 | 0.67 / 0.58 | 0.55 / 0.50 | −0.01 / +0.01 | 90% / 97% | −0.06 | +0.11* | 1.00 |
| ICE-mid-0.6 | 0.00 / 0.00 | 0.62 / 0.47 | 0.53 / 0.42 | +0.63* / +0.48* | 73% / 63% | −0.07* | +0.04* | 0.80 |
| ICE-mid (0.9) | 0.08 / 0.04 | 0.23 / 0.08 | 0.19 / 0.05 | +0.15* / +0.04* | 23% / 0% | −0.10* | +0.01* | 0.01 |
| HIDDEN-ICE-0.6 | 0.62 / 0.49 | 0.67 / 0.53 | 0.56 / 0.43 | −0.04 / +0.05* | 93% / 90% | −0.08* | +0.09* | 0.80 |
| HIDDEN-ICE-0.9 | 0.05 / 0.07 | 0.24 / 0.10 | 0.20 / 0.06 | +0.20* / +0.04* | 27% / 0% | −0.08* | +0.03* | 0.01 |
| BRIDGE-wide | 0.34 / 0.31 | 0.35 / 0.23 | 0.13 / 0.15 | +0.05 / +0.07* | 37% / 0% | −0.10* | +0.04* | 1.00 |
| BRIDGE | 0.11 / 0.11 | 0.20 / 0.12 | 0.06 / 0.09 | +0.11* / +0.07* | 3% / 0% | −0.05* | −0.00 | 1.00 |

* *start:* the base tables tested on the map, before any fine-tuning. *end:* last three
  exams. *adaptation:* tables trained on the map minus tables trained on CONTROL, both
  tested on the map. *recovered:* exam score back to 90% of the team's own base score
  within 3,000 episodes (the proposal's measure). *model kept − wiped:* Dyna-Q with its
  base model minus the same run with the model emptied, mean over the phase.

**Hypotheses**

* **H3, transfer beats learning from scratch: supported.** Transfer is ahead at the start
  and over the phase on every map (p < 0.001). Dyna-Q from scratch learns much faster than
  Q-learning from scratch (0.25 vs 0.06 on CONTROL at episode 500) and catches up with
  transfer on CONTROL and T1.0 by episode 3,000.
* **H1, Dyna-Q recovers faster after a reward change: not supported.** On T1.0 Dyna-Q gains
  more from the new map (adaptation +0.19 vs +0.10, difference p 0.008), but it starts
  lower and recovers on fewer seeds (33% vs 57%, p 0.03). T1.5 has nothing to learn for
  either learner.
* **H2, Dyna-Q recovers slower after a dynamics or geometry change: the outcome holds, the
  mechanism does not.** Dyna-Q recovers on 0% of seeds on both 0.9 ice maps and BRIDGE-wide
  (Q-learning 23–37%), and Q-learning adapts more on three of the four ice maps. But an
  outdated model is not the cause: keeping Dyna-Q's old model beats wiping it on 8 of 9
  maps and never hurts. The gain is largest where the old experience still fits and
  smallest on the 0.9 ice maps. Q-learning is identical in the kept and wiped runs (agents
  never touch off the bridges), so the comparison is clean. Caveat: wiping the model is
  disruptive in its own right (Dyna-Q drops from 0.61 to 0.45 on CONTROL).
* **Dyna-Q's general deficit.** Dyna-Q is behind on most maps, including the unchanged
  CONTROL game (−0.15), and is caught more (0.43 vs 0.22 on CONTROL, 0.90 vs 0.71 on 0.9
  ice). Its policy is faster and riskier. Our best explanation, not tested directly: the
  state does not record how long the light has been green, so planning replays the switch
  to red as random and pushes toward walking. That costs most where stopping is hard.
* **H4, learners beat the scripted baseline: not supported.** On the same exam the scripted
  agent scores 1.00 on the base game, CONTROL, T1.5 and both bridges, 0.80 on both 0.6 ice
  maps and 0.49 on T1.0. The learners beat it only on the 0.9 ice maps, where its fixed
  braking rule fails (0.01).
* **Bridges.** On BRIDGE-wide, 27% of Q-learning's outer-lane agents cross against 9% of
  Dyna-Q's. On BRIDGE (3 m) at most 5% of outer-lane agents cross for anyone; its scores
  come from the inner lanes. Transferred tables start strafing at their walking values (a
  head start from-scratch runs cannot get; NOTES section 6).

## Earlier results: first grid (30 seeds, 800 base + 800 fine-tune episodes)

Kept for comparison; superseded by the final grid. In this grid the light drifted
differently in every run, agents could not see the clock and a time-out cost nothing, so
the time-limit maps had no learnable signal (NOTES sections 3 and 7).

**Base game.** Final finish rate over the last 100 base episodes:

| | mean | median | quartiles | seeds below 0.2 |
|---|---|---|---|---|
| Q-learning | 0.53 | 0.69 | 0.17–0.78 | 8 of 30 |
| Dyna-Q | 0.57 | 0.64 | 0.45–0.75 | 4 of 30 |

The difference is not significant (paired permutation test p = 0.13). The weak
seeds are the ones where the light drifted toward little green time: all 8 failed
Q-learning seeds have a green share (mean green / (green + red)) of at most 0.46 at the
end, and no other seed does. Final finish rate correlates with green share at +0.83 for both
learners. These teams end up waiting out the clock. The scripted policy finishes 100%.

**Fine-tuning.** Recovery is the median number of episodes until the 25-episode finish rate
reaches 0.9 × that seed's base level; 800 means it did not recover. Recovery uses only the
19 seeds where both teams reach a base level of at least 0.5 (`well_trained` in
`summary.csv`); the number in brackets is how many of those 19 never recovered. Every other
column uses all 30 seeds. The ft and scratch columns are the finish rate over the last 100
of the 800 episodes. "Dyna − Q" is the paired difference in mean finish rate over all 800
fine-tune episodes, with a sign-flip permutation p-value.

| variant | kind | recover Q (DNR) | recover Dyna (DNR) | final Q ft / scratch | final Dyna ft / scratch | Dyna − Q, 800-ep average (p) | scripted |
|---|---|---|---|---|---|---|---|
| CONTROL | control | 91 (0) | 222 (4) | 0.83 / 0.52 | 0.67 / 0.57 | -0.10 (<0.001) | 1.00 |
| T1.0 | reward | 772 (9) | 595 (8) | 0.28 / 0.09 | 0.40 / 0.37 | +0.20 (<0.001) | 0.53 |
| T1.25 | reward | 349 (5) | 239 (4) | 0.42 / 0.12 | 0.48 / 0.43 | +0.18 (<0.001) | 0.99 |
| T1.5 | reward | 190 (4) | 200 (4) | 0.51 / 0.27 | 0.49 / 0.53 | +0.05 (0.07) | 1.00 |
| T3.0 | reward | 124 (0) | 204 (3) | 0.85 / 0.68 | 0.63 / 0.64 | -0.15 (<0.001) | 1.00 |
| ICE-mid-0.5 | dynamics | 419 (2) | 367 (4) | 0.61 / 0.27 | 0.57 / 0.48 | +0.03 (0.07) | 0.81 |
| ICE-mid-0.6 | dynamics | 520 (5) | 591 (9) | 0.70 / 0.21 | 0.56 / 0.40 | +0.03 (0.01) | 0.79 |
| ICE-mid-0.7 | dynamics | 743 (7) | 800 (13) | 0.49 / 0.17 | 0.38 / 0.29 | +0.01 (0.32) | 0.08 |
| ICE-mid | dynamics | 800 (18) | 800 (19) | 0.23 / 0.04 | 0.24 / 0.10 | +0.04 (<0.001) | 0.01 |
| ICE-early | dynamics | 800 (17) | 800 (17) | 0.19 / 0.02 | 0.22 / 0.07 | +0.05 (<0.001) | 0.00 |
| ICE-late | dynamics | 800 (19) | 800 (19) | 0.18 / 0.04 | 0.14 / 0.13 | +0.01 (0.05) | 0.01 |
| BRIDGE-wide | geometry | 800 (18) | 800 (19) | 0.24 / 0.00 | 0.22 / 0.00 | -0.03 (0.004) | 1.00 |
| BRIDGE | geometry | 800 (19) | 800 (19) | 0.09 / 0.00 | 0.09 / 0.00 | +0.00 (0.36) | 1.00 |
| ICE+BRIDGE | both | 800 (19) | 800 (19) | 0.00 / 0.00 | 0.00 / 0.00 | +0.00 (0.004) | 0.00 |

Every number comes from `results/summary.csv`. The figures are in `results/figures/`
(fig 9 is the ice sweep), and `figures_dark/` holds the same figures for slides. The
earlier grids are kept for comparison: `results_v1_straight/` (9 variants, 400 fine-tune
episodes); seeds 0–4 of the current grid reproduce the 5-seed results exactly.

**Why recovery is filtered.** A seed whose base level is near 0 has a target near 0 and
"recovers" at once. Over all 30 seeds this pulled CONTROL's median down to 33 episodes;
on the 19 well-trained seeds it is 91 (Q-learning) and 222 (Dyna-Q). Figures 3 (ticks), 4,
5 and 9 (left) use the same 19 seeds.

**Hypotheses**

* **H1, Dyna-Q recovers faster when only the reward changes.** Supported for tighter
  limits, reversed for looser ones. Dyna-Q's advantage over the 800 episodes is +0.20 at
  T1.0, +0.18 at T1.25, +0.05 at T1.5 (n.s.), −0.10 on CONTROL (2.0×) and −0.15 at T3.0.
  Recovery shows the same crossover (fig 5): Dyna-Q is faster at T1.0 (595 vs 772) and
  T1.25 (239 vs 349), level at T1.5, slower on CONTROL (222 vs 91) and T3.0 (204 vs 124).
  * Mechanism: Dyna-Q's base policy is already faster: on CONTROL its agents finish in
    44 s on average, against 56 s for Q-learning, while the T1.0 limit is 43 s.
  * In the first 25 episodes on T1.0, Dyna-Q finishes 0.21 and Q-learning 0.00, almost
    all timeouts (fig 7). The advantage is carried over from base training more than
    produced by planning after the change.
* **H2, Dyna-Q recovers slower when the dynamics or geometry change.** Partly supported,
  in final level only.
  * On ice 0.6 and 0.7, Q-learning ends higher (0.70 vs 0.56, 0.49 vs 0.38; p < 0.001),
    but the 800-episode averages are equal or slightly favour Dyna-Q. Dyna-Q learns ice
    about as fast early on and then plateaus lower.
  * This plateau also appears on the unchanged CONTROL game (0.83 vs 0.67), so it is not
    specific to the dynamics change.
  * On the hardest ice and on both bridges the two learners are equal.
* **H3, transfer beats learning from scratch.** Supported on every variant except
  ICE+BRIDGE (both 0); transfer has the higher 800-episode average on 26–30 of 30 seeds
  per variant (18–19 on T1.0). Q-learning transfer also *ends* higher than scratch
  everywhere. For Dyna-Q, scratch catches up by episode 800 on the time limits and
  CONTROL (differences not significant); the 5-seed hint of negative transfer on T1.5 and
  T3.0 did not hold up.
* **H4, learners beat the scripted baseline.** Rejected on the base game, the time limits
  and both bridges (scripted 99–100%, 53% at T1.0). Reversed on slippery ice: at 0.7,
  learners 0.38–0.49 vs scripted 0.08; at 0.9, 0.23–0.24 vs 0.01; ICE-early, 0.19–0.22
  vs 0.00.
* **Bridges and learnability.** No seed of either learner learned a bridge from scratch
  (0.00 on all 30 seeds), and in greedy episodes from the final fine-tuned tables no
  outer-lane agent crossed BRIDGE-wide on any seed. The inner lanes account for all of
  the 0.22–0.24.
* **Light drift is a major confound.** The proposal's random walk on light durations gives
  every run its own light conditions, and they predict final finish rate on every map the
  learners can finish (r = +0.5 to +0.9). The two Q-learning teams that fall to 0 on CONTROL
  (seeds 0 and 14) have the two lowest green shares. Both teams always share a game, so
  Dyna − Q comparisons are paired and fair. Comparisons between maps, and transfer vs
  scratch, use different light draws (T1.5: 12 of 30 harsh fine-tune runs, 6 of 30 scratch;
  ICE-mid-0.6: 2 and 7), so treat moderate gaps there with caution. See NOTES section 3.

## Wall-clock

* Final grid: 16.75 h for 30 seeds on a 10-core Apple M5 (9 workers).
* `rlgl.analyze_final`: about 2 min the first time (cross exams), then about 15 s.

* First grid: about 6.5 min per seed on a 10-core Apple M5 (9 workers); 30 seeds ran
  overnight in about 8 hours.
* `rlgl.analyze`: about 15 s.
* Unit tests: about 1 s.
