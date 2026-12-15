# HANDOFF: Red Light Green Light — Q-learning vs Dyna-Q transfer experiment

**Course:** CS-138 Reinforcement Learning, final project
**Team:** Bradley Abbott, Owen Haber, Kodi Dotterer
**Source of truth:** `CS138_Project_Proposal_2.pdf` (the approved proposal). Where this document and the proposal disagree, the proposal wins unless the item is explicitly marked as a *decision point* below.
**Scope of the book:** Sutton & Barto 2nd ed., Chapters 1–8 only. Tabular methods only. No neural nets, no policy gradient, no RL libraries.

---

## 0. TL;DR for the implementing agent

Build a small 3D (rendered) / 2D (physics) Red Light Green Light simulator with 10 cube agents, train two populations of tabular agents on it (5 Q-learning, 5 Dyna-Q), save their tables, then fine-tune the saved tables on 9 modified versions of the game and measure how many episodes each algorithm needs to recover. Also train from scratch on each variant as a control. Produce the figures listed in §9. Everything must be reproducible from one `python run_all.py --seeds 5` and seeded.

There is **existing code** (`rlgl_env.py`, `rlgl_train.py`) that implements a close predecessor of this environment. Reuse its physics, renderer, and agent classes; the proposal changes the observation, the action set, and the light-timing model. Read §3 for exactly what to keep and what to change.

---

## 1. Research question and hypotheses (from the proposal)

**Main question.** When a tabular agent trained on Red Light Green Light is dropped into a modified version of the game and allowed to keep learning, does a model-based learner (Dyna-Q) recover faster or slower than a model-free one (Q-learning), and does the answer depend on what kind of change was made?

**H1.** Dyna-Q recovers faster on variants that change only the reward structure (time limit), because its model stays correct and planning spreads the new values quickly.
**H2.** Dyna-Q recovers slower on variants that change the dynamics (ice) or geometry (bridge), because its model replays transitions that are no longer true, n planning updates per real update.
**H3.** Both transferred agents recover faster than agents trained from scratch on the variant (positive transfer). If a transferred agent is slower than from-scratch, that is negative transfer and must be reported.
**H4.** Both learners beat the fixed scripted baseline on the base game by the end of training, and the gap widens as the doll's timing drifts.

Success criterion from the proposal: learning agents consistently beat the scripted agent on the base game and the variants. If there is no clear difference between the two algorithms, or the difference does not depend on the type of change, that is a negative result for the main hypothesis and must still be reported.

---

## 2. Environment specification

### 2.1 Field and agents
- Field 30 (y, forward) × 16 (x) units. Start line y = 0, finish line y = 30. Side walls at x = ±8. Agents cannot move behind y = 0.
- 10 cube agents, size 1.0, 5 per team. Team 0 (blue) = Q-learning, team 1 (orange) = Dyna-Q. Spawn evenly spaced in x on the start line. **Make sure spawn spacing ≥ 1.2 units** — the old code spawned cubes 0.89 apart, so they overlapped and were pushed at t = 0.
- A doll stands at (0, 32.5). It rotates about the vertical axis. Yaw = 180° means facing away (green); yaw = 0° means facing the field (red).

### 2.2 Physics (per step, dt = 1/30 s)
- Gravity −15, ground at z = 0.5. (Jump exists in the env for completeness but is **not** in the learner action set; see §4.)
- Ground drag: horizontal velocity × (1 − drag·dt), drag = 5/s.
- Agent–agent collisions: sphere push-apart with momentum exchange along the contact normal (already in the existing code). Collisions are the only interaction between agents. **No shove action.** Remove or disable `SHOVE` from the existing env.
- Forward acceleration and top speed depend on the action (see §4).

### 2.3 Light cycle and the doll
- GREEN duration ~ U[g_lo, g_hi], RED duration ~ U[r_lo, r_hi]. **Initial** ranges: green [2, 5] s, red [1.5, 4] s.
- When RED begins, the doll rotates from 180° to 0° at constant rate over 0.3 s (turn_rate = π/0.3 rad/s). When GREEN begins it rotates back the same way.
- **Elimination rule:** while the doll's *true* yaw < 90° (facing the field) and the agent's speed ‖v‖ > 0.1, the agent is eliminated. Note: because the doll takes 0.3 s to turn, the first ~0.15 s of a red light is still safe (yaw still > 90°). This is the only "grace" — there is no separate grace parameter anymore.
- Reaching y ≥ 30 finishes the agent (removed from the field, cannot be bumped).
- Episode ends when every agent is finished or eliminated, or at the time limit.

### 2.4 Non-stationary light timing (proposal §3.2)
- Keep per-episode means `mu_green`, `mu_red`. Initialize to the midpoints (3.5 s, 2.75 s).
- At the start of every episode: `mu += N(0, 0.05²)`, then clip to [1, 6].
- Sample each light duration from U[mu − w, mu + w] with the original half-widths (w_green = 1.5, w_red = 1.25), clipped to [0.5, 8].
- The drift uses the environment RNG and is **shared across all agents in an episode** (they play the same game). Log `mu_green`, `mu_red` per episode so the drift can be plotted.
- Decision point: the proposal's σ = 0.05 per episode gives a total drift of ~0.05·√800 ≈ 1.4 s over base training, which is meaningful. Do not change σ without flagging it.

### 2.5 Partial observability (proposal §3.2–3.3)
- Agents **never** receive the light state. Remove `light` from the observation vector entirely.
- Each agent receives `yaw_obs = true_yaw + N(0, σ²)`, σ = 10°, sampled independently per agent per step from the agent's own RNG.
- Each agent receives `time_since_doll_moved`: seconds since the doll's true yaw last changed. Reset to 0 whenever the doll is mid-rotation. This is the agent's only memory feature.
- Also in the raw observation: own (x, y, vx, vy), nearest-teammate (dx, dy). The learner does not use the teammate offset in the tabular state (see §5), but log it in case it's needed.

### 2.6 Variants
Every variant is a constructor argument on the env, so one class serves all runs. Base game = all variant args at their defaults.

| ID | Variant | What changes | Type |
|---|---|---|---|
| base | — | — | — |
| T1.0 | time limit 1.0× | `max_time = 1.0 × T_script` | reward-only |
| T1.25 | time limit 1.25× | `max_time = 1.25 × T_script` | reward-only |
| T1.5 | time limit 1.5× | `max_time = 1.5 × T_script` | reward-only |
| T3.0 | time limit 3.0× | `max_time = 3.0 × T_script` | reward-only |
| ICE-mid | ice band y ∈ [12, 18] | inside the band: drag = 1, BRAKE factor = 0.9 (see §4) | dynamics |
| ICE-early | ice band y ∈ [3, 9] | same | dynamics |
| ICE-late | ice band y ∈ [21, 27] | same | dynamics |
| BRIDGE | walls at y ∈ [14, 16] for |x| > 1.5 | 3-unit gap at x = 0; agents must strafe to the center | geometry |
| ICE+BRIDGE | ICE-mid and BRIDGE together | — | both |

That is 9 variants + base, matching the proposal's "9 variants." **Base time limit is 2.0 × T_script**, where `T_script` = the scripted agent's median finish time over 200 episodes on the base game at the *initial* light distribution (no drift). Compute it once, store it in `config.json`, and derive every `max_time` from it.

- Ice band: when an agent's y is inside the band, apply the ice drag and brake factor instead of the normal ones. The agent's observation includes a `surface` flag (0 normal, 1 ice) read from its current cell. In the base game the flag is always 0.
- Bridge: implement as additional wall segments in the collision code. An agent hitting a bridge wall is stopped (velocity component zeroed), not eliminated.

### 2.7 Rendering
Keep the existing matplotlib 3D renderer. Color: blue = team 0, orange = team 1, gray = eliminated, doll red when true yaw < 90° else green, black bar = finish. Add ice band as a light-blue floor patch and bridge walls as gray boxes. Render is only for GIFs; training must run headless.

---

## 3. Existing code: what to keep and what to change

Files attached: `rlgl_env.py`, `rlgl_train.py`. They implement the pre-proposal version (light flag visible, shove action, action mask). Treat them as a starting point, not a spec.

**Keep as-is:**
- Physics integration, ground contact, side walls, push-apart collisions.
- `_draw_box` and the renderer structure.
- `QAgent` and `DynaQAgent` classes (sample model, random tie-break). `DynaQAgent` must keep the `sample_model` flag; the sample model is the one used in all experiments.
- The `BRAKE` action semantics (multiply horizontal velocity by a factor each grounded step; never reverses).

**Remove:**
- `SHOVE` action, `_shove_target`, `shove_*` params, `last_shoved_by`, shove bonus.
- `light` and `time_in_light` from the observation. Replace with `yaw_obs` and `time_since_doll_moved`.
- `doll_watching` computed from a timer. Replace with `true_yaw < 90°`.
- The **action mask** in `QAgent.act()` that forces NOOP while watched. The proposal removes it (agents can't see the light, so they can't be masked). See §7 for the consequences.
- `JUMP`, `STRAFE`, `ROT` from the learner's action list (keep them in the env enum if convenient, but learners never select ROT or JUMP; STRAFE is used only in BRIDGE runs).

**Change:**
- Split `FORWARD` into `WALK` and `RUN` (§4).
- Drag back to 5 (already), top speeds set by action, not by a single global cap.
- Spawn spacing (§2.1).
- Non-stationary light means (§2.4).

**Known pitfalls from the earlier iterations — do not repeat:**
1. Any action whose single application pushes speed over the elimination threshold (old JUMP set speed to 5) makes ε-greedy exploration lethal and the agents learn "never move." Check: one step of WALK from rest must leave speed ≤ 0.1·(some margin)? It won't — WALK accel is ~0.4 per step — so a single exploratory WALK during a watched red *is* fatal. This is accepted by the proposal; see §7.
2. Raising drag to make stopping easier halves top speed and can make the finish unreachable inside the time limit. Compute `T_script` *after* finalizing physics, and assert the scripted agent finishes ≥ 95% of the time at 2.0×.
3. Braking with reverse thrust overshoots into negative velocity. Use the multiplicative BRAKE, not BACKWARD.
4. Velocity bins must separate "creeping" (0.1–0.4) from "slow" (0.4–0.8) or the agent cannot tell whether to brake or wait; 4 velocity bins was not enough, 6 was.

---

## 4. Actions (learner's set)

| idx | name | effect (grounded) |
|---|---|---|
| 0 | STILL | nothing |
| 1 | WALK | accelerate forward 8 u/s²; top speed 1.3 u/s |
| 2 | RUN | accelerate forward 16 u/s²; top speed 2.6 u/s |
| 3 | BRAKE | v_xy ← v_xy × 0.5 (× 0.9 on ice) |
| 4 | STRAFE_L | accelerate −x at 8 u/s² (BRIDGE variants only; otherwise unused) |
| 5 | STRAFE_R | accelerate +x at 8 u/s² (BRIDGE variants only) |

Top speed is enforced per action: after applying WALK, clip ‖v_xy‖ ≤ 1.3; after RUN, clip ≤ 2.6. With BRAKE at 0.5 and dt = 1/30, stopping from 1.3 to < 0.1 takes 4 steps (0.13 s); from 2.6 takes 5 steps (0.17 s). **Check this against the proposal's stated "walk brakes in 0.2 s, run brakes in 0.5 s."** The proposal's numbers imply BRAKE ≈ 0.75 for RUN. Decision point: either (a) use one BRAKE factor and report the actual stopping times, or (b) make BRAKE factor depend on current speed (0.5 if ‖v‖ ≤ 1.3 else 0.8) so RUN really does take longer to stop. **Recommend (b)**; it is what gives RUN its risk. On ice, BRAKE factor is 0.9 regardless of speed.

The learner action set has 4 actions in non-bridge runs and 6 in bridge runs. Because the Q-table's action axis must be the same for transfer, **always allocate 6 actions**; in non-bridge runs, STRAFE_L/R are simply never selected (mask them out in `act()` by variant flag, not by observation). This mask is legitimate because it depends on the variant, not on hidden state.

---

## 5. Tabular state (discretization)

Fixed before base training and never changed, so that tables transfer.

| feature | bins | edges |
|---|---|---|
| y | 12 | uniform over [0, 30) |
| x | 5 | uniform over [−8, 8) — only informative in BRIDGE, but must be present from the start |
| v_y | 6 | (−∞, −0.1), [−0.1, 0.1), [0.1, 0.4), [0.4, 0.8), [0.8, 1.5), [1.5, ∞) |
| yaw_obs | 6 | [0, 30), [30, 60), [60, 90), [90, 120), [120, 150), [150, 180] degrees |
| time_since_doll_moved | 5 | [0, 0.3), [0.3, 1.0), [1.0, 2.0), [2.0, 3.5), [3.5, ∞) s |
| surface | 2 | 0 normal / 1 ice |

Table shape: (12, 5, 6, 6, 5, 2, 6 actions) = 21,600 × 6 = 129,600 entries per agent. Fine for numpy. Note the `surface` and `x` axes are mostly empty after base training; that's intended — it lets the ICE and BRIDGE variants measure learning in *new* state regions vs. *correcting* old ones.

---

## 6. Agents

Both: α = 0.1, γ = 0.98, ε-greedy with uniform random tie-breaking. Each agent has its own Q-table and its own RNG (seed = run_seed·100 + agent_index). No sharing within a team.

- **Q-learning:** standard update, Sutton & Barto Eq. 6.8.
- **Dyna-Q:** same update, plus a **sample model**: `model[(s,a)]` is a list of every observed `(r, s', done)`. After each real update, do n = 10 planning updates: pick a random previously-visited (s,a), pick a random stored outcome, apply the Q-learning update. Store the model alongside the table for transfer. Also log per step the **model error** `|planning_target − real_target|` where real_target is `r + γ max Q(s')` from the real transition that just occurred and planning_target is computed from a model sample for the same (s,a). Average per episode.

ε schedule:
- Base training: linear 0.3 → 0.02 over the first 70% of 800 episodes, then 0.02.
- Fine-tuning: restart at 0.1, linear to 0.02 over the first 40% of 400 episodes.
- From-scratch control: same as base training schedule but over 400 episodes.

**Scripted baseline:** `WALK if yaw_obs > 90° else BRAKE`. Uses the same noisy observation as the learners. Tuned once at the initial light distribution, never changed. Run it on every variant too.

---

## 7. Decision point: exploration without an action mask

The proposal removes the action mask (agents can't see the light). Consequence: with strict stillness (threshold 0.1), a single random WALK during a watched red is elimination. At ε = 0.3, the probability of surviving a 3 s red with no random move is (1−0.3·0.75)^90 ≈ 10⁻¹⁰. **Base training as specified will produce agents that never leave the start line** unless something is done. Earlier iterations hit exactly this twice.

Implement the proposal as written first and run a 1-seed, 200-episode pilot. If the finish rate at episode 200 is 0 for both teams, apply the following fallback, in this order, and **document which one was used in the report**:

1. **Observation-conditioned exploration.** Random actions are taken only when the agent's own noisy `yaw_obs > 120°` (it *believes* the doll is facing away). This uses only information the agent has, so it is not a leak; it is a cautious exploration policy. Greedy action is still taken in all other states.
2. If still 0: lower the elimination threshold strictness during base training only (0.1 → 0.3) and report it as a curriculum step; keep 0.1 for all variants and all fine-tuning.
3. Do **not** reintroduce the light flag or the mask.

---

## 8. Protocol runner

```
run_all.py --seeds 5 --episodes_base 800 --episodes_ft 400 --n_plan 10 --out results/
```

For each seed s in 0..4:
1. Compute/load `T_script` (once, seed-independent, stored in `results/config.json`).
2. Train base game 800 episodes → save `results/seed{s}/base/{Q_blue.npy, Q_orange.npy, model_orange.pkl, log.csv}`.
3. Record `F_base[team]` = mean finish rate over the last 100 base episodes, per team.
4. For each variant v in §2.6: load tables + model → fine-tune 400 episodes → `results/seed{s}/{v}/ft/log.csv`.
5. For each variant v: fresh tables → train 400 episodes → `results/seed{s}/{v}/scratch/log.csv`.
6. Scripted agent: 100 episodes on base and on every variant → `results/seed{s}/{v}/scripted.csv`.

`log.csv` columns (one row per episode): `episode, eps, mu_green, mu_red, team, finish_rate, mean_return, elim_moved_on_red, elim_bumped, elim_timeout, mean_finish_time, model_error (Dyna only, NaN otherwise)`.

Elimination cause: `moved_on_red` if the agent's own last action was WALK/RUN/STRAFE within the previous 0.5 s; `bumped` if its last action was STILL/BRAKE but it was in collision in the previous 0.5 s; `timeout` if still alive at the time limit.

Total: 5 × (1 + 9 + 9) = 95 training runs. Earlier timing: ~14 min per 600-episode 10-agent run in pure Python. Budget ~25 h single-core; **run seeds in parallel with `multiprocessing`** (5 processes → ~5 h). Make every run resumable (skip if its `log.csv` exists).

Checkpoints: every 100 episodes, save Q-tables and model so a crashed run can resume.

---

## 9. Analysis and figures (`analyze.py`, reads `results/`)

Metrics per (seed, variant, team, mode ∈ {ft, scratch}):
- **episodes_to_recover**: first episode where the 25-episode moving finish rate ≥ 0.9·F_base[team]. `NaN` if never within 400 → report as "did not recover" and count them.
- **immediate_drop**: finish rate over first 25 episodes.
- **final_level**: finish rate over last 100 episodes.
- **elimination cause** fractions over the first 100 episodes.
- Dyna only: mean model_error per episode.

Figures (PNG, 150 dpi, consistent colors: blue = Q-learning, orange = Dyna-Q, gray dashed = scripted, black dotted = from-scratch):
1. `fig1_field.png` — top-down schematic of the field with ice bands and bridge drawn.
2. `fig2_base_training.png` — finish rate vs episode, both teams, mean ± std over seeds; scripted agent as a horizontal band; second panel showing `mu_green`, `mu_red` drift.
3. `fig3_finetune_grid.png` — 3×3 grid, one panel per variant: fine-tune finish rate vs episode for both teams (solid) and from-scratch (dotted), dashed horizontal at 0.9·F_base, vertical tick at each team's median recovery episode.
4. `fig4_recovery_bars.png` — episodes_to_recover per variant, grouped by team, error bars = IQR over seeds. **This is the headline figure.**
5. `fig5_time_sweep.png` — episodes_to_recover vs time-limit multiple (1.0, 1.25, 1.5, 2.0=base, 3.0), log x-axis, both teams.
6. `fig6_model_error.png` — Dyna model error vs fine-tune episode for ICE-mid, BRIDGE, and T1.5 overlaid.
7. `fig7_elim_cause.png` — stacked bars of elimination cause in the first 100 fine-tune episodes, per variant and team.
8. GIFs: one greedy episode of the trained base agents, one on ICE-mid, one on BRIDGE.

Also emit `results/summary.csv` with every metric so the report tables can be generated directly.

---

## 10. Reproducibility requirements

- One `SEED` per run; env RNG and each agent's RNG derived from it deterministically.
- `config.json` records every hyperparameter, `T_script`, and the git hash.
- `requirements.txt`: numpy, matplotlib, pillow (for GIFs). Nothing else.
- README with: how to run the pilot, how to run the full grid, how to regenerate figures from `results/`, expected wall-clock.
- Unit tests (pytest, fast): scripted agent finishes ≥ 95% on base at 2.0× with no drift; an agent that WALKs during a watched red is eliminated within 1 step; BRAKE from 2.6 reaches < 0.1 in the expected number of steps; ice band changes stopping steps; bridge walls stop lateral movement; Q-table shapes identical before/after save-load; Dyna model is a list per (s,a), not a single entry.

---

## 11. Deliverables checklist

- [ ] `rlgl/env.py` — environment with all variant flags
- [ ] `rlgl/agents.py` — QAgent, DynaQAgent, ScriptedAgent, discretize()
- [ ] `rlgl/run_all.py` — protocol runner, resumable, multiprocessing over seeds
- [ ] `rlgl/analyze.py` — metrics + all figures + summary.csv
- [ ] `rlgl/render.py` — GIF generation from a saved table
- [ ] `tests/` — the unit tests above
- [ ] `results/` — logs, tables, figures, summary.csv for 5 seeds
- [ ] `README.md`
- [ ] A short `NOTES.md` recording which §7 fallback (if any) was used, the final `T_script`, and anything that deviated from the proposal

---

## 12. Timeline (from proposal §4, dates already partly passed — compress accordingly)

- Nov 13: environment + scripted agent ✔ (predecessor exists)
- Nov 20: Q-learning and Dyna-Q on base game
- Nov 27: base training, saved tables
- Dec 4: variants implemented
- Dec 11: full grid + from-scratch controls
- Dec 18: analysis and report

Priority if time runs short: base + T1.5 + ICE-mid + BRIDGE with 3 seeds, fine-tune and scratch, figures 2, 3 (reduced), 4, 6. Everything else is secondary.
