# Implementation notes and deviations

The proposal is the source of truth. This file lists every decision it did not pin down
and every place where we had to depart from it or from the handoff, with the evidence.
Numbers come from `results/` unless stated otherwise.

## 1. Making the base game learnable (handoff §7 fallback chain)

**Problem.** The proposal has no action mask and uses a strict stillness threshold: speed
> 0.1 m/s while the doll watches means elimination. With ε = 0.3, a random WALK during a
red light is almost always fatal. `run_all.py --pilot` runs the handoff's chain on seed 0
and writes `results/pilot/summary.txt`. Each row below is one step of that chain.

| step | change | blue last-100 finish | orange last-100 finish |
|---|---|---|---|
| 1 | proposal as written (uniform ε-greedy, tol 0.1), 200 eps | 0.00 | 0.00 |
| 2 | fallback 1: observation-conditioned exploration, tol 0.1, 800 eps | 0.00 | 0.00 |
| 3 | same, 3000 eps | 0.68 | 0.42 |
| 4 | fallback 2: base trained at tol 0.3 | 0.05 | 0.30 |
| 5 | (4) then fine-tune on the *unchanged* base game at tol 0.1 | 0.02 | 0.29 |
| 6 | (4) then fine-tune on the unchanged base game at tol 0.3 | 0.87 | 0.55 |

Exploration in fallback 1 works like this: the agent explores only when its noisy doll
angle is above 120°, meaning the doll appears to face away. This uses only the observation,
so the agent is still not told the light.

**Decisions**

1. **Observation-conditioned exploration** (handoff fallback 1). Set by `AgentConfig.exploration`.
2. **Optimistic initialisation removed: `q_init = −6`.** The proposal does not specify an
   initial value. With Q = 0 and a −0.1 step cost, every untried WALK/RUN in a red state
   looks better than standing still, which kills the agent. −6 is just below the value of
   standing still forever (−0.1 / (1 − γ) = −5). With this change, step 3 learns at tol 0.1.
3. **Elimination tolerance 0.3 m/s in all phases** (`PhysicsConfig.move_tol`).
   * Why not 0.1 everywhere: tol 0.1 learns, but needs about 3000 base episodes (step 3),
     and the protocol budget is 800.
   * Why not the handoff's fallback 2 (0.3 for base only, 0.1 for fine-tuning): step 5
     shows that switching to 0.1 collapses even the *unchanged* game. Every variant would
     then measure the tolerance change rather than the variant.
   * What changes in practice: from rest, RUN is fatal at once and WALK within 2 steps
     (see the tests). Standing still is still required during a watched red.
   * `proposal_move_tol = 0.1` is kept in the config, and `results/pilot_evidence/` holds
     the earlier logs at 0.1.
4. **CONTROL variant added.** It fine-tunes on the unchanged base game. It separates
   "recovering from a change" from "carrying on training with a new ε schedule". Without
   it, the gap between transfer and scratch is not interpretable.

## 2. Choices the proposal leaves open

* **Scripted baseline.**
  * The rule: go when the observed doll angle is above θ, brake otherwise.
  * θ was tuned over 90–175°. We take the *fastest* θ whose finish rate is ≥ 0.95,
    giving θ = 150 with finish 0.999.
  * Picking the most reliable θ instead gave θ = 175, a 93 s policy, and a meaningless
    time limit.
  * T_script = 42.93 s is the scripted median finish time with no drift. Time limits are
    multiples of it: the base game uses 2.0 ×.
* **Scripted policy and walls.** In the bridge variants the scripted policy knows the
  map. While the doll seems to face away and the next wall is within 6 m, it strafes to
  the nearest opening, then walks. Without this it finished 20% on BRIDGE; with it, 100%
  on both bridges.
* **Dyna-Q model.** Stored as a multiset of every observed (r, s′, terminal) per (s, a),
  because the game is stochastic. Planning samples from it, with n_plan = 10.
* **Model error.** For each real update: |planning target from the model − real target|,
  averaged per episode.
* **Time limit.** Treated as truncation, not termination: no −100, and the update
  bootstraps.
* **Cause of elimination.**
  * moved on red: the agent chose a moving action within the last 15 steps.
  * bumped: otherwise, if it was hit by another agent within 15 steps.
  * Otherwise moved on red, because residual momentum counts as moving.
* **Eliminated agents** stop colliding: their bodies are removed from physics.
* **Brake.**
  * Normal ground: from 1.3 m/s to under the tolerance in 2 steps; from 2.6 m/s in 4.
  * Ice takes more than 4× longer (11 steps).
* **Strafe** actions exist only in the bridge variants (both widths, and ICE+BRIDGE), as
  an action mask by variant.
  Elsewhere the table still has six columns, but strafe is never selected.
* **Light-duration drift.** The light means drift every episode by N(0, 0.05²) and are
  clipped to [1, 6] s.
* **Recovery metric.** The first episode at which the 25-episode trailing finish rate
  reaches 0.9 × F_base. F_base is the base finish rate over the last 100 base episodes.
  "Did not recover" is plotted at the 800-episode budget.

## 3. Caveats when reading the results

* **Weak base seeds.**
  * Over 30 seeds, Q-learning's base level is below 0.2 on 8 seeds (3, 7, 11, 19, 21, 24,
    25, 26) and Dyna-Q's on 4 (11, 21, 24, 26).
  * **Cause: light drift.** The means follow an random walk inside
    [1, 6] s, so some seeds end with little green time. All 8 failed Q-learning seeds have a
    green share of at most 0.46 and no other seed does (r = +0.83 for both learners,
    `results/pilot_horizon/drift.txt`). The scripted rule still finishes 84–100% under those
    lights, except seed 11 (0.07), so most of these games are winnable but harder.
  * The teams then wait out the timer: a timeout carries no −100.
  * Where F_base ≈ 0, the target is ≈ 0, so "recovery" happens trivially at episode 25.
    So recovery (README table, figs 3, 4, 5, 9) is computed only on the 19 seeds where
    both teams reach F_base ≥ 0.5 (`WELL_TRAINED` in `rlgl/analyze.py`; `well_trained`
    in `summary.csv`). All other metrics use all 30 seeds.
* **Light drift confounds more than the base game.**
  * Final finish rate correlates with green share in every fine-tune phase checked (r = +0.5
    to +0.9). Seeds 0 and 14, the Q-learning "collapses" on CONTROL, have the two lowest
    green shares (0.26, 0.31).
  * Each map and mode draws its own light schedule, so harsh runs are spread unevenly
    (T1.5: 12 of 30 fine-tune, 6 of 30 scratch; ICE-mid-0.6: 2 and 7).
  * The light means restart at 3.5 / 2.75 s when fine-tuning begins, so even CONTROL changes
    the light relative to the end of base training, and F_base is measured under drifted light.
  * Dyna − Q comparisons are unaffected in kind: both teams play the same games.
  * The well-trained filter (19 seeds) therefore mostly selects milder base light.
* **Greedy episodes are only illustrations.** `render_run --greedy` plays one episode with
  ε = 0 on a fresh light schedule. Single episodes vary a lot and can disagree with a
  seed's training finish rate; use them to show behaviour, never as evidence.
* **Slippery ice is hard for the scripted rule; the learners adapt.**
  * The doll gives 4 safe steps. The scripted policy reacts 1–2 steps late (noisy yaw,
    θ = 150), so it needs to stop in about 2 steps.
  * On ice, drag is 1/s instead of 5/s, so agents coast. Scripted finish rate (no drift)
    by ice BRAKE factor: 0.5 → 0.80, 0.6 → 0.72, 0.7 → 0.06, 0.9 → 0.01.
  * Over 30 seeds the learners reach 0.38–0.49 at 0.7 and 0.23–0.24 at 0.9. They can
    learn to slow down or time the crossing, which a fixed rule cannot.
* **The bridges stay low for both learners** (30 seeds; 9 m: 0.22–0.24, 3 m: 0.09). The four
  outer lanes have to use STRAFE, which base training never had, and strafing is very
  slow to learn here (section 5).
* **"Bumped" eliminations are almost absent** (fig 7). Collisions happen, but their effect
  on who gets caught is small.
* **The 800-episode budget stretches the ε schedule.** Fine-tuning decays ε over 40% of
  the phase: 320 episodes now, 160 in the first grid. On seeds 0–4, CONTROL ended lower
  than in `results_v1_straight/` (0.66 / 0.53 vs 0.87 / 0.73), mostly because of seed 0's
  collapse. Over 30 seeds CONTROL ends at 0.83 / 0.67.
* **Model error starts lower on ICE/BRIDGE than on CONTROL** (fig 6). Episodes there are
  short and deterministic deaths dominate. Treat fig 6 as descriptive, not as evidence
  that the model is "more right".

## 4. Variants added after the first grid

The first grid (`results_v1_straight/`, 400 fine-tune episodes) left every ice and bridge
variant near 0%, so H2 could not be tested. We added:

* **Ice slipperiness sweep, middle band:** ICE-mid-0.5, -0.6 and -0.7 next to ICE-mid
  (0.9).
  * In stopping steps from a walk, these levels are 3, 3, 4 and 11, so the sweep runs from
    mild to severe like the time sweep.
  * A 0.8 level was planned but dropped, because the scripted policy does as badly there
    as at 0.9.
* **BRIDGE-wide,** with a 9 m gap (|x| ≤ 4.5). The six inner start lanes (|x| ≤ 3.75, with
  1 m cubes) walk straight through, and only the four outer lanes must strafe. An 8 m gap
  would still clip the third lane on each side.
* **800 fine-tune and from-scratch episodes** for every variant (was 400).
* **`run_all.py` fixes.** Its command-line defaults now come from `config.py`. A default
  of `--episodes_ft 400` had silently overridden the config once. It also refuses to
  resume when `results/config.json` was made with different settings.

## 5. The chicane pilot: strafe in the base game (dropped)

**Idea.** Put a bend in the base map, so agents learn STRAFE in base training and the
bridge is no longer a brand-new skill. The design was two staggered walls: the left side
blocked at y 6.5–7.5, then the right side at y 21.5–22.5.

**Result.** Neither learner finished a single base episode in 800 (seed 0). The
investigation is in `results/pilot_chicane/`: `summary.txt`, the pilot scripts and every
log, 34 runs in all. The key rows, as last-100 finish rate, Q-learning / Dyna-Q:

| setup | result |
|---|---|
| straight map, 4 actions (the proposal; our base) | 0.87 / 0.88 |
| straight map + STRAFE in the action set, no walls | 0.00 / 0.00 |
| straight map + STRAFE that does nothing physically | 0.00 / 0.00 |
| straight map + STRAFE, 2,500 base episodes | 0.16 / 0.24 |
| chicane, 2,500 episodes, best combination | 0.06 / 0.32 |

**Fixes that did not help**

* path-progress reward (shortest walk left around the walls)
* a lateral feature giving the direction to the next opening instead of absolute x
* |v| instead of vy as the speed feature
* stricter exploration (yaw_obs > 150 or > 165)
* a stand-still prior for untried actions

**Conclusion.** The problem is the action count, not the walls. All Q-values start at
−6, so in an unseen state the greedy choice is a random tie-break. During a red light, 4
of the 6 actions move the agent, against 2 of 4 before, and new states keep appearing for
hundreds of episodes. The first finishes (episode ~330 with 4 actions) move far beyond
800. The same effect explains why the bridges stay low.

**Kept in the code, off by default** (the defaults reproduce the proposal exactly):

* `PhysicsConfig.chicane` and `PhysicsConfig.progress = "path"`
* `agents.configure_state(speed_feature="speed", lateral="gap")`
* `Obs.gap_dx`

## 6. The horizon and planning pilot (nothing adopted)

**Idea.** With γ = 0.98 at 30 decisions/s, agents look about 1.7 s ahead. We tested whether
a longer horizon, or more Dyna-Q planning, fixes freezing and the unlearned bridges. Seeds
0–7, same light schedules as the main grid. Scripts and outputs: `results/pilot_horizon/`.

| setup | base final Q / D | CONTROL 800-ep average Q / D | BRIDGE-wide final Q / D | outer lanes finish Q / D |
|---|---|---|---|---|
| current | 0.51 / 0.59 | 0.68 / 0.57 | 0.18 / 0.17 | 0.01 / 0.00 |
| γ = 0.995 (6.7 s) | 0.44 / 0.49 | 0.70 / 0.63 | 0.31 / 0.20 | 0.00 / 0.00 |
| decide every 2 steps, γ = 0.99 (6.7 s) | 0.57 / 0.65 | 0.48 / 0.46 | 0.35 / 0.22 | 0.00 / 0.01 |
| n_plan = 50 | 0.57 / 0.57 | 0.64 / 0.55 | 0.26 / 0.25 | 0.00 / 0.00 |

* **Not fixed.** Of 24 paired comparisons with the current setup, one has p < 0.05
  (every-2-steps, Q-learning, BRIDGE-wide final, p = 0.02), about what chance gives.
* **Noise floor.** Q-learning does not plan, so its n_plan = 50 row is a rerun of the same
  algorithm in a slightly different game. Single seeds still moved by up to 0.73. Each
  arm gets its own light drift, which explains much of this; 8 seeds only detect large
  effects.
* **Slower decisions are limited by the doll.** Best scripted finish rate (no drift):
  deciding every step 1.00, every 2 steps 0.99, every 3 steps 0.51.
* **Starting STRAFE at the learned WALK values** did not help the outer lanes (0.00).
* **Path-progress reward in the bridge phase** is the only change that moved them: agents
  shift about 1.0–1.4 m inward (0.2–0.4 m before) and finish 1–3%, or 5–8% combined with the
  WALK start. Most then get caught moving at or after the wall. This changes the reward.

Options kept in the code, off by default: `AgentConfig.act_every`, `strafe_from_walk`.

**Long training (3,000 base + 3,000 bridge episodes, seeds 0–7).** `long.py`, `long.txt`.

| BRIDGE-wide arm | team final Q / D | outer lanes finish Q / D |
|---|---|---|
| 800 episodes, original reward | 0.18 / 0.17 | 0.01 / 0.00 |
| 3,000, original reward | 0.47 / 0.38 | 0.10 / 0.07 |
| 3,000, path reward + WALK start | 0.61 / 0.46 | **0.47** / 0.12 |

* The path-reward arm beats the original reward in the outer lanes (Q-learning p = 0.016,
  Dyna-Q p = 0.047), and Q-learning beats Dyna-Q there (p = 0.023). Mean green share is
  matched (0.59 vs 0.60). Reward and WALK start were not separated at this length.
* Base training: 0.62 / 0.58 after 3,000 episodes against 0.51 / 0.59 after 800. Q-learning
  reaches 0.89–0.99 on 5 seeds; the other 3 have green shares of 0.36–0.43, and two of them
  had peaked at 0.89 and 0.96 before the light drifted.

## 7. Second-grid pilot (December 17; seeds 0–7, adopted in section 8)

Code and output: `results/pilot_v2/` (`common.py`, `stage1.py` / `stage1.txt`, `stage2.py` /
`stage2.txt`). The new options are all off by default; the first grid still reproduces
(0 of 240 rows differ). Every run: light matched by (seed, episode) and carried on from base
training into fine-tuning, path reward, 3,000 base + 3,000 fine-tune episodes, and a frozen
exam (no learning, no exploration, one fixed light for everyone, 20 episodes) every 250
episodes. Scores below are exam finish rates, Q-learning / Dyna-Q.

**Why.** In the first grid agents never see the clock and a time-out costs nothing, so the
T maps carry no learnable signal: tables trained on T1.0 did no better on T1.0 than tables
trained on CONTROL (0.09 / 0.32 vs 0.13 / 0.38, 30 seeds, `drift.txt` session). And the ice
surface flag makes ice new states, so Dyna-Q's base model holds nothing about ice (0 of
~2,000 entries per agent) and is not made wrong by it. H1 and H2 were not really tested.

**Stage 1: time limit.** Adaptation = trained on T1.0 minus trained on CONTROL, both tested
on T1.0.

| game | Q-learning | Dyna-Q | base exam |
|---|---|---|---|
| time-out costs nothing (first grid) | −0.03 | +0.01 | 0.71 / 0.61 |
| time-out = −100, terminal | −0.06 | −0.04 | 0.67 / 0.58 |
| −100 + a "behind" bit (needs > 30 m / T_script on average) | +0.09 (p 0.06) | +0.15 (p 0.008) | 0.74 / 0.60 |

* The behind bit makes the limit learnable, but transferred agents start low on T1.0
  (0.28 / 0.24: little experience of being behind) and end near 0.37 / 0.38, below agents
  that ignore the clock (0.40 / 0.47). T1.5 shows no adaptation (−0.05 / +0.01).
* All 8 seeds learned the base game in every arm (exam ≥ 0.34). Training length and the new
  light both changed, so this is not credited to either alone.

**Stage 2 (behind-bit game).**
* *Visible ice 0.6:* CONTROL-trained tables score 0.00 on it (ice states are untouched);
  transfer then learns to 0.56 / 0.47. Keeping vs forgetting Dyna-Q's model: no difference
  over the phase (−0.01, p 0.73), as expected when the model holds nothing about ice.
* *Hidden ice 0.6:* not harder at first, the opposite of what was predicted: the base policy
  already scores 0.58 / 0.50, and Dyna-Q's model error is no higher than on CONTROL (0.77 vs
  0.78). Braking 0.6 is too close to normal ground. A harsher hidden ice (0.9) is needed.
* *Old model helps.* On hidden ice Dyna-Q with its base model beats the same agent with an
  emptied model, +0.07 over the phase (p 0.008, 8 of 8 seeds), the opposite of H2's
  mechanism. Q-learning is identical in both runs (agents in alternate lanes never touch),
  so the comparison is clean.
* *Bridge without the WALK head start:* outer lanes 0.20 / 0.11 at the end (Q − D +0.11,
  p 0.09), against 0.47 / 0.12 with it (section 6). Below the 0.3 bar set in advance.
* *Dyna-Q vs Q-learning:* Dyna-Q scores 0.08–0.13 lower on most exams; it walks faster
  and is caught more (43% vs 20% on CONTROL).

## 8. The final grid (`results_final/`, started December 17)

Code: `rlgl/final_grid.py` (runner) and `rlgl/analyze_final.py` (report and figures). The
first grid in `results/` is kept unchanged for comparison.

* **Game:** the behind-bit game from section 7. Light matched by (seed, episode): base on
  lights 0–2,999, every fine-tune, forgot-model and from-scratch run on lights 3,000–5,999, so
  every run of a seed sees the same light. Path reward, time-out −100 and terminal, behind
  bit. On bridges, transferred tables start STRAFE at their WALK values (the head start from
  section 6); from-scratch runs have no tables to copy, so they get none.
* **Calibration** (T_script 42.93 s, scripted threshold) is copied from `results/config.json`.
  The physics is unchanged, so it still holds.
* **Maps (9):** CONTROL, T1.0, T1.5, visible ice 0.6 (ICE-mid-0.6) and 0.9 (ICE-mid), hidden
  ice 0.6 and 0.9 (new: harsher, as section 7 asked), BRIDGE-wide, BRIDGE.
* **Modes:** transfer (`ft`), transfer with Dyna-Q's model emptied (`forget`), from scratch.
  Scripted agents play 100 episodes on each map with the fine-tune light.
* **30 seeds, 3,000 + 3,000 episodes, exams every 250.** Seeds run lowest first, so an
  interrupted run leaves whole seeds; `analyze_final` uses whole seeds only.
* **Q-learning as a control for the model:** in `ft` vs `forget`, Q-learning is identical on
  every map where agents never touch. On the bridges strafing agents can bump into each
  other, so Q-learning differs slightly there and the model comparison is less clean.
* Replays of seed 0 are recorded for clips (base episodes 1…3,000; transfer and scratch
  runs at fixed episodes).

**Results (finished December 18, 16.75 h, 30 whole seeds).** Full report:
`results_final/analysis/report.txt`; figures in the same folder. Exam finish rates,
Q-learning / Dyna-Q, paired sign-flip tests over 30 seeds.

* *Base game:* 0.69 / 0.61 (Dyna-Q − Q −0.07, p 0.06). Only 2 Q-learning seeds end below
  0.3 (the first grid had 8 of 30).
* *Transfer beats from scratch on every map,* at the start and over the phase (all p < 0.001).
  By episode 3,000 from-scratch Dyna-Q has caught up on CONTROL and T1.0; Q-learning has not.
* *Adaptation* (trained on the map minus trained on CONTROL, tested on the map):
  T1.0 +0.10 / +0.19, T1.5 ≈ 0 / ≈ 0, visible ice 0.6 +0.63 / +0.48, visible ice 0.9
  +0.15 / +0.04, hidden ice 0.6 −0.04 (n.s.) / +0.05, hidden ice 0.9 +0.20 / +0.04,
  BRIDGE-wide +0.05 (n.s.) / +0.07, BRIDGE +0.11 / +0.07. Dyna-Q adapts more to the tight
  time limit (+0.09, p 0.008) and mild hidden ice; Q-learning adapts more to both ice 0.9
  maps and visible ice 0.6 (−0.11 to −0.16, p ≤ 0.02).
* *H2 is not supported.* Keeping Dyna-Q's old model beats emptying it on every map but the
  3 m bridge, over the whole phase (+0.01 to +0.11, p ≤ 0.007). The gain is largest where
  the old experience still fits (T1.5 +0.11, hidden ice 0.6 +0.09, CONTROL +0.08) and
  smallest on the harsh ice maps (visible 0.9 +0.01, hidden 0.9 +0.03): a wrong model helps
  less but never hurts. Q-learning is identical in each pair of runs off the bridges.
  Caveat: emptying the model is itself disruptive (forgot-model Dyna-Q drops from 0.61 to
  0.45 on CONTROL in the first 250 episodes), so this compares "old model" with "planning
  from a handful of new samples", not with a perfect fresh start. Dyna-Q's logged model error
  does not separate the maps (0.44–0.69, lowest on visible ice), so it is not used as
  evidence of which model was wrong.
* *H1: Dyna-Q does not learn the changes faster.* On most maps it scores below Q-learning
  over the phase (−0.05 to −0.15, p < 0.05; T1.0 and T1.5 n.s.) and is caught more
  (0.43 vs 0.22 on CONTROL, 0.90 vs 0.71 on the 0.9 ice maps).
* *Bridges:* on BRIDGE-wide Q-learning's outer lanes reach 0.27 against Dyna-Q's 0.09
  (p < 0.001), and from scratch neither gets far (0.06 / 0.09). The 3 m BRIDGE fails for
  everyone (outer lanes ≤ 0.05); its whole-team scores come from the inner lanes.
* *Recovery speed (the proposal's measure),* episodes until the exam score reaches 90% of
  the team's own final base score, at the resolution of one exam (250 episodes):
  - Where the base policy already works (CONTROL, T1.5, hidden ice 0.6) both teams recover
    at once or within ~500 episodes, with no difference between them.
  - T1.0: Q-learning recovers on 57% of seeds, Dyna-Q on 33% (D slower, p 0.03). So by the
    proposal's own measure H1 fails, even though Dyna-Q's *adaptation* on T1.0 is larger:
    it gains more from T1.0 training but from a lower start, and rarely gets back to 90% of
    its base level.
  - Harsh ice (visible and hidden 0.9) and BRIDGE-wide: Dyna-Q never recovers (0%), Q-learning
    on 23–37% of seeds (D slower, p ≤ 0.016). Mild visible ice: no significant difference.
    This matches H2's prediction about outcome, not its mechanism (see the model test above).
* *Scripted agent on the exam light* (the learners' test, 100 episodes): 1.00 on the base
  game, CONTROL, T1.5 and both bridges; 0.80 on both 0.6 ice maps; 0.49 on T1.0; 0.01 on both
  0.9 ice maps. The learners beat it only on the 0.9 ice maps (Q 0.23–0.24, D 0.08–0.10). So
  H4 fails on a fair comparison too: on the exam's steady light the scripted rule is close to
  perfect, and only braking too weak for its fixed rule beats it.
* Size: 18 GB, of which 464 MB is logs, exams and replays (the rest is tables).

## 9. Things not found or changed from the handoff

* The handoff mentions a predecessor `rlgl_env.py` / `rlgl_train.py` with a matplotlib 3D
  renderer. Neither file was anywhere on disk. The only earlier code was
  `Assignment 4/rlgl/`, a 1-D single-agent version. The environment here was built from
  the proposal and the handoff's spec.
* **Rendering.**
  * Rendering is a separate package (`cinema/`, moderngl). It only reads recorded replays
    or saved tables.
  * The lasers, explosions, confetti, camera work and sound are visual only and never
    reach the learner.
  * If moderngl is missing, `rlgl/render.py` falls back to a top-down matplotlib GIF.
* **Replays** are recorded only for seed 0 (`ProtocolConfig.replay_seed`), at the
  episodes listed in the README. For any other seed, `render_run.py --greedy` replays the
  saved final tables.
* **No git repository.** `config.json` records `git_hash: "not-a-git-repo"`.
