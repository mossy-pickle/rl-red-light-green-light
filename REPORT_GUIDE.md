# Report guide: main results, where they live, which figures to use

The report uses the **final grid** (`results_final/`): 30 seeds, 3,000 base episodes, then
3,000 episodes on each of 9 maps in three modes (transfer, transfer with Dyna-Q's model
wiped, from scratch). Every score is a frozen exam (learning and exploration off, the same
fixed light for every run), written Q-learning / Dyna-Q. "End" = mean of the last three
exams (episodes 2,500–3,000). The first grid (`results/`) is kept for the Methods story:
it is why the game was changed.

## Where the results live

| what | where |
|---|---|
| Every comparison, with p-values | `results_final/analysis/report.txt` |
| One row per seed × map × mode × team × measure | `results_final/analysis/scores.csv` |
| Exam scores of each run (every 250 episodes) | `results_final/seed{s}/{map}/{ft,forget,scratch}/exam.csv`, `.../base/exam.csv` |
| Cross exams (trained on one map, tested on another), scripted on the exam | `results_final/analysis/cross.csv`, `scripted_exam.csv` |
| Results table and hypothesis verdicts | `README.md`, "Results: final grid" |
| Design of the final grid, its results, why the game changed | `NOTES.md` §7 (pilot), §8 (final grid) |
| Older design choices and caveats (learnability, light drift, bridges) | `NOTES.md` §1–6 |
| Figures | `results_final/analysis/fig_*.png`; field diagram `results/figures/fig1_field.png` |
| Grid run log | `results_final/grid_log.txt` |

Rerun with `.venv/bin/python -m rlgl.analyze_final` (about 15 s; the cross exams are cached).

## Main results

p-values: paired sign-flip permutation tests over the 30 seeds.

1. **Both learners learn the base game.** End 0.69 / 0.61 (difference p 0.06); only 2
   Q-learning seeds end below 0.3 (8 of 30 in the first grid, where the light drifted
   differently in every run). The scripted agent scores 1.00 on the same exam.
2. **Transfer beats learning from scratch on every map (H3 supported).** Ahead at the start
   and over the phase everywhere (p < 0.001). Dyna-Q learns much faster than Q-learning from
   scratch (0.25 vs 0.06 on CONTROL at episode 500), the classic benefit of planning, and
   catches up with transfer on CONTROL and T1.0 by episode 3,000. *fig_exam_curves,
   fig_transfer_gain.*
3. **Reward change (H1 not supported).** On T1.0, Dyna-Q gains more from training on the
   map (adaptation +0.19 vs +0.10, difference p 0.008) but starts lower and gets back to 90%
   of its base score on fewer seeds (33% vs 57%, p 0.03). T1.5 has nothing to learn for
   either learner. *fig_adaptation; report "RECOVERY SPEED".*
4. **Dynamics and geometry changes (H2: outcome yes, mechanism no).** Dyna-Q recovers on 0%
   of seeds on both 0.9 ice maps and BRIDGE-wide (Q-learning 23–37%), and Q-learning adapts
   more on three of the four ice maps. But keeping Dyna-Q's old model beats wiping it on 8 of
   9 maps (+0.01 to +0.11) and never hurts: largest where the old experience still fits
   (T1.5 +0.11, hidden ice 0.6 +0.09, CONTROL +0.08), smallest on the 0.9 ice maps
   (+0.01 / +0.03). A wrong model helps less but does not hurt. *fig_model_kept.*
5. **Dyna-Q's deficit is general, not caused by the change.** It is behind even on the
   unchanged CONTROL game (−0.15) and is caught more (0.43 vs 0.22; 0.90 vs 0.71 on 0.9
   ice): a faster, riskier policy. Likely cause (not tested directly): the state does not
   record how long the light has been green, so planning replays the switch to red as random
   and favours walking, which costs most where stopping is hard.
6. **The scripted baseline wins (H4 not supported).** On the exam it scores 1.00 on the
   base game, CONTROL, T1.5 and both bridges, 0.80 on the 0.6 ice maps, 0.49 on T1.0. The
   learners beat it only on the 0.9 ice maps (0.23 / 0.08 vs 0.01).
7. **Bridges.** BRIDGE-wide outer lanes: 0.27 / 0.09 (Q-learning better, p < 0.001); from
   scratch 0.06 / 0.09. BRIDGE (3 m) fails for both (outer lanes ≤ 0.05).

## Figures for the report

| section | figure | shows |
|---|---|---|
| Setup | `results/figures/fig1_field.png` | field, ice band, bridge gaps, start lanes (hidden ice = same band) |
| Setup | table (make from README) | the 9 maps, the 3 modes |
| Main result | **`fig_exam_curves.png`** | every map: transfer / wiped model / scratch, both learners, results 2–7 |
| Transfer (H3) | `fig_transfer_gain.png` | transfer − scratch per map, result 2 |
| Adaptation (H1, H2) | `fig_adaptation.png` | trained on the map − trained on CONTROL, results 3–4 |
| Mechanism (H2) | **`fig_model_kept.png`** | Dyna-Q model kept − wiped; Q-learning = control, result 4 |
| Results table | README "Results: final grid" | start, end, adaptation, recovery, model test, scripted |

Not yet made (optional): base-training curves for the final grid, and a scripted line on
the exam curves.

## Changes from the proposal (state these in the methods)

| | proposal | final experiment | why |
|---|---|---|---|
| Seeds | 5 | 30 | 5 seeds could not settle the small Q vs Dyna gaps |
| Episodes | 800 base + 400 fine-tune | 3,000 base + 3,000 fine-tune / scratch | shorter runs left many seeds and the harder maps unlearned (NOTES §6–7) |
| Light | durations drift (random walk) | same drift, but every run of a seed sees the same light sequence | unmatched drift drove most seed variance and made map comparisons unfair (NOTES §3) |
| Time-out | unstated | −100 and the episode ends; one "behind schedule" bit in the state | without them the time-limit maps had nothing to learn (NOTES §7) |
| Progress reward | +1 per new cell forward | +1 per new cell along the path to the gap (same as forward off the bridges) | rewards bridge agents for moving to the gap (NOTES §6) |
| Maps | 9 | CONTROL, T1.0, T1.5, ice 0.6 / 0.9 visible and hidden, BRIDGE-wide (9 m), BRIDGE (3 m) | CONTROL separates "new phase" from "changed game"; hidden ice makes Dyna-Q's model wrong |
| Modes | transfer, scratch | + transfer with Dyna-Q's model wiped | a direct test of H2's mechanism |
| Bridge transfer | — | strafe starts at the learned walking values | without it the bridge is not learned (NOTES §6–7) |
| Measurement | training finish rate | frozen exams every 250 episodes, fixed light; recovery = first exam ≥ 90% of base score | separates what was learned from exploration and light luck |
| Elimination speed | > 0.1 | > 0.3 | 0.1 is not learnable in budget (NOTES §1) |
| Exploration | ε-greedy | ε-greedy, random actions only when the noisy doll angle reads > 120° | uniform exploration never finished a game (NOTES §1) |
| Initial Q-values | unstated | −6 | at 0, untried moves look better than standing still on red |
| Scripted baseline | walk when doll angle crosses 90° | threshold tuned to 150°; steers to bridge gaps | at 90° it reacts too late |
| Observation | includes teammate offset | not in the tabular state | keeps the table small (handoff §5) |

## Caveats to state in the report

* Wiping Dyna-Q's model is disruptive in its own right (0.61 → 0.45 on CONTROL right
  after), so the model test compares "old model" with "almost no model", not with a perfect
  fresh start.
* Dyna-Q's logged model error does not separate the maps, so it is not evidence of which
  model was wrong.
* On the bridges agents can bump into each other, so Q-learning differs slightly between
  the kept and wiped runs there; off the bridges it is identical.
* The bridge head start is given only to transferred agents (scratch has no walking values
  to copy).
* Exams use 20 episodes (100 agent-episodes per team) every 250 episodes, so recovery has a
  resolution of 250 episodes.
* Error bands in the figures are ± 1 standard error over 30 seeds.
* The "Dyna-Q is more aggressive" explanation is supported by caught rates and crossing
  times but was not isolated by an experiment (future work: fewer planning steps).
