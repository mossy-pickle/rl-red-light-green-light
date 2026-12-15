# Report guide: main results, where they live, which figures to use

All numbers: 30 seeds, 800 base episodes, 800 fine-tune and 800 from-scratch episodes per
variant. "Final" = finish rate over the last 100 episodes, written Q-learning / Dyna-Q.

## Where the results live

| what | where |
|---|---|
| One row per seed × variant × team × mode (recovery, final level, AUC, causes, model error) | `results/summary.csv` |
| Per-episode logs (finish rate, light means, ε, …) | `results/seed{s}/{variant}/{ft,scratch}/log.csv`, `results/seed{s}/base/log.csv` |
| Results table and hypothesis verdicts | `README.md`, "Results" |
| Deviations from the proposal, caveats, added variants, chicane pilot | `NOTES.md` §1–6 |
| Figures (report) / same figures, dark theme (slides) | `results/figures/`, `results/figures_dark/` |
| Chicane pilot (34 runs) | `results/pilot_chicane/summary.txt` |
| First grid (9 variants, 400 fine-tune episodes) | `results_v1_straight/` |
| Grid run log, wall-clock | `results/grid_log.txt` |

Regenerate figures and the summary with `.venv/bin/python -m rlgl.analyze` (add `--dark`).

## Main results

"Dyna − Q" below is the paired difference in mean finish rate over all 800 fine-tune
episodes; p from a sign-flip permutation test over 30 seeds (README table).

1. **Both learners learn the base game, with a long tail of failed seeds.** Mean 0.53 /
   0.57 (median 0.69 / 0.64), no significant difference (p = 0.13). 8 Q-learning and 4
   Dyna-Q seeds stay below 0.2, because their light drifted to little green time (NOTES §3).
   Scripted: 100%.
   *Fig 2; README base table.*
2. **Transfer beats learning from scratch (H3 supported).** Higher 800-episode average on
   every learnable variant, on 26–30 of 30 seeds (18–19 on T1.0). Q-learning transfer
   also ends higher everywhere; Dyna-Q scratch catches up by episode 800 on the time limits
   (n.s.). The 5-seed "negative transfer" hint did not hold up. *Fig 8, fig 4, fig 3.*
3. **Time limits: H1 supported for tight limits, reversed for loose ones.** Dyna − Q:
   +0.20 at T1.0, +0.18 at T1.25, +0.05 at T1.5 (n.s.), −0.10 on CONTROL (2.0×), −0.15 at
   T3.0; recovery on the 19 well-trained seeds shows the same crossover (595 vs 772 at T1.0,
   222 vs 91 on CONTROL). The reason is speed carried over from base training: Dyna-Q's agents finish the
   base game in 44 s on average, Q-learning's in 56 s, and the T1.0 limit is 43 s. In the
   first 25 episodes of T1.0 Q-learning finishes 0.00 (timeouts), Dyna-Q 0.21.
   *Fig 5 (clean crossover), fig 7 grey bars.*
4. **Ice: graded difficulty; H2 holds for final level only.** Finals at slipperiness 0.5
   / 0.6 / 0.7 / 0.9: Q-learning 0.61, 0.70, 0.49, 0.23; Dyna-Q 0.57, 0.56, 0.38, 0.24.
   Q-learning ends higher at 0.6 and 0.7 (p < 0.001), but the 800-episode averages are
   equal; Dyna-Q plateaus lower, as it also does on the unchanged CONTROL game (0.83 vs
   0.67). *Fig 9, fig 3, fig 7.*
5. **Learners beat the scripted policy only on slippery ice (H4).** 0.38–0.49 vs 0.08 at
   0.7; 0.23–0.24 vs 0.01 at 0.9; 0.19–0.22 vs 0.00 on ICE-early. *Fig 9 grey line.*
6. **Bridges are not learned.** From scratch: 0.00 on all 30 seeds for both bridges. After
   fine-tuning: 0.22–0.24 (wide) and 0.09 (narrow), all from inner lanes; in greedy
   episodes no outer-lane agent crosses on any seed. Scripted: 100%. *Fig 3, fig 4,
   NOTES §5.*
7. **Light drift drives much of the seed variance.** Finish rate correlates with the share
   of green time (+0.83 on the base game). Teams that fall to 0 late in training are those
   whose light turned harsh. Dyna − Q is paired within a game; map-to-map and transfer vs
   scratch comparisons are not matched for light. *NOTES §3; results/pilot_horizon/drift.txt.*
8. **Dyna-Q's model error shows no "stale model" effect**: lower on ice and bridges than on
   CONTROL. **Collisions barely matter.** *Fig 6, fig 7.*

## Figures for the report

| section | figure | shows |
|---|---|---|
| Setup | **fig 1** `fig1_field.png` | field, ice bands, bridge gaps, start lanes |
| Setup | table (make from README) | variant list with kind and parameter |
| Base training | **fig 2** `fig2_base_training.png` | learning curves vs scripted, result 1 |
| Transfer (H3) | **fig 8** `fig8_transfer_gain.png` | transfer − scratch per variant, result 2 |
| Recovery overview | **fig 4** `fig4_recovery_bars.png` | episodes to recover + DNR counts, all variants |
| Reward change (H1) | **fig 5** `fig5_time_sweep.png` | recovery vs time limit, result 3 |
| Dynamics change (H2, H4) | **fig 9** `fig9_ice_sweep.png` | recovery and final level vs slipperiness, results 4–5 |
| Why agents fail | **fig 7** `fig7_elim_cause.png` | timeouts on T1.0/T1.25, sliding on ice, results 3–4, 8 |
| Mechanism (H2) | fig 6 `fig6_model_error.png` | model error, result 7 (could go to appendix) |
| Appendix | fig 3 `fig3_finetune_grid.png` | every learning curve, solid vs dotted |
| Limitations | table from NOTES §5 | chicane pilot, result 6 |

Main text needs fig 1, 2, 4, 5, 8, 9 and 7 plus the results table; fig 3 and fig 6 can sit
in an appendix. Use `figures_dark/` for slides.

## Changes from the proposal (state these in the methods)

| | proposal | final experiment | why |
|---|---|---|---|
| Seeds | 5 | 30 | 5 seeds could not settle the small Q vs Dyna gaps |
| Fine-tune / scratch episodes | 400 | 800 | 400 left ice and bridges near 0; ε still restarts at 0.1 and decays over 40% (320 episodes) |
| Variants | 9 | 14: + CONTROL, ice slipperiness 0.5 / 0.6 / 0.7, BRIDGE-wide (9 m gap) | CONTROL separates "new training phase" from "changed game"; the rest give graded difficulty |
| Runs | 95 | 870 (30 × (1 base + 14 fine-tune + 14 scratch)) | |
| Elimination speed | > 0.1 | > 0.3, all phases | 0.1 needs ~3,000 base episodes; 0.3 only in base broke every fine-tune (NOTES §1) |
| Exploration | ε-greedy | ε-greedy, random actions only when the noisy doll angle reads > 120° | uniform exploration never finished a game (NOTES §1) |
| Initial Q-values | unstated | −6 | at 0, untried moves look better than standing still on red |
| Braking | walk 0.2 s, run 0.5 s | walk 0.07 s, run 0.13 s (factor 0.5 / 0.8 per step) | handoff option (b); the doll gives 4 safe steps (0.13 s) |
| Scripted baseline | walk when doll angle crosses 90° | threshold tuned to 150° (fastest with ≥ 95% finishes); steers to bridge gaps | at 90° it reacts too late and dies |
| Timeout | unstated | no −100; treated as truncation | the proposal lists −100 only for elimination |
| Observation | includes teammate offset | logged, not in the tabular state | handoff §5: keeps the table at 21,600 states |
| Recovery metric | 25-ep finish rate ≥ 0.9 × base | same, but only on the 19 seeds where both learners reach base ≥ 0.5 | weak seeds "recover" instantly |
| Added metrics | — | final level, 800-episode average, transfer gain, paired permutation tests | |

## Caveats to state in the report

* Base training fails on 8 / 4 of 30 seeds. Recovery (table, figs 3, 4, 5, 9) uses only
  the 19 seeds where both learners reach base level ≥ 0.5; state this in the methods.
  Final level and the 800-episode average use all 30 seeds.
* Error bars in the figures are ± 1 std over 30 seeds, not confidence intervals.
* The ice sweep and BRIDGE-wide were added after the first grid left all ice and bridge
  variants near 0 (NOTES §4).
* fig 6 covers CONTROL, T1.5, ICE-mid, BRIDGE and ICE+BRIDGE only; fig 3 has no CONTROL
  panel.
* Greedy clips (`--greedy`) are single illustrative episodes, not evidence (NOTES §3).
