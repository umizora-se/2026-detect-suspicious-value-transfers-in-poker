# Detect Suspicious Value Transfers in Poker — solution and reproduction

Solution for the Kaggle competition
[*Detect Suspicious Value Transfers in Poker*](https://www.kaggle.com/competitions/detect-suspicious-value-transfers-in-poker)
(synthetic 6-max no-limit hold'em; find coordinated player pairs, label the behaviour, and cite five
hands as evidence).

| selected entry | private (decides the rank) | public |
|---|---|---|
| `work/submission_v47.csv` **← counted, 19th of 367** | **0.91199** | 0.90645 |
| `submission_v45.csv` (second pick, not shipped; sha256 in `REPRODUCE.md`) | 0.91124 | 0.90598 |
| clean-room rebuild of v47 | 0.91302 | 0.90573 |

Metric: `0.70 · PairAP + 0.20 · EvidenceMAP@5 + 0.10 · BehaviorMAP`. **Final result: 19th of 367 on
the private leaderboard** with `submission_v47.csv` (0.91199). When the competition closed, before the
standings were finalized, it was 22nd of 371 on the private and 25th on the public leaderboard.

## Start here

| | |
|---|---|
| [WRITEUP.md](WRITEUP.md) | how it works, what did not work, and five evidence case reviews |
| [REPRODUCE.md](REPRODUCE.md) | environment, data, one command, and the verification status |
| [EXPERIMENTS.md](EXPERIMENTS.md) | every change that was measured, the rejected ones included, with the numbers |
| [EDA_REPORT.md](EDA_REPORT.md) | the exploratory analysis the solution was built on |

## The short version

The signal that mattered is not chip flow. A multiclass model, fitted on a 4 M-action sample,
estimates `P(action | situation, the actor's own cards)` for all 18.6 M actions; every action then
carries a surprise, `−log P(observed)`.
Summed per player this is weak. **Split by who the deviation is aimed at** — facing the partner
versus facing everyone else, and decisions taken while the partner is merely still live in the pot —
it was worth +0.036 on the leaderboard, about four fifths of the climb from 0.862 to 0.906. (The
largest single step, +0.070, came earlier, from within-hand sequence features and hand evaluation.)

Evidence retrieval is a separate problem: 96% of planted hands are already in the model's top 12, so
the loss is ordering, not detection. A second-stage re-ranker scores each candidate by its
**agreement with the rest of that pair's shortlist**, including direction-carrying properties (which
member lost, led, showed down, folded), because a pair's planted hands share a direction.

## Reproducing

```bash
pip install -r requirements.txt   # torch is installed separately; see the file
# put the eight competition files in data/ (see REPRODUCE.md), then:
cd src && bash reproduce_v47.sh
```

Thirteen stages, about 3.5–6 h on 20 GB RAM / 8 CPU threads / one CUDA GPU. The script has been run
end to end in an empty directory; the result is not byte-identical to the selected file but scores
the same within the measured noise band. [REPRODUCE.md §5](REPRODUCE.md) has the numbers and the five
defects that run exposed.

## Layout

```
README.md            this file
WRITEUP.md           the solution write-up and the five evidence case reviews
REPRODUCE.md         environment, data, one command, and the verification status
EXPERIMENTS.md       every change that was measured, the rejected ones included
EDA_REPORT.md        the exploratory analysis the solution was built on
requirements.txt     pinned package versions as run
LICENSE              MIT

src/                 the 13-step pipeline and the diagnostic scripts (see below)
eda/                 exploratory-analysis output: text records, the report's figures,
                     and make_figures.py; the parquet intermediates are git-ignored
logs/repro_clean/    logs of the clean-room verification run (verbatim; only the absolute
                     home directory was rewritten to /home/user/)
work/                pipeline intermediates, git-ignored except submission_v47.csv
                     and the dev_oof_v26.parquet bootstrap input
```

**Pipeline** (in the order `reproduce_v47.sh` runs them):
`config.py`, `build_pairhand.py`, `hand_strength.py`, `policy.py`, `features.py`, `hand_pu.py`,
`seq_hand.py`, `evidence.py`, `hand_scores.py`, `train_pair.py`, `policy_pair.py`,
`seq_evidence.py`, `make_submission.py`, `assemble_final.py`.

**Tools:** `metrics.py` (the host metric, ported verbatim), `verify_submission.py` (checks a file
against every clause of the submission specification), `check_sub.py` (asserts a rebuild changed only
the intended columns), `show_hand.py` / `case_verify.py` / `case_pick.py` (print a hand as an action
log with hole cards and evaluated categories — used for the case reviews), `ensemble_sub.py`.

**Diagnostics.** The remaining ~80 files in `src/` are the experiments logged in
[EXPERIMENTS.md](EXPERIMENTS.md): feature
candidates that were built and rejected (`equity_feats.py`, `collusion_table.py`, `meta_features.py`,
`coh_features.py`, `hpc_features.py`, `dir_pair_features.py`, `junk_entry.py`), alternative models
(`mil_pair*.py`, `setrank.py`, `seq_tf.py`, `xgb_gpu.py`, `pu_bagging.py`), and the paired-comparison
harnesses used to accept or reject each change (`experiments.py`, `ranker_ablate.py`,
`stage2_experiment.py`, `feat_experiment.py`, `shift_experiment.py`, `cons_*.py`, `hp_*.py`,
`ev_*.py`, `ovr_*.py`). They are kept so those measurements can be checked, not because the solution
needs them.

## Notes on scope

The dataset is synthetic. A high score identifies planted patterns; it does not establish intent.
Competition data is not redistributed here — download it from Kaggle. IDs are used only to join
tables and define cross-validation groups, never decoded into features.

## License

Source in this repository is released under the [MIT License](LICENSE). The competition data remains
subject to Kaggle's competition rules.
