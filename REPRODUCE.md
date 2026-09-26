# Reproducing the selected submission

This repository contains the full pipeline for the selected submission **v47**
(`work/submission_v47.csv`, private **0.91199** — 22nd of 371 — public 0.90645) of the Kaggle competition
*Detect Suspicious Value Transfers in Poker*.

```
sha256  0e4d3be6163f26ece4c4249de2ef64d4a81d6aa8a88f36563a34d2d0334c30dc  submission_v47.csv
sha256  5c8db9280709cc200bad221399a69a0508c266ae68179bb8bbd4debc5cfb6525  submission_v45.csv   (second selected entry, hash only -- the file is not shipped)
```

## 1. Environment

The historical run used Ubuntu 22.04 under WSL2, Python 3.10.12, 20 GB RAM, 8 CPU threads and an
NVIDIA RTX 5080. Package versions as run:

```
polars==1.35.2   pandas==2.3.3   numpy==2.2.6   pyarrow==25.0.1
lightgbm==4.7.0  scikit-learn==1.7.2  treys==0.1.8  torch==2.9.1+cu128
```

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r ../requirements.txt   # or the explicit list above
pip install torch --index-url https://download.pytorch.org/whl/cu128   # CUDA build, for steps 7 and 12
```

A CUDA GPU is needed only for the two sequence models. Without one, skip steps 7 and 12; the
evidence rankers then drop the `s_seq*` and `s_gru` columns, the feature list changes, and the
output will differ from the selected file.

## 2. Data

Place the eight competition files in `data/` exactly as released (295 MB):

```
data/{actions,hands,seats,players}.parquet
data/{development_labels,development_evidence,evaluation_pairs,sample_submission}.csv
```

Nothing else is used. No external data. IDs are used only to join tables and to define
cross-validation groups; they are never decoded into features.

## 3. Run

```bash
cd src && bash reproduce_v47.sh
```

The script is a linear 13-step pipeline and prints a timestamped banner per step. Intermediates go
to `work/` (about 19 GB, of which 2.7 GB is the pair × hand table). Expect roughly six hours on the
machine described above. The final step runs `verify_submission.py`, which checks the file against
every clause of the submission specification, including that each cited hand is an evaluation-phase
hand containing both members of the pair.

Stage order and why it is what it is:

| Step | Script | Produces |
|---|---|---|
| 1, 4 | `build_pairhand.py` | `players_map.parquet`, `work/pairhand/part_*.parquet` (30 M pair × hand rows, 314 columns) |
| 2, 3 | `hand_strength.py`, `policy.py` | hand strength at the final board and per street; the counterfactual action policy and per-action surprise |
| 5 | `features.py` | pair features, on the full history and on three hand-subsampled copies |
| 6 | `hand_pu.py` | hand-level PU model and its per-pair aggregates |
| 7 | `seq_hand.py` | GRU hand-sequence scores (GPU) |
| 8 | `evidence.py` | evidence rankers (stage 1, stage 2, extra-trees set) |
| 9 | `hand_scores.py` | per-pair aggregates of the ranker hand scores (full history and the three subsamples) |
| 10 | `train_pair.py` | pair feature list and development out-of-fold risk |
| 11 | `policy_pair.py`, `hand_pu.py`, `make_submission.py` | the v30 ensemble member |
| 12 | `seq_evidence.py` | GRU evidence scores (GPU) |
| 13 | `evidence.py`, `make_submission.py`, `assemble_final.py` | `work/submission_v47.csv` |

Steps 1–4 are two passes because `build_pairhand.py` joins the policy deviations when
`work/action_policy.parquet` exists, while `policy.py` needs the pair table to exclude the labelled
positive pairs' hands from its baseline fit.

## 4. Bootstrap artefacts

One file in `work/` is an input rather than an output of this script. It is tracked in this
repository and contains no hidden ground truth.

**`work/dev_oof_v26.parquet` (6.9 MB).** Out-of-fold pair risk from an earlier generation of the same
pair model. `hand_pu.py`, `make_submission.py` and the experiment scripts read it to define the
*pseudo-positive* set: unlabelled development pairs this earlier model scored above 0.3 (167 pairs).
They enter training as weak positives, because an unlisted pair is not a confirmed negative. The set
is stable across generations — regenerating it from the current model changes 4 of 167 pairs — so it
is frozen to keep comparisons between runs paired. To regenerate: run steps 1–10 once with
`HPU_PSEUDO=0`, then `cp work/dev_oof.parquet work/dev_oof_v26.parquet`, then run the script.

**`work/eval_scores.parquet`.** `seq_evidence.py` (step 12) needs evaluation pair scores, which
`make_submission.py` writes in step 11. The script orders the steps so this holds, so the file is
not shipped — it only has to exist if you start the pipeline midway.

## 5. Verification status

**The script has been run end to end in an empty directory containing only the eight competition
files and `dev_oof_v26.parquet`.** It completed, `verify_submission.py` passed, and the rebuilt file
was submitted to Kaggle after the deadline to measure it:

| | private | public |
|---|---|---|
| selected `submission_v47.csv` | **0.91199** | 0.90645 |
| clean-room rebuild | **0.91302** | 0.90573 |
| rebuild sha256 | `a8a17ba1a8e2d3b82fc86eebe0db5e0eacdead0229939ff4fdbef56d28e87510` | |

The rebuild is **not byte-identical**. Against the selected file: risk Spearman 0.973, top-300
overlap 97.3%, top-1000 overlap 94.6%, predicted behaviour identical for 99.7% of pairs, evidence
top-5 identical for 22% of pairs with 91% mean set overlap. Both scores sit inside the run-to-run
band measured during development (changing only the evidence seeds moves the public score by
±0.0006), so the pipeline reproduces the method and its performance, but not the exact artefact.

The clean run exposed five defects that had been masked by incrementally built state. All are fixed
in this repository; none of them affected the selected submission, which was produced before the
first was introduced.

1. `hand_pu.make_model()` called itself instead of constructing the estimator — infinite recursion on
   the single-seed path, introduced by a careless global replace during a later experiment.
2. `hand_pu.score_eval()` materialised all 12 M evaluation rows at once and was OOM-killed under the
   20 GB cap; now scored in table chunks.
3. `hand_scores.py` did the same twice (once for each phase, and again when extracting the positive
   pairs' rows); now chunked. Pairs never span tables, so per-chunk aggregation is exact.
4. `seq_hand.py` needs `--build --train --score-eval`; a bare call silently did nothing. Its training
   default was `hidden=96` while `score_eval` defaulted to 128, so a fresh run could not load its own
   checkpoint. Both now default to 128, and the script passes `SEQ_SEEDS=42,7,2024 SEQ_HIDDEN=128`
   explicitly. The seed list is reconstructed from the shipped checkpoint (three nets, hidden 128);
   the original invocation was not recorded.
5. `hand_scores.py` was never run for the three hand-subsampled copies, which `make_submission.py`
   requires for the augmentation. The script now runs all four.

The run's console logs are in `logs/repro_clean/`. They are verbatim apart from one substitution:
the absolute home directory was rewritten from the author's to `/home/user/`. Nothing else in them
was changed.

Two further sources of drift:

- `polars`' `unique()` and `group_by()` do not guarantee row order. Every such call in the pipeline
  is followed by an explicit `sort`, after this caused two weeks of unreproducible A/B tests. Any new
  code must keep that discipline.
- The evidence stage is sensitive to ranker seeds: two runs that differ only in seeds change the
  top-5 list of roughly half the pairs while the mean MAP@5 stays within 0.002. `reproduce_v47.sh`
  pins the seed sets used by v47 (`EV_S1_SEEDS=11,99,3`, `EV_S2_SEEDS=7`).

## 6. Repository layout

```
src/                 pipeline (see the table above) and the diagnostic scripts used to accept
                     or reject changes
work/                intermediates (git-ignored); submission_v47.csv and dev_oof_v26.parquet
                     are tracked
eda/                 exploratory-analysis records and the figures EDA_REPORT.md embeds
logs/repro_clean/    logs of the clean-room run described in §5
WRITEUP.md           the solution write-up, including the five evidence case reviews
EXPERIMENTS.md       every change that was measured, with the numbers
EDA_REPORT.md        the exploratory analysis the solution was built on
```

Useful entry points: `verify_submission.py` (submission specification check), `check_sub.py`
(asserts that a rebuild changed only the intended columns), `metrics.py` (the host metric, ported
verbatim), `show_hand.py` and `case_verify.py` (print a hand as an action log with hole cards and
evaluated hand categories, used for the case reviews).
