# Detect Suspicious Value Transfers in Poker — exploratory analysis

Written 2026-09-06, before any modelling. Data obtained with
`kaggle competitions download -c detect-suspicious-value-transfers-in-poker`.

This is the analysis the solution was built on. Its conclusions (§8) set the priorities that the rest
of the work followed, and two of them turned out to be wrong — see the note at the end of §7.

## 0. The task

| | |
|---|---|
| Sponsor | Slash Financial ($5,000: 1st $3,000 / 2nd $1,250 / 3rd $750) |
| Deadline | 2026-09-20 22:00 UTC (team merger deadline the same day) |
| Limits | 5 submissions/day, 2 final picks, maximum team size 10 |
| Task | Rank all 112,540 evaluation pairs by collusion risk, cite up to five evidence hands, and name the behaviour family |
| Public LB | About 30% of the evaluation pairs, stratified by family; the other 70% is private |
| Top public score on 2026-09-06 | 0.9206 (19 teams; baseline-level entries sat near 0.3) |

### Metric

```
Score = 0.70 × PairAP + 0.20 × EvidenceMAP@5 + 0.10 × BehaviorMAP
```

- **PairAP** — average precision of `risk_score` over every evaluation pair. Ties break
  deterministically on `pair_id`.
- **EvidenceMAP@5** — for each true colluding pair, the AP of the submitted evaluation-phase hand ids
  (at most five, ranked) against the private planted evidence hands. A missed colluding pair scores
  zero. Development-phase hands, and hands where both members were not seated, are invalid.
- **BehaviorMAP** — macro average of the one-vs-rest AP over the three disclosed families
  (directed_transfer / soft_play / coordinated_isolation). A family's score is `risk_score` for pairs
  predicted as that family and 0 otherwise. `other_coordination` is excluded from this term.

### The behaviours

| Family | Definition | Public labels |
|---|---|---|
| directed_transfer | One member deliberately loses chips to the other | yes (148) |
| soft_play | The pair avoids normal aggression against each other | yes (132) |
| coordinated_isolation | The pair avoids conflict with each other while pressuring outsiders | yes (92) |
| other_coordination | An undisclosed fourth mechanism, present only in the evaluation phase | **no** |

The rules state that collusion is episodic: a colluding pair mixes manipulated hands with normal
play, and the relationship is not necessarily active across the whole period. Difficult non-target
patterns are deliberately planted too — tilt, weak play, similar strategies, repeated opponent
selection, winning and losing streaks, and strategy changes.

## 1. Data

| File | Rows | Contents |
|---|---|---|
| players.parquet | 12,000 | Player attributes (account age; experience, stake, region and client buckets) |
| hands.parquet | 2,000,000 | Per hand: table, start time, phase, blinds, board, final pot, players at showdown |
| seats.parquet | 12,000,000 | Hand × seat: **every player's hole cards**, stack, contribution, net chips, fold/showdown flags, won share |
| actions.parquet | 18,609,028 | Ordered betting actions plus the context at decision time (pot, stack, to_call, players_active) |
| development_labels.csv | 1,860 | Development-phase labels (372 positive / 1,488 confirmed non-target) |
| development_evidence.csv | 1,817 | Up to five planted evidence hands per positive pair |
| evaluation_pairs.csv | 112,540 | The scored pairs, with `shared_hands` |
| sample_submission.csv | 112,540 | Submission template |

### Structural facts (verified)

- **400 tables × a fixed pool of 30 players.** Each table has exactly 5,000 hands, and each player
  stays at the same table in both phases. Every pair is closed within one table, so a `tables`
  feature is always 1.
- **Every hand is six-handed.** Six of the table's 30 players are seated per hand. Hands per player
  range from 243 to 2,016 (mean 1,000; 600 development / 400 evaluation), so exposure is uneven.
- **The split is chronological within each table**: the first 60% of a table's hands are
  development, the last 40% evaluation. Globally the data spans 2026-01-01 to 02-02, and because
  tables advance at different speeds the two phases **overlap on the calendar**. Anything aggregated
  per session or per table must therefore be computed within a phase.
- **Blinds** come in three levels: 1/2 (54.5%), 2/4 (35.8%), 5/10 (9.8%). Chip amounts must be
  normalised to big blinds before they can be compared across tables.
- **No rake**: net chips over a hand always sum to zero.
- **Hole cards are observable for every player in every hand** (no nulls). Because the cards of
  players who never reached showdown are visible too, features close to *intent* can be computed
  directly — "folded a strong hand to the partner", "called the partner's raise with a weak hand".
  No production dataset offers this, and it is the single biggest lever in the competition.
- Only 15.6% of hands reach a showdown. The median pot is 9.5 BB.

![hands per day](eda/figs/01_hands_per_day.png)

The two phases overlap on the calendar: the split is per table, not global.

![stakes and showdowns](eda/figs/07_stakes_showdown.png)

### players.parquet

Attributes are distributed almost identically for positive and negative pairs (share of pairs with
matching attribute: experience 0.26 vs 0.27, region 0.30 vs 0.28, client 0.40 vs 0.39; the
distribution of account-age differences matches too). **Player attributes are neither a leak nor a
feature.** At most they serve as a baseline for a player's normal behaviour — their statistics
against everyone other than the partner.

## 2. Labels and evaluation pairs

![label composition](eda/figs/02_label_composition.png)

- 372 of the 1,860 labelled development pairs are positive (20%). The smallest `shared_hands` among
  labelled pairs is 57.
- A positive player almost always appears in exactly one pair (644 players once, 47 twice, 2 three
  times).
- **Evaluation pairs exclude any pair containing a publicly labelled positive player.** There is no
  overlap between labelled development pairs and evaluation pairs, which leaves essentially no room
  to use player identity as a feature.
- 137,739 development pairs share ≥ 57 hands; only 1,860 of them are labelled. **The remaining
  135,879 pairs are unknown**, not negative — this is a positive-unlabelled problem. Assuming they
  are all negative puts the positive rate at 0.27%.
- The 112,540 evaluation pairs are 87.9% of the 128,050 pairs sharing ≥ 38 hands. The 15,510 that
  are absent were removed for containing a publicly labelled positive player.
- Evaluation pairs share a median of 76 hands, fewer than the 108 of labelled development pairs
  because the evaluation phase is 40% of the history against development's 60%. **Features must be
  normalised by `shared_hands` and expressed as rates or BB per hand** (fig. 03).

![shared hands](eda/figs/03_shared_hands.png)

### Evidence hands (development_evidence.csv)

- All 372 positive pairs have evidence: five hands for 340 pairs, four for 21, three for 11.
- Evidence hands are **skewed towards the first part** of the pair's shared-hand sequence (median
  position 0.32; 17% fall in the first tenth, 4% in the last tenth). That is consistent with
  collusion episodes activating early and the pair returning to normal play later (fig. 05).
- Evidence vs non-evidence hands within positive pairs: both members voluntarily entering the pot
  92% vs 36%, both reaching showdown 23% vs 4%, the pair reaching heads-up 48% vs 6%, one winning
  while the other loses 40% vs 10%, median chips moved 2.5 BB vs 0 BB.
- But ranking hands by **chips moved alone** puts the evidence hands at a median rank of 10.5 (mean
  23), so **chip flow cannot carry MAP@5**. Action-level features are required.

![evidence position](eda/figs/05_evidence_position.png)

## 3. Positive vs negative in pair features (from seats)

![pair features by family](eda/figs/04_pair_features_by_family.png)

| Feature (median) | non-target | isolation | transfer | soft_play |
|---|---|---|---|---|
| Gross transfer (BB) | 72 | 151 | **546** | 143 |
| Net flow per hand (BB) | 0.26 | 0.48 | **3.25** | 0.40 |
| Both reach showdown | 0.009 | 0.015 | **0.060** | 0.047 |
| Both enter the pot | 0.27 | 0.37 | 0.36 | **0.41** |
| Largest single-hand transfer (BB) | 9 | 38 | **99** | 22 |

Single-feature AUC (positive vs confirmed negative): both_sd 0.86, both_vpip 0.81, gross 0.80, t_ab
0.75, flow_per_hand 0.73 (fig. 08). `shared`, `span_days` and `imbalance` carry almost nothing
(0.50–0.53).

![feature AUC](eda/figs/08_feature_auc.png)

**Sixteen seats-only features with a 5-fold LightGBM CV**: AUC 0.904, AP 0.775. By family, AUC is
0.956 for transfer, 0.927 for soft_play and **0.788 for isolation** — the hardest. Family
classification among positives is 82.5% accurate.

## 4. Action-level behaviour

![partner-facing action mix](eda/figs/06_partner_facing_action_mix.png)

Splitting the action distribution by whether the previous aggressor was the partner or an outsider
reproduces each family's definition cleanly:

| Family | Facing the partner | Facing outsiders |
|---|---|---|
| directed_transfer | **call 52%**, fold 36%, all-in 5% | call 22%, fold 62% |
| soft_play | **raise 3%** (9% against outsiders), call 38% | fold 55% |
| coordinated_isolation | **raise 22%** (14% against outsiders) | fold 62% |
| non-target | fold 65%, call 24%, raise 10% — essentially the same as against outsiders | fold 66% |

Other observations:

- **The pair reaches heads-up** in 3.4% of hands for non-targets, 9.9% for transfer, 5.7% for
  soft_play and 4.8% for isolation. In evidence hands it is 48%.
- **Heads-up behaviour**: soft_play checks 60% of the time (non-targets 27%), bets 13%, goes all-in
  0.4%. Transfer goes all-in 9% and bets 31%.
- Preflop: soft_play calls 33% in hands involving the partner (non-targets 16%) and raises 11%;
  isolation raises 25%.
- All-in rate against the partner: 4.8% for transfer against 1.4% for non-targets.
- Bet sizing relative to the pot barely separates the families and is weak on its own.

**The key caveat:** hard-negative pairs show nearly the same distribution facing the partner as
facing outsiders. **Tilt and weak play do not pick their opponent**, so the *difference* between
behaviour towards the partner and behaviour towards everyone else is the most promising way to
exclude hard negatives.

## 5. Temporal structure

- For positive and negative pairs alike, shared hands spread over roughly seven days at a median of
  13 hands per day. **The sharing schedule itself is not a signal** (lift 1.61 vs 1.58).
- The gap from an evidence hand to the preceding shared hand matches that of non-evidence hands
  (median 1.3 minutes). Manipulated hands are embedded inside ordinary sessions: they are not a
  temporal burst but a concentration **early in the shared-hand sequence** (§2).

## 6. Hard negatives, unlabelled pairs, and PU learning

Seats features were computed for every development pair sharing ≥ 38 hands: 155,812 unlabelled,
1,488 confirmed negative, 372 positive.

| Single-feature AUC | positive vs confirmed negative | positive vs unlabelled | confirmed negative vs unlabelled |
|---|---|---|---|
| both_sd | 0.856 | 0.856 | 0.505 |
| both_vpip | 0.813 | 0.803 | 0.488 |
| gross | 0.798 | 0.812 | 0.523 |
| flow_per_hand | 0.733 | 0.734 | 0.500 |

- **Confirmed negatives are indistinguishable from unlabelled pairs in seats features** (AUC ≈ 0.5).
  At the seats level the "hard negatives" are not deliberately hard; they are a representative
  sample of non-target pairs. Tilt, weak play and the rest only become hard at the action level.
- Realistic AP (positives against negatives plus unlabelled, a 0.24% positive rate): **0.21** for a
  supervised seats-only model, **0.25** for a PU model that uses the unlabelled pairs as negatives
  (AUC 0.92). That is far below the AP of 0.77 measured by CV on labelled pairs alone, so **PairAP
  on the evaluation set has to be estimated against all candidate pairs**, not just the labelled
  ones.
- The supervised model scores 641 unlabelled pairs (0.41%) above 0.9, a level reached by 34% of
  positives and 0.6% of confirmed negatives. Applying that 0.6% false-positive rate to 156k pairs
  predicts about 930, so **most of those 641 are false positives** and the number of hidden
  positives is smaller. Seats features alone cannot keep the top of the ranking pure.
- The PU model matches the supervised one on positives vs confirmed negatives (AP 0.77 vs 0.77).
  Treating unlabelled pairs as negatives does not damage discrimination, so using all 156k of them
  on the negative side is both safe and useful.

## 7. Action and hole-card features: CV and the reachable evidence score

![CV AP comparison](eda/figs/09_cv_ap_comparison.png)

About 50 features were added to the 16 seats features for the 1,860 labelled pairs — behaviour
towards the partner, behaviour towards outsiders, the difference between the two, hole-card
consistency, and heads-up behaviour — and scored with a 5-fold LightGBM CV:

| Metric | seats only | + action / cards |
|---|---|---|
| AUC (overall) | 0.908 | **0.980** |
| AP (overall) | 0.773 | **0.951** |
| AP isolation | 0.152 | **0.883** |
| AP transfer | 0.831 | **0.950** |
| AP soft_play | 0.648 | **0.875** |
| Family accuracy among positives | 82.5% | **97.8%** |

Top features by importance: both_aggr_multi (both members aggressive while outsiders remain — the
core of isolation), both_vpip, call_rate_fo, both_aggr, call_diff, raise_rate_fo, hu_check, both_sd.

![partner vs other](eda/figs/10_partner_vs_other.png)

Plotting behaviour towards the partner against behaviour towards outsiders puts non-target pairs on
the diagonal — they do not pick their opponent. Transfer pairs stand out on calls to the partner,
soft_play sits low on raises to the partner, and isolation sits high. Tilt and weak play never leave
the diagonal, so **this difference form is what removes hard negatives**.

![hole-card features](eda/figs/12_holecard_features.png)

Hole-card consistency: transfer pairs call the partner's raise with a weak hand (Chen ≤ 2) a median
of 10 times against 0 for non-targets (AUC 0.74), and raising or shoving into the partner with a weak
hand reaches AUC 0.77. Soft_play folds strong hands (Chen ≥ 8) to the partner. Since preflop strength
alone gets this far, a seven-card evaluator for postflop strength should add more.

### Evidence retrieval (EvidenceMAP@5)

![evidence MAP@5](eda/figs/11_evidence_map5.png)

| Method (372 development positives, GroupKFold) | MAP@5 |
|---|---|
| Random | 0.025 |
| Public baseline (transfer + 0.25·gap) | 0.112 |
| Transfer only | 0.184 |
| both_vpip + heads-up flag | 0.206 |
| LightGBM hand classifier (21 features, family not used) | **0.282** (isolation 0.074 / transfer 0.338 / soft_play 0.366) |
| The same, with the family known | **0.310** |

- Evidence hands by family: transfer has both members entering the pot 100% of the time, heads-up in
  67%, 1.6 calls to the partner per hand, 0.56 calls with a weak hand, and a 70 BB pot. Soft_play
  reaches heads-up in 47%, checks 1.6 times heads-up, and has both members at showdown in 35%.
  Isolation has both members aggressive with outsiders still in 39% of the time, and even its
  evidence hands move few chips.
- **Isolation evidence is barely retrievable with these features** (0.07). Within-hand sequence
  features are needed — something like "outsiders folded to the partner's raise, then the pair
  checked it down".
- Evidence hands sit a mean of 17 hands apart and spread over 57% of the pair's time span. They are
  intermittently mixed into normal play rather than forming a contiguous block.

## 8. Conclusions

1. 70% of the score is PairAP, over 156k candidate pairs at a 0.24% positive rate, where a
   seats-only model realistically reaches AP 0.21–0.25. CV on labelled pairs alone (AP 0.77) is
   badly optimistic, so **build a validation frame over all candidate development pairs first**.
2. Action and hole-card features lift labelled CV from AP 0.77 to 0.95 and isolation from 0.15 to
   0.88. **Computing behaviour-level features for every candidate pair is the top priority** —
   especially the partner-versus-outsider difference, both-aggressive (isolation), calling with a
   weak hand (transfer) and checking heads-up (soft_play).
3. Confirmed negatives have the same seats-feature distribution as unlabelled pairs, so PU learning
   with unlabelled pairs as negatives is safe and improves AP (0.21 → 0.25).
4. Evidence retrieval (20% of the score) gets 0.11–0.18 from chip flow and 0.28–0.31 from a hand
   classifier. Sequence features for isolation, and coupling to the family prediction, are where the
   headroom is.
5. Behaviour classification (10%) reaches 97.8% with action features. It is nearly solved; the
   remaining question is holding that accuracy on the top-ranked pairs.
6. `other_coordination` has no public labels and cannot be learned supervised. Treat it as anomaly
   detection: pairs that resemble neither the three families nor non-targets, but whose
   partner-versus-outsider difference is large.
7. Player attributes, the sharing schedule and the table carry no information. Player ids are not
   shared with the evaluation set, so they cannot become a leak feature.

### What this analysis got wrong

Conclusions 1–3 and 7 held for the whole competition. Two did not:

- §7 found isolation evidence "barely retrievable" and I later generalised that into a claim that
  the organiser's choice of which manipulated hands to list was effectively arbitrary, capping
  EvidenceMAP@5. It is not arbitrary: the published 8th-place solution decodes the listing as a
  deterministic sorting rule and scores 0.7218 against my 0.639. A matching distribution over the
  features I had chosen bounded only those features, not the target.
- Conclusion 6's anomaly-detection framing never produced anything for `other_coordination`. What
  did work was a crude divergence rule over the family models — 13 pairs where the one-vs-rest
  maximum collapsed relative to the global risk.
