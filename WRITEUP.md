# 19th place: From counterfactual policy to pair evidence

Selected entries: **v47** and **v45**. v47 is the one that counted, finishing **19th of 367** on the
private leaderboard with **0.91199** (public 0.90645). Code and instructions: `REPRODUCE.md` in the
linked repository.

## Approach

Three outputs, three models: rank every evaluation pair, label the behaviour, and pick five shared
hands that justify the call. The pair models and the evidence rankers share a common substrate — one
row per (pair, shared hand), 314 columns — but they are trained separately, so risk and behaviour can
stay fixed while the ordering of the supporting hands changes.

The signal at the centre of the solution is not chip flow. It is **deviation from a counterfactual
policy, split by who the deviation is aimed at**.

## The counterfactual policy

A multiclass LightGBM model estimates P(action | situation, the actor's own cards). It is fitted per
street on a random sample of 4 M actions, excluding the hands of labelled positive pairs, and then
scores all 18.6 M. Inputs are the situation as the actor sees it: pot, price, stack, position, prior
aggression, Chen score, and the actor's rank among the players still live. Post-action quantities are
excluded — leaving `amount` in raised accuracy from 0.79 to 0.9990 and made the feature useless.

Each action then carries a surprise, −log P(observed). A single sum of surprise per player is a weak
feature (AUC 0.87, no ranker gain). Splitting it is what works. For every pair we aggregate the same
deviations three ways: decisions taken **facing the partner's** aggression, decisions taken facing
**everyone else**, and their difference; then decisions taken while the partner is merely **still
live** in the pot, which catches check-downs, limps and multiway avoidance that the facing-split
misses. On the leaderboard the partner-versus-others contrast was worth +0.0295 and the
partner-alive context a further +0.0063 — together about four fifths of the climb from 0.862 to 0.906.
The largest single step, +0.070, came earlier, from within-hand sequence features and 7-card hand
evaluation.

## Pair risk

Development gives 372 confirmed targets and 1,488 confirmed non-targets out of ~157,000 candidate
pairs; the rest are unknown, not negative. Unlabelled pairs enter training at weight 0.3, and the 167
unlabelled pairs an earlier generation scored above 0.3 enter as weak positives.

Hand-level modelling feeds the pair model. A PU classifier scores each (pair, hand) — one general
model plus one per family — and its per-pair aggregates (max, top-3, top-5, counts above thresholds)
are the strongest single features we have, at AUC 0.997 alone. The pair model is LightGBM with
`extra_trees` (2000 trees, 10 seeds), rank-averaged with three one-vs-rest family models and with a
second build whose hand-level model additionally sees the partner's hole cards. Training adds three
hand-subsampled copies of the development pairs, because evaluation pairs share fewer hands
(median 76 versus 102).

## Evidence

Recall is not the problem: 96% of planted hands are already inside the model's top 12. The loss is
ordering. Stage one is a LambdaRank ranker per family. Stage two re-ranks that shortlist using
features no per-hand model can see: for each candidate, its **agreement with the rest of the
shortlist** — leave-one-out z-score and absolute distance over 22 hand properties. Evidence hands of
a pair resemble each other. The largest single gain came from adding *direction-carrying* properties
(which member lost, led, showed down, folded): a pair's planted hands share a direction, and the
symmetric quantities we had been using could not express it. Development MAP@5 rose 0.6914 → 0.700
and the leaderboard +0.0020. The final score is a 50/50 within-pair rank blend of the two-stage score
and a separate `extra_trees` ranker set.

## Measurement

Three disciplines mattered more than any model choice.

**Determinism first.** `polars`' `unique()` without a sort randomised a 4,000-pair negative sample,
so two identical runs produced different models. Every conclusion drawn before that fix was void.

**Know the noise floor.** Rebuilding one configuration moves the public score by 0.00035; retraining
the hand-level model moves the development metric by ±0.005. Candidates had to hold up across two
seed sets.

**Pick the right local metric.** AP over all unlabelled pairs penalises a model for ranking hidden
positives highly, and twice pointed the wrong way. AP with the suspected hidden positives excluded
tracked the leaderboard.

One probe decomposed the score: v47 with every evidence cell set to `NO_EVIDENCE` scored 0.77871, so
evidence MAP@5 = 0.639. Nearly all of the gap to the leaders is evidence, not detection.

## What did not work

With numbers in `EXPERIMENTS.md`, because the negatives were most of the work: AAAI-13 collusion
tables, a likelihood ratio between policies with and without the partner's hidden cards,
decision-equity and EV-loss features, per-hand maxima, session metadata (a phase leak — session
statistics must be computed within phase), sequence models (GRU, Transformer, SetRank-style attention
over the shortlist), XGBoost rankers including `rank:map`, kNN, PU bagging, attention-MIL over the
hand set, feature selection (the apparent +0.009 vanished under nested selection), and adversarial
reweighting. One structural finding held: coordination does not persist across the
phase boundary. One was wrong. I concluded the organiser's choice among a pair's manipulated hands
was effectively arbitrary, capping evidence MAP@5 near my 0.639. It is not — the published 8th-place
solution decodes the listing as a deterministic sorting rule and reaches 0.7218. Abandoning that
search cost me most of the remaining gap.

## Limitations

Cross-validation stratified by group and family rather than holding out whole player pools, so 37
players appear in more than one fold and local estimates are optimistic.

`reproduce_v47.sh` ran end to end in an empty directory; its output, submitted after the deadline,
scored 0.90573 public and **0.91302** private. It is **not byte-identical** (risk Spearman 0.973), so
the pipeline reproduces the method and its performance, not the artefact. That run exposed five
latent defects, all fixed and listed in `REPRODUCE.md` §5.

This is synthetic data: a high score identifies planted patterns, not intent.

## Five evidence case reviews

All hands were re-read from the logs; both members are seated in each. These are observable patterns
with plausible innocent readings, not findings of guilt.

**1. PD91D4EB58627 — `HCF915E3013CFE9`, `H95B832C81665BD`, `H31ECA94B2242AB`.**
On `T♥9♣5♠3♠A♣` one member holds `2♦4♠` — a made straight, the best hand — and folds it to the
partner's 24 bb river shove after betting 10 bb on the flop and calling 25.5 bb on the turn; the
partner holds `A♦K♦`, one pair.
Later the same member limps `A♠J♠` and folds to the partner's 1.5 bb raise, and folds top pair to a
32.5 bb bet from `A♥K♠`. *Benign alternative:* a straight completed by the board's low cards is
easy to miss, and a river shove is a defensible fold; limping then folding a suited ace is tight but
ordinary.

**2. P1C5835D46C12 — `H528EAD7CC2E9E1`, `H8005E3439395C5`.** On `A♦4♦Q♣` a member checks and folds
top pair of aces (`A♠J♠`) to a 6.5 bb bet from `7♥J♥`, which has no pair. In the other hand the same
member fires 14 bb and 58 bb with `T♥3♣`, which never pairs, into the partner, who calls with pocket
eights; 79.5 bb changes hands. *Benign alternative:* a weak kicker on a coordinated board justifies a
tight fold, and a failed two-street bluff is a normal line.

**3. P854279F82514 — `H91340BC94F0DE1`, `H0E76A393BC6CF7`.** On `3♦6♥K♠` a member holds `6♦K♥`, two
pair, checks and folds to a 3.5 bb bet. On `8♠Q♦3♥` the same member folds top pair (`T♠Q♥`) to an
8.5 bb bet from middle pair. *Benign alternative:* both pots are tiny, and folding one pair to a
continuation bet is common; the two-pair fold is harder to explain, but a single hand proves nothing.

**4. P074E4EC05254 — `H9ABC3071382233`, `HAFEDB7077CCF85`.** On `5♦4♦7♣8♣4♥` a member holds `T♦6♠`,
a straight, flat-calls the partner's 6.5 bb turn bet and checks the river behind, never raising. In
the other hand the same member raises preflop and abandons the flop to the partner's 5.5 bb bet.
*Benign alternative:* flat-calling a straight in a four-way pot keeps worse hands in, and checking
the river is pot control.

**5. P9D260C9DB52B — `H8530B8B85B08DA`, `H765FF1F0D673BB`, `H71C3E2288D4492`.** In a multiway
three-bet pot a member four-bets to 14 bb with `Q♦T♠` and folds after the partner five-bets to 41 bb
and a third player six-bets; the partner goes on to win 193.5 bb. The other two cited hands are
small preflop pots in which the same member opens and folds, or folds to the partner's open. *Benign
alternative:* a light four-bet abandoned to a five-bet and a third player's six-bet is standard, and
the remaining hands are unremarkable folds.
