# Experiments: temporal decoding (Stanislas)

Factual record of the experiments on branch `stanislas/cnn-gru`. All results are on
**validation only** (guitarist 03, 30 complete recordings, 330 reference changes).
The test guitarist (05) was never evaluated. Code, runs and analyses were carried out
with the assistance of Claude (Anthropic); independent verification passes were also
run with Claude agents.

## Problem studied

The selected CNN recognizes supported chords well but predicts about 860 chord
changes for 330 real ones (boundary F1 ≈ 0.35 at ±0.2 s).

## 1. CNN+GRU instead of temporal averaging — negative result

`src/cnn_gru.py`, `scripts/run_cnn_gru.py`. Same data, gain/noise augmentation, conv
trunk and optimizer; only the time reduction changes (mean → per-frame Dense(32) +
GRU(32)). Seeds 42/7/21.

| | CNN | CNN+GRU |
|---|---:|---:|
| Parameters | 49,610 | 55,946 |
| Clip accuracy | 98.1 % | 94.2 % |
| Supported-time accuracy | 84.3 % | 74.6 % |
| Boundary F1 | 0.349 | 0.212 |
| Predicted changes | 860 | 967 |

The GRU works inside one 1 s window, while the errors come from decisions *between*
windows. W&B: [comparison](https://wandb.ai/2vzh54v4bm-cpe-lyon-formation-continue/guitar-chord-recognition/runs/xnutv7kn).

## 2. Wider probability smoothing — no demonstrated gain

`scripts/run_smoothing.py`. Smoothing over 3/5/7/9/11 windows (0.6–2.2 s).
F1 0.349 / 0.361 / 0.362 / 0.346 / 0.325; gains at 5–7 come mainly from one seed.
Accuracy falls because the model abstains more (top score drops under 0.6), not
because it mislabels more. Key finding: 91.5 % of predicted changes are
chord ↔ "unknown" transitions, not chord ↔ chord confusions.
W&B: [smoothing](https://wandb.ai/2vzh54v4bm-cpe-lyon-formation-continue/guitar-chord-recognition/runs/l7ru5b2z).

## 3. Filling short "unknown" gaps — selected on validation (not integrated)

`src/gap_filling.py`, `scripts/run_gap_filling.py`, `scripts/run_gap_split.py`.
Unknown gap of at most X s between two known chords: same chord → filled;
different chords → one boundary at the gap start, middle or end. Gaps at recording
edges and longer gaps stay unknown. No annotated GuitarSet chord lasts under 1 s.

| Setting | Boundary F1 | Supported-time acc. | Unsupported rejection | Seeds passing guardrails |
|---|---:|---:|---:|---:|
| Reference (X = 0) | 0.349 | 84.3 % | 29.6 % | 2 / 3 |
| **End, X = 0.2 s** | **0.393** | 86.6 % | 25.9 % | **3 / 3** |
| End, X = 0.8 s | 0.431 | 89.9 % | 15.2 % | 1 / 3 |
| Middle, X = 0.8 s | 0.384 | 89.7 % | 15.2 % | 1 / 3 |
| Start, X = 0.8 s | 0.282 | 87.2 % | 15.2 % | 1 / 3 |

Guardrails (part 9): supported-time accuracy ≥ 0.80, supported coverage ≥ 0.85,
unsupported rejection ≥ 0.15. End > middle > start for every seed and every X.
W&B: [split comparison](https://wandb.ai/2vzh54v4bm-cpe-lyon-formation-continue/guitar-chord-recognition/runs/jiar7u0n).

**Decision: end, X = 0.2 s** (Stanislas's choice, following Claude's recommendation). The pre-declared rule (guardrails on the seed mean)
selects end, X = 0.8 s, but its mean rejection passes by 0.002 and two of three seeds
fall to about 8 %. End, X = 0.2 s is the only "end" setting meeting every guardrail
for all three seeds: robustness was preferred over the best mean F1.

## Limits

- Validation only: one guitarist, 330 changes reused by all seeds; the three seeds
  share one augmentation draw. Not evaluated on independent data; the frozen test
  set must not be reused for this choice.
- The end-of-gap position was found by inspecting the midpoint results on the same
  validation data; the follow-up grid was fixed only after that first run.
- The decoder announces changes about 0.1 s early on average, even without a gap;
  the cause (strum attack, annotation timing) is not established.
- Filling also converts part of out-of-vocabulary chords (e.g. G7 → G) into known
  labels; 71 % of validation audio is outside the 18-chord vocabulary.
- 572 of 588 exact chord labels have fewer than 20 examples, which is why the
  vocabulary is limited to 18 major/minor chords.
