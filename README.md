# grokking-modular-addition

[![tests](https://github.com/solomonriaz/grokking-modular-addition/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/grokking-modular-addition/actions/workflows/tests.yml)

A one-layer transformer learning (a + b) mod 113 memorises its training set
in 200 steps, then sits at chance on unseen pairs for thousands more before
suddenly generalising ("grokking", Power et al., 2022). This repo:

1. maps when that happens across weight decay and training-set size;
2. reverse-engineers what the trained network computes;
3. shows that the general algorithm is already doing most of the work on
   the training data while test accuracy is still at 8–21%, 1,100–3,000
   steps before it reaches 50%.

The mechanism and the measures follow Nanda et al. (2023), "Progress
measures for grokking via mechanistic interpretability". Everything is
re-implemented and checked across 3 seeds.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="It sits near chance for thousands of steps, then it gets the rule. Line chart: Accuracy on number pairs the model never trained on (weight decay 1, seed 0)">
</picture>

## Setup

- **Task:** all 12,769 pairs (a, b) with a, b < 113. The answer is
  (a + b) mod 113. A random 30% of pairs is used for training and the
  rest for testing, so chance accuracy is 0.9%.
- **Model:** one-layer transformer, d_model 128, 4 heads, ReLU MLP of
  width 512, no LayerNorm. AdamW (lr 1e−3, betas 0.9/0.98), full batch.
- **Batched runs** (`src/model.py`, `src/train.py`). Every parameter has
  a leading "model" axis, so up to 13 runs with different seeds, weight
  decays and data splits train in one pass on the GPU. A run leaves the
  batch 2,000 steps after it reaches 99% test accuracy. Tests check that:
  - the batched forward pass matches a plain causal-attention reference
    model;
  - the batched optimiser matches `torch.optim.AdamW`, run by run;
  - a run's weights do not depend on which other runs share its batch.

## When does it generalise?

From `metrics.json`, written by `python experiment.py`. Each entry is the
step at which test accuracy first reached 99%, or "–" if it had not by
step 25,000. Every run reached 99% *training* accuracy by step 200–300.

**Weight decay** (30% training data):

| Weight decay | seed 0 | seed 1 | seed 2 |
|---:|---:|---:|---:|
| 0 | – (2.6%) | – (1.5%) | |
| 0.03 | – (3.4%) | – (2.4%) | |
| 0.1 | – (5.9%) | – (3.1%) | |
| 0.3 | 21,200 | – (17.4%) | |
| 1 | 6,600 | 12,600 | 6,800 |
| 3 | 3,600 | 2,600 | |

Test accuracy at step 25,000 is in brackets.

**Training-set size** (weight decay 1):

| Training fraction | seed 0 | seed 1 |
|---:|---:|---:|
| 20% | – (3.6%) | – (0.9%) |
| 25% | 10,600 | – (1.5%) |
| 30% | 6,600 | 12,600 |
| 40% | 1,000 | 1,600 |
| 50% | 600 | 800 |
| 70% | 500 | 600 |

- **Weight decay is what makes it grok.** With 0.1 or less, no run
  generalised in 25,000 steps; they memorise and stay there. More decay
  means earlier grokking: about 3,000 steps at 3, against 21,200 or never
  at 0.3.
- **Below about 25% data it stops happening** within this budget. With
  more data the delay shrinks: the gap between memorising and
  generalising is 800–1,400 steps at 40%, and a few hundred at 50% and
  above.
- **Seeds matter a lot near the boundary.** With the same settings, seed 1
  took twice as long as seeds 0 and 2 (12,600 vs ~6,700 steps). At 25%
  data or weight decay 0.3, one seed grokked and the other did not.

## What the network learned

For the three runs with weight decay 1 and 30% data, after 25,000 steps.
A "key frequency" k is one whose logit component cos(2πk(a+b−c)/113)
explains at least 1% of the logit variance. The network turns out to
use only 4 of the 56 possible frequencies.

| | seed 0 | seed 1 | seed 2 |
|---|---:|---:|---:|
| Key frequencies | 1, 19, 38, 42 | 1, 18, 33, 55 | 10, 28, 34, 46 |
| Embedding energy in those 4 frequencies | 97.2% | 89.9% | 95.7% |
| MLP neurons (of 512) with ≥ 80% of variance from one key frequency | 511 | 496 | 472 |
| Logit variance explained by the key-frequency terms | 65.3% | 80.1% | 61.5% |
| Accuracy on all 12,769 pairs, embedding with **only** the key frequencies | 99.98% | 99.70% | 100% |
| Accuracy on all pairs, key frequencies **removed** from the embedding | 0.99% | 1.28% | 1.10% |
| Accuracy on all pairs, 4 random other frequencies removed (min of 10 draws) | 100% | 99.87% | 100% |
| Test accuracy, logits with the key-frequency terms subtracted | 0.0% | 0.0% | 0.1% |

**This is the trig-identity algorithm.**
- Each input is embedded as cos(wa), sin(wa) for a few frequencies w.
- MLP neurons combine the two inputs into terms of cos(w(a+b)) and
  sin(w(a+b)).
- The output reads off cos(w(a+b−c)), which is largest exactly when
  c = a + b mod 113.

The ablations are causal: deleting 4 of 56 frequency pairs from the input
embedding destroys the model, while deleting 4 others does nothing. Which
frequencies get chosen differs from seed to seed. Frequency 1 appears in
two of the three runs.

The key-frequency share of logit variance (61–80%) is lower than the
embedding and neuron numbers. The rest of the logits do not predict
anything on their own: with the key terms removed, accuracy is 0–0.1%.

## The circuit forms before test accuracy catches up

The same analysis, run on checkpoints every 250 steps. The **restricted
loss** keeps only the key-frequency part of the logits. The **excluded
loss** removes it. Both are measured on the training data, which the
model already fits perfectly by step 200.

| Event (step) | seed 0 | seed 1 | seed 2 |
|---|---:|---:|---:|
| Training accuracy reaches 99% | 200 | 200 | 200 |
| Weight norm peaks | 1,000 | 1,000 | 1,000 |
| Excluded training loss rises above 1 | 4,250 | 8,500 | 4,500 |
| Restricted training loss falls below 0.1 | 4,500 | 10,250 | 4,500 |
| Key frequencies explain half the logit variance | 5,250 | 10,750 | 5,500 |
| Test accuracy reaches 50% | 5,600 | 11,500 | 5,700 |
| Test accuracy reaches 99% | 6,600 | 12,600 | 6,800 |

In every seed the order is the same:
- **Memorise** (step 200).
- **The weights grow, then shrink** under weight decay: the norm peaks at
  ~59 at step 1,000 and ends at 35–37.
- **The general circuit takes over while test accuracy is still low.**
  - The restricted loss falls below 0.1, so the Fourier circuit alone
    fits the training data. This happens 1,100–1,250 steps before test
    accuracy reaches 50%, when it is 10–21%.
  - The excluded loss rises above 1, so the fit no longer works without
    the circuit. This happens 1,200–3,000 steps before test accuracy
    reaches 50%, when it is 8–17%.
- **Test accuracy jumps last.** Grokking is not a sudden change in what
  the network learns. It is the visible end of a gradual one: the general
  solution grows under the memorised one until weight decay removes the
  memorisation.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                           # ~10 s
python experiment.py train-wd       # ~75 min on an M4 GPU (MPS)
python experiment.py train-fraction cpu  # alongside, on CPU: ~2 h
python experiment.py analyze        # ~10 min, writes metrics.json
```

Training saves checkpoints in `data/` (not tracked).

## Limitations

- **One task, one architecture.** Modular addition has a known clean
  algorithm; most grokking-like behaviour in larger models is messier.
- **Few seeds.** 2–3 per setting. The seed-to-seed spread is large near
  the boundary, so the "never groks" cells mean "not within 25,000
  steps".
- **float32 training.** Without weight decay, numerical issues in the
  softmax have been proposed as a reason grokking stalls (Prieto et al.,
  2025); that is not separated out here.
- **The 1% threshold for key frequencies is a choice.** The ablations do
  not depend on it: removing the chosen frequencies breaks the model and
  removing others does not.

## License

MIT, for the code in this repository.
