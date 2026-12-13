# How much data does strategic classification need?

CPSC 4610 final project (Topic 10). Sofia Bonazzola.

Code for the project report. It implements Algorithm 1 from Hardt et al. (2016) for a linear cost and compares its sample-size bound with what happens on the review-spam data from Levanon & Rosenfeld (2021).

## How to run

Needs Python 3.12 or later.

```bash
make install   # install the pinned packages
make all       # download the data, run the tests and every experiment (~10 min)
```

The numbers go to `results/` and the figures to `figures/`. The seeds are fixed, so reruns give the same results.

## Files

- `strategic/` the code: Algorithm 1, the bounds, the race model and the smoothed data
- `experiments/` one script per experiment
- `tests/` checks, e.g. that the fast Algorithm 1 matches playing the game directly

## Data

`make data` downloads it from github.com/SagiLevanon1/scmp (commit `de7a617`). It has 7,076 reviews with 15 features, labelled legit or spam. The cost vector α is also theirs.
