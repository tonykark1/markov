# Equity factor regimes in Gaussian and Student-t models

[![ci](https://github.com/tonykark1/markov/actions/workflows/ci.yml/badge.svg)](https://github.com/tonykark1/markov/actions/workflows/ci.yml) [![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/tonykark1/markov/badges/coverage.json)](https://github.com/tonykark1/markov/actions/workflows/ci.yml)

The Python package `markovlab` fits Gaussian and Student-t hidden Markov models to monthly equity factor returns.

## Quick start

After `pip install -e .`, this fits both emission families to simulated two-regime data and measures their agreement the same way the study does. It runs in a few seconds:

```python
import numpy as np

from markovlab.alignment import align_by_distribution_distance, reorder_states
from markovlab.diagnostics import hard_state_agreement
from markovlab.hmm import fit_hmm

# Two persistent regimes in two simulated factors: calm and volatile
rng = np.random.default_rng(7)
states = np.zeros(240, dtype=int)
for t in range(1, 240):
    states[t] = states[t - 1] if rng.random() < 0.95 else 1 - states[t - 1]
X = rng.normal(size=(240, 2)) * np.where(states[:, None] == 1, 3.0, 1.0)

gauss = fit_hmm(X, n_states=2, family="gaussian", random_state=7)
t5 = fit_hmm(X, n_states=2, family="student_t", nu=5, random_state=7)
order = align_by_distribution_distance(
    gauss.means, gauss.covariances, t5.means, t5.covariances, metric="bhattacharyya"
)
g_hard = gauss.smoothed.argmax(axis=1)
t_hard = reorder_states(t5.smoothed, order).argmax(axis=1)
print(f"Gaussian vs Student-t agreement: {hard_state_agreement(g_hard, t_hard):.1%}")
print(f"Gaussian states vs simulated truth: {max(np.mean(g_hard == states), np.mean(g_hard != states)):.1%}")
```

```text
Gaussian vs Student-t agreement: 98.8%
Gaussian states vs simulated truth: 97.5%
```

On clean simulated regimes the two families agree almost everywhere. On the 2004-2017 factor data they agree in 80% of months for the style chain and 36-60% for a three-state model (see [Results](#results)).

## Validation findings

Scope: a research study of regime-model robustness on one 14-year sample of monthly factor returns. It is not a trading or allocation model. See [Limitations](#limitations).

| ID | Area | Finding | Severity | Status | Evidence |
|---|---|---|---|---|---|
| F1 | Reproducibility | The earlier headline agreement figures (99.4% style chain, 77.4% structural chain, 29.8% monolithic) do not reproduce on the current data vintage. | High | Fixed. The rerun figures are reported, and the old ones are marked not reproduced. | `results/key_findings.csv`, [Earlier figures](#earlier-figures-that-did-not-reproduce) |
| F2 | Sample window | The research script could not select the 2004-2017 window the README described. | Medium | Fixed. `--start` and `--end` select the window and print it. | `scripts/run_research.py` |
| F3 | Unverified results | The state-conditional market returns and the forecasting log losses come from code that is not in the repository. | Medium | Open, accepted. Labelled unverified. | [Results](#results) |
| F4 | Model choice | Agreement for the three-state monolithic model depends on the label-matching rule (36.3% to 59.5%), and BIC prefers two states. | Medium | Open, accepted. Reported as a negative result. | `results/alignment_sensitivity.csv`, `results/model_selection.csv` |
| F5 | Model structure | The style and structural chains are combined under an explicit independence assumption, not a factorial HMM. The Student-t degrees of freedom are fixed at 5. | Low | Open, accepted. Documented. | `src/markovlab/parallel.py` |
| F6 | Look-ahead | Walk-forward refits standardise with training-window statistics only and filter new data under fixed parameters. | Low | Mitigated. Tested. | `tests/test_inference_walkforward.py` |

## Reproduce the alignment check

Follow [Installation and tests](#installation-and-tests) and [build the factor file](#reproducing-the-robustness-comparison). With `data/factors.csv` in place, run `python overlap.py .` from the repository root.

The script compares mean-distance and Bhattacharyya pairings for 2004–2017. Expected counts are 100 mean-only matches, 61 Bhattacharyya-only matches, zero shared matches and seven months with neither. See [the state orders](results/alignment_sensitivity.csv) for all four rules. The replay script accompanies this README separately from the original release.

![Headline chart](Headline.png)

[Vector chart](Headline.pdf) · [Original evidence](https://github.com/tonykark1/markov/blob/0e9cbd556a3d37e7f609d052c2ac27f75317bfb6/results/alignment_sensitivity.csv) · [Method](https://github.com/tonykark1/markov/blob/0e9cbd556a3d37e7f609d052c2ac27f75317bfb6/scripts/run_research.py)

Claude and Codex assisted throughout this study. Full author verification is pending.

## Results

All results are for monthly factor returns from the Kenneth R. French Data Library, January 2004 to December 2017 (168 months), with full-sample (smoothed) state probabilities. Agreement is the share of months in which the Gaussian and Student-t (nu = 5) fits assign the same hard state after the states have been aligned. The figures below come from running `scripts/run_research.py` with its default settings on the library files downloaded on 13 December 2026 (built from the October 2026 CRSP database). The outputs are in `results/`.

| Result | Value |
|---|---:|
| Gaussian vs Student-t agreement, monolithic 3-state HMM | 36.3% to 59.5%, depending on the alignment rule |
| Gaussian vs Student-t agreement, HML/MOM style chain | 80.4% under all four alignment rules |
| Gaussian vs Student-t agreement, SMB/RMW/CMA structural chain | 67.3% under all four alignment rules |
| BIC-preferred number of states, monolithic model (both families) | 2 |

The four alignment rules are Euclidean distance between state means, symmetric Gaussian KL divergence, Bhattacharyya distance and Gaussian 2-Wasserstein distance (`results/alignment_sensitivity.csv`). For the monolithic model they choose three different state mappings, so even the size of its fragility is not well defined. For the two chains every rule chooses the same mapping. The style-chain result does not depend on the random seed or the number of EM restarts: five seeds with 6 or 30 restarts reach the same log-likelihoods and the same 80.4%. The structural chain gives 66.7% when EM is allowed 300 rather than 120 iterations. BIC prefers two states over three in both families (`results/model_selection.csv`), a further reason not to read much into the three-state monolithic states.

### Earlier figures that did not reproduce

An earlier version of this study reported agreement of 29.8% for the monolithic model, 99.4% for the style chain and 77.4% for the structural chain on the same 2004-2017 window. Rerunning the current code on the current data vintage does not reproduce them. The style-chain figure in particular falls from 99.4% to 80.4%, and that 80.4% is stable across seeds and restarts. The likely causes are revisions to the factor data since the original download or differences in the original estimation settings, but the original data file and settings were not kept, so this cannot be checked. The earlier figures are kept in `results/key_findings.csv`, marked as not reproduced.

The same earlier analysis reported state-conditional market excess returns: -2.60% per month (volatility 9.18%) when a value/reversal style state coincided with a quality/investment structural state, and +1.76% (Gaussian) or +1.24% (Student-t) when it coincided with a small/cyclical structural state. The code that produced them is not in this repository, and they were computed from state classifications that the rerun does not reproduce, so they should be treated as unverified.

### Negative results

The following extensions were tried in the earlier analysis and did not help. The code for them is not part of this repository.

1. The factor-risk state was not a stable early-warning signal for macroeconomic shocks.
2. Raw factor covariates did not improve next-state transition forecasts.
3. Macro and diversification parent layers did not improve next-month factor-state forecasts out of sample. The out-of-sample log loss was 1.126 for the full hierarchy against 1.066 for a static Markov benchmark.
4. Rolling factor-network concentration described regimes but did not reliably lead regime switches.

## Installation and tests

Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

The test suite (62 tests) runs in about ten seconds. CI runs Ruff and pytest with a coverage floor on Python 3.10 to 3.13.

## Reproducing the robustness comparison

Download `F-F_Research_Data_5_Factors_2x3_CSV.zip` and `F-F_Momentum_Factor_CSV.zip` from the Kenneth R. French Data Library, unzip them into `data/`, and build the monthly CSV (columns `date,MKT,SMB,HML,RMW,CMA,MOM`, see `data/README.md`):

```bash
python scripts/build_factor_csv.py data/F-F_Research_Data_5_Factors_2x3.csv data/F-F_Momentum_Factor.csv --output data/factors.csv
```

Then run

```bash
python scripts/run_research.py data/factors.csv --start 2004-01-01 --end 2017-12-31 --output results/reproduced
```

The script fits Gaussian and Student-t monolithic HMMs for K = 2, 3, 4 and the two-state style and structural chains, and writes `model_selection.csv`, `alignment_sensitivity.csv` (with the state permutation chosen by each alignment rule) and `robustness_summary.csv`. On a laptop it takes about two minutes for 168 months. It is a full-sample comparison, not a real-time experiment.

For real-time state probabilities, `scripts/run_walkforward.py` refits the model before every out-of-sample month using only earlier data:

```bash
python scripts/run_walkforward.py data/factors.csv --columns HML,MOM --initial-train 72 \
  --states 2 --family student_t --alignment-metric symmetric_kl --output results/walkforward_style.csv
```

Because it refits once per month, this takes several minutes (about eight minutes for 96 out-of-sample months with the default settings).

## Methods

Estimation. `markovlab.hmm.fit_hmm` fits HMMs with full covariance matrices by EM with several k-means starts. Emissions are Gaussian or multivariate Student-t with fixed degrees of freedom. The Student-t M-step uses the usual latent-scale weights. Covariance estimates are shrunk towards their diagonal and floored at a minimum eigenvalue. The fit object reports convergence, the number of iterations and the log-likelihood path.

Probabilities. The package computes predicted P(S_t | Y_1:t-1), filtered P(S_t | Y_1:t) and smoothed P(S_t | Y_1:T) probabilities. Only the first two are usable for real-time claims. `markovlab.inference.infer_hmm` filters new observations under fixed parameters, optionally continuing from the last in-sample filtered state.

For Student-t emissions the fitted matrix is a scale matrix, and `fit.covariances` returns the covariance nu / (nu - 2) times the scale matrix.

Walk-forward evaluation. `markovlab.walkforward.expanding_walk_forward` standardizes each out-of-sample observation with statistics from the training window only, refits before every out-of-sample row and aligns each refit to the previous one in the original data scale.

State alignment. State labels are arbitrary, so fits must be aligned before they are compared. `markovlab.alignment` solves the assignment problem (Hungarian algorithm) on a distance matrix between states. Mean-only Euclidean distance is available, as are three distances that also use the covariance matrices: symmetric Gaussian KL, Bhattacharyya and Gaussian 2-Wasserstein. For Student-t states these use the implied covariance, so the comparison is between moment-matched Gaussians, not an exact Student-t divergence.

Parallel chains. The style and structural chains are fitted separately. `markovlab.parallel` combines their probabilities and transition matrices (a Kronecker product) under an explicit independence assumption. This is not a factorial HMM, which would require joint latent-state inference and a joint likelihood. If the chains interact materially, a factorial or coupled HMM would be needed.

First passage. `markovlab.first_passage` computes the probability of reaching a given state within h steps, from a known state or from a probability vector over states, and the expected hitting time. These probabilities are conditional on the fitted model and inherit its specification sensitivity.

## Example

```python
import numpy as np
from markovlab.hmm import fit_hmm
from markovlab.inference import infer_hmm

X = np.random.default_rng(7).normal(size=(240, 2))
fit = fit_hmm(X[:200], n_states=2, family="student_t", nu=5, random_state=7)

# Filter observations that arrive after the estimation sample.
new = infer_hmm(fit, X[200:205], continuation=True)
new.filtered[-1]    # P(S_t | data up to t)
new.predicted[-1]   # prior for the last row, before it was observed
```

## Repository layout

```text
src/markovlab/       package: hmm, inference, walkforward, alignment, parallel,
                     diagnostics, first_passage
scripts/             build_factor_csv.py, run_research.py (full-sample robustness),
                     run_walkforward.py
tests/               unit tests, including no-look-ahead checks for walk-forward
results/             rerun outputs (alignment_sensitivity, model_selection,
                     robustness_summary) and key_findings.csv with sources
docs/research_note.md
data/README.md       data contract. Raw data are not included
CHANGELOG.md
```

## Limitations

The raw factor data are not redistributed, and the library revises its files, so reruns on a later vintage may differ again. The sample is a single 14-year window, and the results have not been checked on other periods in this repository. The degrees of freedom of the Student-t model are fixed at 5 rather than estimated. Agreement between two specifications is evidence of robustness to that one change, not of the states being economically meaningful. The state names (Value/reversal, Momentum-led, Quality/investment, Small/cyclical) are post-hoc labels based on the fitted means.

## Conclusion

The three-state monolithic HMM is not a reliable description of factor regimes in this sample: its classification depends heavily on the emission distribution, the measured agreement depends on the label-matching rule, and BIC does not prefer three states. Separate style and structural chains are more stable and their agreement does not depend on the matching rule, but on current data the style chain agrees in about four months out of five, not almost always as originally reported. The economic interpretation of the combined states rests on earlier figures that have not been reproduced here.
