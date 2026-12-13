# Are Factor Regimes Real?

A robustness study of hidden Markov regimes in equity factor returns, with a small Python package (`markovlab`) for Gaussian and Student-t HMMs, real-time filtering, state alignment and first-passage probabilities.

The question is whether a regime classification survives reasonable changes to the model. A conventional three-state multivariate HMM on the SMB, HML, RMW, CMA and MOM factors gives economically plausible states, but the classification changes substantially when only the emission distribution is switched from Gaussian to Student-t. Splitting the factors into two separately fitted two-state chains, a style chain (HML, MOM) and a structural chain (SMB, RMW, CMA), gives a style classification that is almost unchanged by the same switch.

## Results

All results are for monthly factor returns, January 2004 to December 2017 (168 months), with full-sample (smoothed) state probabilities. Agreement is the share of months in which the Gaussian and Student-t (nu = 5) fits assign the same hard state after the states have been aligned.

| Result | Value | Source |
|---|---:|---|
| Gaussian vs Student-t agreement, monolithic 3-state HMM | 29.8% | `results/key_findings.csv` |
| Gaussian vs Student-t agreement, HML/MOM style chain | 99.4% | `results/alignment_sensitivity.csv` |
| Gaussian vs Student-t agreement, SMB/RMW/CMA structural chain | 77.4% | `results/alignment_sensitivity.csv` |
| BIC-preferred number of states, monolithic model (both families) | 2 | `results/key_findings.csv` |
| Mean market excess return, Value/reversal style with Quality/investment structure | -2.60% per month | `results/key_findings.csv` |
| Market volatility in that combined state | 9.18% per month | `results/key_findings.csv` |
| Mean market excess return, Value/reversal style with Small/cyclical structure | +1.76% (Gaussian), +1.24% (Student-t) per month | `results/key_findings.csv` |

The style-chain and structural-chain agreement rates are identical under all four alignment rules in the package (Euclidean distance between means, symmetric Gaussian KL divergence, Bhattacharyya distance and Gaussian 2-Wasserstein distance), so they do not depend on how the state labels were matched. The three-state BIC result is a further reason not to read much into the three-state monolithic states.

### What can be reproduced from this repository

The raw factor data are not redistributed (see `data/README.md`). With a factor file covering the sample, `scripts/run_research.py` recomputes the three agreement rates, the alignment-rule comparison and the BIC-preferred state counts. It does not compute the state-conditional market returns, which come from an earlier analysis whose code is not in this repository, and neither do the negative results listed below. Those numbers should be read as recorded findings rather than outputs of the current code.

The committed `results/alignment_sensitivity.csv` was written by an earlier version of the script. It contains the style and structural chains only, without the monolithic rows or the `candidate_order` column that the current script adds. The alignment rule used for the 29.8% monolithic figure is not recorded in the committed outputs. Re-running the script on the 2004-2017 sample would settle both points.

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

Prepare a monthly CSV with columns `date,MKT,SMB,HML,RMW,CMA,MOM` (see `data/README.md`; the Kenneth R. French Data Library is the intended source), then run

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

Estimation. `markovlab.hmm.fit_hmm` fits HMMs with full covariance matrices by EM with several k-means starts. Emissions are Gaussian or multivariate Student-t with fixed degrees of freedom; the Student-t M-step uses the usual latent-scale weights. Covariance estimates are shrunk towards their diagonal and floored at a minimum eigenvalue. The fit object reports convergence, the number of iterations and the log-likelihood path.

Probabilities. Three state probabilities are kept apart: predicted, P(S_t | Y_1:t-1); filtered, P(S_t | Y_1:t); and smoothed, P(S_t | Y_1:T). Only the first two are usable for real-time claims. `markovlab.inference.infer_hmm` filters new observations under fixed parameters, optionally continuing from the last in-sample filtered state.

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
scripts/             run_research.py (full-sample robustness), run_walkforward.py
tests/               unit tests, including no-look-ahead checks for walk-forward
results/             key_findings.csv, alignment_sensitivity.csv (see above)
docs/research_note.md
data/README.md       data contract; raw data are not included
CHANGELOG.md
```

## Limitations

The sample is a single 14-year window, and the results have not been checked on other periods in this repository. The degrees of freedom of the Student-t model are fixed at 5 rather than estimated. Agreement between two specifications is evidence of robustness to that one change, not of the states being economically meaningful. The state names (Value/reversal, Momentum-led, Quality/investment, Small/cyclical) are post-hoc labels based on the fitted means.

## Conclusion

The three-state monolithic HMM is not a reliable description of factor regimes in this sample: its classification depends heavily on the emission distribution and BIC does not prefer three states. Separate style and structural chains are more stable, the style chain almost completely so. The economically adverse combination is a value/reversal style state together with a quality/investment structural state; a value/reversal style state with a small/cyclical structural state coincided with positive market returns.
