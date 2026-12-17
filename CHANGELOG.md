# Changelog

## 0.5.0 (2026-12-15)

- `scripts/run_research.py` accepts `--start` and `--end` to select the sample window and prints the window it used.
- `scripts/build_factor_csv.py` builds the factor CSV from Kenneth French library files.
- Results rerun on the 2004-2017 sample with data downloaded 13 December 2026. The earlier style-chain (99.4%) and structural-chain (77.4%) agreement figures did not reproduce (80.4% and 67.3%).
- MIT licence added.
- README quick start on simulated data, validation findings table and a coverage badge published by CI.

## 0.4.0

State alignment uses the first two moments of each state rather than only the means.

- `align_by_distribution_distance()` performs Hungarian matching using symmetric Gaussian KL, Bhattacharyya or Gaussian 2-Wasserstein distance. Student-t states are compared through their implied covariance (a moment-matched Gaussian proxy).
- The walk-forward engine defaults to `symmetric_kl` alignment across refits. `mean` alignment remains available.
- `scripts/run_research.py` writes `alignment_sensitivity.csv`, and `scripts/run_walkforward.py` exposes `--alignment-metric`.
- Walk-forward results keep aligned state covariance matrices as well as means.

## 0.3.0

Real-time evaluation.

- `infer_hmm()` evaluates new observations under fixed fitted parameters, optionally continuing from the last in-sample filtered state.
- `forecast_state_probabilities()` propagates state probabilities through the transition matrix.
- `expanding_walk_forward()` standardizes with training-window statistics only, refits before every out-of-sample observation and aligns states across refits.
- `joint_probabilities()` and `joint_transition()` make the independence assumption for parallel chains explicit.
- `scripts/run_walkforward.py` writes out-of-sample predicted and filtered probabilities.

## 0.2.0

Hardening after a code review.

- `filtered`, `smoothed` and `predicted` probabilities are exposed separately with their correct meaning.
- EM returns parameters and state probabilities from the same final E-step.
- Student-t scale matrices are named as such, with covariances available separately.
- Emission likelihoods use Cholesky solves, and covariance estimates use shrinkage and an eigenvalue floor.
- Fit objects report convergence status, iteration count and log-likelihood history.
- Invalid inputs fail explicitly, and state alignment uses the Hungarian algorithm.
- CI on Python 3.10 to 3.13 with lint, format and coverage checks.
