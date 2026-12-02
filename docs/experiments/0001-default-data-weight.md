---
id: 0001-default-data-weight
title: "Default data weight at 125², and does the best weight align in λ̃ or in w_d across 60–120 kHz?"
date: 2026-12-01
outcome: inconclusive
issue: 80
commit: 8220aa3e552fbac8505c87872165a6896c1ea7a5
spec: configs/experiments/0001-default-data-weight.yaml
experiment_dir: outputs/experiments/0001-default-data-weight
device: cpu
variables: continuation.bands, loss.weights.data
baseline: default config at the launch commit (125², one 80 kHz band, w_d = 1)
answer: "No w_d beats the homogeneous start on rmse_brain, so the rule keeps w_d = 1; transfer inconclusive (argmin at the no-op grid end)."
---

# 0001-default-data-weight: Default data weight, and its transfer across frequency

## Question

What should the default data weight `loss.weights.data` be at the 125² Baseline, and do the best weights at 60–120 kHz align in relative PDE weight λ̃ or in `w_d`?

## Hypothesis

λ̃ ≈ λ̃₀·w_p/w_d weights the PDE term. At today's `w_d = 1`, λ̃ ≈ 4e-4 at 80 kHz, far below the literature's balanced regime (#132, `research/penalty-weight.md`). Expect the best `w_d` between 1e-3 and 1e-1 at 80 kHz. Expect `w_d = 1e-4` (λ̃ > 1) to stall again. #97's case-3 sweep was flat for 0.1–100, so the gain may come only below 0.1.

λ̃₀ at the warm start, default problem, 2 mm, median shot (#131 §6 script on HEAD; 80 kHz matches §6):

| band | 60 kHz | 80 kHz | 100 kHz | 120 kHz |
|---|---|---|---|---|
| λ̃₀ | 8.9e-4 | 4.0e-4 | 2.0e-4 | 1.3e-4 |

If the optima align in λ̃, `w_d*` scales with λ̃₀: 6.7× (0.83 decade) from 60 to 120 kHz.

**Metrics:** final iterate. Primary `rmse_brain`; secondary `rmse_skull`, `ssim_brain`, `sat_frac`.

**Decision rule, default (80 kHz band):** take the grid value with the lowest `rmse_brain`. It becomes the default if all of these hold; otherwise the default stays 1:
- it beats `w_d = 1` by ≥ 5 % of `w_d = 1`'s `rmse_brain`;
- `rmse_skull` is no more than 5 % worse;
- `sat_frac` does not rise.

**Decision rule, frequency transfer:** per band, take `w_d*` from a parabola through the argmin of `rmse_brain` and its two neighbours, in log `w_d`. Then fit the slope `s` of log `w_d*` against log λ̃₀ over the 4 bands:
- `s ≥ 0.7`: the optima align in λ̃. Build the λ̃ target (#209).
- `s ≤ 0.3`: the optima align in `w_d`. Don't build it.
- Otherwise inconclusive. The same holds if any band's argmin is at a grid end, or a band is flat (`rmse_brain` varies < 5 % across the grid).

## Design

Factorial sweep, 4 × 7 = 28 runs:
- **`loss.weights.data`** ∈ {1, 1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4}, with `loss.weights.pde = 1` held.
  - 1 is today's default and the upward control.
  - 1e-4 is the low control (λ̃ = 1.3–9 across the bands).
  - The interior has half-decade steps over 1e-3 to 1e-1.
- **`continuation.bands`** ∈ one band each at 60, 80, 100 and 120 kHz, `n_iter` null (20 outer steps of 20 L-BFGS iterations).
- **Baseline:** the default config at the launch commit: 125², one 80 kHz band, `w_d = 1`.
- **Fixed:**
  - the source (tone burst, `f0` = 80 kHz);
  - phantom (analytic Shepp-Logan, #84), grid 125² with PML 15, 76 transducers;
  - budgets, `model_latent` `sigmoid_slowness`, preconditioners none, reg 0.

## Deviations from protocol

- **Runs 06–27 failed to start on the first pass.** Partway through, another session left an uncommitted edit (`GLOSSARY.md`) in the launch checkout, and a run refuses a dirty tree.
  - The launch command was re-run at the same commit (`launch/0001-default-data-weight`), from a clean worktree, with `--out` pointing at the same experiment directory.
  - It resumed the 22 runs; all 28 completed. Same commit, spec and device (cpu).
- The issue body was not edited after the launch comment.

## Assumptions and limitations

- Inverse crime; one phantom; no seeds.
- **Constraint warnings outside 80 kHz, accepted:**
  - 60 and 100 kHz: source amplitude 0.73 of peak.
  - 100 kHz: k·σ_s = 1.21.
  - 120 kHz: source amplitude 0.29 of peak, k·σ_s = 1.45, dispersion 0.62 rad.
  - 100 and 120 kHz: ring undersampled.
- λ̃₀ is the median shot; it spreads 1.2–1.3× across shots.
- A fixed budget per band: the optimum at a larger budget may differ.
- Resolution transfer is link 2 (#226).

## Results

Final iterate, from `summary.csv`. All runs completed. `sat_frac` 0.0049 is 76 of 15 625 interior cells, the transducer count.

| label | w_d | base | rmse_brain | rmse_skull | bias_skull | ssim_brain | sat_frac | rel_data_res | rel_u_err | c_min / c_max | n_eval | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 60khz | 1 | | 44.90 | 1244 | −1195 | 0.114 | 0.0049 | 0.0042 | 0.66 | 1300 / 2902 | 431 | 70 |
| 60khz | 1e-1 | | 48.64 | 1213 | −1165 | 0.065 | 0.0049 | 0.031 | 0.63 | 1300 / 2565 | 432 | 71 |
| 60khz | 3e-2 | | 44.84 | 1214 | −1165 | 0.090 | 0.0001 | 0.101 | 0.62 | 1301 / 2239 | 430 | 82 |
| 60khz | 1e-2 | | 41.47 | 1235 | −1187 | 0.118 | 0 | 0.215 | 0.64 | 1325 / 2006 | 433 | 88 |
| 60khz | 3e-3 | | 32.43 | 1287 | −1239 | 0.190 | 0 | 0.418 | 0.69 | 1355 / 2098 | 433 | 90 |
| 60khz | 1e-3 | | 28.58 | 1308 | −1260 | 0.278 | 0 | 0.534 | 0.74 | 1377 / 1965 | 429 | 86 |
| 60khz | 1e-4 | | 26.33 | 1328 | −1280 | 0.482 | 0 | 0.691 | 0.80 | 1500 / 1500 | 83 | 15 |
| 80khz | 1 | ✓ | 49.02 | 1253 | −1198 | 0.034 | 0.0049 | 0.0021 | 0.71 | 1300 / 2970 | 432 | 69 |
| 80khz | 1e-1 | | 49.58 | 1245 | −1190 | 0.029 | 0.0049 | 0.016 | 0.69 | 1300 / 2935 | 433 | 74 |
| 80khz | 3e-2 | | 47.56 | 1240 | −1185 | 0.031 | 0.0049 | 0.057 | 0.68 | 1300 / 2782 | 430 | 72 |
| 80khz | 1e-2 | | 48.21 | 1234 | −1177 | 0.028 | 0.0049 | 0.134 | 0.66 | 1300 / 2651 | 431 | 72 |
| 80khz | 3e-3 | | 37.73 | 1280 | −1227 | 0.068 | 0 | 0.314 | 0.72 | 1319 / 2520 | 439 | 70 |
| 80khz | 1e-3 | | 30.28 | 1309 | −1260 | 0.154 | 0 | 0.482 | 0.78 | 1322 / 2900 | 437 | 76 |
| 80khz | 1e-4 | | 26.33 | 1328 | −1280 | 0.482 | 0 | 0.742 | 0.90 | 1500 / 1500 | 80 | 14 |
| 100khz | 1 | | 41.68 | 1307 | −1255 | 0.014 | 0.0049 | 0.0009 | 0.85 | 1300 / 3059 | 435 | 79 |
| 100khz | 1e-1 | | 42.25 | 1306 | −1255 | 0.006 | 0.0049 | 0.0085 | 0.84 | 1300 / 3057 | 430 | 78 |
| 100khz | 3e-2 | | 43.74 | 1304 | −1252 | −0.002 | 0.0049 | 0.026 | 0.83 | 1300 / 3058 | 431 | 77 |
| 100khz | 1e-2 | | 48.52 | 1298 | −1244 | −0.038 | 0.0049 | 0.064 | 0.80 | 1300 / 2916 | 431 | 80 |
| 100khz | 3e-3 | | 51.92 | 1290 | −1234 | −0.061 | 0.0008 | 0.166 | 0.78 | 1300 / 2351 | 431 | 79 |
| 100khz | 1e-3 | | 30.62 | 1318 | −1269 | 0.105 | 0 | 0.395 | 0.88 | 1313 / 2973 | 435 | 82 |
| 100khz | 1e-4 | | 26.33 | 1328 | −1280 | 0.482 | 0 | 0.771 | 1.00 | 1500 / 1500 | 83 | 15 |
| 120khz | 1 | | 39.31 | 1321 | −1269 | −0.002 | 0.0049 | 0.0004 | 0.90 | 1300 / 2987 | 430 | 83 |
| 120khz | 1e-1 | | 42.06 | 1320 | −1266 | −0.023 | 0.0049 | 0.0031 | 0.89 | 1300 / 2979 | 429 | 88 |
| 120khz | 3e-2 | | 43.15 | 1320 | −1266 | −0.029 | 0.0049 | 0.011 | 0.88 | 1300 / 2977 | 433 | 86 |
| 120khz | 1e-2 | | 44.91 | 1320 | −1265 | −0.034 | 0.0049 | 0.028 | 0.87 | 1300 / 2868 | 431 | 87 |
| 120khz | 3e-3 | | 42.80 | 1323 | −1266 | −0.031 | 0.0042 | 0.101 | 0.86 | 1300 / 2464 | 430 | 91 |
| 120khz | 1e-3 | | 36.72 | 1324 | −1269 | 0.003 | 0 | 0.227 | 0.88 | 1313 / 2294 | 437 | 96 |
| 120khz | 1e-4 | | 26.33 | 1328 | −1280 | 0.482 | 0 | 0.740 | 1.04 | 1500 / 1500 | 80 | 17 |

**Start row** of the Baseline (`07_80khz_data-1`, homogeneous 1500 m/s): `rmse_brain` 26.33, `rmse_skull` 1328 (`bias_skull` −1280), `ssim_brain` 0.482, `sat_frac` 0, `rel_data_residual` 0.742, `rel_wavefield_error` 0.897.

![Final models, one row per band, one column per w_d](0001-default-data-weight/recovery_grid.png)

![Final metrics against w_d, one line per band](0001-default-data-weight/metric_lines.png)

![Convergence per run](0001-default-data-weight/convergence_faceted.png)

## Conclusions supported

- **No data weight beats the homogeneous starting model in the brain.** Every run whose model moves ends above the start row's `rmse_brain` (26.33) and below its `ssim_brain` (0.482), in every band (table; `metric_lines.png`).
  - So the primary metric ranks weights by how little damage they do, not by how much they recover.
  - Lower `w_d` moves the model less (narrower `c_min`/`c_max`) and does less damage: at 80 kHz, `rmse_brain` 49.0 at `w_d = 1` against 30.3 at 1e-3.
- **Decision rule, default: `w_d` stays 1.**
  - At 80 kHz the argmin is `w_d = 1e-4` (26.33, −46 % against 49.02).
  - Its `rmse_skull` is 6.0 % worse (1328 against 1253), past the 5 % guard.
  - The hypothesis's predicted interior optimum (1e-3 to 1e-1) was not found.
  - **`w_d = 1e-3` is a viable candidate** (human gate): the lowest `rmse_brain` among runs that move (30.28, −38 %), no transducer collapse (`sat_frac` 0), `rmse_skull` 4.5 % worse (1309). The default stays 1 for now.
- **Decision rule, transfer: inconclusive.** Every band's argmin is the 1e-4 grid end, and those runs never moved (next Surprise).
  - Among the runs that moved, every band's lowest `rmse_brain` is also at the 1e-3 end.
- **The skull is not recovered at any weight or band.**
  - `bias_skull` stays between −1165 and −1280 m/s (start −1280), #111 symptom 1.
  - The best skull is at high `w_d` and low frequency (60 kHz, `w_d` 1e-1 / 3e-2: 1213–1214), opposite to the best brain.
- **The data fit and the model error diverge** (#111 symptom 4). At `w_d = 1`, `rel_data_residual` reaches 0.0004–0.004, while `rmse_brain` nearly doubles from the start and `rel_wavefield_error` stays 0.66–0.90.
- **Low `w_d` removes the transducer collapse** (#111 symptom 3).
  - `sat_frac` = 0.0049, i.e. 76 cells, the transducer count, with `c_min` at 1300, in every band at high `w_d`. It is 0 below a band-dependent threshold: 60 kHz ≤ 1e-2, 80 kHz ≤ 3e-3, 100 and 120 kHz ≤ 1e-3.
  - In λ̃ = λ̃₀/w_d, the collapse is gone at λ̃ ≥ 0.089, 0.13, 0.20, 0.13 and present at λ̃ ≤ 0.030, 0.040, 0.067, 0.044. One λ̃ threshold, between 0.067 and 0.089, separates all four bands. In `w_d` the threshold moves 10×.
  - This metric was not the pre-registered transfer readout, so it is post hoc. But it points to **λ̃ alignment**, and it supports H1: the transducers absorb the PDE/data tension when the PDE weight is low.
- **Outside the skull, every run that moves fills the water with ringing**, densest at high `w_d`, with bright high-speed spots on the transducer ring where the collapse is (`recovery_grid.png`). The 60 kHz runs at `w_d` ≤ 3e-3 are the cleanest.

## Conclusions not supported

- That `w_d = 1` is a good default: it keeps that value only because the rule's guard rejected the argmin. On `rmse_brain` and `ssim_brain` it is among the worst values in every band.
- That `w_d = 1e-4` is "the stall returning" (λ̃ > 1): it is an optimiser no-op (Surprises), not a measurement of λ̃ > 1.
- That the optima align in λ̃ or in `w_d`: the pre-registered readout is inconclusive. The collapse threshold above is post hoc.
- Anything about other grids (link 2), budgets, or a moved source `f0`.

## Surprises

- **`w_d = 1e-4` never moves the model.**
  - In all four bands L-BFGS takes 1 iteration per outer step (80 evaluations in total, `lbfgs_iter` 20). `c` stays at 1500 m/s everywhere, and `rel_data_residual` doesn't change at 7 digits.
  - Likely cause: the objective and its gradient scale with `w_d`; `grad_z_norm` is 2e-9 at `w_d = 1`. At 1e-4 the gradient falls under `optimiser.tolerance_grad` (1e-12), or the line search can't resolve a decrease in float32.
  - Fix: scale the tolerances with the objective, or normalise the objective. Either way it's a scratch check before any run below `w_d` ≈ 1e-3.
- **Lower `w_d` helped the brain only by moving the model less**, not by recovering it (hypothesis: a better-posed balance near λ̃ ≈ 0.1–1). Even at λ̃ ≈ 0.4 (80 kHz, `w_d = 1e-3`), `rmse_brain` is 15 % above the start.
- **100 kHz is non-monotone:** `rmse_brain` rises from 41.7 (`w_d = 1`) to 51.9 (3e-3), then falls to 30.6 (1e-3). Possibly the transition between the collapsed and uncollapsed regimes.

## Follow-ups

Settled at the human gate (2026-12-02):

- **[Why does L-BFGS stop at a small data weight?](https://github.com/Commit2Cosmos/Transcranial-Ultrasound-ODIL/issues/229)** (scratch): the `w_d = 1e-4` no-op, with tolerances scaled by `w_d` and float64. Baseline: the default config.
- **[Relative PDE weight vs the sanity checks at 125² (no skull)](https://github.com/Commit2Cosmos/Transcranial-Ultrasound-ODIL/issues/230)** (scratch): #93's cases 1, 2, 2-frozen and 3 over `w_d` ∈ {1, 1e-1, 1e-2, 3e-3, 1e-3}. Baseline: the default config with `truth.extra.c_skull = 1500`.
- **[Working parameter set on a no-skull Shepp-Logan truth](https://github.com/Commit2Cosmos/Transcranial-Ultrasound-ODIL/issues/231)**: `w_d` ∈ {1, 1e-2, 3e-3, 1e-3} × band {60, 80 kHz}, judged visually. Baseline: the default config with `truth.extra.c_skull = 1500`.
- **[Does a known-skull initial model let the brain recover?](https://github.com/Commit2Cosmos/Transcranial-Ultrasound-ODIL/issues/232)**: `init: shepp_logan_skull`, `skull_alpha` × `skull_sigma`. Baseline: the working set from #231.
- **Transducer mask × data weight:** `w_d` ∈ {1, 1e-2, 1e-3} added as a factor to #141 (comment there).
- **λ̃ target (#209):** the post hoc collapse threshold posted there as input.
- **Link 2, [Does the best data weight at 125² transfer to 250²?](https://github.com/Commit2Cosmos/Transcranial-Ultrasound-ODIL/issues/226):** on hold; no interior optimum to transfer.
