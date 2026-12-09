---
title: 'epanet-ident: Practical Parameter Identifiability, Optimal Calibration Sensor Placement, and Conformal Uncertainty Quantification for EPANET Water Distribution Models'
tags:
  - Python
  - hydraulics
  - water distribution networks
  - EPANET
  - WNTR
  - parameter identifiability
  - optimal experimental design
  - conformal prediction
authors:
  - name: Ardıl Baran
    affiliation: 1
affiliations:
  - name: Istanbul Technical University (ITU), Istanbul, Turkey
    index: 1
date: 09 December 2026
bibliography: paper.bib
---

# Summary

Water distribution network (WDN) hydraulic models built in EPANET are routinely calibrated against sparse Supervisory Control and Data Acquisition (SCADA) pressure and flow records before being deployed for operational forecasting, leakage management, and capital planning. In practice, engineers often optimize dozens of pipe roughness groups, nodal demand multipliers, emitter leakage coefficients, and valve settings simultaneously using only a handful of pressure loggers. Because Hazen–Williams headloss obeys $\Delta h \propto (Q / C)^{1.852}$, scaling pipe roughness $C$ and demand $Q$ proportionally leaves nodal pressures nearly invariant in the absence of flow measurements, causing calibration optimizers to converge to non-unique parameter estimates that degrade sharply under altered operating regimes.

`epanet-ident` is an open-source, strictly typed Python 3.12+ library and command-line interface (CLI) built natively on top of EPANET 2.2 via WNTR [@Klise2017]. It answers a foundational pre-calibration and operational question: *"What do your sensors actually tell you about your EPANET hydraulic model?"* The package integrates four closely coupled inverse-problem workflows:

1. **Bound-safe hydraulic sensitivity Jacobians** over grouped or per-element roughness, demand multiplier, emitter leakage, and scalar valve-setting parameters;
2. **Practical parameter identifiability diagnostics** via the noise-weighted Fisher Information Matrix (FIM), direct singular-value decomposition (SVD) Cramér–Rao lower bounds, Brun collinearity indices [@Brun2001; @Brun2002], and automatic largest-identifiable-subset search;
3. **Optimal calibration sensor placement** using thin-QR / SVD experimental design (D-, A-, and E-optimality) grouped by physical sensor location across extended-period simulation (EPS) timesteps; and
4. **Calibrated hydraulic uncertainty bands and anomaly detection** combining First-Order Second-Moment (FOSM) linearization, seeded nonlinear Monte Carlo ensembles, and distribution-free split-conformal and locally-scaled conformal prediction [@Lei2018] scored with the Winkler interval score [@Winkler1972].

# Statement of Need

The open-source WDN software ecosystem provides mature tools for hydraulic simulation, contamination detection, and synthetic benchmark data generation, yet lacks a unified, numerically rigorous library for calibration identifiability and uncertainty quantification:

- **WNTR** [@Klise2017] provides Pythonic EPANET 2.2/2.0 simulation and resilience analysis, but does not compute parameter sensitivity Jacobians, Fisher Information diagnostics, Brun collinearity subsets, or conformal uncertainty intervals.
- **Chama** [@Klise2020] solves mixed-integer sensor placement problems for *event and contamination detection* (minimizing detection time or impact), which is mathematically distinct from maximizing Fisher Information for *continuous parameter calibration*.
- **EPyT-Flow** [@Artelt2024] and benchmark suites such as **BattLeDIM** [@Vrachimis2022] focus on SCADA scenario generation and machine-learning fault benchmarks rather than local/practical parameter identifiability or Fisher-optimal calibration design.

`epanet-ident` fills this exact inverse-problem white space. It wraps WNTR's EPANET 2.2 engine through a clean `ForwardModel` protocol so all numerical linear algebra and statistical routines are verified analytically against closed-form models as well as end-to-end on real extended-period EPANET hydraulics.

# Mathematical & Software Architecture

All hydraulic inputs and outputs strictly adhere to WNTR internal SI units (`m` for pressure/head/length/diameter, `m^3/s` for flow/demand, dimensionless Hazen–Williams `C`, `m` for Darcy–Weisbach roughness, and `m^3/(s * m^n)` for emitter coefficients), preventing silent unit-conversion bugs.

## Bound-Safe Jacobians and EPANET Engine Safeguards

`compute_jacobian` evaluates central or forward finite-difference derivatives $\partial y / \partial \theta$ with automatic one-sided fallback whenever a parameter lies at or near a physical bound (such as zero-nominal leak emitters with lower bound `0.0`) and a scale-aware perturbation floor (`abs_step=1e-12`) that accurately resolves smooth Darcy–Weisbach PVC roughness ($\varepsilon \approx 1.5\times 10^{-6}\text{ m}$).

Each evaluation of `EpanetForwardModel` deep-copies the network model and executes EPANET 2.2 inside an isolated `tempfile.TemporaryDirectory` after switching working directory under a process-local lock—leaving zero stray `.inp`, `.rpt`, `.bin`, or `enXXXXXX` scratch files even when the caller's working directory is read-only. Multi-worker execution defaults to `ProcessPoolExecutor` with picklable top-level workers to avoid native C-library thread contention on large networks. In addition, `EpanetForwardModel` detects hydraulic non-convergence even under `UNBALANCED CONTINUE`, rejects non-scalar `GPV` headloss-curve valves and unsupported EPANET 2.0 pressure-driven demand configurations, and automatically switches `inpfile_units` to `LPS` when `emitter_exponent != 0.5` to prevent WNTR's hardcoded square-root GPM emitter conversion bias.

## SVD-Based Practical Identifiability Diagnostics

Given independent observation noise standard deviations $\sigma_i$ and positive parameter characteristic scales $s_j$ (defaulting to $|\theta_{0,j}|$, or explicit positive `scale` for zero-nominal parameters), the noise-whitened dimensionless Jacobian $\tilde{J}_{ij} = (s_j / \sigma_i) (\partial y_i / \partial \theta_j)$ yields the root-mean-square sensitivity $\delta^{\mathrm{msqr}}_j = \sqrt{\frac{1}{m}\sum_i \tilde{J}_{ij}^2}$ and Brun collinearity index $\gamma_K = 1 / \sigma_{\min}(\hat{J}_K)$ on unit-norm columns [@Brun2001; @Brun2002].

Crucially, `analyze_identifiability` computes singular values, numerical rank, condition number, and nullspace-aware Cramér–Rao standard errors directly from the full-$V$ SVD of $\tilde{J}$ rather than eigendecomposing the normal matrix $F = \tilde{J}^T \tilde{J}$. Avoiding condition-number squaring preserves numerical accuracy up to $\kappa(\tilde{J}) \sim 10^{14}$ and ensures that parameters with non-negligible nullspace projection receive $\mathrm{SE}_{\mathrm{CR}} = \infty$ rather than misleading finite pseudoinverse values. An exact exhaustive subset search ($p \le 12$) or greedy + 1-swap search ($p > 12$) identifies the largest practically identifiable subset satisfying $\gamma_K \le \gamma_{\max}$ (default `15.0`) together with plain-language confounding explanations.

## QR/SVD Optimal Calibration Sensor Placement

Each candidate physical sensor $s$ (e.g., `pressure:J4` or `flow:P1`) aggregates all its EPS timesteps into a thin-QR upper-triangular factor $R_s = \mathrm{qr}(\tilde{J}_s, \mathrm{mode}=\text{"r"})$. Candidate additions evaluate singular values of stacked factors $[R_{\text{curr}}; R_s]$ in $O(p^3)$ linear algebra without re-running EPANET or forming squared Fisher blocks, eliminating floating-point roundoff traps in rank-deficient A-optimality ($-\sum_j (\sigma_j^2 + \lambda)^{-1}$) and E-optimality ($\sigma_{\min}^2$, with D-optimal rank-building tie-breaking). Dead/zero-gain sensors are skipped automatically. Under non-uniform deployment costs `sensor_costs`, D-optimality ($\sum_j \log(\sigma_j^2 + \lambda)$) incorporates the single-element safeguard of @Khuller1999 to retain its $\frac{1}{2}(1 - 1/e)$ budgeted submodular approximation guarantee.

## Conformal Uncertainty Bands and Anomaly Detection

`epanet_ident.uncertainty` provides linearized FOSM propagation (`propagate_linearized`), seeded nonlinear Monte Carlo ensembles (`propagate_monte_carlo` with honest failed-run reporting), and distribution-free split-conformal and locally-scaled (studentized) conformal calibration (`calibrate_conformal`) using the exact finite-sample quantile at rank $k = \lceil (n_{\mathrm{cal}} + 1)(1 - \alpha) \rceil$ [@Lei2018]. Locally-scaled conformal normalizes residuals by $\hat{\sigma}_i = \sqrt{\sigma_{\text{ens}, i}^2 + \sigma_{\text{obs}, i}^2}$, cleanly unifying heterogeneous pressure (`m`) and flow (`m^3/s`) channels under dimensionless nonconformity scores. Coverage, sharpness, out-of-band anomalies, and Winkler interval scores [@Winkler1972] are summarized via `evaluate_coverage`.

# Reproducible Benchmark Results

All results below are directly reproduced by running `python examples/benchmark_study.py --mode synthetic` (seed `42`, zero external files required) on the built-in 2-loop, 12-junction, 1-reservoir, 1-tank, 16-pipe, 24-hour EPS network with 5 calibration parameters (3 pipe-diameter roughness cohorts and 2 diurnal demand zones) and 15 candidate sensors (12 pressure junctions and 3 trunk flow meters).

## 20-Trial Nonlinear Calibration Recovery

Starting from a single deployed pressure logger (`pressure:J12`), 20 independent ground-truth parameter realizations ($\pm 15\%$ uniform perturbations around nominal) with noisy SCADA observations ($\sigma_p = 0.15\text{ m}$, $\sigma_q = 0.001\text{ m}^3/\text{s}$) were recovered via noise-weighted nonlinear least squares (`scipy.optimize.least_squares`, `diff_step=5e-3`):

| Monitoring Design | Brun $\gamma$ | Mean Rel RMSE | Median Rel RMSE | P90 Rel RMSE | Max Rel RMSE |
|---|---:|---:|---:|---:|---:|
| Baseline 1 sensor (`pressure:J12`) | 64.43 | 15.15% | 14.62% | 23.26% | 26.12% |
| +3 Random sensors (fresh per trial) | 30.71 (median) | 2.90% | 2.48% | 4.19% | 10.64% |
| +3 D-Optimal (`flow:P1, pressure:J3, pressure:J11`) | 7.97 | 0.89% | 0.77% | 1.44% | 2.37% |
| +3 A-Optimal (`flow:P1, pressure:J1, pressure:J4`) | 5.48 | 0.67% | 0.64% | 1.09% | 1.50% |

Adding three Fisher-optimal sensors reduces Brun collinearity from `64.43` to `5.48–7.97` (resolving all 5/5 parameters) and slashes mean nonlinear calibration RMSE by **17.0× (D-optimal)** and **22.5× (A-optimal)** relative to the single-sensor baseline—and by **3.3× to 4.3×** compared to random three-sensor placements. Consistent with optimal experimental design theory, A-optimality achieves the lowest parameter RMSE (`0.67%` mean, `1.50%` max) because it directly minimizes the trace of the asymptotic parameter covariance matrix.

## Uncertainty Calibration and Seeded Defect Detection

On the D-optimal 4-sensor network, four 90% ($\alpha = 0.10$) interval methods were evaluated across 20 calibration episodes, 20 held-out nominal episodes, and two seeded hydraulic anomalies—closing interior pipe `P4` and introducing a hidden burst leak emitter ($C = 5\times 10^{-3}\text{ m}^3/(\text{s}\cdot\text{m}^{0.5})$) at junction `J7`:

| Method | Nominal Coverage | Mean Width | Nominal Winkler | Defect 1 (`P4` closed) Flag Rate | Defect 1 Winkler | Defect 2 (`J7` leak) Flag Rate | Defect 2 Winkler |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uncalibrated FOSM (+obs noise) | 92.9% | 4.312 | 4.834 | 100.0% | 71.18 | 55.6% | 7.67 |
| Monte Carlo raw quantiles | 90.6% | 3.881 | 4.488 | 100.0% | 71.89 | 41.7% | 6.03 |
| Split-conformal (90%) | 91.0% | 5.592 | 7.602 | 63.9% | 72.52 | 8.3% | 7.79 |
| Locally-scaled conformal (90%) | 93.1% | 4.330 | 4.708 | 100.0% | 68.69 | 44.4% | 6.17 |

Because unscaled split-conformal pools raw residuals across pressure (`m`) and flow (`m^3/s`), its uniform half-width (`2.796`) over-widens flow channels, yielding a nominal Winkler score of `7.602` and missing flow-driven anomalies (`8.3%` flag rate on the `J7` burst). Locally-scaled conformal eliminates this scale mismatch (`quantile = 1.614`), cutting nominal Winkler score by **38%** (`4.708`), achieving **100.0%** detection on the pipe closure, and boosting burst-leak detection **5.3×** (`44.4%`) while retaining distribution-free finite-sample validity under exchangeable episodes.

## Scalability and Real-World Benchmark Support

Parallel Jacobian evaluation was stress-tested on a 1,024-junction, 1,985-pipe looped EPS grid (4 parameters, 9 EPANET runs), completing with bit-identical Jacobians and zero native crashes across sequential (`2.20 s`), 4-worker `ProcessPoolExecutor` (`5.80 s` including macOS spawn), and lock-protected 4-worker `ThreadPoolExecutor` (`2.67 s`). For real-world utility benchmarks, `examples/benchmark_study.py --mode ltown --ltown-dir <path>` directly ingests the CC BY 4.0 L-Town / BattLeDIM dataset [@Vrachimis2022] (Zenodo DOI `10.5281/zenodo.4017659`, downloaded externally) to run identifiability, D/A/E sensor placement, and 2018-to-2019 conformal anomaly evaluation.

# Acknowledgements

The author thanks the developers of EPANET, WNTR, NumPy, SciPy, and Pydantic for the open-source scientific Python and hydraulic modeling infrastructure upon which `epanet-ident` builds.

# References
