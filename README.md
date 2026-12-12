# `epanet-ident`

[![CI](https://github.com/ardilbarann/epanet-ident/actions/workflows/ci.yml/badge.svg)](https://github.com/ardilbarann/epanet-ident/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/epanet-ident.svg)](https://pypi.org/project/epanet-ident/)
[![Python versions](https://img.shields.io/pypi/pyversions/epanet-ident.svg)](https://pypi.org/project/epanet-ident/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/ardilbarann/epanet-ident/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25108708.svg)](https://doi.org/10.5281/zenodo.25108708)

**What do your sensors actually tell you about your EPANET hydraulic model?**

`epanet-ident` is an open-source, EPANET 2.2 / WNTR-native Python library and CLI for **practical parameter identifiability**, **optimal calibration sensor placement**, and **conformal uncertainty quantification** in water distribution networks.

Hydraulic models are routinely calibrated with far more free parameters (pipe roughness zones, demand multipliers, emitter leakage coefficients, valve settings) than sparse SCADA pressure loggers can actually distinguish. Because Hazen–Williams headloss scales as $\Delta h \propto (Q / C)^{1.852}$, a pressure-only monitoring network often cannot separate pipe roughness $C$ from nodal demand $Q$ — causing optimizers to converge to non-unique parameters that fail under unseen operating regimes.

`epanet-ident` quantifies this inverse problem rigorously *before* you calibrate or buy new field loggers.

---

## Core Capabilities

1. **Bound-Safe Hydraulic Sensitivity Jacobians (`epanet_ident.sensitivity`)**
   - Central and forward finite-difference Jacobians ($\partial p / \partial \theta$, $\partial h / \partial \theta$, $\partial q / \partial \theta$) over individual or grouped parameters (`roughness`, `demand_multiplier`, `emitter_coeff`, `valve_setting`).
   - Automatic one-sided fallback at physical bounds (e.g., zero-nominal leak emitters with lower bound `0.0`), scale-aware step floor (`abs_step=1e-12` for smooth Darcy–Weisbach PVC pipes), process-parallel EPANET 2.2 execution in isolated temporary directories (safe even from read-only working directories), and `raw`, `semi_relative`, and `relative` scaling.

2. **Practical Parameter Identifiability Diagnostics (`epanet_ident.identifiability`)**
   - Noise-weighted Fisher Information Matrix $F = \tilde{J}^T \tilde{J}$ paired with direct SVD computation of singular values, condition number, numerical rank, and nullspace-aware Cramér–Rao lower bounds (avoiding condition-number squaring in $\tilde{J}^T \tilde{J}$).
   - Brun et al. (2001, 2002) sensitivity importance (δ<sub>j</sub><sup>msqr</sup>) and collinearity index (γ<sub>K</sub> = 1 / σ<sub>min</sub>(Ĵ<sub>K</sub>)) for all pairs and subsets.
   - Automatic largest-identifiable-subset search (exact exhaustive search for $p \le 12$, greedy + 1-swap for $p > 12$) with plain-language confounding diagnoses.

3. **Optimal Calibration Sensor Placement (`epanet_ident.sensors`)**
   - Precomputes thin-QR upper-triangular factors $R_s = \mathrm{qr}(\tilde{J}_s, \mathrm{mode}=\text{"r"})$ grouping all EPS timesteps of each physical sensor (`pressure:J4`, `flow:P1`) without forming squared normal matrices.
   - Greedy **D-optimal** ($\log\det(F + \lambda I)$, monotone submodular with Khuller et al. 1999 cost safeguard), **A-optimal** ($-\mathrm{tr}((F + \lambda I)^{-1})$), and **E-optimal** ($\lambda_{\min}(F)$) placement with existing sensors, candidate pools, dead-sensor skipping, optional deployment costs, and diminishing-returns trajectories.

4. **Calibrated Uncertainty Bands & Anomaly Detection (`epanet_ident.uncertainty`)**
   - Linearized FOSM propagation ($J \Sigma_\theta J^T$), seeded nonlinear Monte Carlo EPANET ensembles (`normal`, `lognormal`, `uniform` priors with honest failed-run reporting), and distribution-free **split-conformal** and **locally-scaled (studentized) conformal** prediction bands (Lei et al., 2018).
   - Empirical coverage, interval width, Winkler (1972) interval score, and out-of-band hydraulic anomaly flagging.

---

## Mathematical Formulation

Let $y = f(\theta) + \varepsilon \in \mathbb{R}^m$ be the extended-period EPANET observation vector across sensors and timesteps with independent measurement noise $\varepsilon \sim \mathcal{N}(0, \Sigma_y)$, $\Sigma_y = \mathrm{diag}(\sigma_1^2, \dots, \sigma_m^2)$, and parameter vector $\theta \in \mathbb{R}^p$ with positive characteristic scales $s_1, \dots, s_p > 0$ (defaulting to $|\theta_{0,j}|$, or an explicit positive `scale` for zero-nominal parameters such as leak emitters).

- **Noise-whitened (dimensionless) sensitivity Jacobian** (Brun et al., 2001 Eq. 3):
  $$\tilde{J}_{ij} = \frac{s_j}{\sigma_i} \frac{\partial y_i}{\partial \theta_j}, \qquad \delta^{\mathrm{msqr}}_j = \sqrt{\frac{1}{m}\sum_{i=1}^m \tilde{J}_{ij}^2}$$
- **Noise-weighted Fisher Information Matrix (FIM) & Cramér–Rao bound:**
  $$F = \tilde{J}^T \tilde{J} \in \mathbb{R}^{p \times p}, \qquad \mathrm{SE}_{\mathrm{CR}}(\hat{\theta}_j) = s_j \sqrt{(F^{-1})_{jj}}$$
  Parameters with non-negligible projection onto the nullspace of $F$ receive $\mathrm{SE}_{\mathrm{CR}} = \infty$ rather than an artificial pseudoinverse estimate.
- **Brun collinearity index** for parameter subset $K \subseteq \{1,\dots,p\}$:
  $$\hat{J}_{:,j} = \frac{\tilde{J}_{:,j}}{\|\tilde{J}_{:,j}\|_2}, \qquad \gamma_K = \frac{1}{\sigma_{\min}(\hat{J}_K)}$$
  where $\gamma_K = 1$ denotes mutually orthogonal parameter effects and $\gamma_K > 15$ (typical threshold $10\text{–}20$) flags practical confounding.
- **Calibration sensor placement:** Each physical sensor $s$ is compressed via thin QR to $R_s = \mathrm{qr}(\tilde{J}_s) \in \mathbb{R}^{r_s \times p}$ ($r_s = \min(m_s, p)$) across all its EPS timesteps; candidate additions stack $[R_{\text{curr}}; R_s]$ and evaluate singular values directly in $O(p^3)$ linear algebra without extra EPANET runs or condition-number squaring:
  - D-optimality: $\max_S \sum_j \log(\sigma_j^2 + \lambda)$
  - A-optimality: $\max_S -\sum_j (\sigma_j^2 + \lambda)^{-1}$
  - E-optimality: $\max_S \sigma_{\min}^2$ (with rank-building D-optimal tie-breaking)
- **Split & locally-scaled conformal prediction** (Lei et al., 2018):
  Given calibration residuals $r_i = |y_i - \hat{y}_i|$ and optional local uncertainty scale $\hat{\sigma}_i > 0$ (e.g., $\sqrt{\sigma_{\text{ens}, i}^2 + \sigma_{\text{obs}, i}^2}$), nonconformity scores are $s_i = r_i$ (split) or $s_i = r_i / \max(\hat{\sigma}_i, \epsilon)$ (locally scaled). Taking the exact finite-sample order statistic at rank $k = \lceil (n_{\mathrm{cal}} + 1)(1 - \alpha) \rceil$ yields $\hat{q}_{1-\alpha} = s_{(k)}$ and adaptive bands $\hat{y} \pm \hat{q}_{1-\alpha} \hat{\sigma}$ satisfying $\mathbb{P}(Y_{\mathrm{new}} \in [\hat{l}, \hat{u}]) \ge 1 - \alpha$ under exchangeability. *Note on hydraulic dependence:* because sensors/hours within a single hydraulic episode share common demand and roughness errors, treat independent episodes/days (at least $\lceil 1/\alpha \rceil - 1$ calibration episodes, e.g. $\ge 10$ at $\alpha = 0.10$) as the exchangeable unit when invoking the strict finite-sample guarantee. Intervals are scored with the proper Winkler (1972) score:
  $$W_\alpha(l, u; y) = (u - l) + \frac{2}{\alpha}(l - y)_+ + \frac{2}{\alpha}(y - u)_+$$

---

## Explicit Unit Conventions (WNTR / EPANET SI)

`epanet-ident` enforces WNTR's internal SI units everywhere with zero silent unit conversions:

| Quantity | Unit |
|---|---|
| Nodal pressure / hydraulic head | `m` |
| Link volumetric flowrate / junction base demand | `m^3/s` |
| Pipe length / pipe diameter | `m` |
| Hazen–Williams roughness `C` | dimensionless (`H-W C`) |
| Darcy–Weisbach roughness $\varepsilon$ | `m` |
| Emitter leakage coefficient | `m^3/(s * m^n)` (default `n = 0.5`) |
| Measurement noise `noise_std` | matches channel observation unit (`m` or `m^3/s`) |

---

## Installation

Requires Python 3.12+.

```bash
pip install epanet-ident
```

For local development and running the test suite:

```bash
pip install -e ".[dev]"
```

Runtime dependencies: `numpy>=1.26`, `scipy>=1.12`, `wntr>=1.5`, `pydantic>=2.0`.

---

## Quickstart (Python API)

```python
from epanet_ident import (
    EpanetForwardModel,
    ObservationSpec,
    OptimalityCriterion,
    analyze_identifiability,
    build_looped_benchmark_network,
    compute_jacobian,
    default_benchmark_parameters,
    default_benchmark_timesteps,
    optimize_sensor_placement,
)

wn = build_looped_benchmark_network()  # 2-loop, 12-junction, 16-pipe, 24h EPS
params = default_benchmark_parameters(wn)  # 3 diameter roughness cohorts + 2 demand zones
spec = ObservationSpec.from_sensors(
    pressure_nodes=sorted(wn.junction_name_list),
    flow_links=("P1", "P4", "P16"),
    timesteps_s=default_benchmark_timesteps(step_hours=2),
    noise_pressure_m=0.15,
    noise_flow_m3s=0.001,
)

model = EpanetForwardModel(wn, params, spec)
sens = compute_jacobian(model, n_workers=2)

# Diagnose sparse 1-sensor monitoring (pressure:J12 only)
sparse = analyze_identifiability(sens.subset_sensors(["pressure:J12"]), gamma_max=15.0)
print(sparse.to_text())

# Place +3 optimal calibration sensors using D-optimality
placement = optimize_sensor_placement(
    sens,
    budget=3,
    criterion=OptimalityCriterion.D_OPTIMAL,
    existing_sensors=["pressure:J12"],
)
print(placement.to_text())
```

See [`examples/quickstart_identifiability.py`](examples/quickstart_identifiability.py) for a complete runnable script covering all four pillars including FOSM propagation, seeded Monte Carlo ensembles, locally-scaled conformal calibration, and seeded pipe-closure anomaly detection.

---

## Command-Line Interface (`epanet-ident`)

```bash
# Self-contained end-to-end demo on a synthetic 2-loop 24h EPS network (no .inp needed)
epanet-ident demo

# Diagnose practical identifiability of an EPANET .inp model
epanet-ident diagnose model.inp --sensors J2,J5 --flow-sensors P1 --group-by diameter --format markdown

# Optimize calibration sensor placement with existing loggers
epanet-ident place-sensors model.inp --budget 4 --existing J2 --include-flows --criterion D

# Monte Carlo ensemble propagation + locally-scaled conformal calibration against SCADA CSV
epanet-ident uq model.inp --samples 40 --alpha 0.10 --seed 42 --observed scada.csv
```

### Example Benchmark Output (`epanet-ident demo`)

On the built-in 2-loop, 12-junction, 1-reservoir, 1-tank, 16-pipe 24-hour EPS network (5 parameters: 3 diameter-based roughness cohorts + residential & commercial demand multipliers):

- **Sparse baseline (`pressure:J12` only):** full-set Brun $\gamma = 72.59$ (threshold $15$), condition number $232.22$, worst Cramér–Rao SE on `roughness_200mm` = $\pm 27.4$ H-W C units (26.1% relative); only **3/5** parameters are jointly identifiable.
- **D-optimal +3 sensors (`flow:P1`, `pressure:J3`, `pressure:J9`):**
  - Step 1 (`flow:P1`): $\log\det(F + \lambda I)$ gains `+11.10`, Brun $\gamma$ drops `72.59 -> 10.02`, max CR std drops `0.261 -> 0.037`.
  - Step 2 (`pressure:J3`): gain `+3.51`, $\gamma \to 9.17$, max CR std `-> 0.017`.
  - Step 3 (`pressure:J9`): gain `+2.38`, $\gamma \to 7.11$, condition number `232.22 -> 12.63`, max CR std `-> 0.009`. **All 5/5 parameters become practically identifiable.**
- **Locally-scaled conformal 90% bands (12 calibration / 12 held-out episodes):** **83.7%** empirical coverage across 624 held-out noisy observations (mean width `3.04`, Winkler score `6.22`, max normalized residual `1.26`). Closing interior pipe `P4` collapses coverage to **26.9%** (`38/52` channels flagged out-of-band, Winkler score `47.44`, max normalized residual `6.53`).

### Reproducible Publication Benchmark (`examples/benchmark_study.py`)

Run the full 20-trial nonlinear calibration recovery & conformal UQ benchmark offline:

```bash
python examples/benchmark_study.py --mode synthetic --out-json bench.json --out-md bench.md
```

Measured 20-trial parameter recovery (`scipy.optimize.least_squares`, `seed=42`, $\pm 15\%$ ground-truth shifts, 5 parameters):

| Monitoring Design | Brun $\gamma$ | Mean Rel RMSE | Median Rel RMSE | P90 Rel RMSE | Max Rel RMSE |
|---|---:|---:|---:|---:|---:|
| Baseline 1 sensor (`pressure:J12`) | 64.43 | 15.15% | 14.62% | 23.26% | 26.12% |
| +3 Random sensors (per trial) | 30.71 (median) | 2.90% | 2.48% | 4.19% | 10.64% |
| +3 D-Optimal (`epanet-ident`) | 7.97 | 0.89% | 0.77% | 1.44% | 2.37% |
| +3 A-Optimal (`epanet-ident`) | 5.48 | 0.67% | 0.64% | 1.09% | 1.50% |

To run against the real-world **L-Town / BattLeDIM** benchmark (782 junctions, 905 pipes, 33 SCADA pressure + 3 flow sensors; CC BY 4.0, Zenodo DOI `10.5281/zenodo.4017659`):

```bash
python examples/benchmark_study.py --mode ltown --ltown-dir /path/to/battledim --budget 6
```

Measured on real L-Town SCADA (`L-TOWN.inp` + 2018/2019 SCADA): full 36-sensor Brun $\gamma = 4.67$ exposes the `210–275 mm` trunk roughness cohort as practically unidentifiable (`224.7%` Cramér–Rao SE) while resolving `0–110 mm` (`6.4%`), `110–210 mm` (`2.4%`), and global demand (`1.1%`); selecting just **6 D-optimal sensors** reduces $\gamma$ from `235.5` (1 sensor) to **`3.33`**, and 2018→2019 locally-scaled conformal bands flag `1,398 / 10,368` out-of-band observations (`86.5%` empirical coverage under 2019 leaks). Publication figures are reproduced via `examples/generate_paper_figures.py`.

---

## Citation & Paper

If you use `epanet-ident` in research or engineering work, please cite it via Zenodo DOI [10.5281/zenodo.25108708](https://doi.org/10.5281/zenodo.25108708) or [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" panel). A JOSS manuscript draft is available at [`paper/paper.md`](paper/paper.md) (with BibTeX in [`paper/paper.bib`](paper/paper.bib)).

---

## Ecosystem Positioning

`epanet-ident` complements existing open-source water distribution libraries rather than duplicating them:

| Tool | Primary Focus | Relationship to `epanet-ident` |
|---|---|---|
| [**WNTR**](https://github.com/USEPA/WNTR) | EPANET/hydraulic & resilience simulation | Underlying EPANET 2.2 engine wrapped safely by `EpanetForwardModel` |
| [**Chama**](https://github.com/sandialabs/chama) | Event / contamination **detection** sensor placement (MIP) | Complementary: `chama` optimizes event detection time/impact, whereas `epanet-ident` optimizes Fisher Information for **parameter calibration identifiability** |
| [**EPyT-Flow**](https://github.com/WaterFutures/EPyT-Flow) | Hydraulic / water-quality scenario simulation & ML fault benchmarks | Complementary: focuses on SCADA scenario generation and ML fault classification, not FIM / Brun identifiability or OED calibration sensor placement |
| [**WaterBenchmarkHub**](https://github.com/WaterFutures/WaterBenchmarkHub) | Curated benchmark network datasets | Complementary: standard benchmark datasets that can be analyzed directly with `epanet-ident` |

---

## References

- Brun, R., Reichert, P., & Künsch, H. R. (2001). Practical identifiability analysis of large environmental simulation models. *Water Resources Research*, 37(4), 1015–1030.
- Brun, R., Kühni, M., Siegrist, H., Gujer, W., & Reichert, P. (2002). Practical identifiability of ASM2d parameters — systematic selection and tuning of parameter subsets. *Water Research*, 36(16), 4113–4127.
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free predictive inference for regression. *Journal of the American Statistical Association*, 113(523), 1094–1111.
- Winkler, R. L. (1972). A decision-theoretic approach to interval estimation. *Journal of the American Statistical Association*, 67(337), 187–191.
- Klise, K. A., Bynum, M., Moriarty, D., & Murray, R. (2017). A software framework for assessing the resilience of drinking water systems to disasters with an example earthquake case study. *Environmental Modelling & Software*, 95, 420–431.

## License

MIT License — see [`LICENSE`](LICENSE).
