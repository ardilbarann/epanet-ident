"""Practical parameter identifiability diagnostics for hydraulic inverse problems.

Implements:
- Noise-weighted Fisher Information Matrix (FIM) ``F = J_tilde^T J_tilde``
- Singular value spectrum, condition number, and numerical rank
- Nullspace-aware Cramér-Rao lower bounds on parameter standard errors
- Brun et al. (2001, 2002) collinearity index ``gamma_K = 1 / sigma_min(J_hat_K)``
- Automatic largest-identifiable-subset and confounded-group detection
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from epanet_ident.sensitivity import ScalingMode, SensitivityResult

_Z_95 = 1.959963984540054


@dataclass(frozen=True)
class ParameterDiagnostic:
    """Identifiability and Cramér-Rao precision metrics for one calibration parameter."""

    name: str
    index: int
    unit: str
    nominal: float
    scale: float
    msqr_sensitivity: float
    cramer_rao_std: float
    cramer_rao_std_raw: float
    cramer_rao_ci95: tuple[float, float]
    identifiable_alone: bool

    def to_dict(self, *, json_safe: bool = False) -> dict[str, Any]:
        return {
            "name": self.name,
            "index": self.index,
            "unit": self.unit,
            "nominal": self.nominal,
            "scale": self.scale,
            "msqr_sensitivity": _fmt_float(self.msqr_sensitivity, json_safe=json_safe),
            "cramer_rao_std": _fmt_float(self.cramer_rao_std, json_safe=json_safe),
            "cramer_rao_std_raw": _fmt_float(self.cramer_rao_std_raw, json_safe=json_safe),
            "cramer_rao_ci95": [
                _fmt_float(self.cramer_rao_ci95[0], json_safe=json_safe),
                _fmt_float(self.cramer_rao_ci95[1], json_safe=json_safe),
            ],
            "identifiable_alone": self.identifiable_alone,
        }


@dataclass(frozen=True)
class PairwiseCollinearity:
    """Pairwise Brun collinearity between two calibration parameters."""

    param_a: str
    param_b: str
    gamma: float
    cosine_similarity: float
    confounded: bool

    def to_dict(self, *, json_safe: bool = False) -> dict[str, Any]:
        return {
            "param_a": self.param_a,
            "param_b": self.param_b,
            "gamma": _fmt_float(self.gamma, json_safe=json_safe),
            "cosine_similarity": _fmt_float(self.cosine_similarity, json_safe=json_safe),
            "confounded": self.confounded,
        }


@dataclass(frozen=True)
class IdentifiableSubset:
    """Largest parameter subset satisfying the Brun collinearity criterion ``gamma_K <= gamma_max``."""

    parameter_names: tuple[str, ...]
    indices: tuple[int, ...]
    collinearity_index: float
    total_msqr: float
    excluded_parameters: tuple[str, ...]
    excluded_reasons: dict[str, str]

    def to_dict(self, *, json_safe: bool = False) -> dict[str, Any]:
        return {
            "parameter_names": list(self.parameter_names),
            "indices": list(self.indices),
            "collinearity_index": _fmt_float(self.collinearity_index, json_safe=json_safe),
            "total_msqr": _fmt_float(self.total_msqr, json_safe=json_safe),
            "excluded_parameters": list(self.excluded_parameters),
            "excluded_reasons": dict(self.excluded_reasons),
        }


@dataclass(frozen=True)
class IdentifiabilityReport:
    """Comprehensive practical identifiability analysis report."""

    scaling: ScalingMode
    n_observations: int
    n_parameters: int
    gamma_threshold: float
    fim: NDArray[np.float64]
    singular_values: NDArray[np.float64]
    eigenvalues: NDArray[np.float64]
    condition_number: float
    numerical_rank: int
    full_set_collinearity: float
    parameter_diagnostics: tuple[ParameterDiagnostic, ...]
    pairwise_collinearity: tuple[PairwiseCollinearity, ...]
    largest_identifiable_subset: IdentifiableSubset
    summary_diagnosis: str

    def to_dict(self, *, json_safe: bool = False) -> dict[str, Any]:
        """Serialize report into a plain dictionary."""
        return {
            "scaling": self.scaling.value,
            "n_observations": self.n_observations,
            "n_parameters": self.n_parameters,
            "gamma_threshold": self.gamma_threshold,
            "singular_values": [
                _fmt_float(float(v), json_safe=json_safe) for v in self.singular_values
            ],
            "eigenvalues": [
                _fmt_float(float(v), json_safe=json_safe) for v in self.eigenvalues
            ],
            "condition_number": _fmt_float(self.condition_number, json_safe=json_safe),
            "numerical_rank": self.numerical_rank,
            "full_set_collinearity": _fmt_float(self.full_set_collinearity, json_safe=json_safe),
            "fim": [
                [_fmt_float(float(val), json_safe=json_safe) for val in row]
                for row in self.fim
            ],
            "parameter_diagnostics": [
                diag.to_dict(json_safe=json_safe) for diag in self.parameter_diagnostics
            ],
            "pairwise_collinearity": [
                pair.to_dict(json_safe=json_safe) for pair in self.pairwise_collinearity
            ],
            "largest_identifiable_subset": self.largest_identifiable_subset.to_dict(
                json_safe=json_safe
            ),
            "summary_diagnosis": self.summary_diagnosis,
        }

    def to_markdown(self) -> str:
        """Render a publication-ready Markdown summary."""
        from epanet_ident.reports import format_identifiability_markdown

        return format_identifiability_markdown(self)

    def to_text(self) -> str:
        """Render a clean terminal text summary."""
        from epanet_ident.reports import format_identifiability_text

        return format_identifiability_text(self)


def _fmt_float(value: float, *, json_safe: bool) -> float | str:
    if not json_safe:
        return float(value)
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    if math.isnan(value):
        return "NaN"
    return float(value)


def compute_fim(sensitivity: SensitivityResult) -> NDArray[np.float64]:
    """Compute symmetric noise-weighted Fisher Information Matrix ``F = J_tilde^T J_tilde``."""
    j_tilde = sensitivity.whitened_jacobian
    fim = j_tilde.T @ j_tilde
    return np.asarray(0.5 * (fim + fim.T), dtype=np.float64)


def _collinearity_from_normalized(
    j_hat: NDArray[np.float64],
    col_norms: NDArray[np.float64],
    subset_indices: Sequence[int],
    *,
    zero_tol: float = 1e-15,
) -> float:
    k = len(subset_indices)
    if k == 0:
        raise ValueError("subset_indices must be non-empty.")
    m = int(j_hat.shape[0])
    if k > m:
        return math.inf
    for idx in subset_indices:
        if col_norms[idx] <= zero_tol:
            return math.inf
    if k == 1:
        return 1.0
    sub = j_hat[:, list(subset_indices)]
    svals = np.linalg.svd(sub, compute_uv=False)
    sigma_min = float(svals[-1])
    if sigma_min <= zero_tol:
        return math.inf
    return float(1.0 / sigma_min)


def collinearity_index(
    sensitivity: SensitivityResult,
    subset_indices: Sequence[int] | None = None,
    *,
    zero_tol: float = 1e-15,
) -> float:
    """Compute Brun et al. (2001) collinearity index ``gamma_K = 1 / sigma_min(J_hat_K)``.

    Columns of the noise-whitened Jacobian are normalized to unit Euclidean norm
    prior to SVD. Returns ``1.0`` for orthogonal columns and ``math.inf`` if any
    column has negligible norm, ``|K| > m``, or the subset is rank-deficient.

    Args:
        sensitivity: Sensitivity Jacobian result.
        subset_indices: Optional column indices defining parameter subset ``K``.
            Defaults to all parameters ``0 .. p-1``.
        zero_tol: Norm / singular-value floor treated as numerically zero.

    Returns:
        Collinearity index ``gamma_K >= 1.0`` (or ``math.inf``).
    """
    p = sensitivity.n_parameters
    indices = list(range(p)) if subset_indices is None else list(subset_indices)
    if not indices:
        raise ValueError("subset_indices must contain at least one index.")
    if len(set(indices)) != len(indices):
        raise ValueError(f"subset_indices contains duplicate indices: {indices}")
    for idx in indices:
        if idx < 0 or idx >= p:
            raise IndexError(f"Parameter index {idx} out of range [0, {p}).")

    col_norms = np.linalg.norm(sensitivity.whitened_jacobian, axis=0)
    return _collinearity_from_normalized(
        sensitivity.column_normalized_jacobian,
        col_norms,
        indices,
        zero_tol=zero_tol,
    )


def _cramer_rao_stds(
    fim: NDArray[np.float64],
    *,
    rank_rtol: float = 1e-8,
) -> NDArray[np.float64]:
    """Compute nullspace-aware Cramér-Rao standard errors ``sqrt((F^-1)_jj)``.

    Parameters with non-negligible projection onto the nullspace of ``F`` receive
    ``math.inf`` rather than a misleading finite pseudoinverse estimate.
    """
    p = int(fim.shape[0])
    eigvals, eigvecs = np.linalg.eigh(fim)
    eigvals_pos = np.maximum(eigvals, 0.0)
    max_eig = float(eigvals_pos[-1]) if p > 0 else 0.0
    if max_eig <= 1e-30:
        return np.full(p, math.inf, dtype=np.float64)

    eig_tol = max((rank_rtol**2) * max_eig, 1e-30)
    active = eigvals_pos > eig_tol
    null_mask = ~active

    stds = np.empty(p, dtype=np.float64)
    for j in range(p):
        if np.any(null_mask):
            null_proj = float(np.sum(eigvecs[j, null_mask] ** 2))
            if null_proj > 1e-10:
                stds[j] = math.inf
                continue
        var_j = float(np.sum((eigvecs[j, active] ** 2) / eigvals_pos[active]))
        stds[j] = math.sqrt(max(var_j, 0.0))
    return stds


def _search_largest_identifiable_subset(
    j_hat: NDArray[np.float64],
    col_norms: NDArray[np.float64],
    msqr: NDArray[np.float64],
    names: tuple[str, ...],
    pairwise_lookup: dict[tuple[int, int], PairwiseCollinearity],
    *,
    gamma_max: float,
    sensitivity_tol: float,
) -> IdentifiableSubset:
    p = len(names)
    sensitive_indices = [j for j in range(p) if float(msqr[j]) > sensitivity_tol]

    best_indices: tuple[int, ...] = ()
    best_gamma = 1.0
    best_msqr = 0.0

    if not sensitive_indices:
        best_indices = ()
        best_gamma = math.inf
    elif len(sensitive_indices) <= 12:
        # Exact exhaustive search over subsets from largest cardinality downward.
        for size in range(len(sensitive_indices), 0, -1):
            found_at_size = False
            size_best_indices: tuple[int, ...] = ()
            size_best_msqr = -1.0
            size_best_gamma = math.inf
            for combo in itertools.combinations(sensitive_indices, size):
                gamma = _collinearity_from_normalized(j_hat, col_norms, combo)
                if gamma <= gamma_max:
                    found_at_size = True
                    tot_msqr = float(np.sum(msqr[list(combo)]))
                    if (tot_msqr > size_best_msqr + 1e-12) or (
                        abs(tot_msqr - size_best_msqr) <= 1e-12 and gamma < size_best_gamma
                    ):
                        size_best_indices = combo
                        size_best_msqr = tot_msqr
                        size_best_gamma = gamma
            if found_at_size:
                best_indices = size_best_indices
                best_msqr = size_best_msqr
                best_gamma = size_best_gamma
                break
    else:
        # Greedy forward addition + 1-swap refinement for larger parameter counts.
        ranked = sorted(sensitive_indices, key=lambda idx: float(msqr[idx]), reverse=True)
        chosen: list[int] = [ranked[0]]
        current_gamma = 1.0
        remaining = ranked[1:]

        while remaining:
            best_cand: int | None = None
            best_cand_score = (-1.0, -math.inf)
            best_cand_gamma = math.inf
            for cand in remaining:
                trial = [*chosen, cand]
                g_val = _collinearity_from_normalized(j_hat, col_norms, trial)
                if g_val <= gamma_max:
                    score = (float(msqr[cand]), -g_val)
                    if score > best_cand_score:
                        best_cand_score = score
                        best_cand = cand
                        best_cand_gamma = g_val
            if best_cand is None:
                break
            chosen.append(best_cand)
            remaining.remove(best_cand)
            current_gamma = best_cand_gamma

        # Single-swap refinement to maximize total delta_msqr at the same cardinality.
        improved = True
        while improved and remaining:
            improved = False
            for pos, inc in enumerate(list(chosen)):
                for cand in list(remaining):
                    if float(msqr[cand]) <= float(msqr[inc]) + 1e-12:
                        continue
                    trial = list(chosen)
                    trial[pos] = cand
                    g_val = _collinearity_from_normalized(j_hat, col_norms, trial)
                    if g_val <= gamma_max:
                        chosen[pos] = cand
                        remaining.remove(cand)
                        remaining.append(inc)
                        current_gamma = g_val
                        improved = True
                        break
                if improved:
                    break

        best_indices = tuple(sorted(chosen))
        best_gamma = current_gamma
        best_msqr = float(np.sum(msqr[list(best_indices)]))

    included_set = set(best_indices)
    excluded_indices = [j for j in range(p) if j not in included_set]
    excluded_reasons: dict[str, str] = {}

    for j in excluded_indices:
        if float(msqr[j]) <= sensitivity_tol:
            excluded_reasons[names[j]] = (
                f"negligible sensitivity (delta_msqr={msqr[j]:.3e} <= {sensitivity_tol:.1e})"
            )
            continue

        # Check pairwise confounding against included parameters first.
        confounded_partners: list[tuple[str, float]] = []
        for inc in best_indices:
            key = (min(j, inc), max(j, inc))
            pair = pairwise_lookup[key]
            if pair.gamma > gamma_max:
                confounded_partners.append((names[inc], pair.gamma))

        if confounded_partners:
            confounded_partners.sort(key=lambda item: item[1], reverse=True)
            partner_desc = ", ".join(
                f"{pname} (gamma={gval:.1f})" if math.isfinite(gval) else f"{pname} (gamma=inf)"
                for pname, gval in confounded_partners[:2]
            )
            excluded_reasons[names[j]] = f"confounded with {partner_desc}"
        else:
            trial_gamma = _collinearity_from_normalized(
                j_hat, col_norms, [*best_indices, j]
            )
            g_str = f"{trial_gamma:.1f}" if math.isfinite(trial_gamma) else "inf"
            excluded_reasons[names[j]] = (
                f"multi-parameter collinearity with selected subset "
                f"(joint gamma={g_str} > {gamma_max:g})"
            )

    return IdentifiableSubset(
        parameter_names=tuple(names[j] for j in best_indices),
        indices=best_indices,
        collinearity_index=best_gamma,
        total_msqr=best_msqr,
        excluded_parameters=tuple(names[j] for j in excluded_indices),
        excluded_reasons=excluded_reasons,
    )


def analyze_identifiability(
    sensitivity: SensitivityResult,
    *,
    gamma_max: float = 15.0,
    sensitivity_tol: float = 1e-6,
    rank_rtol: float = 1e-8,
) -> IdentifiabilityReport:
    """Perform full practical identifiability diagnostics on a sensitivity Jacobian.

    Args:
        sensitivity: Computed :class:`SensitivityResult`.
        gamma_max: Maximum acceptable Brun collinearity index for a parameter
            subset to be considered practically identifiable (Brun et al., 2001
            commonly recommend ``10`` to ``20``; default ``15.0``).
        sensitivity_tol: Minimum ``delta_msqr`` threshold below which a
            parameter is flagged as insensitive / unidentifiable alone.
        rank_rtol: Relative singular-value threshold for numerical rank and
            nullspace detection.

    Returns:
        :class:`IdentifiabilityReport` with spectral, Cramér-Rao, pairwise, and
        identifiable-subset diagnostics.
    """
    if gamma_max < 1.0 or not math.isfinite(gamma_max):
        raise ValueError(f"gamma_max must be finite and >= 1.0, got {gamma_max}.")
    if sensitivity_tol < 0.0 or not math.isfinite(sensitivity_tol):
        raise ValueError(f"sensitivity_tol must be finite and >= 0, got {sensitivity_tol}.")
    if rank_rtol <= 0.0 or not math.isfinite(rank_rtol):
        raise ValueError(f"rank_rtol must be finite and > 0, got {rank_rtol}.")

    j_tilde = sensitivity.whitened_jacobian
    j_hat = sensitivity.column_normalized_jacobian
    m, p = j_tilde.shape

    fim = compute_fim(sensitivity)
    raw_svals = np.linalg.svd(j_tilde, compute_uv=False)
    singular_values = np.zeros(p, dtype=np.float64)
    singular_values[: len(raw_svals)] = raw_svals

    eigvals = np.maximum(np.linalg.eigvalsh(fim)[::-1], 0.0)
    sigma_max = float(singular_values[0]) if p > 0 else 0.0
    sigma_min = float(singular_values[-1]) if p > 0 else 0.0

    if sigma_max <= 1e-15 or sigma_min <= 1e-15:
        condition_number = math.inf
    else:
        condition_number = float(sigma_max / sigma_min)

    if sigma_max <= 1e-15:
        numerical_rank = 0
    else:
        numerical_rank = int(np.sum(singular_values > rank_rtol * sigma_max))

    col_norms = np.linalg.norm(j_tilde, axis=0)
    full_gamma = _collinearity_from_normalized(j_hat, col_norms, list(range(p)))

    msqr = sensitivity.msqr_sensitivity
    cr_stds = _cramer_rao_stds(fim, rank_rtol=rank_rtol)

    diagnostics: list[ParameterDiagnostic] = []
    for j in range(p):
        nom = float(sensitivity.nominal_theta[j])
        scale = float(sensitivity.parameter_scales[j])
        cr_std = float(cr_stds[j])
        cr_std_raw = float(cr_std * scale) if math.isfinite(cr_std) else math.inf
        if math.isfinite(cr_std_raw):
            half = _Z_95 * cr_std_raw
            ci95 = (nom - half, nom + half)
        else:
            ci95 = (-math.inf, math.inf)
        diagnostics.append(
            ParameterDiagnostic(
                name=sensitivity.parameter_names[j],
                index=j,
                unit=sensitivity.parameter_units[j],
                nominal=nom,
                scale=scale,
                msqr_sensitivity=float(msqr[j]),
                cramer_rao_std=cr_std,
                cramer_rao_std_raw=cr_std_raw,
                cramer_rao_ci95=ci95,
                identifiable_alone=bool(float(msqr[j]) > sensitivity_tol),
            )
        )

    pairwise_list: list[PairwiseCollinearity] = []
    pairwise_lookup: dict[tuple[int, int], PairwiseCollinearity] = {}
    for i in range(p):
        for j in range(i + 1, p):
            if col_norms[i] <= 1e-15 or col_norms[j] <= 1e-15:
                cos_sim = 0.0
                gamma_ij = math.inf
            else:
                cos_sim = float(np.clip(np.dot(j_hat[:, i], j_hat[:, j]), -1.0, 1.0))
                gamma_ij = _collinearity_from_normalized(j_hat, col_norms, [i, j])
            entry = PairwiseCollinearity(
                param_a=sensitivity.parameter_names[i],
                param_b=sensitivity.parameter_names[j],
                gamma=gamma_ij,
                cosine_similarity=cos_sim,
                confounded=bool(gamma_ij > gamma_max),
            )
            pairwise_list.append(entry)
            pairwise_lookup[(i, j)] = entry

    pairwise_list.sort(
        key=lambda item: (item.gamma, abs(item.cosine_similarity)),
        reverse=True,
    )

    largest_subset = _search_largest_identifiable_subset(
        j_hat,
        col_norms,
        msqr,
        sensitivity.parameter_names,
        pairwise_lookup,
        gamma_max=gamma_max,
        sensitivity_tol=sensitivity_tol,
    )

    if len(largest_subset.parameter_names) == p and full_gamma <= gamma_max:
        summary = (
            f"All {p}/{p} parameters are practically identifiable "
            f"(full-set Brun gamma={full_gamma:.2f} <= {gamma_max:g}, "
            f"rank={numerical_rank}/{p}, cond={condition_number:.2f})."
        )
    elif not largest_subset.parameter_names:
        summary = (
            f"No parameters are identifiable from the current {m} observation channel(s) "
            f"(all delta_msqr <= {sensitivity_tol:.1e})."
        )
    else:
        g_str = f"{full_gamma:.1f}" if math.isfinite(full_gamma) else "inf"
        excl = ", ".join(largest_subset.excluded_parameters)
        summary = (
            f"Only {len(largest_subset.parameter_names)}/{p} parameters are jointly identifiable "
            f"at gamma_max={gamma_max:g} (full-set gamma={g_str}, rank={numerical_rank}/{p}). "
            f"Exclude or constrain [{excl}] or add sensors."
        )

    return IdentifiabilityReport(
        scaling=sensitivity.scaling,
        n_observations=m,
        n_parameters=p,
        gamma_threshold=gamma_max,
        fim=fim,
        singular_values=singular_values,
        eigenvalues=eigvals,
        condition_number=condition_number,
        numerical_rank=numerical_rank,
        full_set_collinearity=full_gamma,
        parameter_diagnostics=tuple(diagnostics),
        pairwise_collinearity=tuple(pairwise_list),
        largest_identifiable_subset=largest_subset,
        summary_diagnosis=summary,
    )
