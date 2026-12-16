r"""Matrix-free exact diagonalization (ED) oracle acting directly on an :class:`MPO`."""

from __future__ import annotations

from math import prod

import numpy as np

from ._ops import apply_mpo_to_statevector, krylov_solve, renyi_entropy
from .mpo import MPO
from .mps import MPS, _statevector_to_mps_with_err
from .results import SpectrumResult, StateResult

__all__ = ["exact_diag"]


def exact_diag(
    hamiltonian: MPO,
    n_states: int = 6,
    *,
    dense_threshold: int = 512,
    tol: float = 1e-12,
    max_bond_dim: int | None = None,
    check_hermitian: bool = True,
) -> SpectrumResult:
    r"""Compute exact lowest ``n_states`` eigenstates directly from an :class:`MPO`.

    Applies the MPO tensor chain matrix-free to dense statevectors so the ED oracle
    diagonalizes the exact same truncated Hamiltonian as DMRG, QEA, and TDVP without
    duplicating Hamiltonian construction.

    Parameters
    ----------
    hamiltonian : MPO
        Hermitian finite MPO representing the Hamiltonian.
    n_states : int, optional
        Number of lowest-energy eigenstates to return (must be ``>= 1``).
    dense_threshold : int, optional
        Use dense ``eigh`` when :math:`\prod_i d_i \le \mathrm{dense\_threshold}`, else
        matrix-free Lanczos via ``scipy.sparse.linalg.eigsh``.
    tol : float, optional
        Iterative eigensolver convergence tolerance.
    max_bond_dim : int or None, optional
        Optional maximum bond dimension when converting eigenvectors back to :class:`MPS`
        (``None`` retains exact MPS form). When truncation occurs, ``truncation_error``
        and ``converged`` accurately reflect the truncated MPS state.
    check_hermitian : bool, optional
        If ``True`` (default), verify Hermiticity of ``hamiltonian`` before solving.

    Returns
    -------
    SpectrumResult
        Lowest eigenstates wrapped as canonical :class:`MPS` results with verified
        energy variances and truncation certificates.
    """
    if int(n_states) < 1:
        raise ValueError(f"n_states must be >= 1, got {n_states}")
    if check_hermitian and not hamiltonian.is_hermitian():
        raise ValueError("exact_diag requires a Hermitian MPO")
    dims = hamiltonian.dims
    total_dim = prod(dims)
    k_req = min(int(n_states), total_dim)
    w_tensors = hamiltonian.to_dense_tensors()
    dtype = hamiltonian.dtype

    def matvec(vec: np.ndarray) -> np.ndarray:
        return apply_mpo_to_statevector(w_tensors, vec, dims)

    rng = np.random.default_rng(0)
    v0 = rng.normal(size=total_dim)
    if np.issubdtype(dtype, np.complexfloating):
        v0 = v0 + 1j * rng.normal(size=total_dim)
    evals, evecs = krylov_solve(
        matvec,
        total_dim,
        k_req,
        dtype,
        hermitian=True,
        which="SA",
        tol=tol,
        dense_threshold=dense_threshold,
        v0=v0,
    )
    evals_shifted = np.real(evals).astype(np.float64)
    offset = hamiltonian.energy_offset
    evals_total = evals_shifted + offset
    d_e = evals_shifted - evals_shifted[0]

    states: list[StateResult] = []
    variances = np.zeros(k_req, dtype=np.float64)
    for m in range(k_req):
        vec = evecs[:, m]
        idx_max = int(np.argmax(np.abs(vec)))
        if abs(vec[idx_max]) > 0.0:
            vec = vec * (np.conj(vec[idx_max]) / abs(vec[idx_max]))
        psi, trunc_err = _statevector_to_mps_with_err(
            hamiltonian.sites, vec, max_bond_dim=max_bond_dim, normalize=True
        )
        var = hamiltonian.variance(psi)
        variances[m] = var
        ent = _bond_entropies(psi)
        e_scale = max(abs(float(evals_shifted[m])), 1.0)
        var_tol = max(tol, 1e-12 * e_scale * e_scale)
        is_conv = bool(trunc_err <= tol and var <= var_tol)
        states.append(
            StateResult(
                psi=psi,
                energy=float(evals_total[m]),
                energy_shifted=float(evals_shifted[m]),
                energy_offset=offset,
                variance=var,
                std=float(np.sqrt(var)),
                truncation_error=trunc_err,
                bond_dims=psi.bond_dims,
                entanglement_entropy=ent,
                max_entropy=float(np.max(ent)) if len(ent) > 0 else 0.0,
                converged=is_conv,
                info={"total_dim": total_dim, "solver": "exact_diag"},
            )
        )

    return SpectrumResult(
        states=states,
        energies=evals_total,
        energies_shifted=evals_shifted,
        excitation_energies=d_e,
        variances=variances,
        method="ed",
        info={"total_dim": total_dim},
    )


def _bond_entropies(psi: MPS) -> np.ndarray:
    """Compute von Neumann entropies across all internal bonds from cached Schmidt spectra."""
    s_all = psi.all_singular_values()
    return np.array([renyi_entropy(sv, alpha=1.0) for sv in s_all], dtype=np.float64)
