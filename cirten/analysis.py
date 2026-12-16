r"""MPS observable, correlation, entanglement, transition, bare-overlap, and Pauli-crosstalk tools."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from ._analysis_core import (
    check_int_index,
    fwht_pauli_weights,
    normalize_config_batch,
    product_overlap_sq,
    sample_mps_ipr,
)
from ._ops import is_complex_dtype, promote_dtype, renyi_entropy
from .mpo import MPO
from .mps import MPS
from .results import SpectrumResult, StateResult

__all__ = [
    "bare_overlaps",
    "correlator",
    "effective_pauli_hamiltonian",
    "entanglement_entropy",
    "expectation",
    "match_bare_states",
    "transition_elements",
]


def _unwrap_mps(state: MPS | StateResult) -> MPS:
    """Extract the underlying :class:`MPS` without mutating caller input."""
    return state.psi if isinstance(state, StateResult) else state


def _resolve_site_ops(
    psi: MPS,
    op: str | np.ndarray | Sequence[str | np.ndarray],
    site_indices: Sequence[int],
    *,
    positional: bool = False,
) -> list[np.ndarray]:
    """Resolve local operator matrices for ``site_indices``."""
    if isinstance(op, (str, np.ndarray)):
        return [psi.sites[i].op(op) for i in site_indices]
    op_list = list(op)
    if positional:
        if len(op_list) != len(site_indices):
            raise ValueError(
                f"Expected {len(site_indices)} operators matching sites, got {len(op_list)}"
            )
        return [psi.sites[i].op(o) for i, o in zip(site_indices, op_list, strict=True)]
    if len(op_list) == psi.L:
        return [psi.sites[i].op(op_list[i]) for i in site_indices]
    raise ValueError(f"Expected 1 or {psi.L} local operators, got {len(op_list)}")


def _contract_single_site_exp(ac: np.ndarray, op: np.ndarray) -> complex:
    """Compute ``<A_C | op | A_C>`` for one center tensor ``(vL, p, vR)``."""
    op_ac = np.tensordot(op, ac, axes=([1], [1]))
    return complex(np.tensordot(np.conj(ac), op_ac, axes=([1, 0, 2], [0, 1, 2])))


def _init_left_transfer(al_i: np.ndarray, op_i: np.ndarray) -> np.ndarray:
    """Inject ``op_i`` into left-canonical tensor ``al_i`` to start a transfer matrix."""
    o_al = np.tensordot(op_i, al_i, axes=([1], [1]))
    return np.tensordot(np.conj(al_i), o_al, axes=([0, 1], [1, 0]))


def _step_left_transfer(env: np.ndarray, al_k: np.ndarray) -> np.ndarray:
    """Propagate a two-site transfer environment rightward across ``al_k``."""
    return np.tensordot(
        np.conj(al_k), np.tensordot(env, al_k, axes=([1], [0])), axes=([0, 1], [0, 1])
    )


def _close_right_transfer(env: np.ndarray, ac_j: np.ndarray, op_j: np.ndarray) -> complex:
    """Close a left transfer environment on center tensor ``ac_j`` with ``op_j``."""
    tmp = np.tensordot(env, ac_j, axes=([1], [0]))
    o_tmp = np.tensordot(op_j, tmp, axes=([1], [1]))
    return complex(np.tensordot(np.conj(ac_j), o_tmp, axes=([1, 0, 2], [0, 1, 2])))


def expectation(
    state: MPS | StateResult,
    op: str | np.ndarray | Sequence[str | np.ndarray] | MPO,
    *,
    site: int | None = None,
    sites: Sequence[int] | None = None,
) -> float | complex | np.ndarray:
    r"""Evaluate :math:`\langle\psi\vert O \vert\psi\rangle` for local operators or an :class:`MPO`.

    Parameters
    ----------
    state : MPS or StateResult
        Quantum state (unit-norm or unnormalized; never mutated).
    op : str, np.ndarray, Sequence[str or np.ndarray], or MPO
        Full :class:`MPO` or local site operator(s). When ``sites`` is supplied, a sequence
        ``op`` is matched positionally to ``sites``.
    site : int or None, optional
        Single site index (mutually exclusive with ``sites`` and ``MPO``).
    sites : Sequence[int] or None, optional
        Subset of site indices (default: all sites ``0 .. L - 1``).

    Returns
    -------
    float, complex, or np.ndarray
        Scalar for an :class:`MPO` or single ``site``; 1D array otherwise.
    """
    psi = _unwrap_mps(state)
    if isinstance(op, MPO):
        if site is not None or sites is not None:
            raise ValueError("site/sites cannot be specified when op is an MPO")
        val = op.expectation(psi, include_offset=True)
        return float(val.real) if not is_complex_dtype(promote_dtype(psi.dtype, op.dtype)) else val

    if site is not None and sites is not None:
        raise ValueError("Specify at most one of site and sites")
    if site is not None:
        indices = [check_int_index(site, psi.L, "site")]
        positional = True
    elif sites is not None:
        indices = [check_int_index(i, psi.L, "site") for i in sites]
        positional = True
    else:
        indices = list(range(psi.L))
        positional = False

    if not indices:
        return np.zeros(0, dtype=psi.dtype)
    ops = _resolve_site_ops(psi, op, indices, positional=positional)
    dtype = promote_dtype(psi.dtype, *(o.dtype for o in ops))
    scale = float(psi.norm) ** 2
    _, _, ac_list, _ = psi.canonical_forms()
    vals = [
        scale * _contract_single_site_exp(ac_list[i], o) for i, o in zip(indices, ops, strict=True)
    ]
    if site is not None:
        return complex(vals[0]) if is_complex_dtype(dtype) else float(vals[0].real)
    arr = np.asarray(vals, dtype=np.complex128)
    return arr if is_complex_dtype(dtype) else np.real(arr).astype(np.float64)


def _correlator_ordered_pair(
    al: list[np.ndarray],
    ac: list[np.ndarray],
    op_left: np.ndarray,
    op_right: np.ndarray,
    i: int,
    j: int,
) -> complex:
    """Compute ``<psi_unit | op_left_i op_right_j | psi_unit>`` for ``i < j``."""
    env = _init_left_transfer(al[i], op_left)
    for k in range(i + 1, j):
        env = _step_left_transfer(env, al[k])
    return _close_right_transfer(env, ac[j], op_right)


def correlator(
    state: MPS | StateResult,
    op_a: str | np.ndarray | Sequence[str | np.ndarray],
    op_b: str | np.ndarray | Sequence[str | np.ndarray],
    *,
    pairs: Sequence[tuple[int, int]] | None = None,
    connected: bool = False,
) -> np.ndarray:
    r"""Evaluate two-site correlators :math:`C_{ij} = \langle\psi\vert A_i B_j \vert\psi\rangle`.

    Supports general non-Hermitian and distinct operators :math:`A \neq B` for all pairs
    :math:`(i, j)`. When ``connected=True``, subtracts
    :math:`\langle A_i\rangle\langle B_j\rangle / \lVert\psi\rVert^2`.

    Parameters
    ----------
    state : MPS or StateResult
        Quantum state (never mutated).
    op_a, op_b : str, np.ndarray, or Sequence[str or np.ndarray]
        Local operators :math:`A_i` and :math:`B_j`.
    pairs : Sequence[tuple[int, int]] or None, optional
        Specific ``(i, j)`` pairs; if ``None``, computes the full ``(L, L)`` matrix in
        :math:`O(L^2 \chi^3 d)` time.
    connected : bool, optional
        Subtract disconnected single-site expectation products (default ``False``).

    Returns
    -------
    np.ndarray
        ``(L, L)`` matrix or length-``len(pairs)`` 1D array.
    """
    psi = _unwrap_mps(state)
    n_sites = psi.L
    all_idx = list(range(n_sites))
    ops_a = _resolve_site_ops(psi, op_a, all_idx)
    ops_b = _resolve_site_ops(psi, op_b, all_idx)
    dtype = promote_dtype(psi.dtype, *(o.dtype for o in ops_a), *(o.dtype for o in ops_b))
    scale = float(psi.norm) ** 2
    al, _, ac, _ = psi.canonical_forms()
    exp_a = np.array([_contract_single_site_exp(ac[i], ops_a[i]) for i in range(n_sites)])
    exp_b = np.array([_contract_single_site_exp(ac[i], ops_b[i]) for i in range(n_sites)])

    if pairs is not None:
        out_1d = np.empty(len(pairs), dtype=np.complex128)
        for p_idx, (raw_i, raw_j) in enumerate(pairs):
            i = check_int_index(raw_i, n_sites, "pair[0]")
            j = check_int_index(raw_j, n_sites, "pair[1]")
            if i == j:
                val = _contract_single_site_exp(ac[i], ops_a[i] @ ops_b[i])
            elif i < j:
                val = _correlator_ordered_pair(al, ac, ops_a[i], ops_b[j], i, j)
            else:
                val = _correlator_ordered_pair(al, ac, ops_b[j], ops_a[i], j, i)
            out_1d[p_idx] = scale * (val - exp_a[i] * exp_b[j] if connected else val)
        return out_1d if is_complex_dtype(dtype) else np.real(out_1d).astype(np.float64)

    mat = np.zeros((n_sites, n_sites), dtype=np.complex128)
    for i in range(n_sites):
        mat[i, i] = _contract_single_site_exp(ac[i], ops_a[i] @ ops_b[i])
        if i + 1 >= n_sites:
            continue
        env_a = _init_left_transfer(al[i], ops_a[i])
        env_b = _init_left_transfer(al[i], ops_b[i])
        for j in range(i + 1, n_sites):
            mat[i, j] = _close_right_transfer(env_a, ac[j], ops_b[j])
            mat[j, i] = _close_right_transfer(env_b, ac[j], ops_a[j])
            if j + 1 < n_sites:
                env_a = _step_left_transfer(env_a, al[j])
                env_b = _step_left_transfer(env_b, al[j])

    if connected:
        mat = mat - np.outer(exp_a, exp_b)
    mat = scale * mat
    return mat if is_complex_dtype(dtype) else np.real(mat).astype(np.float64)


def entanglement_entropy(
    state: MPS | StateResult,
    *,
    bond: int | None = None,
    alpha: float = 1.0,
) -> float | np.ndarray:
    r"""Compute von Neumann (``alpha=1``) or Renyi-:math:`\alpha` entanglement entropy across bonds.

    Parameters
    ----------
    state : MPS or StateResult
        Canonical matrix product state.
    bond : int or None, optional
        Single bond index ``0 <= bond < L - 1``; if ``None``, returns all internal bonds.
    alpha : float, optional
        Finite positive Renyi order (``alpha = 1.0`` is von Neumann entropy in nats).

    Returns
    -------
    float or np.ndarray
        Scalar entropy for one bond, or 1D ``float64`` array of length ``max(0, L - 1)``.
    """
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"alpha must be finite and strictly positive, got {alpha}")
    psi = _unwrap_mps(state)
    if bond is not None:
        return float(renyi_entropy(psi.singular_values(bond), alpha=alpha))
    return np.array(
        [renyi_entropy(sv, alpha=alpha) for sv in psi.all_singular_values()], dtype=np.float64
    )


def transition_elements(
    bra: MPS | StateResult,
    ket: MPS | StateResult,
    op: str | np.ndarray | Sequence[str | np.ndarray],
    *,
    coeffs: Sequence[float | complex] | np.ndarray | None = None,
) -> np.ndarray | float | complex:
    r"""Compute single-site or collective matrix elements :math:`\langle\mathrm{bra}\vert O_i \vert\mathrm{ket}\rangle` in :math:`O(L\chi^3 d)`.

    Parameters
    ----------
    bra, ket : MPS or StateResult
        States of identical site dimensions.
    op : str, np.ndarray, or Sequence[str or np.ndarray]
        Local operator name/matrix or length-``L`` operator sequence.
    coeffs : array-like or None, optional
        Optional 1D ``(L,)`` or 2D ``(M, L)`` collective linear-combination coefficients.

    Returns
    -------
    np.ndarray, float, or complex
        Length-``L`` array (``coeffs=None``), scalar (1D ``coeffs``), or length-``M`` array (2D).
    """
    psi_b, psi_k = _unwrap_mps(bra), _unwrap_mps(ket)
    if psi_b.L != psi_k.L or psi_b.dims != psi_k.dims:
        raise ValueError(
            f"bra shape (L={psi_b.L}, dims={psi_b.dims}) does not match "
            f"ket (L={psi_k.L}, dims={psi_k.dims})"
        )
    n_sites = psi_b.L
    ops = _resolve_site_ops(psi_k, op, list(range(n_sites)))
    dtype = promote_dtype(psi_b.dtype, psi_k.dtype, *(o.dtype for o in ops))
    c_arr = np.asarray(coeffs) if coeffs is not None else None
    if c_arr is not None:
        dtype = promote_dtype(dtype, c_arr)

    tb = [t.astype(dtype, copy=False) for t in psi_b.to_dense_tensors()]
    tk = [t.astype(dtype, copy=False) for t in psi_k.to_dense_tensors()]

    l_env: list[np.ndarray] = [np.ones((1, 1), dtype=dtype)]
    for i in range(n_sites - 1):
        tmp = np.tensordot(l_env[-1], tk[i], axes=([1], [0]))
        l_env.append(np.tensordot(np.conj(tb[i]), tmp, axes=([0, 1], [0, 1])))

    r_env: list[np.ndarray] = [np.ones((1, 1), dtype=dtype)] * n_sites
    cur = np.ones((1, 1), dtype=dtype)
    for i in range(n_sites - 1, 0, -1):
        tmp = np.tensordot(tk[i], cur, axes=([2], [1]))
        cur = np.tensordot(np.conj(tb[i]), tmp, axes=([1, 2], [1, 2]))
        r_env[i - 1] = cur

    vals = np.empty(n_sites, dtype=np.complex128)
    for i in range(n_sites):
        t1 = np.tensordot(l_env[i], tk[i], axes=([1], [0]))
        t2 = np.tensordot(t1, r_env[i], axes=([2], [1]))
        ot = np.tensordot(ops[i].astype(dtype, copy=False), t2, axes=([1], [1]))
        vals[i] = complex(np.tensordot(np.conj(tb[i]), ot, axes=([1, 0, 2], [0, 1, 2])))

    if c_arr is None:
        return vals if is_complex_dtype(dtype) else np.real(vals).astype(np.float64)
    if c_arr.ndim == 1:
        if c_arr.shape[0] != n_sites:
            raise ValueError(f"Expected coeffs of length {n_sites}, got {c_arr.shape[0]}")
        comb = complex(c_arr @ vals)
        return comb if is_complex_dtype(dtype) else float(comb.real)
    if c_arr.ndim == 2:
        if c_arr.shape[1] != n_sites:
            raise ValueError(f"Expected 2D coeffs with {n_sites} columns, got {c_arr.shape}")
        res = c_arr @ vals
        return res if is_complex_dtype(dtype) else np.real(res).astype(np.float64)
    raise ValueError(f"coeffs must be 1D or 2D, got ndim={c_arr.ndim}")


def bare_overlaps(
    state: MPS | StateResult,
    configs: Sequence[int | np.ndarray]
    | Sequence[Sequence[int | np.ndarray]]
    | np.ndarray
    | None = None,
    *,
    basis_rotations: Sequence[np.ndarray | None] | None = None,
    normalize: bool = True,
    n_samples: int | None = None,
    top_k: int = 8,
    seed: int = 0,
    exact_dim_limit: int = 65536,
) -> float | np.ndarray | dict[str, Any]:
    r"""Compute normalized bare overlaps :math:`\lvert\langle c \vert \psi\rangle\rvert^2 / \lVert\psi\rVert^2` or IPR.

    Parameters
    ----------
    state : MPS or StateResult
        Quantum state to analyze.
    configs : 1D config, sequence of configs, 2D ndarray ``(K, L)``, or None, optional
        Configurations to overlap against. When ``None``, computes the bare-basis IPR
        :math:`\sum_c p(c)^2` and top-``top_k`` configurations.
    basis_rotations : Sequence[np.ndarray or None] or None, optional
        Optional per-site bare-to-local rotation matrices (supported with explicit ``configs``).
    normalize : bool, optional
        Divide overlaps by :math:`\lVert\psi\rVert^2` so results are probabilities (default ``True``).
    n_samples : int or None, optional
        Number of Ferris-Vidal exact MPS samples for stochastic IPR.
    top_k : int, optional
        Number of highest-probability configurations returned in IPR mode (must be ``>= 1``).
    seed : int, optional
        Random seed for Ferris-Vidal sampling.
    exact_dim_limit : int, optional
        Hilbert-space cutoff for exact dense IPR enumeration (default ``65536``).

    Returns
    -------
    float, np.ndarray, or dict[str, Any]
        Scalar overlap (single config), 1D array (batch of configs), or IPR dictionary.
    """
    psi = _unwrap_mps(state)
    if basis_rotations is not None and len(basis_rotations) != psi.L:
        raise ValueError(f"Expected {psi.L} basis_rotations, got {len(basis_rotations)}")

    if configs is not None:
        batch, is_single = normalize_config_batch(configs, psi.dims, allow_single=True)
        if not batch:
            return np.zeros(0, dtype=np.float64)
        norm_sq = float(psi.norm) ** 2 if normalize else 1.0
        if norm_sq <= 0.0:
            raise ValueError("Cannot normalize bare_overlaps for a zero-norm MPS")
        tensors = psi.to_dense_tensors()
        vals = np.array(
            [
                product_overlap_sq(tensors, psi.dims, cfg, basis_rotations, norm_sq=norm_sq)
                for cfg in batch
            ],
            dtype=np.float64,
        )
        return float(vals[0]) if is_single else vals

    if basis_rotations is not None:
        raise ValueError("basis_rotations is only supported when explicit configs are provided")
    if int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    total_dim = math.prod(psi.dims)
    if n_samples is None and total_dim <= exact_dim_limit:
        probs = np.abs(psi.to_statevector()) ** 2
        p_sum = float(np.sum(probs))
        if p_sum > 0.0:
            probs = probs / p_sum
        k_use = min(int(top_k), total_dim)
        top_flat = np.argsort(probs)[-k_use:][::-1]
        top_cfgs = [tuple(int(x) for x in np.unravel_index(int(idx), psi.dims)) for idx in top_flat]
        return {
            "ipr": float(np.sum(probs**2)),
            "ipr_stderr": 0.0,
            "top_configs": top_cfgs,
            "top_overlaps": probs[top_flat].astype(np.float64),
            "exact": True,
            "n_samples": None,
        }
    return sample_mps_ipr(
        psi, n_samples=(2048 if n_samples is None else int(n_samples)), top_k=int(top_k), seed=seed
    )


def match_bare_states(
    states: SpectrumResult | Sequence[MPS | StateResult],
    configs: Sequence[Sequence[int | np.ndarray]] | np.ndarray,
    *,
    basis_rotations: Sequence[np.ndarray | None] | None = None,
    min_overlap: float = 0.0,
) -> dict[str, Any]:
    r"""Assign eigenstates one-to-one to bare product configurations via the Hungarian algorithm.

    Parameters
    ----------
    states : SpectrumResult or Sequence[MPS or StateResult]
        Candidate eigenstates to label.
    configs : Sequence of length-``L`` configurations or 2D ndarray ``(K, L)``
        Candidate bare product configurations.
    basis_rotations : Sequence[np.ndarray or None] or None, optional
        Optional per-site bare-to-local rotation matrices.
    min_overlap : float, optional
        Minimum normalized squared overlap required for a clean match.

    Returns
    -------
    dict[str, Any]
        Dictionary with ``state_indices``, ``config_indices``, ``overlaps``,
        ``overlap_matrix``, ``unmatched_state_indices``, ``unmatched_config_indices``, and
        ``all_above_threshold`` (``True`` only if all states are matched and exceed ``min_overlap``).
    """
    state_list = list(states.states) if isinstance(states, SpectrumResult) else list(states)
    if not state_list:
        raise ValueError("match_bare_states requires non-empty states")
    dims = _unwrap_mps(state_list[0]).dims
    cfg_batch, _ = normalize_config_batch(configs, dims, allow_single=False)
    if not cfg_batch:
        raise ValueError("match_bare_states requires non-empty configs")

    w_mat = np.zeros((len(state_list), len(cfg_batch)), dtype=np.float64)
    for m, st in enumerate(state_list):
        psi = _unwrap_mps(st)
        norm_sq = float(psi.norm) ** 2
        if norm_sq <= 0.0:
            raise ValueError(f"State {m} has zero norm")
        tensors = psi.to_dense_tensors()
        for k, cfg in enumerate(cfg_batch):
            w_mat[m, k] = product_overlap_sq(
                tensors, psi.dims, cfg, basis_rotations, norm_sq=norm_sq
            )

    row_ind, col_ind = linear_sum_assignment(-w_mat)
    matched_ov = w_mat[row_ind, col_ind]
    unmatched_states = np.setdiff1d(np.arange(len(state_list), dtype=np.int64), row_ind)
    unmatched_configs = np.setdiff1d(np.arange(len(cfg_batch), dtype=np.int64), col_ind)
    return {
        "state_indices": row_ind.astype(np.int64),
        "config_indices": col_ind.astype(np.int64),
        "overlaps": matched_ov,
        "overlap_matrix": w_mat,
        "unmatched_state_indices": unmatched_states,
        "unmatched_config_indices": unmatched_configs,
        "all_above_threshold": bool(
            len(unmatched_states) == 0 and np.all(matched_ov >= float(min_overlap))
        ),
    }


def effective_pauli_hamiltonian(
    energies: Mapping[str | Sequence[int], float] | Sequence[float] | np.ndarray,
    *,
    max_weight: int | None = None,
) -> dict[str, float]:
    r"""Extract diagonal Pauli-:math:`Z` weights via exact vectorized :math:`O(n 2^n)` Walsh-Hadamard transform.

    Expands computational-subspace energies :math:`E(b_0, \dots, b_{n-1})`
    (:math:`b_k \in \{0, 1\}`) as

    .. math::
        E(b) = \sum_{P \in \{I, Z\}^{\otimes n}} w_P \prod_{k: P_k=Z} (-1)^{b_k},

    where ``key[0]`` (and the most-significant index bit) corresponds to qubit ``0`` and the
    leftmost character of each Pauli label, with :math:`Z\lvert 0\rangle = +\lvert 0\rangle`,
    :math:`Z\lvert 1\rangle = -\lvert 1\rangle`, and :math:`\zeta_{ZZ} = 4\,w_{ZZ}`.

    Parameters
    ----------
    energies : Mapping or 1D array-like
        Mapping from all :math:`2^n` length-``n`` bitstrings/tuples to eigenenergies, or a
        lexicographically ordered length-:math:`2^n` array.
    max_weight : int or None, optional
        Optional maximum Pauli weight (number of ``'Z'`` factors) to return.

    Returns
    -------
    dict[str, float]
        Mapping from Pauli-Z string (e.g., ``'II'``, ``'ZI'``, ``'IZ'``, ``'ZZ'``) to :math:`w_P`.
    """
    return fwht_pauli_weights(energies, max_weight=max_weight)
