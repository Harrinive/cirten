r"""Pure ``_ops`` multi-target DMRG (MTDMRG), DMRG-X, and Multi-Target DMRG-X (MTDMRG-X) engine.

Implements the unified 2-site Multi-Target MPS (MTMPS) sweep algorithm of
Gonzalez-Garcia et al. (arXiv:2506.24109, Eqs. 9-13) and single-target DMRG-X
(Khemani et al.; Lange et al. arXiv:2504.10298; Rui et al. arXiv:2510.08680).

Using one MTMPS representation ``Gamma = sum_k |phi_k> |k>`` with one-to-one
Hungarian overlap matching prevents degenerate or resonant eigenstates
(e.g., ``|01> +/- |10>`` or QEC logical codewords) from collapsing onto duplicates.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from ._krylov import block_davidson_x, block_lanczos, match_targets_hungarian
from ._ops import (
    apply_eff_2site,
    diag_eff_2site,
    is_complex_dtype,
    promote_dtype,
    step_left_env,
    step_right_env,
    svd_truncate,
)
from .mpo import MPO
from .mps import MPS


def _orthonormalize_center_states(center: np.ndarray) -> np.ndarray:
    """Symmetrically (Lowdin polar) orthonormalize ``m`` states in ``center[m, vL, d, vR]``."""
    m = center.shape[0]
    mat = center.reshape(m, -1).T  # (N, m)
    if mat.shape[0] < m:
        raise ValueError(
            f"max_bond_dim is too small to represent {m} orthonormal multi-target states "
            f"(center space dimension is {mat.shape[0]} < {m})"
        )
    u, s, vh = np.linalg.svd(mat, full_matrices=False)
    if float(s[-1]) <= 1e-14 * max(1.0, float(s[0])):
        raise ValueError(
            f"Multi-target center states became linearly dependent (min singular value {s[-1]:.2e}); "
            "increase max_bond_dim or check target states for duplicates"
        )
    q = u @ vh  # Polar factor: closest orthonormal frame, invariant to target ordering.
    return q.T.reshape(center.shape)


def _init_mtmps_from_states(
    targets: Sequence[MPS], *, max_bond_dim: int, svd_min: float, dtype: np.dtype
) -> tuple[list[np.ndarray], np.ndarray]:
    """Pack ``m`` canonical target MPSs into right-canonical ``R[1..L-1]`` + center ``C0[m, 1, d0, vR]``."""
    m = len(targets)
    n_sites = targets[0].L
    if n_sites == 1:
        c0 = np.stack([t.site_tensor(0).astype(dtype) for t in targets], axis=0)
        return [np.empty(0)], _orthonormalize_center_states(c0)

    bulk: list[np.ndarray] = [np.empty(0)]
    for i in range(1, n_sites):
        ts = [t.site_tensor(i).astype(dtype) for t in targets]
        d = ts[0].shape[1]
        if i == n_sites - 1:
            blk = np.concatenate(ts, axis=0)
        else:
            vl_tot = sum(a.shape[0] for a in ts)
            vr_tot = sum(a.shape[2] for a in ts)
            blk = np.zeros((vl_tot, d, vr_tot), dtype=dtype)
            ol, or_ = 0, 0
            for a in ts:
                vl, _, vr = a.shape
                blk[ol : ol + vl, :, or_ : or_ + vr] = a
                ol += vl
                or_ += vr
        bulk.append(blk)

    d0 = targets[0].dims[0]
    vr0_tot = sum(t.site_tensor(0).shape[2] for t in targets)
    c0 = np.zeros((m, 1, d0, vr0_tot), dtype=dtype)
    off = 0
    for k, t in enumerate(targets):
        a0 = t.site_tensor(0).astype(dtype)
        vr = a0.shape[2]
        c0[k, :, :, off : off + vr] = a0
        off += vr

    for i in range(n_sites - 1, 0, -1):
        vl, d, vr = bulk[i].shape
        u, s, vh, _ = svd_truncate(
            bulk[i].reshape(vl, d * vr),
            max_bond_dim=max_bond_dim,
            svd_min=svd_min,
            normalize=False,
        )
        bulk[i] = vh.reshape(len(s), d, vr)
        us = u * s[None, :]
        if i > 1:
            bulk[i - 1] = np.tensordot(bulk[i - 1], us, axes=([2], [0]))
        else:
            c0 = np.tensordot(c0, us, axes=([3], [0]))
    return bulk, _orthonormalize_center_states(c0)


def _step_overlap_left(env: np.ndarray, shared: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Propagate target-overlap left environment ``(bond_shared, bond_ref)`` rightward."""
    tmp = np.tensordot(env, ref, axes=([1], [0]))
    return np.tensordot(np.conj(shared), tmp, axes=([0, 1], [0, 1]))


def _step_overlap_right(env: np.ndarray, shared: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Propagate target-overlap right environment ``(bond_shared, bond_ref)`` leftward."""
    tmp = np.tensordot(ref, env, axes=([2], [1]))
    return np.tensordot(np.conj(shared), tmp, axes=([1, 2], [1, 2]))


def _project_target_2site(
    tl: np.ndarray, ref_i: np.ndarray, ref_j: np.ndarray, tr: np.ndarray
) -> np.ndarray:
    """Project target MPS onto 2-site local basis ``(vL, p_i, p_{i+1}, vR)``."""
    t1 = np.tensordot(tl, ref_i, axes=([1], [0]))
    t2 = np.tensordot(t1, ref_j, axes=([2], [0]))
    return np.tensordot(t2, tr, axes=([3], [1]))


def _select_local_target_states(
    matvec: Any,
    dim_loc: int,
    proj_targets: np.ndarray,
    cur_states: np.ndarray,
    dtype: np.dtype,
    *,
    diag: np.ndarray | None = None,
    dense_threshold: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Select ``m`` orthonormal local eigenstates maximizing one-to-one overlap with ``proj_targets``."""
    m = proj_targets.shape[0]
    ref_vecs = np.empty_like(proj_targets)
    for k in range(m):
        p_norm = float(np.linalg.norm(proj_targets[k]))
        ref_vecs[k] = proj_targets[k] / p_norm if p_norm > 1e-12 else cur_states[k]

    if dim_loc <= dense_threshold:
        h_mat = np.empty((dim_loc, dim_loc), dtype=dtype)
        eye = np.eye(dim_loc, dtype=dtype)
        for col in range(dim_loc):
            h_mat[:, col] = matvec(eye[:, col])
        h_mat = 0.5 * (h_mat + h_mat.conj().T)
        evals, evecs = np.linalg.eigh(h_mat)
        sel_evals, col_ind = match_targets_hungarian(ref_vecs, evals, evecs)
        return sel_evals, evecs[:, col_ind].T

    return block_davidson_x(matvec, dim_loc, ref_vecs, cur_states, dtype, diag=diag)


def _solve_local_lowest(
    matvec: Any,
    dim_loc: int,
    cur_states: np.ndarray,
    dtype: np.dtype,
    *,
    dense_threshold: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve lowest ``m`` local eigenstates via dense ``eigh`` or shared Block Lanczos."""
    m = cur_states.shape[0]
    if dim_loc <= dense_threshold:
        h_mat = np.empty((dim_loc, dim_loc), dtype=dtype)
        eye = np.eye(dim_loc, dtype=dtype)
        for col in range(dim_loc):
            h_mat[:, col] = matvec(eye[:, col])
        h_mat = 0.5 * (h_mat + h_mat.conj().T)
        evals, evecs = np.linalg.eigh(h_mat)
        return np.real(evals[:m]).astype(np.float64), evecs[:, :m].T

    blk = block_lanczos(
        matvec,
        dim_loc,
        dtype,
        [cur_states[k] for k in range(m)],
        n_rounds=16,
        min_rounds=2,
        early_stop_tol=1e-10,
        target_mode="low_energy",
        freq_max=float("inf"),
    )
    evals = blk["omegas"][:m]
    evecs = blk["Q_basis"] @ blk["evecs_sub"][:, :m]
    return np.real(evals).astype(np.float64), evecs.T


def _extract_and_polish_mtmps(
    hamiltonian: MPO,
    tensors: list[np.ndarray],
    center: np.ndarray,
    center_site: int,
) -> tuple[list[MPS], np.ndarray]:
    """Extract ``m`` orthonormal ``MPS``s and apply exact Rayleigh-Ritz rotation inside the subspace."""
    m = center.shape[0]
    raw_states: list[MPS] = []
    for k in range(m):
        site_list = [t.copy() for t in tensors]
        site_list[center_site] = center[k].copy()
        raw_states.append(MPS(hamiltonian.sites, site_list, center=center_site, normalize=True))

    if m == 1:
        e0 = float(np.real(hamiltonian.expectation(raw_states[0], include_offset=False)))
        return raw_states, np.array([e0], dtype=np.float64)

    dtype = promote_dtype(center.dtype, hamiltonian.dtype)
    h_sub = np.zeros((m, m), dtype=dtype)
    for j in range(m):
        for k in range(j, m):
            val = complex(hamiltonian.expectation(raw_states[k], bra=raw_states[j]))
            h_sub[j, k] = val if is_complex_dtype(dtype) else float(val.real)
            h_sub[k, j] = np.conj(h_sub[j, k])
    h_sub = 0.5 * (h_sub + h_sub.conj().T)
    evals, u_rot = np.linalg.eigh(h_sub)
    c_rot = np.tensordot(u_rot.T, center, axes=([1], [0]))
    polished: list[MPS] = []
    for a in range(m):
        site_list = [t.copy() for t in tensors]
        site_list[center_site] = c_rot[a].copy()
        polished.append(MPS(hamiltonian.sites, site_list, center=center_site, normalize=True))
    return polished, np.real(evals).astype(np.float64)


def run_mtmps_dmrg(
    hamiltonian: MPO,
    *,
    mode: Literal["lowest", "target"],
    n_states: int,
    targets: Sequence[MPS] | None = None,
    max_bond_dim: int = 64,
    svd_min: float = 1e-12,
    max_sweeps: int = 20,
    tol_energy: float = 1e-9,
    dense_threshold: int = 512,
) -> tuple[list[MPS], np.ndarray, float, bool, dict[str, Any]]:
    """Run unified 2-site MTMPS sweeps for MTDMRG (``mode='lowest'``) or DMRG-X / MTDMRG-X (``mode='target'``)."""
    n_sites = hamiltonian.L
    w_list = hamiltonian.to_dense_tensors()
    if mode == "target":
        if not targets:
            raise ValueError("mode='target' requires at least one target MPS")
        ref_mps = list(targets)
        m = len(ref_mps)
    else:
        m = int(n_states)
        ref_mps = _default_mtmps_seeds(hamiltonian, m, max_bond_dim=max_bond_dim)

    dtype = promote_dtype(hamiltonian.dtype, *(s.dtype for s in ref_mps))
    w_list = [w.astype(dtype, copy=False) for w in w_list]

    if n_sites == 1:
        return _solve_mtmps_l1(hamiltonian, mode, m, ref_mps, dtype)

    tensors, center = _init_mtmps_from_states(
        ref_mps, max_bond_dim=max_bond_dim, svd_min=svd_min, dtype=dtype
    )
    tensors[0] = np.empty(0)
    ref_tensors = [
        [s.site_tensor(i).astype(dtype, copy=False) for i in range(n_sites)] for s in ref_mps
    ]

    el_h: list[np.ndarray] = [np.ones((1, 1, 1), dtype=dtype)] * n_sites
    er_h: list[np.ndarray] = [np.ones((1, 1, 1), dtype=dtype)] * n_sites
    for i in range(n_sites - 1, 0, -1):
        er_h[i - 1] = step_right_env(er_h[i], tensors[i], w_list[i], tensors[i])

    tl_ov: list[list[np.ndarray]] = [[np.ones((1, 1), dtype=dtype)] * n_sites for _ in range(m)]
    tr_ov: list[list[np.ndarray]] = [[np.ones((1, 1), dtype=dtype)] * n_sites for _ in range(m)]
    if mode == "target":
        for k in range(m):
            for i in range(n_sites - 1, 0, -1):
                tr_ov[k][i - 1] = _step_overlap_right(tr_ov[k][i], tensors[i], ref_tensors[k][i])

    prev_evals: np.ndarray | None = None
    max_trunc, converged, sweeps_done = 0.0, False, 0
    sweep_kw = {
        "max_bond_dim": max_bond_dim,
        "svd_min": svd_min,
        "dense_threshold": dense_threshold,
    }
    sweep_args = (tensors, el_h, er_h, w_list, mode, dtype, tl_ov, tr_ov, ref_tensors)

    for sweep in range(1, int(max_sweeps) + 1):
        sweeps_done = sweep
        center, trunc_r, _ = _mtmps_half_sweep_right(
            sweep_args[0], center, *sweep_args[1:], **sweep_kw
        )
        center, trunc_l, last_evals = _mtmps_half_sweep_left(
            sweep_args[0], center, *sweep_args[1:], **sweep_kw
        )
        max_trunc = max(trunc_r, trunc_l)
        if (
            prev_evals is not None
            and sweep >= 2
            and float(np.max(np.abs(last_evals - prev_evals))) <= tol_energy
        ):
            converged = True
            break
        prev_evals = last_evals.copy()

    states, evals = _extract_and_polish_mtmps(hamiltonian, tensors, center, 0)
    return states, evals, float(max_trunc), converged, {"sweeps": sweeps_done, "mode": mode}


def _mtmps_half_sweep_right(
    tensors: list[np.ndarray],
    center: np.ndarray,
    el_h: list[np.ndarray],
    er_h: list[np.ndarray],
    w_list: list[np.ndarray],
    mode: str,
    dtype: np.dtype,
    tl_ov: list[list[np.ndarray]],
    tr_ov: list[list[np.ndarray]],
    ref_tensors: list[list[np.ndarray]],
    *,
    max_bond_dim: int,
    svd_min: float,
    dense_threshold: int,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Sweep left-to-right across bonds ``(0, 1) .. (L-2, L-1)`` updating MTMPS tensors."""
    m = center.shape[0]
    max_trunc = 0.0
    last_evals = np.zeros(m, dtype=np.float64)
    for i in range(len(tensors) - 1):
        theta_cur = np.tensordot(center, tensors[i + 1], axes=([3], [0]))
        last_evals, gamma = _update_2site_bond(
            i,
            theta_cur,
            el_h[i],
            w_list[i],
            w_list[i + 1],
            er_h[i + 1],
            mode,
            dtype,
            tl_ov,
            tr_ov,
            ref_tensors,
            dense_threshold=dense_threshold,
        )
        vl, d1, d2, vr = theta_cur.shape[1:]
        mat = np.transpose(gamma, (1, 2, 0, 3, 4)).reshape(vl * d1, m * d2 * vr)
        u, s, vh, trunc_err = svd_truncate(
            mat, max_bond_dim=max_bond_dim, svd_min=svd_min, normalize=False
        )
        max_trunc = max(max_trunc, trunc_err)
        bond_dim_new = len(s)
        tensors[i] = u.reshape(vl, d1, bond_dim_new)
        center = np.transpose((s[:, None] * vh).reshape(bond_dim_new, m, d2, vr), (1, 0, 2, 3))
        center = _orthonormalize_center_states(center)
        el_h[i + 1] = step_left_env(el_h[i], tensors[i], w_list[i], tensors[i])
        if mode == "target":
            for k in range(m):
                tl_ov[k][i + 1] = _step_overlap_left(tl_ov[k][i], tensors[i], ref_tensors[k][i])
    return center, max_trunc, last_evals


def _mtmps_half_sweep_left(
    tensors: list[np.ndarray],
    center: np.ndarray,
    el_h: list[np.ndarray],
    er_h: list[np.ndarray],
    w_list: list[np.ndarray],
    mode: str,
    dtype: np.dtype,
    tl_ov: list[list[np.ndarray]],
    tr_ov: list[list[np.ndarray]],
    ref_tensors: list[list[np.ndarray]],
    *,
    max_bond_dim: int,
    svd_min: float,
    dense_threshold: int,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Sweep right-to-left across bonds ``(L-2, L-1) .. (0, 1)`` updating MTMPS tensors."""
    m = center.shape[0]
    max_trunc = 0.0
    last_evals = np.zeros(m, dtype=np.float64)
    for i in range(len(tensors) - 2, -1, -1):
        theta_cur = np.transpose(np.tensordot(tensors[i], center, axes=([2], [1])), (2, 0, 1, 3, 4))
        last_evals, gamma = _update_2site_bond(
            i,
            theta_cur,
            el_h[i],
            w_list[i],
            w_list[i + 1],
            er_h[i + 1],
            mode,
            dtype,
            tl_ov,
            tr_ov,
            ref_tensors,
            dense_threshold=dense_threshold,
        )
        vl, d1, d2, vr = theta_cur.shape[1:]
        mat = gamma.reshape(m * vl * d1, d2 * vr)
        u, s, vh, trunc_err = svd_truncate(
            mat, max_bond_dim=max_bond_dim, svd_min=svd_min, normalize=False
        )
        max_trunc = max(max_trunc, trunc_err)
        bond_dim_new = len(s)
        tensors[i + 1] = vh.reshape(bond_dim_new, d2, vr)
        center = _orthonormalize_center_states((u * s[None, :]).reshape(m, vl, d1, bond_dim_new))
        er_h[i] = step_right_env(er_h[i + 1], tensors[i + 1], w_list[i + 1], tensors[i + 1])
        if mode == "target":
            for k in range(m):
                tr_ov[k][i] = _step_overlap_right(
                    tr_ov[k][i + 1], tensors[i + 1], ref_tensors[k][i + 1]
                )
    return center, max_trunc, last_evals


def _update_2site_bond(
    site_i: int,
    theta_cur: np.ndarray,
    el: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    er: np.ndarray,
    mode: str,
    dtype: np.dtype,
    tl_ov: list[list[np.ndarray]],
    tr_ov: list[list[np.ndarray]],
    ref_tensors: list[list[np.ndarray]],
    *,
    dense_threshold: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the 2-site local eigenproblem in lowest-energy or target-overlap mode."""
    m, vl, d1, d2, vr = theta_cur.shape
    dim_loc = vl * d1 * d2 * vr

    def matvec(vec: np.ndarray) -> np.ndarray:
        th = vec.reshape(vl, d1, d2, vr)
        return apply_eff_2site(el, w1, w2, er, th).reshape(-1)

    cur_flat = theta_cur.reshape(m, dim_loc)
    if mode == "lowest":
        evals, sel_flat = _solve_local_lowest(
            matvec, dim_loc, cur_flat, dtype, dense_threshold=dense_threshold
        )
        return evals, sel_flat.reshape(m, vl, d1, d2, vr)

    proj_targets = np.stack(
        [
            _project_target_2site(
                tl_ov[k][site_i],
                ref_tensors[k][site_i],
                ref_tensors[k][site_i + 1],
                tr_ov[k][site_i + 1],
            ).reshape(-1)
            for k in range(m)
        ],
        axis=0,
    )
    h_diag = diag_eff_2site(el, w1, w2, er).reshape(-1) if dim_loc > dense_threshold else None
    evals, sel_flat = _select_local_target_states(
        matvec,
        dim_loc,
        proj_targets,
        cur_flat,
        dtype,
        diag=h_diag,
        dense_threshold=dense_threshold,
    )
    return np.real(evals).astype(np.float64), sel_flat.reshape(m, vl, d1, d2, vr)


def _default_mtmps_seeds(hamiltonian: MPO, n_states: int, *, max_bond_dim: int = 16) -> list[MPS]:
    """Generate deterministic entangled random MPS seeds for untargeted MTDMRG.

    Random low-bond-dimension seeds avoid computational-basis saddle points on multi-body
    non-adjacent Hamiltonians (such as 4-body QEC plaquette stabilizers).
    """
    sites = hamiltonian.sites
    n_sites = hamiltonian.L
    rng = np.random.default_rng(7)
    dtype = hamiltonian.dtype
    if n_sites == 1:
        seeds: list[MPS] = []
        d0 = sites[0].dim
        for k in range(n_states):
            v = np.zeros(d0, dtype=dtype)
            v[k % d0] = 1.0
            seeds.append(MPS.from_product(sites, [v]))
        return seeds

    seed_bond_dim = min(4, max(1, int(max_bond_dim) // max(n_states, 1)))
    bonds = [1]
    for i in range(n_sites - 1):
        bonds.append(min(seed_bond_dim, bonds[-1] * sites[i].dim))
    bonds.append(1)
    for i in range(n_sites - 1, 0, -1):
        bonds[i] = min(bonds[i], bonds[i + 1] * sites[i].dim)
    seeds = []
    for _ in range(n_states):
        tensors = [
            (
                rng.normal(size=(bonds[i], sites[i].dim, bonds[i + 1]))
                + (
                    1j * rng.normal(size=(bonds[i], sites[i].dim, bonds[i + 1]))
                    if is_complex_dtype(dtype)
                    else 0.0
                )
            ).astype(dtype)
            for i in range(n_sites)
        ]
        seeds.append(MPS(sites, tensors, center=0, normalize=True))
    return seeds


def _solve_mtmps_l1(
    hamiltonian: MPO, mode: str, m: int, ref_mps: list[MPS], dtype: np.dtype
) -> tuple[list[MPS], np.ndarray, float, bool, dict[str, Any]]:
    """Exact ``L == 1`` MTMPS solve for lowest-energy or target-overlap matching."""
    h1 = hamiltonian.site_tensor(0)[0, 0].astype(dtype)
    h1 = 0.5 * (h1 + h1.conj().T)
    if m > h1.shape[0]:
        raise ValueError(
            f"Requested {m} states exceeds single-site Hilbert dimension {h1.shape[0]}"
        )
    evals, evecs = np.linalg.eigh(h1)
    if mode == "lowest":
        sel = np.arange(m)
    else:
        refs = np.stack([r.to_statevector().astype(dtype) for r in ref_mps], axis=0)
        _, sel = match_targets_hungarian(refs, evals, evecs)
        sel = sel[np.argsort(evals[sel])]
    states = [MPS.from_product(hamiltonian.sites, [evecs[:, idx]]) for idx in sel]
    return states, np.real(evals[sel]).astype(np.float64), 0.0, True, {"sweeps": 0, "mode": mode}
