r"""Internal full-reorthogonalized Lanczos and deflated Block Lanczos kernels."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
from scipy.linalg import qr as scipy_qr
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, gmres

from ._ops import is_complex_dtype


def _coerce_vector(vec: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Validate and cast ``vec`` to ``dtype``, forbidding lossy complex-to-real casts."""
    arr = np.asarray(vec)
    if not is_complex_dtype(dtype) and np.iscomplexobj(arr):
        raise TypeError("Complex seed vector passed to a real float64 Krylov solver")
    return arr.astype(dtype, copy=False).reshape(-1)


def lanczos_spectral(
    matvec: Callable[[np.ndarray], np.ndarray],
    dim: int,
    dtype: np.dtype,
    seed_vec: np.ndarray,
    *,
    n_steps: int = 80,
    reorth: bool = True,
) -> dict[str, Any]:
    r"""Run full-reorthogonalized Hermitian Lanczos with exact Ritz residuals.

    Parameters
    ----------
    matvec : Callable[[np.ndarray], np.ndarray]
        Hermitian matrix-vector product on ``dim``-dimensional vectors.
    dim : int
        Ambient vector-space dimension (must be ``>= 1``).
    dtype : np.dtype
        Working floating/complex dtype (``float64`` or ``complex128``).
    seed_vec : np.ndarray
        Non-zero seed vector.
    n_steps : int, optional
        Maximum Lanczos iterations.
    reorth : bool, optional
        Apply two-pass Classical Gram-Schmidt reorthogonalization at every step.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``omegas``, ``weights``, ``ritz_residuals``, ``beta_last``,
        ``Q_basis``, ``evecs_T``, and ``seed_norm_sq``.
    """
    if dim < 1:
        raise ValueError(f"Krylov space dimension must be >= 1, got {dim}")
    v0 = _coerce_vector(seed_vec, dtype)
    if v0.size != dim:
        raise ValueError(f"Expected seed vector of length {dim}, got {v0.size}")
    norm0 = float(np.linalg.norm(v0))
    if norm0 < 1e-15:
        raise ValueError("Seed tangent vector has zero norm")

    m_max = min(max(1, int(n_steps)), dim)
    q_rows = np.empty((m_max, dim), dtype=dtype)
    alphas = np.zeros(m_max, dtype=np.float64)
    betas = np.zeros(m_max, dtype=np.float64)

    q = v0 / norm0
    q_rows[0] = q
    m_eff = 0
    beta_last = 0.0
    h_scale = 1.0
    for j in range(m_max):
        w = matvec(q)
        h_scale = max(h_scale, float(np.linalg.norm(w)))
        a = float(np.real(np.vdot(q, w)))
        alphas[j] = a
        w = w - a * q
        if j > 0:
            w = w - betas[j - 1] * q_rows[j - 1]
        if reorth:
            q_act = q_rows[: j + 1]
            for _ in range(2):
                proj = np.conj(q_act) @ w
                w = w - proj @ q_act
        b = float(np.linalg.norm(w))
        m_eff = j + 1
        beta_last = b
        if b <= 1e-13 * h_scale or m_eff == m_max:
            break
        betas[j] = b
        q = w / b
        q_rows[j + 1] = q

    t_mat = np.diag(alphas[:m_eff])
    if m_eff > 1:
        off = betas[: m_eff - 1]
        t_mat = t_mat + np.diag(off, 1) + np.diag(off, -1)
    evals, evecs_t = np.linalg.eigh(t_mat)
    weights = (norm0**2) * (np.abs(evecs_t[0, :]) ** 2)
    ritz_res = beta_last * np.abs(evecs_t[-1, :])
    return {
        "omegas": evals,
        "weights": weights,
        "ritz_residuals": ritz_res,
        "beta_last": beta_last,
        "Q_basis": q_rows[:m_eff].T,
        "evecs_T": evecs_t,
        "seed_norm_sq": norm0**2,
    }


def block_lanczos(
    matvec: Callable[[np.ndarray], np.ndarray],
    dim: int,
    dtype: np.dtype,
    seed_vecs: Sequence[np.ndarray],
    *,
    n_rounds: int = 8,
    min_rounds: int = 2,
    early_stop_tol: float | None = None,
    target_mode: Literal["seed_overlap", "low_energy"] = "seed_overlap",
    freq_max: float = 1.5,
    deflate_tol: float = 1e-12,
    reorth: bool = True,
) -> dict[str, Any]:
    r"""Run deflated multi-round Hermitian Block Lanczos with exact Ritz residuals.

    Parameters
    ----------
    matvec : Callable[[np.ndarray], np.ndarray]
        Hermitian matrix-vector product on ``dim``-dimensional vectors.
    dim : int
        Ambient vector-space dimension (must be ``>= 1``).
    dtype : np.dtype
        Working floating/complex dtype.
    seed_vecs : Sequence[np.ndarray]
        Non-empty sequence of starting vectors spanning the initial block.
    n_rounds : int, optional
        Maximum Krylov expansion rounds beyond the initial seed block.
    min_rounds : int, optional
        Minimum expansion rounds before early stopping or best-round selection.
    early_stop_tol : float or None, optional
        Stop once the worst target Ritz residual falls below this tolerance.
    target_mode : {'seed_overlap', 'low_energy'}, optional
        Criterion for scoring convergence across rounds.
    freq_max : float, optional
        Upper energy window used when ``target_mode='low_energy'``.
    deflate_tol : float, optional
        Relative rank-deflation threshold on pivoted QR diagonals.
    reorth : bool, optional
        Apply full two-pass reorthogonalization against all prior Krylov blocks.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``omegas``, ``evecs_sub``, ``Q_basis``, ``ritz_residuals``,
        ``n_seed``, ``n_rounds_used``, and ``subspace_dim``.
    """
    if dim < 1:
        raise ValueError(f"Krylov space dimension must be >= 1, got {dim}")
    if not seed_vecs:
        raise ValueError("block_lanczos requires at least one seed vector")
    v0 = np.column_stack([_coerce_vector(v, dtype) for v in seed_vecs])
    if v0.shape[0] != dim:
        raise ValueError(f"Expected seed vectors of length {dim}, got {v0.shape[0]}")
    qr_res0: Any = scipy_qr(v0, mode="economic", pivoting=True)
    q_c0, r_c0 = qr_res0[0], qr_res0[1]
    r0_diag = np.abs(np.diag(r_c0))
    r0_max = float(r0_diag[0]) if len(r0_diag) > 0 else 0.0
    b0 = int(np.sum(r0_diag > deflate_tol * max(1.0, r0_max))) if r0_max > 1e-15 else 0
    if b0 == 0:
        raise ValueError("All seed vectors in block_lanczos have zero norm")

    m_cap = min(dim, (int(n_rounds) + 1) * b0)
    q_rows = np.empty((m_cap, dim), dtype=dtype)
    h_sub = np.zeros((m_cap, m_cap), dtype=dtype)
    q_rows[:b0] = q_c0[:, :b0].T
    off_r, m_cur, rounds_done = 0, b0, 0
    evals = np.zeros(0, dtype=np.float64)
    evecs = np.zeros((0, 0), dtype=dtype)
    ritz_res = np.zeros(0, dtype=np.float64)
    best_score = float("inf")
    best_snap: tuple[np.ndarray, np.ndarray, np.ndarray, int, int] | None = None
    h_scale = 1.0

    for r in range(int(n_rounds) + 1):
        b_r = m_cur - off_r
        w_rows = np.empty((b_r, dim), dtype=dtype)
        for j in range(b_r):
            w_rows[j] = matvec(q_rows[off_r + j])
            h_scale = max(h_scale, float(np.linalg.norm(w_rows[j])))

        q_act = q_rows[:m_cur]
        c_mat = np.conj(q_act) @ w_rows.T
        w_rows = w_rows - c_mat.T @ q_act
        if reorth:
            c2 = np.conj(q_act) @ w_rows.T
            w_rows = w_rows - c2.T @ q_act
            c_mat = c_mat + c2

        if off_r > 0:
            h_sub[:off_r, off_r:m_cur] = c_mat[:off_r, :]
            h_sub[off_r:m_cur, :off_r] = np.conj(c_mat[:off_r, :].T)
        c_diag = c_mat[off_r:m_cur, :]
        h_sub[off_r:m_cur, off_r:m_cur] = 0.5 * (c_diag + np.conj(c_diag.T))

        qr_res: Any = scipy_qr(w_rows.T, mode="economic", pivoting=True)
        q_cand, r_cand, piv = qr_res[0], qr_res[1], qr_res[2]
        r_unperm = np.empty_like(r_cand)
        r_unperm[:, piv] = r_cand
        b_next = min(int(np.sum(np.abs(np.diag(r_cand)) > deflate_tol * h_scale)), dim - m_cur)

        h_cur = 0.5 * (h_sub[:m_cur, :m_cur] + np.conj(h_sub[:m_cur, :m_cur].T))
        evals, evecs = np.linalg.eigh(h_cur)
        ritz_res = np.linalg.norm(r_unperm @ evecs[off_r:m_cur, :], axis=0)
        rounds_done = r

        cur_score = _score_block_round(evals, evecs, ritz_res, b0, target_mode, freq_max)
        if (
            target_mode == "seed_overlap"
            and r >= min_rounds
            and cur_score is not None
            and cur_score < best_score
        ):
            best_score = cur_score
            best_snap = (evals.copy(), evecs.copy(), ritz_res.copy(), m_cur, rounds_done)

        stop_early = (
            early_stop_tol is not None
            and r >= min_rounds
            and cur_score is not None
            and cur_score < early_stop_tol
        )
        if r == n_rounds or b_next == 0 or m_cur >= m_cap or stop_early:
            break

        q_next = _reorth_next_block(q_cand[:, : min(b_next, m_cap - m_cur)], q_act, reorth)
        if q_next.shape[1] == 0:
            break
        b_add = q_next.shape[1]
        q_rows[m_cur : m_cur + b_add] = q_next.T
        off_r = m_cur
        m_cur += b_add

    if target_mode == "seed_overlap" and best_snap is not None:
        evals, evecs, ritz_res, m_cur, rounds_done = best_snap
    return {
        "omegas": evals,
        "evecs_sub": evecs,
        "Q_basis": q_rows[:m_cur].T,
        "ritz_residuals": ritz_res,
        "n_seed": b0,
        "n_rounds_used": rounds_done,
        "subspace_dim": m_cur,
    }


def _score_block_round(
    evals: np.ndarray,
    evecs: np.ndarray,
    ritz_res: np.ndarray,
    b0: int,
    target_mode: str,
    freq_max: float,
) -> float | None:
    """Compute worst Ritz residual among the top-``b0`` seed-weight modes."""
    weights_seed = np.sum(np.abs(evecs[:b0, :]) ** 2, axis=0)
    if target_mode == "low_energy":
        low_idx = np.where(evals < freq_max)[0]
        if len(low_idx) < b0:
            return None
        sel = low_idx[np.argsort(weights_seed[low_idx])[-b0:]]
        return float(np.max(ritz_res[sel]))
    sel = np.argsort(weights_seed)[-b0:]
    return float(np.max(ritz_res[sel]))


def _reorth_next_block(q_next: np.ndarray, q_act: np.ndarray, reorth: bool) -> np.ndarray:
    """Reorthogonalize new block Lanczos basis columns against ``q_act`` and deflate."""
    if not reorth or q_next.shape[1] == 0:
        return q_next
    proj = np.conj(q_act) @ q_next
    q_clean = q_next - q_act.T @ proj
    qr_fix: Any = scipy_qr(q_clean, mode="economic", pivoting=True)
    q_f, r_f = qr_fix[0], qr_fix[1]
    keep = int(np.sum(np.abs(np.diag(r_f)) > 1e-10))
    return q_f[:, :keep]


def svd_orthonormalize_cols(mat: np.ndarray, *, rtol: float = 1e-12) -> np.ndarray:
    """Return an orthonormal column basis of ``mat`` dropping singular values below ``rtol * s[0]``."""
    if mat.size == 0:
        return np.zeros((mat.shape[0], 0), dtype=mat.dtype)
    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    if s.size == 0 or float(s[0]) <= 1e-15:
        return np.zeros((mat.shape[0], 0), dtype=mat.dtype)
    keep = int(np.sum(s > rtol * float(s[0])))
    return u[:, :keep]


def match_targets_hungarian(
    ref_vecs: np.ndarray, evals: np.ndarray, evecs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Select one-to-one column indices maximizing ``|<ref_k | evecs_j>|^2``."""
    overlaps = np.abs(np.conj(ref_vecs) @ evecs) ** 2
    _, col_ind = linear_sum_assignment(-overlaps)
    return evals[col_ind], col_ind


def _jd_correction_step(
    matvec: Callable[[np.ndarray], np.ndarray],
    dim_loc: int,
    uk: np.ndarray,
    rk: np.ndarray,
    shift: float,
    diag: np.ndarray | None,
    dtype: np.dtype,
) -> np.ndarray:
    """Solve projected Jacobi-Davidson ``P(H - shift I)P t = -r`` with Olsen diagonal preconditioning."""
    linop_cls: Any = LinearOperator
    gmres_fn: Any = gmres

    def jd_mv(v: np.ndarray) -> np.ndarray:
        vp = v - uk * np.vdot(uk, v)
        hv = matvec(vp) - shift * vp
        return hv - uk * np.vdot(uk, hv)

    op_jd = linop_cls((dim_loc, dim_loc), matvec=jd_mv, dtype=dtype)
    precond = None
    if diag is not None:
        floor = 1e-2 * max(1.0, abs(shift))
        denom = diag - shift
        denom = np.where(np.abs(denom) < floor, np.where(denom >= 0.0, floor, -floor), denom)
        inv_d = 1.0 / denom
        ku = inv_d * uk
        u_ku = np.vdot(uk, ku)
        if abs(u_ku) > 1e-14:

            def prec_mv(v: np.ndarray) -> np.ndarray:
                kv = inv_d * v
                return kv - (np.vdot(uk, kv) / u_ku) * ku

            precond = linop_cls((dim_loc, dim_loc), matvec=prec_mv, dtype=dtype)

    tk, _ = gmres_fn(op_jd, -rk, M=precond, rtol=1e-2, atol=0.0, restart=15, maxiter=1)
    return tk if float(np.linalg.norm(tk)) > 1e-14 else rk


def _refined_gram_evecs(q_basis: np.ndarray, hq_basis: np.ndarray, sigma: float) -> np.ndarray:
    """Return eigenvectors of ``(HQ - sigma Q)^H (HQ - sigma Q)`` sorted ascending."""
    w_sh = hq_basis - sigma * q_basis
    g_mat = w_sh.conj().T @ w_sh
    return np.linalg.eigh(0.5 * (g_mat + g_mat.conj().T))[1]


def _select_refined_single(
    q_basis: np.ndarray,
    hq_basis: np.ndarray,
    ref_vec: np.ndarray,
    sigma: float,
    cur_res: float,
) -> tuple[float, np.ndarray, np.ndarray, float, float]:
    """Select the highest-overlap minimum-residual Refined Ritz pair near ``sigma``."""
    g_evecs = _refined_gram_evecs(q_basis, hq_basis, sigma)
    k_cand = min(6, g_evecs.shape[1])
    cand_u = q_basis @ g_evecs[:, :k_cand]
    cand_hu = hq_basis @ g_evecs[:, :k_cand]
    cand_e = np.real(np.sum(np.conj(cand_u) * cand_hu, axis=0))
    cand_r = np.linalg.norm(cand_hu - cand_u * cand_e[None, :], axis=0)
    cand_ov = np.abs(np.conj(ref_vec) @ cand_u) ** 2
    elig = np.where(cand_r <= cur_res + 1e-12)[0]
    pick = int(elig[np.argmax(cand_ov[elig])]) if len(elig) > 0 else int(np.argmin(cand_r))
    uk = cand_u[:, pick]
    ek = float(cand_e[pick])
    rk = cand_hu[:, pick] - ek * uk
    return ek, uk, rk, float(cand_r[pick]), float(cand_ov[pick])


def _select_refined_block(
    q_basis: np.ndarray,
    hq_basis: np.ndarray,
    ref_vecs: np.ndarray,
    shifts: np.ndarray,
    best_res: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select ``m`` orthonormal Refined Ritz eigenpairs free of spurious interior mixtures."""
    m, q_dim = ref_vecs.shape[0], q_basis.shape[1]
    order = np.argsort(shifts)
    cluster_tol = max(
        0.05, 0.01 * max(1.0, float(np.max(np.abs(shifts)))), 4.0 * float(np.max(best_res))
    )
    clusters: list[list[int]] = [[int(order[0])]]
    for idx in order[1:]:
        if shifts[int(idx)] - shifts[clusters[-1][-1]] <= cluster_tol:
            clusters[-1].append(int(idx))
        else:
            clusters.append([int(idx)])

    z_cols: list[np.ndarray] = []
    for cl in clusters:
        mc, sigma_c = len(cl), float(np.mean(shifts[cl]))
        delta_c = float(np.max(np.abs(shifts[cl] - sigma_c)))
        r_max_c, scale_c = float(np.max(best_res[cl])), max(1.0, abs(sigma_c))
        g_vecs = _refined_gram_evecs(q_basis, hq_basis, sigma_c)
        n_base, k_extra = min(mc, q_dim), min(q_dim, mc + 4)
        keep_idx = list(range(n_base))
        res_cap = max(2.0 * r_max_c, 1e-3 * scale_c)
        win_cap = max(4.0 * (delta_c + r_max_c), 0.25 * scale_c)
        for j in range(n_base, k_extra):
            uj, huj = q_basis @ g_vecs[:, j], hq_basis @ g_vecs[:, j]
            ej = float(np.real(np.vdot(uj, huj)))
            if float(np.linalg.norm(huj - ej * uj)) <= res_cap and abs(ej - sigma_c) <= win_cap:
                keep_idx.append(j)
        z_cols.append(g_vecs[:, keep_idx])

    z_basis = svd_orthonormalize_cols(np.hstack(z_cols), rtol=1e-12)
    if z_basis.shape[1] < m:
        z_basis = _refined_gram_evecs(q_basis, hq_basis, float(np.mean(shifts)))[:, : min(m, q_dim)]

    u_z, hu_z = q_basis @ z_basis, hq_basis @ z_basis
    h_z = u_z.conj().T @ hu_z
    evals_z, evecs_z = np.linalg.eigh(0.5 * (h_z + h_z.conj().T))
    ritz_vecs, h_ritz_vecs = u_z @ evecs_z, hu_z @ evecs_z
    sel_evals, cols = match_targets_hungarian(ref_vecs, evals_z, ritz_vecs)
    res_mat = h_ritz_vecs[:, cols] - ritz_vecs[:, cols] * sel_evals[None, :]
    return sel_evals, ritz_vecs[:, cols].T, res_mat, np.linalg.norm(res_mat, axis=0)


def block_davidson_x(
    matvec: Callable[[np.ndarray], np.ndarray],
    dim_loc: int,
    ref_vecs: np.ndarray,
    cur_states: np.ndarray,
    dtype: np.dtype,
    *,
    diag: np.ndarray | None = None,
    max_rounds: int = 18,
    res_tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Matrix-free Block Projected Jacobi-Davidson-X solver for interior eigenstates.

    Builds an orthonormal subspace incrementally from ``{cur_states, ref_vecs}`` and
    expands unconverged target states using diagonally preconditioned projected
    Jacobi-Davidson solves of :math:`P_k (H - \theta_k I) P_k t_k = -r_k`
    (Sleijpen & van der Vorst 1996). Both single- and multi-target solves use
    Refined Ritz extraction minimizing :math:`\lVert (H - \sigma I) u \rVert` with
    monotonic residual guards to eliminate spurious interior Ritz mixtures.
    """
    m = ref_vecs.shape[0]
    q_basis = svd_orthonormalize_cols(np.vstack([cur_states, ref_vecs]).T, rtol=1e-12)
    if q_basis.shape[1] < m:
        q_basis = svd_orthonormalize_cols(cur_states.T, rtol=1e-12)
    hq_basis = np.column_stack([matvec(q_basis[:, j]) for j in range(q_basis.shape[1])])
    max_sub = min(dim_loc, max(40, 12 * m))

    cur_h = np.column_stack([matvec(cur_states[k]) for k in range(m)])
    best_evals = np.array(
        [float(np.real(np.vdot(cur_states[k], cur_h[:, k]))) for k in range(m)], dtype=np.float64
    )
    cur_res = np.array(
        [float(np.linalg.norm(cur_h[:, k] - best_evals[k] * cur_states[k])) for k in range(m)],
        dtype=np.float64,
    )
    best_vecs = cur_states.copy()
    best_res = cur_res.copy()
    best_ov = np.array(
        [float(abs(np.vdot(ref_vecs[k], cur_states[k])) ** 2) for k in range(m)], dtype=np.float64
    )

    for _ in range(max_rounds):
        if m == 1:
            ek, uk, rk, rk_norm, ov_k = _select_refined_single(
                q_basis, hq_basis, ref_vecs[0], float(best_evals[0]), float(best_res[0])
            )
            scale0 = max(1.0, abs(ek))
            if rk_norm <= best_res[0] + 1e-12 and (
                ov_k >= 0.5 * best_ov[0] or rk_norm <= 1e-6 * scale0
            ):
                best_evals[0], best_vecs[0], best_res[0], best_ov[0] = ek, uk, rk_norm, ov_k
            sel_evals = np.array([ek], dtype=np.float64)
            sel_vecs = uk[None, :]
            res_mat = rk[:, None]
            res_norms = np.array([rk_norm], dtype=np.float64)
        else:
            sel_evals, sel_vecs, res_mat, res_norms = _select_refined_block(
                q_basis, hq_basis, ref_vecs, best_evals, best_res
            )
            if float(np.max(res_norms)) <= float(np.max(best_res)) + 1e-12:
                best_evals, best_vecs, best_res = sel_evals, sel_vecs, res_norms

        scales = np.maximum(1.0, np.abs(sel_evals))
        if float(np.max(res_norms / scales)) <= res_tol or q_basis.shape[1] >= max_sub:
            break

        cand_cols = [
            _jd_correction_step(
                matvec, dim_loc, sel_vecs[k], res_mat[:, k], float(sel_evals[k]), diag, dtype
            )
            for k in range(m)
            if res_norms[k] > res_tol * scales[k]
        ]
        if not cand_cols:
            break
        w_new = np.column_stack(cand_cols)
        for _ in range(2):
            w_new = w_new - q_basis @ (q_basis.conj().T @ w_new)
        q_new = svd_orthonormalize_cols(w_new, rtol=1e-12)
        if q_new.shape[1] == 0:
            break
        q_new = q_new[:, : max_sub - q_basis.shape[1]]
        hq_new = np.column_stack([matvec(q_new[:, j]) for j in range(q_new.shape[1])])
        q_basis = np.hstack([q_basis, q_new])
        hq_basis = np.hstack([hq_basis, hq_new])
    return best_evals, best_vecs


def select_block_lanczos_indices(
    omegas: np.ndarray,
    evecs_sub: np.ndarray,
    n_seed: int,
    k_take: int,
    target_mode: Literal["seed_overlap", "low_energy"],
    freq_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Choose ``k_take`` Ritz modes according to ``target_mode`` and return ``(indices, seed_weights)``."""
    seed_w = np.sum(np.abs(evecs_sub[:n_seed, :]) ** 2, axis=0)
    if target_mode == "seed_overlap":
        chosen = np.argsort(seed_w)[-k_take:]
    else:
        low_idx = np.where(omegas < freq_max)[0]
        if len(low_idx) >= k_take:
            chosen = low_idx[np.argsort(seed_w[low_idx])[-k_take:]]
        else:
            chosen = np.arange(k_take)
    chosen = chosen[np.argsort(omegas[chosen])]
    return chosen, seed_w[chosen]
