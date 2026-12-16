r"""Internal dense tensor-algebra, LAPACK, and Krylov dispatch seam for ``cirten``.

Centralizing contractions, decompositions, Householder null-space projections, and
linear-operator eigensolvers here keeps all numerical algorithms array-backend agnostic
so a future GPU backend (e.g., CuPy or PyTorch) can drop in without algorithm rewrites.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.linalg import lapack as scipy_lapack
from scipy.linalg import qr as scipy_qr
from scipy.sparse.linalg import LinearOperator, eigs, eigsh

_lapack_mod: Any = scipy_lapack
_dormqr: Any = _lapack_mod.dormqr
_zunmqr: Any = _lapack_mod.zunmqr


def promote_dtype(*arrays: np.ndarray | np.dtype[Any] | complex | float) -> np.dtype:
    """Return ``float64`` if all inputs are real, else ``complex128``."""
    for item in arrays:
        if isinstance(item, np.dtype):
            if is_complex_dtype(item):
                return np.dtype(np.complex128)
            continue
        arr = np.asarray(item)
        if np.iscomplexobj(arr):
            return np.dtype(np.complex128)
    return np.dtype(np.float64)


def is_complex_dtype(dtype: np.dtype | type) -> bool:
    """Return ``True`` when ``dtype`` is complex."""
    return bool(np.issubdtype(np.dtype(dtype), np.complexfloating))


def qr_left(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute a deterministic economy QR factorization with nonnegative R diagonal."""
    q, r = np.linalg.qr(matrix, mode="reduced")
    diag = np.diag(r)
    abs_d = np.abs(diag)
    phases = np.where(abs_d > 0.0, diag / np.where(abs_d > 0.0, abs_d, 1.0), 1.0)
    return q * phases[None, :], np.conj(phases)[:, None] * r


def lq_right(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute a deterministic economy LQ factorization ``M = L @ Q`` with ``Q @ Q^H = I``."""
    q_t, r_t = qr_left(matrix.conj().T)
    return r_t.conj().T, q_t.conj().T


def svd_truncate(
    matrix: np.ndarray,
    *,
    max_bond_dim: int | None = None,
    svd_min: float = 0.0,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute a truncated SVD with discarded-weight error accounting.

    Uses ``full_matrices=False`` and retains singular values exceeding ``svd_min`` up to
    ``max_bond_dim`` (always keeping at least one singular value).
    """
    try:
        u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    except np.linalg.LinAlgError:
        # Fallback to gesvd via SciPy when divide-and-conquer fails on ill-conditioned blocks.
        from scipy.linalg import svd as scipy_svd

        u, s, vh = scipy_svd(matrix, full_matrices=False, lapack_driver="gesvd")

    total_sq = float(np.sum(s * s))
    if total_sq == 0.0:
        s_keep = np.array([1.0], dtype=np.float64) if normalize else s[:1].copy()
        return u[:, :1].copy(), s_keep, vh[:1, :].copy(), 0.0

    eps_floor = np.finfo(np.float64).eps * max(matrix.shape) * float(s[0])
    cutoff = max(svd_min * float(s[0]), eps_floor)
    keep = max(1, int(np.sum(s > cutoff)))
    if max_bond_dim is not None:
        keep = max(1, min(keep, int(max_bond_dim)))

    u_k = u[:, :keep].copy()
    s_k = s[:keep].copy()
    vh_k = vh[:keep, :].copy()
    trunc_err = float(np.sum(s[keep:] ** 2))
    if normalize:
        norm_k = float(np.linalg.norm(s_k))
        if norm_k > 0.0:
            s_k /= norm_k
        trunc_err /= total_sq
    return u_k, s_k, vh_k, trunc_err


@dataclass(frozen=True)
class HouseholderNullspaceQR:
    """Compact Householder QR factor representing the left null-space ``V_L`` of a site tensor.

    Stores LAPACK raw reflectors ``(H_raw, tau)`` of shape ``(bond_l * d, bond_k)`` for both
    ``float64`` (``dormqr``) and ``complex128`` (``zunmqr``), applying ``V_L @ X`` and
    ``V_L^H @ G`` in :math:`O(d D^3)` operations without forming dense ``V_L``.
    """

    h_raw: np.ndarray
    tau: np.ndarray
    bond_l: int
    d: int
    bond_k: int
    bond_out: int
    lwork: int
    is_complex: bool

    @property
    def null_dim(self) -> int:
        """Number of orthogonal null-space rows ``bond_l * d - bond_k``."""
        return self.bond_l * self.d - self.bond_k

    @property
    def param_size(self) -> int:
        """Flattened parameter count ``null_dim * bond_out`` at this site."""
        return self.null_dim * self.bond_out

    def apply_null(self, x_mat: np.ndarray) -> np.ndarray:
        """Map null-space coordinates ``X`` of shape ``(null_dim, bond_out)`` to ``(bond_l, d, bond_out)``."""
        if not self.is_complex and np.iscomplexobj(x_mat):
            raise TypeError("Cannot apply real HouseholderNullspaceQR to a complex array")
        m = self.bond_l * self.d
        dtype = np.complex128 if self.is_complex else np.float64
        padded = np.zeros((m, self.bond_out), dtype=dtype, order="F")
        if self.null_dim > 0 and self.bond_out > 0:
            padded[self.bond_k :, :] = x_mat
            if self.is_complex:
                out, _, info = _zunmqr("L", "N", self.h_raw, self.tau, padded, self.lwork)
            else:
                out, _, info = _dormqr("L", "N", self.h_raw, self.tau, padded, self.lwork)
            if info != 0:
                raise RuntimeError(f"LAPACK unmqr/ormqr failed with info={info}")
            return np.asarray(out, dtype=dtype).reshape(self.bond_l, self.d, self.bond_out)
        return np.zeros((self.bond_l, self.d, self.bond_out), dtype=dtype)

    def apply_null_adj(self, g_tensor: np.ndarray) -> np.ndarray:
        """Project gradient tensor ``(bond_l, d, bond_out)`` via ``V_L^H @ G`` to ``(null_dim, bond_out)``."""
        if not self.is_complex and np.iscomplexobj(g_tensor):
            raise TypeError("Cannot apply real HouseholderNullspaceQR to a complex array")
        dtype = np.complex128 if self.is_complex else np.float64
        if self.null_dim == 0 or self.bond_out == 0:
            return np.zeros((self.null_dim, self.bond_out), dtype=dtype)
        g_mat = np.asfortranarray(
            g_tensor.reshape(self.bond_l * self.d, self.bond_out), dtype=dtype
        )
        if self.is_complex:
            out, _, info = _zunmqr("L", "C", self.h_raw, self.tau, g_mat, self.lwork)
        else:
            out, _, info = _dormqr("L", "T", self.h_raw, self.tau, g_mat, self.lwork)
        if info != 0:
            raise RuntimeError(f"LAPACK unmqr/ormqr failed with info={info}")
        return np.asarray(out[self.bond_k :, :], dtype=dtype).copy()


def build_householder_nullspace(tensor: np.ndarray, bond_out: int) -> HouseholderNullspaceQR:
    """Factor a site tensor ``(bond_l, d, bond_k)`` into a compact Householder null-space object."""
    bond_l, d, bond_k = tensor.shape
    if bond_l * d < bond_k:
        raise ValueError(
            f"Site tensor has bond_k={bond_k} > bond_l*d={bond_l * d}; canonicalize first."
        )
    use_complex = is_complex_dtype(tensor.dtype)
    dtype = np.complex128 if use_complex else np.float64
    mat = np.asfortranarray(tensor.reshape(bond_l * d, bond_k), dtype=dtype)
    qr_res: Any = scipy_qr(mat, mode="raw")
    raw_pair = qr_res[0]
    h_raw = np.asfortranarray(raw_pair[0], dtype=dtype)
    tau = np.ascontiguousarray(raw_pair[1], dtype=dtype)
    dummy = np.empty((bond_l * d, max(1, bond_out)), dtype=dtype, order="F")
    if use_complex:
        _, work_n, _ = _zunmqr("L", "N", h_raw, tau, dummy, -1)
        _, work_c, _ = _zunmqr("L", "C", h_raw, tau, dummy, -1)
        lwork = max(int(np.real(work_n[0])), int(np.real(work_c[0])), max(1, bond_out))
    else:
        _, work_n, _ = _dormqr("L", "N", h_raw, tau, dummy, -1)
        _, work_t, _ = _dormqr("L", "T", h_raw, tau, dummy, -1)
        lwork = max(int(work_n[0]), int(work_t[0]), max(1, bond_out))
    return HouseholderNullspaceQR(
        h_raw=h_raw,
        tau=tau,
        bond_l=bond_l,
        d=d,
        bond_k=bond_k,
        bond_out=bond_out,
        lwork=lwork,
        is_complex=use_complex,
    )


def step_left_env(
    env_l: np.ndarray,
    bra: np.ndarray,
    w_mpo: np.ndarray,
    ket: np.ndarray,
) -> np.ndarray:
    """Advance left MPO environment ``E_L[wL, bL, kL]`` one site rightward.

    Index conventions: ``bra/ket`` have shape ``(vL, p, vR)``, ``w_mpo`` has shape
    ``(wL, wR, p_bra, p_ket)``. ``bra`` is conjugated internally.
    """
    tmp = np.tensordot(env_l, ket, axes=([2], [0]))  # (wL, bL, p_ket, kR)
    tmp = np.tensordot(tmp, w_mpo, axes=([0, 2], [0, 3]))  # (bL, kR, wR, p_bra)
    out = np.tensordot(np.conj(bra), tmp, axes=([0, 1], [0, 3]))  # (bR, kR, wR)
    return np.transpose(out, (2, 0, 1))


def step_right_env(
    env_r: np.ndarray,
    bra: np.ndarray,
    w_mpo: np.ndarray,
    ket: np.ndarray,
) -> np.ndarray:
    """Advance right MPO environment ``E_R[wR, bR, kR]`` one site leftward.

    Index conventions: ``bra/ket`` have shape ``(vL, p, vR)``, ``w_mpo`` has shape
    ``(wL, wR, p_bra, p_ket)``. ``bra`` is conjugated internally.
    """
    tmp = np.tensordot(ket, env_r, axes=([2], [2]))  # (kL, p_ket, wR, bR)
    tmp = np.tensordot(w_mpo, tmp, axes=([1, 3], [2, 1]))  # (wL, p_bra, kL, bR)
    out = np.tensordot(tmp, np.conj(bra), axes=([1, 3], [1, 2]))  # (wL, kL, bL)
    return np.transpose(out, (0, 2, 1))


def apply_eff_1site(
    env_l: np.ndarray,
    w_mpo: np.ndarray,
    env_r: np.ndarray,
    ket: np.ndarray,
) -> np.ndarray:
    """Apply 1-site effective Hamiltonian ``(E_L, W, E_R)`` to site tensor ``ket[vL, p, vR]``."""
    tmp = np.tensordot(env_l, ket, axes=([2], [0]))  # (wL, bL, p_ket, kR)
    tmp = np.tensordot(tmp, w_mpo, axes=([0, 2], [0, 3]))  # (bL, kR, wR, p_bra)
    out = np.tensordot(tmp, env_r, axes=([1, 2], [2, 0]))  # (bL, p_bra, bR)
    return out


def apply_eff_2site(
    env_l: np.ndarray,
    w_left: np.ndarray,
    w_right: np.ndarray,
    env_r: np.ndarray,
    theta: np.ndarray,
) -> np.ndarray:
    """Apply 2-site effective Hamiltonian to ``theta[vL, p1, p2, vR]``."""
    tmp = np.tensordot(env_l, theta, axes=([2], [0]))  # (wL, bL, p1k, p2k, kR)
    tmp = np.tensordot(tmp, w_left, axes=([0, 2], [0, 3]))  # (bL, p2k, kR, wM, p1b)
    tmp = np.tensordot(tmp, w_right, axes=([3, 1], [0, 3]))  # (bL, kR, p1b, wR, p2b)
    out = np.tensordot(tmp, env_r, axes=([1, 3], [2, 0]))  # (bL, p1b, p2b, bR)
    return out


def diag_eff_2site(
    env_l: np.ndarray,
    w_left: np.ndarray,
    w_right: np.ndarray,
    env_r: np.ndarray,
) -> np.ndarray:
    """Compute exact real diagonal of the 2-site effective Hamiltonian in ``O(chi^2 d^2 D)``."""
    el_d = np.einsum("waa->aw", env_l)
    w1_d = np.einsum("wxpp->wxp", w_left)
    w2_d = np.einsum("xyqq->xyq", w_right)
    er_d = np.einsum("wcc->cw", env_r)
    left = np.einsum("aw,wxp->apx", el_d, w1_d)
    right = np.einsum("xyq,cy->xqc", w2_d, er_d)
    return np.real(np.einsum("apx,xqc->apqc", left, right)).astype(np.float64)


def krylov_solve(
    matvec: Callable[[np.ndarray], np.ndarray],
    dim: int,
    k: int,
    dtype: np.dtype,
    *,
    hermitian: bool = True,
    which: Literal["SA", "LA", "SR", "SM", "LM"] = "SA",
    tol: float = 1e-12,
    dense_threshold: int = 256,
    v0: np.ndarray | None = None,
    ncv: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve extremal eigenpairs of a general linear operator (Hermitian Lanczos or Arnoldi).

    Provides a unified Krylov hook for Hermitian solvers today and non-Hermitian
    Liouvillian/MPDO solvers in future extensions.
    """
    k_eff = min(max(1, k), dim)
    if dim <= dense_threshold or k_eff >= dim - 1:
        mat = np.empty((dim, dim), dtype=dtype)
        eye = np.eye(dim, dtype=dtype)
        for col in range(dim):
            mat[:, col] = matvec(eye[:, col])
        if hermitian:
            mat = 0.5 * (mat + mat.conj().T)
            evals, evecs = np.linalg.eigh(mat)
        else:
            evals, evecs = np.linalg.eig(mat)
        order = _sort_eigenvalues(evals, which)[:k_eff]
        return evals[order], evecs[:, order]

    linop_cls: Any = LinearOperator
    linop = linop_cls((dim, dim), matvec=matvec, dtype=dtype)
    ncv_eff = min(dim, max(2 * k_eff + 10, 30) if ncv is None else ncv)
    eigsh_fn: Any = eigsh
    eigs_fn: Any = eigs
    if hermitian:
        w_arg = "SA" if which in ("SA", "SR") else which
        evals, evecs = eigsh_fn(linop, k=k_eff, which=w_arg, tol=tol, v0=v0, ncv=ncv_eff)
    else:
        w_arg = "SR" if which == "SA" else ("LR" if which == "LA" else which)
        evals, evecs = eigs_fn(linop, k=k_eff, which=w_arg, tol=tol, v0=v0, ncv=ncv_eff)
    order = _sort_eigenvalues(evals, which)
    return evals[order], evecs[:, order]


def _sort_eigenvalues(evals: np.ndarray, which: str) -> np.ndarray:
    """Return sort indices for real or complex eigenvalues according to ``which``."""
    if which in ("SA", "SR"):
        return np.argsort(np.real(evals))
    if which == "LA":
        return np.argsort(-np.real(evals))
    if which == "SM":
        return np.argsort(np.abs(evals))
    if which == "LM":
        return np.argsort(-np.abs(evals))
    raise ValueError(f"Unknown eigenvalue ordering which={which!r}")


def estimate_dmrg_memory_bytes(
    n_sites: int,
    d_max: int,
    mpo_bond_dim: int,
    max_bond_dim: int,
    *,
    complex_dtype: bool = False,
) -> int:
    """Estimate peak working-set RAM (bytes) for MPS, left/right environments, and 2-site workspace."""
    itemsize = 16 if complex_dtype else 8
    mps_bytes = n_sites * d_max * max_bond_dim * max_bond_dim * itemsize
    env_bytes = 2 * n_sites * mpo_bond_dim * max_bond_dim * max_bond_dim * itemsize
    # Include Krylov / 2-site local workspace overhead (~4x single 2-site tensor).
    local_bytes = 4 * (d_max * d_max * max_bond_dim * max_bond_dim) * itemsize
    return int(mps_bytes + env_bytes + local_bytes)


def renyi_entropy(singular_values: np.ndarray, *, alpha: float = 1.0) -> float:
    """Compute von Neumann (``alpha=1``) or Renyi-``alpha`` entropy from normalized Schmidt values."""
    if alpha <= 0.0:
        raise ValueError(f"Renyi index alpha must be positive, got {alpha}")
    p = np.asarray(singular_values, dtype=np.float64) ** 2
    total = float(np.sum(p))
    if total <= 0.0:
        return 0.0
    p = p / total
    p = p[p > 1e-30]
    if len(p) == 0:
        return 0.0
    if abs(alpha - 1.0) < 1e-12:
        return float(max(-np.sum(p * np.log(p)), 0.0))
    return float(max(np.log(np.sum(p**alpha)) / (1.0 - alpha), 0.0))


def apply_mpo_to_statevector(
    w_tensors: Sequence[np.ndarray],
    vec: np.ndarray,
    dims: tuple[int, ...],
) -> np.ndarray:
    """Apply an MPO tensor chain ``W[wL, wR, p_bra, p_ket]`` matrix-free to a dense statevector."""
    n_sites = len(w_tensors)
    dtype = promote_dtype(vec, *w_tensors)
    state = np.asarray(vec, dtype=dtype).reshape((1, *dims))
    # Invariant after step i: axis 0 is wR, axes 1..(n-1-i) are remaining kets,
    # and trailing axes are already-transformed bras (p_bra_0 .. p_bra_i).
    for i in range(n_sites):
        w_i = np.asarray(w_tensors[i], dtype=dtype)
        state = np.tensordot(w_i, state, axes=([0, 3], [0, 1]))
        state = np.moveaxis(state, 1, -1)
    return state.reshape(-1)


def shift_right_step(tensors: list[np.ndarray], site: int) -> None:
    """Shift MPS orthogonality center from ``site`` to ``site + 1`` in place via QR."""
    vl, d, vr = tensors[site].shape
    q_mat, r_mat = qr_left(tensors[site].reshape(vl * d, vr))
    tensors[site] = q_mat.reshape(vl, d, q_mat.shape[1])
    tensors[site + 1] = np.tensordot(r_mat, tensors[site + 1], axes=([1], [0]))


def shift_left_step(tensors: list[np.ndarray], site: int) -> None:
    """Shift MPS orthogonality center from ``site`` to ``site - 1`` in place via LQ."""
    vl, d, vr = tensors[site].shape
    l_mat, q_mat = lq_right(tensors[site].reshape(vl, d * vr))
    tensors[site] = q_mat.reshape(q_mat.shape[0], d, vr)
    tensors[site - 1] = np.tensordot(tensors[site - 1], l_mat, axes=([2], [0]))


def canonical_sweep_right_to_left(
    tensors: list[np.ndarray], target_center: int
) -> list[np.ndarray]:
    """Bring sites ``target_center + 1 .. L - 1`` into right-canonical form via LQ."""
    out = [t.copy() for t in tensors]
    for i in range(len(out) - 1, target_center, -1):
        shift_left_step(out, i)
    return out


def canonical_sweep_left_to_right(
    tensors: list[np.ndarray], target_center: int
) -> list[np.ndarray]:
    """Bring sites ``0 .. target_center - 1`` into left-canonical form via QR."""
    out = [t.copy() for t in tensors]
    for i in range(target_center):
        shift_right_step(out, i)
    return out


def compute_canonical_forms(
    tensors: list[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Compute unit-normalized ``(A_L, A_R, A_C, S_list)`` on an open-boundary MPS."""
    n_sites = len(tensors)
    work = canonical_sweep_right_to_left(tensors, 0)
    norm0 = float(np.linalg.norm(work[0]))
    if norm0 > 0.0:
        work[0] = work[0] / norm0

    al_list: list[np.ndarray] = []
    ar_list: list[np.ndarray] = [work[i].copy() for i in range(n_sites)]
    ac_list: list[np.ndarray] = [np.empty(0)] * n_sites
    s_list: list[np.ndarray] = [np.array([1.0], dtype=np.float64)]

    cur_ac = work[0].copy()
    for i in range(n_sites - 1):
        ac_list[i] = cur_ac.copy()
        vl, d, vr = cur_ac.shape
        u, s, vh, _ = svd_truncate(cur_ac.reshape(vl * d, vr), normalize=False)
        al_list.append(u.reshape(vl, d, len(s)))
        s_norm = float(np.linalg.norm(s))
        s_list.append((s / s_norm) if s_norm > 0.0 else s.copy())
        cur_ac = np.tensordot(s[:, None] * vh, ar_list[i + 1], axes=([1], [0]))

    ac_list[n_sites - 1] = cur_ac.copy()
    vl_last, d_last, vr_last = cur_ac.shape
    q_last, _ = qr_left(cur_ac.reshape(vl_last * d_last, vr_last))
    al_list.append(q_last.reshape(vl_last, d_last, vr_last))
    s_list.append(np.array([1.0], dtype=np.float64))
    return al_list, ar_list, ac_list, s_list


def mpo_norm_sq_expectation(
    w_tensors: Sequence[np.ndarray], mps_tensors: Sequence[np.ndarray]
) -> float:
    """Compute exact ``<psi | H^H H | psi>`` without compressing ``H |psi>``."""
    dtype = promote_dtype(mps_tensors[0], *w_tensors)
    env = np.ones((1, 1, 1, 1), dtype=dtype)
    for w_raw, a_raw in zip(w_tensors, mps_tensors, strict=True):
        a = a_raw.astype(dtype, copy=False)
        w = w_raw.astype(dtype, copy=False)
        t1 = np.tensordot(env, a, axes=([3], [0]))
        t2 = np.tensordot(t1, w, axes=([2, 3], [0, 3]))
        t3 = np.tensordot(t2, np.conj(w), axes=([1, 4], [0, 2]))
        env = np.tensordot(np.conj(a), t3, axes=([0, 1], [0, 4]))
        env = np.transpose(env, (0, 3, 2, 1))
    return float(np.real(env[0, 0, 0, 0]))


def tangent_linear_op_grads(
    al: Sequence[np.ndarray],
    ar: Sequence[np.ndarray],
    ac: Sequence[np.ndarray],
    coeffs: np.ndarray,
    ops: Sequence[np.ndarray],
) -> list[np.ndarray]:
    """Compute site gradients of ``sum_i coeffs[i] O_i |G>`` in canonical forms ``(AL, AR, AC)``."""
    n = len(al)
    lo: list[np.ndarray | None] = [None] * n
    for i in range(n - 1):
        acc = None
        lo_i = lo[i]
        if lo_i is not None:
            t = np.tensordot(lo_i, al[i], axes=([1], [0]))
            acc = np.tensordot(np.conj(al[i]), t, axes=([0, 1], [0, 1]))
        if abs(coeffs[i]) > 0.0:
            o_al = coeffs[i] * np.transpose(np.tensordot(ops[i], al[i], axes=([1], [1])), (1, 0, 2))
            inj = np.tensordot(np.conj(al[i]), o_al, axes=([0, 1], [0, 1]))
            acc = inj if acc is None else (acc + inj)
        lo[i + 1] = acc

    ro: list[np.ndarray | None] = [None] * n
    for i in range(n - 2, -1, -1):
        acc = None
        ro_next = ro[i + 1]
        if ro_next is not None:
            t = np.tensordot(ar[i + 1], ro_next, axes=([2], [1]))
            acc = np.tensordot(np.conj(ar[i + 1]), t, axes=([1, 2], [1, 2]))
        if abs(coeffs[i + 1]) > 0.0:
            o_ar = coeffs[i + 1] * np.transpose(
                np.tensordot(ops[i + 1], ar[i + 1], axes=([1], [1])), (1, 0, 2)
            )
            inj = np.tensordot(np.conj(ar[i + 1]), o_ar, axes=([1, 2], [1, 2]))
            acc = inj if acc is None else (acc + inj)
        ro[i] = acc

    grads: list[np.ndarray] = []
    for i in range(n):
        g_i = np.zeros_like(ac[i])
        if abs(coeffs[i]) > 0.0:
            g_i = g_i + coeffs[i] * np.transpose(
                np.tensordot(ops[i], ac[i], axes=([1], [1])), (1, 0, 2)
            )
        lo_i = lo[i]
        if lo_i is not None:
            g_i = g_i + np.tensordot(lo_i, ac[i], axes=([1], [0]))
        ro_i = ro[i]
        if ro_i is not None:
            g_i = g_i + np.tensordot(ac[i], ro_i, axes=([2], [1]))
        grads.append(g_i)
    return grads


def solve_projected_dense(
    h_mat: np.ndarray, orth_vecs: list[np.ndarray]
) -> tuple[float, np.ndarray]:
    """Find the lowest eigenpair of Hermitian ``h_mat`` in the exact orthogonal complement of ``orth_vecs``."""
    h_sym = 0.5 * (h_mat + h_mat.conj().T)
    dim = h_sym.shape[0]
    if not orth_vecs:
        evals, evecs = np.linalg.eigh(h_sym)
        return float(np.real(evals[0])), evecs[:, 0]
    basis = np.column_stack(orth_vecs).astype(h_sym.dtype, copy=False)
    u, s, _ = np.linalg.svd(basis, full_matrices=True)
    rank = int(np.sum(s > 1e-12 * max(1.0, float(s[0]))))
    if rank >= dim:
        raise ValueError(
            f"Cannot find another orthogonal state: {rank} orthogonal constraints saturate dimension {dim}"
        )
    q_comp = u[:, rank:]
    h_red = q_comp.conj().T @ h_sym @ q_comp
    evals, evecs = np.linalg.eigh(0.5 * (h_red + h_red.conj().T))
    return float(np.real(evals[0])), q_comp @ evecs[:, 0]
