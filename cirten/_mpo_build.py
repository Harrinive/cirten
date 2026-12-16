r"""Internal MPO term-IR assembly, sequential-SVD bilinear factorization, and MPO compression."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._ops import is_complex_dtype, promote_dtype, qr_left, svd_truncate
from .site import Site


def validate_mpo_tensors(
    sites: tuple[Site, ...], tensors: Sequence[np.ndarray]
) -> tuple[list[np.ndarray], np.dtype]:
    """Validate 4D MPO shapes ``(wL, wR, d, d)`` and promote to float64/complex128."""
    if len(sites) == 0:
        raise ValueError("MPO requires at least one site")
    if len(tensors) != len(sites):
        raise ValueError(f"Expected {len(sites)} MPO tensors, got {len(tensors)}")
    dtype = promote_dtype(*tensors)
    checked: list[np.ndarray] = []
    prev_wr = 1
    for i, (site, raw) in enumerate(zip(sites, tensors, strict=True)):
        w = np.asarray(raw, dtype=dtype)
        if w.ndim != 4 or w.shape[0] != prev_wr or w.shape[2] != site.dim or w.shape[3] != site.dim:
            raise ValueError(
                f"Invalid MPO tensor shape {w.shape} at site {i} "
                f"(expected ({prev_wr}, *, {site.dim}, {site.dim}))"
            )
        prev_wr = w.shape[1]
        checked.append(w.copy())
    if prev_wr != 1:
        raise ValueError(f"Right MPO boundary bond must be 1, got {prev_wr}")
    return checked, dtype


def validate_cell_mpo_tensors(
    sites: tuple[Site, ...], start_site: int, tensors: Sequence[np.ndarray]
) -> tuple[np.ndarray, ...]:
    """Validate contiguous intra-cell MPO tensors on ``[start_site .. start_site + m - 1]``."""
    m_len = len(tensors)
    if m_len == 0:
        raise ValueError("Cell MPO must have at least one tensor")
    if start_site < 0 or start_site + m_len > len(sites):
        raise ValueError(f"Cell MPO [{start_site}..{start_site + m_len - 1}] out of range")
    checked: list[np.ndarray] = []
    prev_rr = 1
    for step, raw in enumerate(tensors):
        t = np.asarray(raw)
        d = sites[start_site + step].dim
        if t.ndim != 4 or t.shape[2] != d or t.shape[3] != d:
            raise ValueError(f"Invalid cell tensor shape {t.shape} at step {step} (d={d})")
        if t.shape[0] != prev_rr:
            raise ValueError(
                f"Cell MPO bond mismatch at step {step}: expected rL={prev_rr}, got {t.shape[0]}"
            )
        prev_rr = t.shape[1]
        checked.append(t.copy())
    if prev_rr != 1:
        raise ValueError(f"Cell MPO must end with rR=1, got {prev_rr}")
    return tuple(checked)


@dataclass(frozen=True)
class BilinearFactorization:
    """Sequential-SVD factorization of strictly upper-triangular couplings ``M[i, j]``."""

    r_in: list[int]
    r_out: list[int]
    close_vec: list[np.ndarray]
    start_vec: list[np.ndarray]
    trans_mat: list[np.ndarray]

    @property
    def max_rank(self) -> int:
        return max(self.r_out, default=0)


@dataclass(frozen=True)
class BilinearTerm:
    """Decoupled IR entry for a bilinear coupling channel ``sum_{i < j} M[i, j] A_i B_j``."""

    matrix: np.ndarray
    ops_left: tuple[np.ndarray, ...]
    ops_right: tuple[np.ndarray, ...]
    label: str


@dataclass(frozen=True)
class StringTerm:
    """Decoupled IR entry for a multi-site operator product ``coeff * prod_k O_{i_k}``."""

    coeff: complex
    factors: tuple[tuple[int, np.ndarray], ...]


@dataclass(frozen=True)
class CellMPOTerm:
    """Decoupled IR entry for a strictly intra-cell MPO block on contiguous sites."""

    start_site: int
    tensors: tuple[np.ndarray, ...]


def factorize_upper_bilinear(
    matrix: np.ndarray, *, rtol: float = 1e-13, abs_tol: float = 1e-14
) -> BilinearFactorization:
    """Sequential-SVD factorization of strictly upper-triangular ``M[i, j]`` (``i < j``).

    Drops singular values below ``max(rtol * max|triu(M, 1)|, abs_tol)`` so floating-point
    roundoff noise never spawns spurious MPO channels. Supports ``float64`` and ``complex128``.
    """
    arr = np.asarray(matrix)
    n_sites = arr.shape[0]
    if arr.shape != (n_sites, n_sites):
        raise ValueError(f"Bilinear coupling matrix must be square, got {arr.shape}")
    dtype = promote_dtype(arr)
    mat = arr.astype(dtype, copy=False)
    scale = float(np.max(np.abs(np.triu(mat, k=1)))) if n_sites > 1 else 0.0
    cutoff = max(rtol * scale, abs_tol)

    r_in: list[int] = []
    r_out: list[int] = []
    close_vec: list[np.ndarray] = []
    start_vec: list[np.ndarray] = []
    trans_mat: list[np.ndarray] = []
    r_curr = np.zeros((n_sites, 0), dtype=dtype)

    for k in range(n_sites):
        rk = r_curr.shape[1]
        r_in.append(rk)
        close_vec.append(r_curr[0, :].copy() if rk > 0 else np.zeros((0,), dtype=dtype))
        if k == n_sites - 1:
            r_out.append(0)
            start_vec.append(np.zeros((0,), dtype=dtype))
            trans_mat.append(np.zeros((rk, 0), dtype=dtype))
            break

        rem = n_sites - k - 1
        top = r_curr[1:, :].T if rk > 0 else np.zeros((0, rem), dtype=dtype)
        new_row = mat[k, k + 1 :].reshape(1, rem)
        stacked = np.vstack([top, new_row])
        if float(np.max(np.abs(stacked))) <= cutoff:
            r_next = 0
            t_k = np.zeros((rk, 0), dtype=dtype)
            b_k = np.zeros((0,), dtype=dtype)
            r_next_mat = np.zeros((rem, 0), dtype=dtype)
        else:
            u, s, vh = np.linalg.svd(stacked, full_matrices=False)
            r_next = int(np.sum(s > cutoff))
            u_k = u[:, :r_next]
            t_k = u_k[:rk, :].copy()
            b_k = u_k[rk, :].copy()
            r_next_mat = vh[:r_next, :].T * s[:r_next][None, :]
        r_out.append(r_next)
        trans_mat.append(t_k)
        start_vec.append(b_k)
        r_curr = r_next_mat

    return BilinearFactorization(r_in, r_out, close_vec, start_vec, trans_mat)


def reconstruct_upper_bilinear(fac: BilinearFactorization) -> np.ndarray:
    """Reconstruct strictly upper-triangular ``M[i, j]`` from a bilinear factorization."""
    n_sites = len(fac.r_in)
    dtype = promote_dtype(*fac.start_vec, *fac.close_vec)
    out = np.zeros((n_sites, n_sites), dtype=dtype)
    for i in range(n_sites - 1):
        vec = fac.start_vec[i].copy()
        for j in range(i + 1, n_sites):
            if len(vec) == 0:
                break
            out[i, j] = vec @ fac.close_vec[j]
            vec = vec @ fac.trans_mat[j]
    return out


def compress_mpo_tensors(
    w_tensors: list[np.ndarray], *, rtol: float = 1e-13, abs_tol: float = 1e-14
) -> list[np.ndarray]:
    """Compress MPO bond dimensions via left-to-right QR and right-to-left truncated SVD."""
    n_sites = len(w_tensors)
    if n_sites <= 1:
        return [w.copy() for w in w_tensors]
    dtype = promote_dtype(*w_tensors)
    work = [w.astype(dtype, copy=True) for w in w_tensors]

    for i in range(n_sites - 1):
        wl, wr, d1, d2 = work[i].shape
        mat = np.transpose(work[i], (0, 2, 3, 1)).reshape(wl * d1 * d2, wr)
        q, r = qr_left(mat)
        work[i] = np.transpose(q.reshape(wl, d1, d2, q.shape[1]), (0, 3, 1, 2))
        work[i + 1] = np.tensordot(r, work[i + 1], axes=([1], [0]))

    for i in range(n_sites - 1, 0, -1):
        wl, wr, d1, d2 = work[i].shape
        mat = work[i].reshape(wl, wr * d1 * d2)
        u, s, vh = np.linalg.svd(mat, full_matrices=False)
        cutoff = max(rtol * float(s[0]) if len(s) > 0 else 0.0, abs_tol)
        keep = max(1, int(np.sum(s > cutoff)))
        work[i] = vh[:keep, :].reshape(keep, wr, d1, d2).copy()
        u_s = u[:, :keep] * s[:keep][None, :]
        work[i - 1] = np.tensordot(work[i - 1], u_s, axes=([1], [0]))
        work[i - 1] = np.transpose(work[i - 1], (0, 3, 1, 2))
    return work


def assemble_dense_mpo(
    sites: tuple[Site, ...],
    local_ops: list[np.ndarray | None],
    bilinears: list[BilinearTerm],
    strings: list[StringTerm],
    cells: list[CellMPOTerm],
    *,
    rtol: float,
    abs_tol: float,
) -> tuple[list[np.ndarray], dict[str, int]]:
    """Assemble minimal finite-automaton ``W[wL, wR, p_bra, p_ket]`` arrays from term IR."""
    n_sites = len(sites)
    dtype = _infer_ir_dtype(local_ops, bilinears, strings, cells)

    if n_sites == 1:
        d = sites[0].dim
        h0 = np.zeros((d, d), dtype=dtype) if local_ops[0] is None else local_ops[0].astype(dtype)
        return [h0.reshape(1, 1, d, d)], {}

    facs = [factorize_upper_bilinear(b.matrix, rtol=rtol, abs_tol=abs_tol) for b in bilinears]
    ranks = {b.label: f.max_rank for b, f in zip(bilinears, facs, strict=True)}
    all_cells = list(cells) + [_string_to_cell(s, sites, dtype) for s in strings]
    cell_by_site: list[list[tuple[int, int, np.ndarray]]] = [[] for _ in range(n_sites)]
    for cell in all_cells:
        m_len = len(cell.tensors)
        for step, t in enumerate(cell.tensors):
            cell_by_site[cell.start_site + step].append((step, m_len, t.astype(dtype, copy=False)))

    w_arrays = [
        _build_site_w_tensor(
            k, n_sites, sites[k].dim, local_ops[k], bilinears, facs, cell_by_site[k], dtype
        )
        for k in range(n_sites)
    ]
    return w_arrays, ranks


def _infer_ir_dtype(
    local_ops: list[np.ndarray | None],
    bilinears: list[BilinearTerm],
    strings: list[StringTerm],
    cells: list[CellMPOTerm],
) -> np.dtype:
    """Determine ``float64`` vs ``complex128`` across all terms in the builder IR."""
    samples: list[Any] = [op for op in local_ops if op is not None]
    for b in bilinears:
        samples.append(b.matrix)
        samples.extend(b.ops_left)
        samples.extend(b.ops_right)
    for s in strings:
        if s.coeff.imag != 0.0:
            return np.dtype(np.complex128)
        samples.extend(op for _, op in s.factors)
    for c in cells:
        samples.extend(c.tensors)
    return promote_dtype(*samples) if samples else np.dtype(np.float64)


def _string_to_cell(term: StringTerm, sites: tuple[Site, ...], dtype: np.dtype) -> CellMPOTerm:
    """Represent a multi-site product term as a bond-dim-1 cell MPO over ``[s_min .. s_max]``."""
    s_min = term.factors[0][0]
    s_max = term.factors[-1][0]
    by_site = dict(term.factors)
    tensors: list[np.ndarray] = []
    coeff = term.coeff if is_complex_dtype(dtype) else float(term.coeff.real)
    for site_idx in range(s_min, s_max + 1):
        d = sites[site_idx].dim
        op = by_site[site_idx].astype(dtype) if site_idx in by_site else np.eye(d, dtype=dtype)
        if site_idx == s_min:
            op = coeff * op
        tensors.append(op.reshape(1, 1, d, d))
    return CellMPOTerm(s_min, tuple(tensors))


def _build_site_w_tensor(
    k: int,
    n_sites: int,
    d: int,
    local_op: np.ndarray | None,
    bilinears: list[BilinearTerm],
    facs: list[BilinearFactorization],
    site_cells: list[tuple[int, int, np.ndarray]],
    dtype: np.dtype,
) -> np.ndarray:
    """Assemble site ``k`` MPO tensor combining local, bilinear SVD, and cell channels."""
    rb_in = sum(f.r_in[k] for f in facs)
    rb_out = sum(f.r_out[k] for f in facs)
    rc_in = sum(t.shape[0] for step, _, t in site_cells if step > 0)
    rc_out = sum(t.shape[1] for step, m_len, t in site_cells if step < m_len - 1)

    d_l = 1 if k == 0 else (2 + rb_in + rc_in)
    d_r = 1 if k == n_sites - 1 else (2 + rb_out + rc_out)
    w = np.zeros((d_l, d_r, d, d), dtype=dtype)
    eye = np.eye(d, dtype=dtype)
    out_done = d_r - 1
    in_done = d_l - 1

    if k < n_sites - 1:
        w[0, 0] = eye
    if k > 0:
        w[in_done, out_done] = eye
    if local_op is not None:
        w[0, out_done] = local_op.astype(dtype, copy=False)

    off_in, off_out = 1, 1
    for term, fac in zip(bilinears, facs, strict=True):
        ri, ro = fac.r_in[k], fac.r_out[k]
        op_l = term.ops_left[k].astype(dtype, copy=False)
        op_r = term.ops_right[k].astype(dtype, copy=False)
        if k < n_sites - 1 and ro > 0:
            w[0, off_out : off_out + ro] = fac.start_vec[k][:, None, None] * op_l[None, :, :]
        if k > 0 and ri > 0:
            w[off_in : off_in + ri, out_done] = fac.close_vec[k][:, None, None] * op_r[None, :, :]
            if k < n_sites - 1 and ro > 0:
                w[off_in : off_in + ri, off_out : off_out + ro] = (
                    fac.trans_mat[k][:, :, None, None] * eye[None, None, :, :]
                )
        off_in += ri
        off_out += ro

    for step, m_len, t in site_cells:
        rl, rr = t.shape[0], t.shape[1]
        if step == 0:
            w[0, off_out : off_out + rr] += t[0, :, :, :]
            off_out += rr
        elif step == m_len - 1:
            w[off_in : off_in + rl, out_done] += t[:, 0, :, :]
            off_in += rl
        else:
            w[off_in : off_in + rl, off_out : off_out + rr] += t
            off_in += rl
            off_out += rr
    return w


def dense_operator_to_mpo_tensors(
    mat: np.ndarray,
    dims: tuple[int, ...],
    *,
    max_bond_dim: int | None = None,
    svd_min: float = 1e-13,
) -> list[np.ndarray]:
    """Factor a dense composite operator matrix into finite MPO tensors ``(wL, wR, d, d)`` via SVD."""
    n_sites = len(dims)
    if n_sites == 1:
        return [mat.reshape(1, 1, dims[0], dims[0]).copy()]
    tensor = mat.reshape(*dims, *dims)
    perm: list[int] = []
    for i in range(n_sites):
        perm.extend([i, n_sites + i])
    cur = np.transpose(tensor, perm)
    w_tensors: list[np.ndarray] = []
    wl = 1
    for i in range(n_sites - 1):
        di = dims[i]
        rem_dim = cur.size // (wl * di * di)
        u, s, vh, _ = svd_truncate(
            cur.reshape(wl * di * di, rem_dim),
            max_bond_dim=max_bond_dim,
            svd_min=svd_min,
            normalize=False,
        )
        wr = len(s)
        w_tensors.append(np.transpose(u.reshape(wl, di, di, wr), (0, 3, 1, 2)))
        cur = s[:, None] * vh
        wl = wr
    d_last = dims[-1]
    w_tensors.append(np.transpose(cur.reshape(wl, d_last, d_last, 1), (0, 3, 1, 2)))
    return w_tensors
