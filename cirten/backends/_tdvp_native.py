r"""Pure-NumPy identity- and sparsity-aware 1-site projector-splitting TDVP engine.

Implements the symmetric 2nd-order 1-site TDVP integrator of Haegeman et al.
(Phys. Rev. B 94, 165116, 2016) directly on ``cirten``'s dense canonical MPS/MPO
tensors, exploiting zero and scalar-identity blocks in both the MPO and
left/right environments to bypass pure-Python symmetry-tensor overhead while
preserving exact unitarity, norm, and energy conservation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh_tridiagonal

from .._ops import apply_eff_1site, lq_right, qr_left, step_left_env, step_right_env
from ..mpo import MPO
from ..mps import MPS

__all__ = ["evolve_native_1site_tdvp"]

_ID_TOL = 1e-12
_BLOCK_ID_TOL = 1e-14


@dataclass(frozen=True)
class _CompiledMPOBlock:
    """Pre-classified sparse MPO tensor at one lattice site."""

    dl: int
    dr: int
    d: int
    entries: tuple[tuple[int, int, bool, complex, np.ndarray | None], ...]
    active_a: tuple[int, ...]
    active_b: tuple[int, ...]
    dense_w: np.ndarray | None


def _is_identity_matrix(mat: np.ndarray) -> bool:
    """Fast check for whether a square matrix equals the identity up to ``_ID_TOL``."""
    n = mat.shape[0]
    if mat.shape[1] != n or abs(mat[0, 0] - 1.0) > _ID_TOL:
        return False
    diag_err = float(np.max(np.abs(np.diag(mat) - 1.0)))
    if diag_err > _ID_TOL:
        return False
    return bool(np.allclose(mat, np.eye(n, dtype=mat.dtype), atol=_ID_TOL, rtol=0.0))


def _compile_mpo(hamiltonian: MPO) -> list[_CompiledMPOBlock]:
    """Classify each MPO site tensor into zero, scalar-identity, or general operator blocks."""
    compiled: list[_CompiledMPOBlock] = []
    for i in range(hamiltonian.L):
        w = np.ascontiguousarray(hamiltonian.site_tensor(i), dtype=np.complex128)
        dl, dr, d, _ = w.shape
        eye = np.eye(d, dtype=np.complex128)
        entries: list[tuple[int, int, bool, complex, np.ndarray | None]] = []
        for a in range(dl):
            for b in range(dr):
                blk = w[a, b]
                mx = float(np.max(np.abs(blk)))
                if mx == 0.0:
                    continue
                c = complex(blk[0, 0])
                if float(np.max(np.abs(blk - c * eye))) <= _BLOCK_ID_TOL * mx:
                    entries.append((a, b, True, c, None))
                else:
                    entries.append((a, b, False, 1.0 + 0.0j, np.ascontiguousarray(blk)))
        # Fall back to dense tensordot when a heavily compressed MPO has few zero blocks.
        use_dense = dl >= 6 and dr >= 6 and len(entries) > (dl * dr) // 2
        compiled.append(
            _CompiledMPOBlock(
                dl=dl,
                dr=dr,
                d=d,
                entries=tuple(entries),
                active_a=tuple(sorted({e[0] for e in entries})),
                active_b=tuple(sorted({e[1] for e in entries})),
                dense_w=w if use_dense else None,
            )
        )
    return compiled


def _step_left_iso(el: np.ndarray, q_iso: np.ndarray, blk: _CompiledMPOBlock) -> np.ndarray:
    """Advance left MPO environment ``E_L[wL, bL, kL]`` using a left-isometric tensor."""
    if blk.dense_w is not None:
        return step_left_env(el, q_iso, blk.dense_w, q_iso)
    bl, d, br = q_iso.shape
    out = np.zeros((blk.dr, br, br), dtype=np.complex128)
    bra_mat = np.conj(q_iso).reshape(bl * d, br).T
    ket2 = q_iso.reshape(bl, d * br)
    lk = {
        a: (q_iso if _is_identity_matrix(el[a]) else (el[a] @ ket2).reshape(bl, d, br))
        for a in blk.active_a
    }
    eye_r: np.ndarray | None = None
    for a, b, is_id, c, op in blk.entries:
        t = lk[a]
        if is_id:
            if t is q_iso:
                if eye_r is None:
                    eye_r = np.eye(br, dtype=np.complex128)
                out[b] += c * eye_r
            else:
                out[b] += c * (bra_mat @ t.reshape(bl * d, br))
        else:
            assert op is not None
            t2 = np.matmul(op, t).reshape(bl * d, br)
            out[b] += bra_mat @ t2
    return out


def _step_right_iso(er: np.ndarray, q_iso: np.ndarray, blk: _CompiledMPOBlock) -> np.ndarray:
    """Advance right MPO environment ``E_R[wR, bR, kR]`` using a right-isometric tensor."""
    if blk.dense_w is not None:
        return step_right_env(er, q_iso, blk.dense_w, q_iso)
    bl, d, br = q_iso.shape
    out = np.zeros((blk.dl, bl, bl), dtype=np.complex128)
    bra_mat = np.conj(q_iso).reshape(bl, d * br)
    ket2 = q_iso.reshape(bl * d, br)
    kr = {
        b: (q_iso if _is_identity_matrix(er[b]) else (ket2 @ er[b].T).reshape(bl, d, br))
        for b in blk.active_b
    }
    eye_l: np.ndarray | None = None
    for a, b, is_id, c, op in blk.entries:
        t = kr[b]
        if is_id:
            if t is q_iso:
                if eye_l is None:
                    eye_l = np.eye(bl, dtype=np.complex128)
                out[a] += c * eye_l
            else:
                out[a] += c * (bra_mat @ t.reshape(bl, d * br).T)
        else:
            assert op is not None
            t2 = np.matmul(op, t).reshape(bl, d * br)
            out[a] += bra_mat @ t2.T
    return out


def _make_apply_1site(
    el: np.ndarray, blk: _CompiledMPOBlock, er: np.ndarray, shift: float
) -> Callable[[np.ndarray], np.ndarray]:
    """Build an identity- and sparsity-aware 1-site ``(H_eff - shift)`` matvec."""
    if blk.dense_w is not None:
        w_dense = blk.dense_w

        def dense_mv(ket: np.ndarray) -> np.ndarray:
            res = apply_eff_1site(el, w_dense, er, ket)
            return res - shift * ket if shift != 0.0 else res

        return dense_mv

    d = blk.d
    el_is_id = {a: _is_identity_matrix(el[a]) for a in blk.active_a}
    er_is_id = {b: _is_identity_matrix(er[b]) for b in blk.active_b}
    er_t = {b: np.ascontiguousarray(er[b].T) for b in blk.active_b if not er_is_id[b]}

    local_op = np.zeros((d, d), dtype=np.complex128)
    has_local = False
    other: list[tuple[int, int, bool, complex, np.ndarray | None, bool, bool]] = []
    for a, b, is_id, c, op in blk.entries:
        if el_is_id[a] and er_is_id[b]:
            has_local = True
            if is_id:
                local_op += c * np.eye(d, dtype=np.complex128)
            else:
                assert op is not None
                local_op += op
        else:
            other.append((a, b, is_id, c, op, el_is_id[a], er_is_id[b]))
    if shift != 0.0:
        has_local = True
        local_op -= shift * np.eye(d, dtype=np.complex128)
    need_el = tuple(sorted({e[0] for e in other if not e[5]}))

    def sparse_mv(ket: np.ndarray) -> np.ndarray:
        bl, _, br = ket.shape
        out = np.matmul(local_op, ket) if has_local else np.zeros_like(ket)
        if need_el:
            ket2 = ket.reshape(bl, d * br)
            lk = {a: (el[a] @ ket2).reshape(bl, d, br) for a in need_el}
        else:
            lk = {}
        for a, b, is_id, c, op, aid, bid in other:
            t = ket if aid else lk[a]
            if not is_id:
                assert op is not None
                t = np.matmul(op, t)
            if bid:
                out += (c * t) if is_id else t
            else:
                t_r = (t.reshape(bl * d, br) @ er_t[b]).reshape(bl, d, br)
                out += (c * t_r) if is_id else t_r
        return out

    return sparse_mv


def _make_apply_0site(
    el: np.ndarray, er: np.ndarray, shift: float
) -> Callable[[np.ndarray], np.ndarray]:
    """Build an identity-aware 0-site bond ``(K_eff - shift)`` matvec."""
    terms: list[tuple[int, np.ndarray, np.ndarray | None]] = []
    scalar = -shift
    for w in range(el.shape[0]):
        aid = _is_identity_matrix(el[w])
        bid = _is_identity_matrix(er[w])
        if aid and bid:
            scalar += 1.0
        elif aid:
            terms.append((1, np.ascontiguousarray(er[w].T), None))
        elif bid:
            terms.append((2, el[w], None))
        else:
            terms.append((3, el[w], np.ascontiguousarray(er[w].T)))

    def matvec(cmat: np.ndarray) -> np.ndarray:
        out = scalar * cmat if scalar != 0.0 else np.zeros_like(cmat)
        for kind, m1, m2 in terms:
            if kind == 1:
                out += cmat @ m1
            elif kind == 2:
                out += m1 @ cmat
            else:
                assert m2 is not None
                out += m1 @ (cmat @ m2)
        return out

    return matvec


def _lanczos_expm(
    matvec: Callable[[np.ndarray], np.ndarray],
    v: np.ndarray,
    alpha: complex,
    *,
    tol: float = 1e-10,
    max_k: int = 28,
    _depth: int = 0,
) -> np.ndarray:
    """Compute ``exp(alpha * H) v`` for Hermitian ``H`` via adaptive Lanczos Krylov."""
    vflat = v.ravel()
    nrm = float(np.linalg.norm(vflat))
    if nrm == 0.0:
        return np.zeros_like(v)
    n = vflat.size
    m_cap = min(max_k, n)
    q_basis = np.empty((m_cap, n), dtype=np.complex128)
    q_basis[0] = vflat / nrm
    alphas = np.empty(m_cap, dtype=np.float64)
    betas = np.empty(m_cap, dtype=np.float64)

    for k in range(m_cap):
        k_used = k + 1
        w = matvec(q_basis[k].reshape(v.shape)).ravel()
        if k > 0:
            w -= betas[k - 1] * q_basis[k - 1]
        ak = float(np.real(np.vdot(q_basis[k], w)))
        alphas[k] = ak
        w -= ak * q_basis[k]
        bk = float(np.linalg.norm(w))
        if bk < 1e-14:
            if k == 0:
                return (nrm * np.exp(alpha * ak) * q_basis[0]).reshape(v.shape)
            evals, evecs = eigh_tridiagonal(alphas[:k_used], betas[:k])
            coeffs = evecs @ (np.exp(alpha * evals) * evecs[0, :])
            return (nrm * (coeffs @ q_basis[:k_used])).reshape(v.shape)
        if k < m_cap - 1:
            betas[k] = bk
            q_basis[k + 1] = w / bk
        check_now = (k >= 3 and k % 2 == 1) or k == m_cap - 1
        if check_now and k > 0:
            evals, evecs = eigh_tridiagonal(alphas[:k_used], betas[:k])
            coeffs = evecs @ (np.exp(alpha * evals) * evecs[0, :])
            err = abs(alpha) * bk * abs(complex(coeffs[-1]))
            if err < tol or (k == m_cap - 1 and _depth >= 6):
                return (nrm * (coeffs @ q_basis[:k_used])).reshape(v.shape)
            if k == m_cap - 1:
                # Sub-step adaptively when |alpha * ||H_eff||| exceeds single Krylov budget.
                half = _lanczos_expm(
                    matvec, v, 0.5 * alpha, tol=0.5 * tol, max_k=max_k, _depth=_depth + 1
                )
                return _lanczos_expm(
                    matvec, half, 0.5 * alpha, tol=0.5 * tol, max_k=max_k, _depth=_depth + 1
                )
    raise AssertionError("Unreachable")


def _tdvp1_symmetric_step(
    compiled: list[_CompiledMPOBlock],
    tensors: list[np.ndarray],
    env_r: list[np.ndarray],
    dt: float,
    shift: float,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Run one symmetric 2nd-order 1-site TDVP sweep (L->R ``dt/2``, R->L ``dt/2``)."""
    n_sites = len(tensors)
    work = list(tensors)
    env_l: list[np.ndarray] = [np.empty(0, dtype=np.complex128)] * n_sites
    env_l[0] = np.ones((1, 1, 1), dtype=np.complex128)

    # Left-to-right half-step
    for i in range(n_sites):
        mv1 = _make_apply_1site(env_l[i], compiled[i], env_r[i], shift)
        a_upd = _lanczos_expm(mv1, work[i], -0.5j * dt)
        if i < n_sites - 1:
            bl, d, br = a_upd.shape
            q_mat, c_mat = qr_left(a_upd.reshape(bl * d, br))
            q3 = q_mat.reshape(bl, d, q_mat.shape[1])
            work[i] = q3
            env_l[i + 1] = _step_left_iso(env_l[i], q3, compiled[i])
            mv0 = _make_apply_0site(env_l[i + 1], env_r[i], shift)
            c_mat = _lanczos_expm(mv0, c_mat, +0.5j * dt)
            nxt = work[i + 1]
            work[i + 1] = (c_mat @ nxt.reshape(c_mat.shape[1], -1)).reshape(
                c_mat.shape[0], nxt.shape[1], nxt.shape[2]
            )
        else:
            work[i] = a_upd

    # Right-to-left half-step (leaves work right-canonical with orthogonality center at site 0)
    env_r_new: list[np.ndarray] = [np.empty(0, dtype=np.complex128)] * n_sites
    env_r_new[n_sites - 1] = np.ones((1, 1, 1), dtype=np.complex128)
    svs: list[np.ndarray] = [np.array([1.0], dtype=np.float64)] * (n_sites + 1)
    for i in range(n_sites - 1, -1, -1):
        mv1 = _make_apply_1site(env_l[i], compiled[i], env_r_new[i], shift)
        a_upd = _lanczos_expm(mv1, work[i], -0.5j * dt)
        if i > 0:
            bl, d, br = a_upd.shape
            c_mat, q_mat = lq_right(a_upd.reshape(bl, d * br))
            q3 = q_mat.reshape(q_mat.shape[0], d, br)
            work[i] = q3
            env_r_new[i - 1] = _step_right_iso(env_r_new[i], q3, compiled[i])
            mv0 = _make_apply_0site(env_l[i], env_r_new[i - 1], shift)
            c_mat = _lanczos_expm(mv0, c_mat, +0.5j * dt)
            sv = np.linalg.svd(c_mat, compute_uv=False).astype(np.float64)
            sv_norm = float(np.linalg.norm(sv))
            svs[i] = sv / sv_norm if sv_norm > 0.0 else sv
            prv = work[i - 1]
            work[i - 1] = (prv.reshape(-1, c_mat.shape[0]) @ c_mat).reshape(
                prv.shape[0], prv.shape[1], c_mat.shape[1]
            )
        else:
            work[i] = a_upd

    return work, env_r_new, svs


def evolve_native_1site_tdvp(
    hamiltonian: MPO,
    start_state: MPS,
    *,
    dt: float,
    n_steps: int,
    start_step: int,
    init_norm: float,
    energy_shift: float = 0.0,
    on_step: Callable[[int, MPS], None] | None = None,
) -> tuple[MPS, int, float]:
    """Run ``n_steps`` of pure-NumPy sparse-block 1-site TDVP starting at ``start_step``."""
    psi_cur = start_state.copy().canonicalize(center=0, normalize=False).astype(np.complex128)
    compiled = _compile_mpo(hamiltonian)
    n_sites = hamiltonian.L
    tensors = [psi_cur.site_tensor(i) for i in range(n_sites)]

    env_r: list[np.ndarray] = [np.empty(0, dtype=np.complex128)] * n_sites
    env_r[n_sites - 1] = np.ones((1, 1, 1), dtype=np.complex128)
    for i in range(n_sites - 1, 0, -1):
        env_r[i - 1] = _step_right_iso(env_r[i], tensors[i], compiled[i])

    max_bond_seen = psi_cur.max_bond_dim
    max_norm_drift = 0.0
    for offset in range(1, int(n_steps) + 1):
        tensors, env_r, svs = _tdvp1_symmetric_step(compiled, tensors, env_r, dt, energy_shift)
        step_norm = float(np.linalg.norm(tensors[0]))
        max_norm_drift = max(max_norm_drift, abs(step_norm - init_norm))
        psi_cur = MPS._from_trusted_canonical(
            hamiltonian.sites,
            tensors,
            singular_values=svs,
            center=0,
            norm=step_norm,
        )
        max_bond_seen = max(max_bond_seen, psi_cur.max_bond_dim)
        if on_step is not None:
            on_step(start_step + offset, psi_cur)

    return psi_cur, max_bond_seen, max_norm_drift
