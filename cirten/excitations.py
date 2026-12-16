r"""Finite-MPS Tangent-Space Quasiparticle Excitation Ansatz (QEA) solver.

Computes single-quasiparticle excitations in the left-gauge tangent space
:math:`T_{\lvert G\rangle}\mathcal{M}_\chi` of a converged ground-state MPS
:math:`\lvert G\rangle` using Householder QR nullspace projections (LAPACK
``dormqr`` / ``zunmqr``) and matrix-free effective Hamiltonian action in
:math:`O(L D \chi^3 d)` time for both ``float64`` and ``complex128`` Hamiltonians.

References
----------
- J. Haegeman et al., *Post-matrix product state methods: To tangent space and beyond*,
  Phys. Rev. B 88, 075133 (2013).
- L. Vanderstraeten et al., *Tangent-space methods for uniform matrix product states*,
  SciPost Phys. Lect. Notes 7 (2019).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from ._krylov import block_lanczos as _run_block_lanczos
from ._krylov import lanczos_spectral as _run_lanczos_spectral
from ._krylov import select_block_lanczos_indices
from ._ops import (
    HouseholderNullspaceQR,
    apply_eff_1site,
    build_householder_nullspace,
    is_complex_dtype,
    krylov_solve,
    promote_dtype,
    renyi_entropy,
    step_left_env,
    step_right_env,
    tangent_linear_op_grads,
)
from .mpo import MPO
from .mps import MPS
from .results import SpectrumResult, StateResult

__all__ = ["TangentSpace", "tangent_excitations"]


class TangentSpace:
    r"""Left-gauge tangent space :math:`T_{\lvert G\rangle}\mathcal{M}_\chi` of a finite MPS.

    Parameters
    ----------
    hamiltonian : MPO
        Hermitian finite Hamiltonian MPO.
    ground_state : MPS or StateResult
        Converged ground-state MPS (left-, right-, and mixed-canonical forms are computed
        internally without mutating the input).
    check_hermitian : bool, optional
        Verify ``hamiltonian.is_hermitian()`` on construction (default ``True``).
    """

    def __init__(
        self,
        hamiltonian: MPO,
        ground_state: MPS | StateResult,
        *,
        check_hermitian: bool = True,
    ) -> None:
        if check_hermitian and not hamiltonian.is_hermitian():
            raise ValueError("TangentSpace requires a Hermitian MPO")
        psi0 = ground_state.psi if isinstance(ground_state, StateResult) else ground_state
        if psi0.L != hamiltonian.L or psi0.dims != hamiltonian.dims:
            raise ValueError(
                f"ground_state shape (L={psi0.L}, dims={psi0.dims}) does not match "
                f"hamiltonian (L={hamiltonian.L}, dims={hamiltonian.dims})"
            )

        self._hamiltonian = hamiltonian
        self._psi0 = psi0.copy()
        self._L = hamiltonian.L
        self._dtype = promote_dtype(hamiltonian.dtype, self._psi0.dtype)
        self._w = [w.astype(self._dtype, copy=False) for w in hamiltonian.to_dense_tensors()]

        al_raw, ar_raw, ac_raw, _ = self._psi0.canonical_forms()
        self._al = [a.astype(self._dtype, copy=False) for a in al_raw]
        self._ar = [a.astype(self._dtype, copy=False) for a in ar_raw]
        self._ac = [a.astype(self._dtype, copy=False) for a in ac_raw]

        self._qr_factors: list[HouseholderNullspaceQR] = []
        self._offsets: list[int] = [0]
        for i in range(self._L):
            bond_out = self._al[i].shape[2]
            hq = build_householder_nullspace(self._al[i], bond_out)
            self._qr_factors.append(hq)
            self._offsets.append(self._offsets[-1] + hq.param_size)
        self._dim = self._offsets[-1]

        self._lh: list[np.ndarray] = [np.ones((1, 1, 1), dtype=self._dtype)]
        for i in range(self._L - 1):
            self._lh.append(step_left_env(self._lh[-1], self._al[i], self._w[i], self._al[i]))

        self._rh: list[np.ndarray] = [np.ones((1, 1, 1), dtype=self._dtype)] * self._L
        cur = np.ones((1, 1, 1), dtype=self._dtype)
        for i in range(self._L - 1, 0, -1):
            cur = step_right_env(cur, self._ar[i], self._w[i], self._ar[i])
            self._rh[i - 1] = cur

        h_ac0 = apply_eff_1site(self._lh[0], self._w[0], self._rh[0], self._ac[0])
        self._e0_shifted = float(np.real(np.vdot(self._ac[0], h_ac0)))

    @property
    def hamiltonian(self) -> MPO:
        """Hamiltonian MPO attached to this tangent space."""
        return self._hamiltonian

    @property
    def dim(self) -> int:
        """Total left-gauge tangent-space dimension."""
        return self._dim

    @property
    def dtype(self) -> np.dtype:
        """Working floating/complex dtype of the tangent space."""
        return self._dtype

    @property
    def ground_energy_shifted(self) -> float:
        """Ground-state energy excluding ``hamiltonian.energy_offset``."""
        return self._e0_shifted

    @property
    def ground_energy(self) -> float:
        """Total ground-state energy including ``hamiltonian.energy_offset``."""
        return self._e0_shifted + self._hamiltonian.energy_offset

    def unpack_site_tensors(self, vec: np.ndarray) -> list[np.ndarray]:
        r"""Expand flat tangent vector ``vec`` into left-gauge site tensors ``B[i] = V_L[i] X[i]``.

        Parameters
        ----------
        vec : np.ndarray
            Flat tangent vector of length :attr:`dim`.

        Returns
        -------
        list[np.ndarray]
            Per-site excitation tensors ``B[i]`` of shape ``(vL, d_i, vR)``.
        """
        raw = np.asarray(vec)
        if not is_complex_dtype(self._dtype) and np.iscomplexobj(raw):
            raise TypeError(
                "Complex tangent vector passed to a real float64 TangentSpace; "
                "cast MPO/MPS to complex128"
            )
        arr = raw.astype(self._dtype, copy=False).reshape(-1)
        if arr.size != self._dim:
            raise ValueError(f"Expected tangent vector of length {self._dim}, got {arr.size}")
        out: list[np.ndarray] = []
        for i, hq in enumerate(self._qr_factors):
            s0, s1 = self._offsets[i], self._offsets[i + 1]
            if s1 == s0:
                out.append(np.zeros((hq.bond_l, hq.d, hq.bond_out), dtype=self._dtype))
            else:
                x_i = arr[s0:s1].reshape(hq.null_dim, hq.bond_out)
                out.append(hq.apply_null(x_i))
        return out

    def pack_site_gradients(self, grads: Sequence[np.ndarray]) -> np.ndarray:
        r"""Project site gradients ``G[i]`` onto ``V_L[i]^H G[i]`` and flatten.

        Parameters
        ----------
        grads : Sequence[np.ndarray]
            Per-site gradient tensors of shape ``(vL, d_i, vR)``.

        Returns
        -------
        np.ndarray
            Flat tangent-space vector of length :attr:`dim`.
        """
        out = np.empty(self._dim, dtype=self._dtype)
        for i, hq in enumerate(self._qr_factors):
            s0, s1 = self._offsets[i], self._offsets[i + 1]
            if s1 > s0:
                out[s0:s1] = hq.apply_null_adj(grads[i]).ravel()
        return out

    def matvec(self, vec: np.ndarray) -> np.ndarray:
        r"""Apply :math:`(H_{\mathrm{eff}} - E_0)` matrix-free in :math:`O(L D \chi^3 d)`."""
        bs = self.unpack_site_tensors(vec)
        n = self._L

        fl: list[np.ndarray | None] = [None] * n
        for i in range(n - 1):
            term = step_left_env(self._lh[i], self._al[i], self._w[i], bs[i])
            fl_i = fl[i]
            if fl_i is not None:
                term = term + step_left_env(fl_i, self._al[i], self._w[i], self._ar[i])
            fl[i + 1] = term

        fr: list[np.ndarray | None] = [None] * n
        for i in range(n - 2, -1, -1):
            term = step_right_env(self._rh[i + 1], self._ar[i + 1], self._w[i + 1], bs[i + 1])
            fr_next = fr[i + 1]
            if fr_next is not None:
                term = term + step_right_env(
                    fr_next, self._ar[i + 1], self._w[i + 1], self._al[i + 1]
                )
            fr[i] = term

        gs: list[np.ndarray] = []
        for i in range(n):
            g_i = (
                apply_eff_1site(self._lh[i], self._w[i], self._rh[i], bs[i])
                - self._e0_shifted * bs[i]
            )
            fl_i = fl[i]
            if fl_i is not None:
                g_i = g_i + apply_eff_1site(fl_i, self._w[i], self._rh[i], self._ar[i])
            fr_i = fr[i]
            if fr_i is not None:
                g_i = g_i + apply_eff_1site(self._lh[i], self._w[i], fr_i, self._al[i])
            gs.append(g_i)
        return self.pack_site_gradients(gs)

    def to_mps(
        self,
        vec: np.ndarray,
        *,
        compress_svd_min: float = 0.0,
        compress_max_bond_dim: int | None = None,
        normalize: bool = True,
    ) -> MPS:
        r"""Convert a tangent vector into an exact canonical :class:`MPS` (bond dim :math:`\le 2 D`).

        Defaults to zero re-truncation (``compress_svd_min=0.0``) so subsequent MPO
        variance checks evaluate the exact tangent-space eigenstate.
        """
        bs = self.unpack_site_tensors(vec)
        n = self._L
        if n == 1:
            return MPS(self._hamiltonian.sites, [bs[0]], center=0, normalize=normalize)

        m_list: list[np.ndarray] = []
        for i in range(n):
            al, ar, b = self._al[i], self._ar[i], bs[i]
            bond_l, d, bond_r = al.shape
            if i == 0:
                m = np.zeros((1, d, 2 * bond_r), dtype=self._dtype)
                m[:, :, :bond_r] = al
                m[:, :, bond_r:] = b
            elif i == n - 1:
                m = np.zeros((2 * bond_l, d, 1), dtype=self._dtype)
                m[:bond_l, :, :] = b
                m[bond_l:, :, :] = ar
            else:
                m = np.zeros((2 * bond_l, d, 2 * bond_r), dtype=self._dtype)
                m[:bond_l, :, :bond_r] = al
                m[:bond_l, :, bond_r:] = b
                m[bond_l:, :, bond_r:] = ar
            m_list.append(m)

        psi_exc = MPS(self._hamiltonian.sites, m_list, center=0, normalize=normalize)
        if compress_max_bond_dim is not None or compress_svd_min > 0.0:
            psi_exc.compress(
                max_bond_dim=compress_max_bond_dim, svd_min=compress_svd_min, normalize=normalize
            )
        return psi_exc

    def project_linear_operator(
        self, coeffs: Sequence[float | complex] | np.ndarray, local_ops: Sequence[str | np.ndarray]
    ) -> tuple[np.ndarray, float]:
        r"""Project :math:`(O - \langle O \rangle_G)\lvert G \rangle` for :math:`O = \sum_i c_i O_i` exactly onto the tangent space.

        Returns ``(vec, norm_sq)`` where ``norm_sq`` equals the connected operator variance
        :math:`\langle G \vert (O - \langle O \rangle_G)^\dagger (O - \langle O \rangle_G) \vert G \rangle`.
        """
        n = self._L
        if len(coeffs) != n or len(local_ops) != n:
            raise ValueError(f"Expected length {n} coeffs and local_ops")
        ops = [self._hamiltonian.sites[i].op(local_ops[i]) for i in range(n)]
        c_arr = np.asarray(coeffs)
        if not is_complex_dtype(self._dtype) and (
            np.iscomplexobj(c_arr) or any(np.iscomplexobj(o) for o in ops)
        ):
            raise TypeError(
                "Complex probe operator passed to a real float64 TangentSpace; cast MPO/MPS to complex128"
            )
        ops = [o.astype(self._dtype, copy=False) for o in ops]
        c_typed = c_arr.astype(self._dtype, copy=False)
        gs = tangent_linear_op_grads(self._al, self._ar, self._ac, c_typed, ops)
        vec = self.pack_site_gradients(gs)
        return vec, float(np.real(np.vdot(vec, vec)))

    def krylov_spectral(
        self, seed_vec: np.ndarray, *, n_steps: int = 80, reorth: bool = True
    ) -> dict[str, Any]:
        r"""Run full-reorthogonalized Lanczos from ``seed_vec`` returning Ritz peaks and exact residuals."""
        return _run_lanczos_spectral(
            self.matvec, self._dim, self._dtype, seed_vec, n_steps=n_steps, reorth=reorth
        )

    def block_lanczos(
        self,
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
        r"""Run deflated multi-round Block Lanczos with exact Ritz residuals and best-round tracking."""
        return _run_block_lanczos(
            self.matvec,
            self._dim,
            self._dtype,
            seed_vecs,
            n_rounds=n_rounds,
            min_rounds=min_rounds,
            early_stop_tol=early_stop_tol,
            target_mode=target_mode,
            freq_max=freq_max,
            deflate_tol=deflate_tol,
            reorth=reorth,
        )

    def solve(
        self,
        n_excitations: int = 12,
        *,
        tol: float = 1e-9,
        compute_variance: bool = True,
        compress_svd_min: float = 0.0,
        compress_max_bond_dim: int | None = None,
        dense_threshold: int = 600,
    ) -> SpectrumResult:
        r"""Solve lowest ``n_excitations`` tangent-space eigenstates via direct ``eigh`` / ``eigsh``.

        Parameters
        ----------
        n_excitations : int, optional
            Number of lowest tangent-space excitations to compute.
        tol : float, optional
            Lanczos/ARPACK residual tolerance.
        compute_variance : bool, optional
            Attach exact un-retruncated MPO variances to each excitation.
        compress_svd_min : float, optional
            Optional SVD re-truncation cutoff applied when converting tangent vectors to MPS.
        compress_max_bond_dim : int or None, optional
            Optional bond-dimension cap applied when converting tangent vectors to MPS.
        dense_threshold : int, optional
            Use dense ``eigh`` whenever ``self.dim <= dense_threshold``.

        Returns
        -------
        SpectrumResult
            Sorted tangent-space excitation spectrum and accuracy certificates.
        """
        if int(n_excitations) < 1:
            raise ValueError(f"n_excitations must be >= 1, got {n_excitations}")
        if self._dim == 0:
            return SpectrumResult(
                states=[],
                energies=np.zeros(0, dtype=np.float64),
                energies_shifted=np.zeros(0, dtype=np.float64),
                excitation_energies=np.zeros(0, dtype=np.float64),
                variances=np.zeros(0, dtype=np.float64),
                method="qea",
                info={"e0_shifted": self._e0_shifted, "tangent_dim": 0},
            )
        k_req = min(int(n_excitations), self._dim)
        evals, evecs = krylov_solve(
            self.matvec,
            self._dim,
            k_req,
            self._dtype,
            hermitian=True,
            which="SA",
            tol=tol,
            dense_threshold=dense_threshold,
            ncv=min(self._dim, max(2 * k_req + 12, 40)),
        )
        omegas = np.real(evals).astype(np.float64)
        return self._package_tangent_vectors(
            omegas,
            [evecs[:, i] for i in range(len(omegas))],
            ritz_residuals=None,
            tol=tol,
            compute_variance=compute_variance,
            compress_svd_min=compress_svd_min,
            compress_max_bond_dim=compress_max_bond_dim,
            method="qea",
        )

    def _package_tangent_vectors(
        self,
        omegas: np.ndarray,
        vecs: Sequence[np.ndarray],
        *,
        ritz_residuals: np.ndarray | None,
        tol: float,
        compute_variance: bool,
        compress_svd_min: float,
        compress_max_bond_dim: int | None,
        method: str,
        seed_weights: np.ndarray | None = None,
        info: dict[str, Any] | None = None,
    ) -> SpectrumResult:
        """Convert tangent vectors into :class:`SpectrumResult` states."""
        offset = self._hamiltonian.energy_offset
        states: list[StateResult] = []
        e_shifted_arr = np.zeros(len(vecs), dtype=np.float64)
        var_arr = np.zeros(len(vecs), dtype=np.float64)
        for idx, vec in enumerate(vecs):
            psi_m = self.to_mps(
                vec,
                compress_svd_min=compress_svd_min,
                compress_max_bond_dim=compress_max_bond_dim,
                normalize=True,
            )
            e_sh = float(np.real(self._hamiltonian.expectation(psi_m, include_offset=False)))
            var = self._hamiltonian.variance(psi_m) if compute_variance else float("nan")
            ov_g = float(abs(self._psi0.overlap(psi_m)))
            s_all = psi_m.all_singular_values()
            ent = np.array([renyi_entropy(sv, alpha=1.0) for sv in s_all], dtype=np.float64)
            r_res = None if ritz_residuals is None else float(ritz_residuals[idx])
            is_conv = True if r_res is None else bool(r_res <= tol)
            st_info: dict[str, Any] = {"omega": float(omegas[idx]), "ground_overlap": ov_g}
            if seed_weights is not None:
                st_info["seed_weight"] = float(seed_weights[idx])
            e_shifted_arr[idx] = e_sh
            var_arr[idx] = var
            states.append(
                StateResult(
                    psi=psi_m,
                    energy=e_sh + offset,
                    energy_shifted=e_sh,
                    energy_offset=offset,
                    variance=var,
                    std=float(np.sqrt(var)) if compute_variance else float("nan"),
                    truncation_error=0.0,
                    bond_dims=psi_m.bond_dims,
                    entanglement_entropy=ent,
                    max_entropy=float(np.max(ent)) if len(ent) > 0 else 0.0,
                    converged=is_conv,
                    ritz_residual=r_res,
                    info=st_info,
                )
            )
        meta: dict[str, Any] = dict(
            info or {"e0_shifted": self._e0_shifted, "tangent_dim": self._dim}
        )
        if seed_weights is not None:
            meta["seed_weights"] = seed_weights.copy()
        return SpectrumResult(
            states=states,
            energies=e_shifted_arr + offset,
            energies_shifted=e_shifted_arr,
            excitation_energies=omegas.copy(),
            variances=var_arr,
            ritz_residuals=None if ritz_residuals is None else ritz_residuals.copy(),
            method=method,
            info=meta,
        )


def tangent_excitations(
    hamiltonian: MPO,
    ground_state: MPS | StateResult,
    *,
    n_excitations: int = 12,
    probes: Sequence[tuple[Sequence[float | complex] | np.ndarray, Sequence[str | np.ndarray]]]
    | None = None,
    n_rounds: int = 8,
    min_rounds: int = 2,
    early_stop_tol: float | None = None,
    target_mode: Literal["seed_overlap", "low_energy"] = "seed_overlap",
    freq_max: float = 1.5,
    tol: float = 1e-9,
    compute_variance: bool = True,
    compress_svd_min: float = 0.0,
    compress_max_bond_dim: int | None = None,
) -> SpectrumResult:
    r"""Solve single-quasiparticle excitations in the tangent space of ``ground_state``.

    When ``probes is None``, solves the lowest ``n_excitations`` tangent-space eigenstates
    directly. When ``probes`` are supplied as ``[(coeffs, local_ops), ...]``, projects
    each linear probe onto the tangent space and runs deflated multi-round Block Lanczos
    with exact Ritz residuals, selecting modes according to ``target_mode``.
    """
    ts = TangentSpace(hamiltonian, ground_state)
    if probes is None:
        return ts.solve(
            n_excitations=n_excitations,
            tol=tol,
            compute_variance=compute_variance,
            compress_svd_min=compress_svd_min,
            compress_max_bond_dim=compress_max_bond_dim,
        )
    if int(n_excitations) < 1:
        raise ValueError(f"n_excitations must be >= 1, got {n_excitations}")

    seed_vecs: list[np.ndarray] = []
    for coeffs, ops in probes:
        vec, norm_sq = ts.project_linear_operator(coeffs, ops)
        if norm_sq > 1e-24:
            seed_vecs.append(vec / np.sqrt(norm_sq))
    if not seed_vecs:
        raise ValueError(
            "All supplied probes have zero connected norm in ground_state; cannot seed Block Lanczos"
        )

    blk = ts.block_lanczos(
        seed_vecs,
        n_rounds=n_rounds,
        min_rounds=min_rounds,
        early_stop_tol=early_stop_tol,
        target_mode=target_mode,
        freq_max=freq_max,
    )
    omegas = blk["omegas"]
    ritz = blk["ritz_residuals"]
    q_basis = blk["Q_basis"]
    evecs_sub = blk["evecs_sub"]
    k_take = min(int(n_excitations), len(omegas))
    sel_idx, sel_weights = select_block_lanczos_indices(
        omegas, evecs_sub, int(blk["n_seed"]), k_take, target_mode, freq_max
    )
    conv_tol = float(early_stop_tol) if early_stop_tol is not None else float(tol)
    vecs = [q_basis @ evecs_sub[:, int(i)] for i in sel_idx]
    return ts._package_tangent_vectors(
        omegas[sel_idx],
        vecs,
        ritz_residuals=ritz[sel_idx],
        tol=conv_tol,
        compute_variance=compute_variance,
        compress_svd_min=compress_svd_min,
        compress_max_bond_dim=compress_max_bond_dim,
        method="qea_block_lanczos",
        seed_weights=sel_weights,
        info={
            "e0_shifted": ts.ground_energy_shifted,
            "tangent_dim": ts.dim,
            "n_rounds_used": blk["n_rounds_used"],
            "subspace_dim": blk["subspace_dim"],
            "n_seed": blk["n_seed"],
        },
    )
