r"""Internal ``physics-tenpy`` CPU backend for ground-state DMRG, orthogonalized DMRG, and TDVP.

This module is the sole location inside ``cirten`` permitted to import ``tenpy``. All
public inputs and outputs use backend-agnostic ``cirten`` :class:`MPS` and :class:`MPO`
objects; no TeNPy objects escape onto public attributes unless explicitly requested via
the conversion helpers in this module.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import tenpy.linalg.np_conserved as npc
from scipy.linalg import expm
from tenpy.algorithms import dmrg as tenpy_dmrg
from tenpy.algorithms import tdvp as tenpy_tdvp
from tenpy.models.lattice import Lattice
from tenpy.models.model import MPOModel
from tenpy.networks.mpo import MPO as TenPyMPO
from tenpy.networks.mps import MPS as TenPyMPS
from tenpy.networks.site import Site as TenPySite

from .._ops import (
    apply_eff_2site,
    is_complex_dtype,
    krylov_solve,
    promote_dtype,
    solve_projected_dense,
    svd_truncate,
)
from ..mpo import MPO
from ..mps import MPS
from ..site import Site
from ._tdvp_native import evolve_native_1site_tdvp

__all__ = ["TenPyBackend", "from_tenpy_mps", "to_tenpy_mpo", "to_tenpy_mps"]


def _is_triangular_automaton_mpo(w_tensors: list[np.ndarray], tol: float = 1e-12) -> bool:
    """Return ``True`` if ``W[k]`` follows upper-triangular ``IdL=0, IdR=D-1`` form."""
    n_sites = len(w_tensors)
    if n_sites <= 1:
        return True
    for k, w in enumerate(w_tensors):
        d = w.shape[2]
        eye = np.eye(d, dtype=w.dtype)
        if k < n_sites - 1:
            if float(np.max(np.abs(w[0, 0] - eye))) > tol:
                return False
            if w.shape[0] > 1 and float(np.max(np.abs(w[1:, 0]))) > tol:
                return False
        if k > 0:
            if float(np.max(np.abs(w[-1, -1] - eye))) > tol:
                return False
            if w.shape[1] > 1 and float(np.max(np.abs(w[-1, :-1]))) > tol:
                return False
    return True


def _make_tenpy_sites(sites: tuple[Site, ...]) -> list[TenPySite]:
    """Create trivial-charge TeNPy ``Site`` objects matching local dimensions."""
    out: list[TenPySite] = []
    for site in sites:
        leg = npc.LegCharge.from_trivial(site.dim)
        labels = [str(k) for k in range(site.dim)]
        out.append(TenPySite(leg, state_labels=labels, sort_charge=False))
    return out


def to_tenpy_mpo(
    hamiltonian: MPO,
    *,
    force_complex: bool = False,
    energy_shift: float = 0.0,
) -> tuple[list[TenPySite], TenPyMPO, MPOModel, bool]:
    r"""Convert a ``cirten`` :class:`MPO` into a TeNPy ``(sites, MPO, MPOModel, is_triangular)``.

    Parameters
    ----------
    hamiltonian : MPO
        Backend-agnostic finite MPO.
    force_complex : bool, optional
        Promote MPO tensors to ``complex128`` (required for real-time TDVP).
    energy_shift : float, optional
        Optional scalar shift subtracted from the shifted MPO (:math:`H - E_{\mathrm{shift}}`).

    Returns
    -------
    tuple
        ``(tenpy_sites, tenpy_mpo, tenpy_model, is_triangular)``.
    """
    w_tensors = hamiltonian.to_dense_tensors()
    dtype = np.complex128 if (force_complex or is_complex_dtype(hamiltonian.dtype)) else np.float64
    w_tensors = [w.astype(dtype, copy=True) for w in w_tensors]
    n_sites = len(w_tensors)
    is_tri = _is_triangular_automaton_mpo(w_tensors)

    if energy_shift != 0.0:
        w_tensors = _apply_shift_to_mpo_tensors(w_tensors, energy_shift, dtype, is_tri)

    tsites = _make_tenpy_sites(hamiltonian.sites)
    bond_legs = [npc.LegCharge.from_trivial(w_tensors[0].shape[0])]
    for w in w_tensors:
        bond_legs.append(npc.LegCharge.from_trivial(w.shape[1]))
    ws_npc = [
        npc.Array.from_ndarray(
            w,
            [bond_legs[k], bond_legs[k + 1].conj(), tsites[k].leg, tsites[k].leg.conj()],
            labels=["wL", "wR", "p", "p*"],
        )
        for k, w in enumerate(w_tensors)
    ]

    if n_sites == 1:
        id_l: list[int | None] = [0, None]
        id_r: list[int | None] = [None, 0]
    elif is_tri:
        id_l = [0] * n_sites + [None]
        id_r = [None] + [w.shape[1] - 1 for w in w_tensors[:-1]] + [0]
    else:
        id_l = [0] + [None] * n_sites
        id_r = [None] * n_sites + [0]

    tmpo = TenPyMPO(tsites, ws_npc, bc="finite", IdL=id_l, IdR=id_r, mps_unit_cell_width=n_sites)
    lat = Lattice([1], tsites, bc="open", bc_MPS="finite")
    model = MPOModel(lat, tmpo)
    return tsites, tmpo, model, is_tri


def _apply_shift_to_mpo_tensors(
    w_tensors: list[np.ndarray], energy_shift: float, dtype: Any, is_tri: bool
) -> list[np.ndarray]:
    """Subtract ``energy_shift * I`` from ``w_tensors`` with or without triangular structure."""
    n_sites = len(w_tensors)
    eye0 = np.eye(w_tensors[0].shape[2], dtype=dtype)
    if n_sites == 1 or is_tri:
        w_tensors[0][0, 0 if n_sites == 1 else -1] -= energy_shift * eye0
        return w_tensors
    new_w: list[np.ndarray] = []
    for k, wk in enumerate(w_tensors):
        wl, wr, dk, _ = wk.shape
        dl_new, dr_new = (1 if k == 0 else wl + 1), (1 if k == n_sites - 1 else wr + 1)
        aug = np.zeros((dl_new, dr_new, dk, dk), dtype=dtype)
        aug[:wl, :wr] = wk
        aug[0 if k == 0 else wl, 0 if k == n_sites - 1 else wr] = (
            -energy_shift if k == 0 else 1.0
        ) * np.eye(dk, dtype=dtype)
        new_w.append(aug)
    return new_w


def to_tenpy_mps(psi: MPS, tsites: list[TenPySite], *, force_complex: bool = False) -> TenPyMPS:
    r"""Convert a ``cirten`` :class:`MPS` into a unit-norm canonical TeNPy ``MPS``."""
    dtype = np.complex128 if (force_complex or is_complex_dtype(psi.dtype)) else np.float64
    bflat = [np.transpose(t.astype(dtype, copy=False), (1, 0, 2)) for t in psi.to_dense_tensors()]
    tpsi_cls: Any = TenPyMPS
    tpsi = tpsi_cls.from_Bflat(
        tsites,
        bflat,
        bc="finite",
        dtype=dtype,
        form="B" if psi.L == 1 else None,
        unit_cell_width=psi.L,
    )
    if psi.L > 1:
        tpsi.canonical_form()
    return tpsi


def from_tenpy_mps(
    tpsi: TenPyMPS, sites: tuple[Site, ...], *, normalize: bool = True, scale: float = 1.0
) -> MPS:
    r"""Convert a TeNPy ``MPS`` into a canonical ``cirten`` :class:`MPS` without mutating ``tpsi``."""
    n_sites = len(sites)
    is_rc = (
        n_sites > 1
        and all(f == (0.0, 1.0) for f in tpsi.form[1:])
        and tpsi.form[0] in ((0.0, 1.0), (1.0, 0.0), (1.0, 1.0))
        and float(tpsi.norm) > 0.0
    )
    if is_rc:
        tensors = [
            tpsi.get_B(i, form=("Th" if i == 0 else "B"))
            .transpose(["vL", "p", "vR"])
            .to_ndarray()
            .copy()
            for i in range(n_sites)
        ]
        n0 = float(np.linalg.norm(tensors[0]))
        if n0 > 0.0:
            svs = [np.asarray(tpsi.get_SL(i), dtype=np.float64).copy() for i in range(n_sites)]
            svs.append(np.array([1.0], dtype=np.float64))
            factor = 1.0 if normalize else float(tpsi.norm) * float(scale)
            tensors[0] = tensors[0] * (factor / n0)
            return MPS._from_trusted_canonical(sites, tensors, svs, 0, abs(factor))
    work = tpsi.copy()
    if n_sites > 1:
        work.canonical_form()
    tensors = [
        work.get_B(i, form=("Th" if i == 0 else "B")).transpose(["vL", "p", "vR"]).to_ndarray()
        for i in range(n_sites)
    ]
    if not normalize:
        factor = float(work.norm) * float(scale)
        if factor != 1.0:
            tensors[0] = tensors[0] * factor
    return MPS(sites, tensors, center=0, normalize=normalize)


def _solve_single_site_exact(
    hamiltonian: MPO, orthogonal_to: Sequence[MPS] | None
) -> tuple[MPS, float, float, bool, dict[str, Any]]:
    """Unit-agnostic exact ``L == 1`` eigensolve with orthogonal-complement projection."""
    dtype = promote_dtype(hamiltonian.dtype, *(s.dtype for s in (orthogonal_to or ())))
    h1 = hamiltonian.site_tensor(0)[0, 0].astype(dtype, copy=False)
    orth_vecs = [s.to_statevector().astype(dtype, copy=False) for s in (orthogonal_to or ())]
    e_val, vec = solve_projected_dense(h1, orth_vecs)
    psi = MPS.from_product(hamiltonian.sites, [vec], normalize=True)
    return psi, e_val, 0.0, True, {"backend": "tenpy", "sweeps": 0, "exact_l1": True}


def _solve_two_site_exact(
    hamiltonian: MPO,
    *,
    max_bond_dim: int,
    svd_min: float,
    orthogonal_to: Sequence[MPS] | None,
) -> tuple[MPS, float, float, bool, dict[str, Any]]:
    """Exact 2-site eigensolve for ``L == 2`` (TeNPy ``TwoSiteDMRGEngine`` requires ``L > 2``)."""
    dtype = promote_dtype(hamiltonian.dtype, *(s.dtype for s in (orthogonal_to or ())))
    w0 = hamiltonian.site_tensor(0).astype(dtype, copy=False)
    w1 = hamiltonian.site_tensor(1).astype(dtype, copy=False)
    d0, d1 = hamiltonian.dims
    dim = d0 * d1
    el = np.ones((1, 1, 1), dtype=dtype)
    er = np.ones((1, 1, 1), dtype=dtype)

    orth_vecs = [s.to_statevector().astype(dtype, copy=False) for s in (orthogonal_to or ())]
    if dim <= 512:
        h_mat = hamiltonian.to_dense_matrix().astype(dtype, copy=False)
        _, vec = solve_projected_dense(h_mat, orth_vecs)
    else:
        q_orth = None
        if orth_vecs:
            u, s, _ = np.linalg.svd(np.column_stack(orth_vecs), full_matrices=False)
            rank = int(np.sum(s > 1e-12 * max(1.0, float(s[0]))))
            if rank >= dim:
                raise ValueError("Orthogonal constraints saturate the two-site Hilbert space")
            q_orth = u[:, :rank]

        h_shift = float(np.linalg.norm(w0) * np.linalg.norm(w1)) + 1e3

        def matvec(v: np.ndarray) -> np.ndarray:
            v_use = v - q_orth @ (q_orth.conj().T @ v) if q_orth is not None else v
            out = apply_eff_2site(el, w0, w1, er, v_use.reshape(1, d0, d1, 1)).reshape(-1)
            if q_orth is not None:
                proj = q_orth.conj().T @ v
                out = out - q_orth @ (q_orth.conj().T @ out) + h_shift * (q_orth @ proj)
            return out

        _, evecs = krylov_solve(matvec, dim, 1, dtype, hermitian=True, which="SA")
        vec = evecs[:, 0]

    u, s, vh, trunc_err = svd_truncate(
        vec.reshape(d0, d1), max_bond_dim=max_bond_dim, svd_min=svd_min, normalize=True
    )
    bond_dim = len(s)
    t0 = (u * s[None, :]).reshape(1, d0, bond_dim)
    t1 = vh.reshape(bond_dim, d1, 1)
    psi = MPS(hamiltonian.sites, [t0, t1], center=0, normalize=True)
    e_true = float(np.real(hamiltonian.expectation(psi, include_offset=False)))
    return psi, e_true, float(trunc_err), True, {"backend": "tenpy", "sweeps": 1, "exact_l2": True}


class TenPyBackend:
    r"""CPU :class:`SolverBackend` wrapping ``physics-tenpy`` DMRG and TDVP engines."""

    @property
    def name(self) -> str:
        """Backend identifier ``'tenpy'``."""
        return "tenpy"

    def ground_state(
        self,
        hamiltonian: MPO,
        *,
        init_state: MPS | None = None,
        max_bond_dim: int = 128,
        svd_min: float = 1e-12,
        max_sweeps: int = 30,
        tol_energy: float = 1e-9,
        tol_entropy: float = 1e-6,
        two_site: bool = False,
        mixer: bool = True,
        orthogonal_to: Sequence[MPS] | None = None,
    ) -> tuple[MPS, float, float, bool, dict[str, Any]]:
        r"""Run 1-site (3S SubspaceExpansion) or 2-site TeNPy DMRG and return a canonical ``MPS``."""
        if hamiltonian.L == 1:
            return _solve_single_site_exact(hamiltonian, orthogonal_to)

        force_complex = is_complex_dtype(hamiltonian.dtype) or (
            init_state is not None and is_complex_dtype(init_state.dtype)
        )
        if orthogonal_to:
            force_complex = force_complex or any(is_complex_dtype(s.dtype) for s in orthogonal_to)

        # TeNPy orthogonal_to projects P H P (eigenvalue 0 on orthogonal_to); shift H strictly
        # negative so excited eigenvalues stay below 0 (tenpy/issues/329) without scaling with L.
        e_shift_orth = 0.0
        if orthogonal_to:
            e_orth = max(
                float(np.real(hamiltonian.expectation(s, include_offset=False)))
                for s in orthogonal_to
            )
            e_in = (
                float(np.real(hamiltonian.expectation(init_state, include_offset=False)))
                if init_state is not None
                else e_orth
            )
            e_ref = max(e_orth, e_in)
            if e_ref > -1.0:
                e_shift_orth = e_ref + max(5.0, 2.0 * abs(e_in - e_orth) + 1.0)

        for attempt in range(2):
            tsites, _, model, is_tri = to_tenpy_mpo(
                hamiltonian, force_complex=force_complex, energy_shift=e_shift_orth
            )
            use_two_site = bool(two_site or (not is_tri) or bool(orthogonal_to))
            if hamiltonian.L == 2 and use_two_site:
                return _solve_two_site_exact(
                    hamiltonian,
                    max_bond_dim=max_bond_dim,
                    svd_min=svd_min,
                    orthogonal_to=orthogonal_to,
                )
            if init_state is not None:
                tpsi = to_tenpy_mps(init_state, tsites, force_complex=force_complex)
            else:
                dtype = np.complex128 if force_complex else np.float64
                tpsi_cls: Any = TenPyMPS
                tpsi = tpsi_cls.from_product_state(
                    tsites,
                    [0] * hamiltonian.L,
                    bc="finite",
                    unit_cell_width=hamiltonian.L,
                    dtype=dtype,
                )
            orth_list = (
                [to_tenpy_mps(s, tsites, force_complex=force_complex) for s in orthogonal_to]
                if orthogonal_to
                else None
            )
            use_mixer = True if (not use_two_site) else mixer
            options: dict[str, Any] = {
                "trunc_params": {"chi_max": int(max_bond_dim), "svd_min": float(svd_min)},
                "max_sweeps": int(max_sweeps),
                "max_E_err": float(tol_energy),
                "max_S_err": float(tol_entropy),
                "mixer": ("DensityMatrixMixer" if (use_mixer and not is_tri) else use_mixer),
                "combine": bool(orth_list),
                "max_N_sites_per_ring": max(1000, hamiltonian.L + 10),
            }
            if use_mixer:
                options["mixer_params"] = {
                    "amplitude": 1e-3 if (not use_two_site or bool(orth_list)) else 1e-4,
                    "decay": 2.0 if not orth_list else 1.8,
                    "disable_after": 15 if orth_list else (8 if not use_two_site else 5),
                }
            eng_cls: Any = (
                tenpy_dmrg.TwoSiteDMRGEngine if use_two_site else tenpy_dmrg.SingleSiteDMRGEngine
            )
            eng = eng_cls(tpsi, model, options, orthogonal_to=orth_list)
            e_val, psi_out = eng.run()
            psi_scq = from_tenpy_mps(psi_out, hamiltonian.sites, normalize=True)
            max_orth_ov = (
                max(float(abs(psi_scq.overlap(s))) for s in orthogonal_to) if orthogonal_to else 0.0
            )
            if (not orthogonal_to) or max_orth_ov < 1e-6 or attempt == 1:
                sweeps = int(getattr(eng, "sweeps", 0))
                trunc_hist = eng.sweep_stats.get("max_trunc_err", [0.0])
                max_trunc = float(trunc_hist[-1]) if len(trunc_hist) > 0 else 0.0
                d_e_hist = eng.sweep_stats.get("Delta_E", [])
                d_s_hist = eng.sweep_stats.get("Delta_S", [])
                converged = bool(
                    (max_orth_ov < 1e-6)
                    and (
                        (sweeps < max_sweeps)
                        or (
                            len(d_e_hist) > 0
                            and abs(float(d_e_hist[-1])) <= tol_energy
                            and (len(d_s_hist) == 0 or abs(float(d_s_hist[-1])) <= tol_entropy)
                        )
                    )
                )
                e_true = float(np.real(hamiltonian.expectation(psi_scq, include_offset=False)))
                info = {
                    "backend": "tenpy",
                    "engine": "two_site" if use_two_site else "single_site_3s",
                    "sweeps": sweeps,
                    "tenpy_energy": float(np.real(e_val)) + e_shift_orth,
                    "max_orthogonal_overlap": max_orth_ov,
                }
                return psi_scq, e_true, max_trunc, converged, info
            w_bound = sum(
                float(np.max(np.abs(hamiltonian.site_tensor(i)))) * hamiltonian.dims[i]
                for i in range(hamiltonian.L)
            )
            e_shift_orth = max(e_shift_orth, w_bound + abs(e_shift_orth) + 1.0)
        raise AssertionError("Unreachable")

    def tdvp_evolve(
        self,
        hamiltonian: MPO,
        init_state: MPS,
        *,
        dt: float,
        n_steps: int,
        max_bond_dim: int = 96,
        svd_min: float = 1e-11,
        two_site_warmup_steps: int = 6,
        energy_scale: float = 1.0,
        energy_shift: float = 0.0,
        on_step: Callable[[int, MPS], None] | None = None,
    ) -> tuple[MPS, dict[str, Any]]:
        r"""Run 2-site warmup + 1-site projector-splitting TDVP via TeNPy preserving initial norm."""
        init_norm = float(init_state.norm)
        if init_norm <= 0.0:
            raise ValueError("init_state must have strictly positive norm for TDVP")
        if hamiltonian.L == 1:
            return _evolve_single_site_exact(
                hamiltonian,
                init_state,
                dt=dt,
                n_steps=n_steps,
                energy_scale=energy_scale,
                energy_shift=energy_shift,
                on_step=on_step,
            )

        if int(two_site_warmup_steps) == 0 and init_state.max_bond_dim == 1:
            warnings.warn(
                "1-site TDVP starting from a bond-dim-1 product state with two_site_warmup_steps=0 "
                "cannot grow entanglement and remains trapped in a product manifold.",
                UserWarning,
                stacklevel=3,
            )

        dt_eff = float(energy_scale * dt)
        n_two = min(int(two_site_warmup_steps), int(n_steps))
        max_norm_drift = 0.0
        trunc_err = 0.0

        if n_two > 0:
            tsites, _, model, _ = to_tenpy_mpo(
                hamiltonian, force_complex=True, energy_shift=energy_shift
            )
            tpsi = to_tenpy_mps(init_state, tsites, force_complex=True)
            psi_cur = from_tenpy_mps(tpsi, hamiltonian.sites, normalize=False, scale=init_norm)
            if on_step is not None:
                on_step(0, psi_cur)
            max_bond_seen = psi_cur.max_bond_dim
            opts_two = {
                "dt": dt_eff,
                "N_steps": 1,
                "trunc_params": {"chi_max": int(max_bond_dim), "svd_min": float(svd_min)},
                "max_N_sites_per_ring": max(1000, hamiltonian.L + 10),
            }
            eng_two: Any = tenpy_tdvp.TwoSiteTDVPEngine(tpsi, model, opts_two)
            for step in range(1, n_two + 1):
                eng_two.run()
                tpsi = eng_two.psi
                psi_cur = from_tenpy_mps(tpsi, hamiltonian.sites, normalize=False, scale=init_norm)
                max_norm_drift = max(max_norm_drift, abs(float(psi_cur.norm) - init_norm))
                max_bond_seen = max(max_bond_seen, psi_cur.max_bond_dim)
                if on_step is not None:
                    on_step(step, psi_cur)
            warmup_max_bond_dim = max_bond_seen
            trunc_err = float(eng_two.trunc_err.eps)
        else:
            psi_cur = (
                init_state.copy().canonicalize(center=0, normalize=False).astype(np.complex128)
            )
            if on_step is not None:
                on_step(0, psi_cur)
            max_bond_seen = psi_cur.max_bond_dim
            warmup_max_bond_dim = max_bond_seen

        n_one = int(n_steps) - n_two
        if n_one > 0:
            psi_cur, one_max_bd, one_norm_drift = evolve_native_1site_tdvp(
                hamiltonian,
                psi_cur,
                dt=dt_eff,
                n_steps=n_one,
                start_step=n_two,
                init_norm=init_norm,
                energy_shift=energy_shift,
                on_step=on_step,
            )
            max_bond_seen = max(max_bond_seen, one_max_bd)
            max_norm_drift = max(max_norm_drift, one_norm_drift)

        return psi_cur, {
            "backend": "tenpy",
            "max_bond_dim": max_bond_seen,
            "warmup_max_bond_dim": warmup_max_bond_dim,
            "norm_drift": float(max_norm_drift),
            "truncation_error": trunc_err,
        }


def _evolve_single_site_exact(
    hamiltonian: MPO,
    init_state: MPS,
    *,
    dt: float,
    n_steps: int,
    energy_scale: float,
    energy_shift: float,
    on_step: Callable[[int, MPS], None] | None,
) -> tuple[MPS, dict[str, Any]]:
    """Exact ``L == 1`` matrix-exponential time evolution preserving initial norm."""
    h1 = hamiltonian.site_tensor(0)[0, 0].astype(np.complex128)
    h1 = h1 - energy_shift * np.eye(h1.shape[0], dtype=np.complex128)
    u_step = expm(-1j * float(energy_scale * dt) * h1)
    vec = init_state.to_statevector().astype(np.complex128)
    init_norm = float(np.linalg.norm(vec))
    psi_cur = MPS.from_product(hamiltonian.sites, [vec], normalize=False)
    if on_step is not None:
        on_step(0, psi_cur)
    max_drift = 0.0
    for step in range(1, int(n_steps) + 1):
        vec = u_step @ vec
        max_drift = max(max_drift, abs(float(np.linalg.norm(vec)) - init_norm))
        psi_cur = MPS.from_product(hamiltonian.sites, [vec], normalize=False)
        if on_step is not None:
            on_step(step, psi_cur)
    return psi_cur, {
        "backend": "tenpy",
        "max_bond_dim": 1,
        "warmup_max_bond_dim": 1,
        "norm_drift": float(max_drift),
        "truncation_error": 0.0,
    }
