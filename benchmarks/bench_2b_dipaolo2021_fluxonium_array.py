"""Suite 2b: Di Paolo et al. (npj QI 2021, arXiv:1912.01018) & Sorokanich et al. (PRB 2024).

Reproduces five verified tiers with direct vector-PDF reference comparison against
Di Paolo et al. (arXiv:1912.01018) Figs. 2(a), 3 (bottom panel), and 4(a):
1. Small-N_J exact ED oracle (N_J = 4): 4-state MTDMRG vs exact_diag to < 1e-8 GHz.
2. Sorokanich, Hays & Warrington (PRB 2024) exact closed-form open-chain dispersion at E_J^b = 0.
3. Di Paolo Fig. 4(a) (N_J = 40, C_J^b = 7.5 fF, E_J^b = 8.9 GHz, z = 0.09, omega_p/2pi = 12.5 GHz,
   C_0 = 0): full 40-junction DMRG flux sweep vs extracted Fig. 4(a) DMRG & Eq. (4) single-mode
   curves, plus a Phi_ext = 0 convergence study in both local cutoff d in {7, 9, 11, 13} and
   max_bond_dim in {24, 32, 48, 64} confirming the ~109-120 MHz shift vs single-mode theory is
   genuine multi-mode array hybridization.
4. Di Paolo Fig. 3 bottom panel (N_J = 40, C_0 = 0, half-flux CQPS charge dispersion vs
   z in {0.06, 0.08, 0.10, 0.12, 0.14}): full DMRG |f_01(n_g=0) - f_01(n_g=0.5)| at d = 12
   (with max_bond_dim = 32, 48 checks and sigma_E certificates) vs extracted Fig. 3 DMRG points
   and analytical Eq. (6), capturing both perturbative low-z scaling and the nonperturbative
   high-z turnover at z = 0.14.
5. Di Paolo Fig. 2(a) heavy-fluxonium scaling (N_J = 120, E_J^b = 7.5 GHz, C_J^b = 40 fF,
   omega_p/2pi = 25 GHz, z = 0.03, C_0 = 0, Hilbert space dim 9^120 > 10^114): full 120-junction
   DMRG across flux with max_bond_dim = 24, 48 convergence vs extracted Fig. 2(a) DMRG points and
   effective single-mode fluxonium models.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from _common import save_result
from bench_2a_rui2025_jj_array import build_rui_mpo
from scipy.linalg import eigh

import cirten

EC_FF_GHZ = 19.370155

PAPER_REFERENCE_PROVENANCE: dict[str, Any] = {
    "source": "A. Di Paolo et al., npj Quantum Information 7, 11 (2021), arXiv:1912.01018",
    "extraction_method": (
        "Exact vector-PDF SVG path parsing via pdftocairo -svg (preceded by Ghostscript pdfwrite "
        "sanitization on page 7), linearly calibrated to major axis ticks and visually verified "
        "by overlaying extracted markers onto 200-dpi rendered figure PNGs."
    ),
    "calibration_residuals": {
        "fig2a_x_Phi0": 1.56e-6,
        "fig2a_y_GHz": 9.87e-5,
        "fig3_x_z": 1.00e-6,
        "fig3_y_dec": 2.52e-4,
        "fig4a_x_Phi0": 1.20e-5,
        "fig4a_y_GHz": 9.06e-6,
    },
}

# Extracted vector-PDF DMRG points from Di Paolo Fig. 2(a) (N_J = 120, E_J^b = 7.5 GHz, C_J^b = 40 fF)
FIG2A_PAPER_DMRG_GHZ: dict[float, tuple[float, float]] = {
    0.0: (5.2820, 10.0525),
    0.25: (5.1952, 8.7859),
    0.4: (3.5247, 5.0439),
    0.5: (0.0072, 4.7797),
}

# Extracted vector-PDF points from Di Paolo Fig. 3 bottom panel (N_J = 40, C_0 = 0, Phi_ext = 0.5)
# Format: z -> (full_dmrg_MHz, eq6_dmrg_MHz, eq6_single_mode_MHz)
FIG3_PAPER_CQPS_MHZ: dict[float, tuple[float, float, float]] = {
    0.06: (0.008340, 0.008187, 0.008187),
    0.08: (1.209952, 1.483592, 1.483592),
    0.10: (23.04965, 32.57802, 32.57802),
    0.12: (160.1987, 250.8769, 250.8769),
    0.14: (533.7651, 1062.334, 1063.647),
}

# Extracted vector-PDF DMRG & single-mode dashed curve points from Di Paolo Fig. 4(a) (N_J = 40, z = 0.09)
FIG4A_PAPER_DMRG_GHZ: dict[float, tuple[float, float]] = {
    0.0: (8.3803, 8.5370),
    0.25: (4.2765, 10.2544),
    0.4: (1.7386, 9.8002),
    0.5: (0.3231, 9.2824),
}
FIG4A_PAPER_SM_GHZ: dict[float, tuple[float, float]] = {
    0.0: (8.4999, 8.6707),
    0.25: (4.3421, 10.2703),
    0.4: (1.7644, 9.8056),
    0.5: (0.3231, 9.2780),
}

# Extracted vector-PDF DMRG points from Di Paolo Fig. 6 (Appendix B.3, N_J = 180 heavy fluxonium,
# C_J^b = 40 fF, E_J^b = 7.5 GHz, omega_p/2pi = 25 GHz, z = 0.03, C_0 = 0; circle bbox centers).
# Format: flux -> dict of transitions (GHz) and matrix elements |<i|n|j>|, |<i|cos phi|j>|, |<i|sin phi|j>|
FIG6_PAPER_DMRG: dict[float, dict[str, float]] = {
    0.0: {
        "f01_GHz": 5.1434,
        "f02_GHz": 9.7335,
        "n_01": 0.81615,
        "n_12": 1.08769,
        "cos_00": 0.82962,
        "cos_11": 0.49053,
        "sin_01": 0.50248,
    },
    0.25: {
        "f01_GHz": 5.0983,
        "f02_GHz": 6.1978,
        "n_01": 0.81147,
        "n_02": 0.00665,
        "n_12": 0.01328,
        "cos_00": 0.13191,
        "cos_01": 0.49429,
        "cos_11": 0.12400,
        "sin_00": 0.81798,
        "sin_01": 0.09280,
        "sin_11": 0.46892,
    },
    0.4: {
        "f01_GHz": 2.4805,
        "f02_GHz": 5.0230,
        "n_01": 0.00300,
        "n_02": 0.80363,
        "n_12": 0.01819,
        "cos_00": 0.52263,
        "cos_01": 0.00141,
        "cos_11": 0.79945,
        "sin_00": 0.64037,
        "sin_11": 0.19092,
    },
    0.5: {
        "f01_GHz": 0.0027,
        "f02_GHz": 4.9000,
        "n_12": 0.79387,
        "cos_00": 0.78045,
        "cos_11": 0.78254,
        "sin_01": 0.26332,
    },
}


def single_mode_fluxonium_matrix_elements(
    ej: float,
    ec: float,
    el: float,
    flux_ext: float,
    *,
    n_j_cos: int | None = None,
    n_osc: int = 120,
) -> dict[str, Any]:
    """Exact single-mode Eq. (B12) transition energies and ``|n|``, ``|cos phi|``, ``|sin phi|``."""
    a = np.diag(np.sqrt(np.arange(1, n_osc, dtype=np.float64)), k=1)
    phi_zpf = (2.0 * ec / el) ** 0.25
    phi = phi_zpf * (a + a.T)
    n_op = 1j * (a.T - a) / (2.0 * phi_zpf)
    x_vals, u_phi = eigh(phi)
    theta = 2.0 * np.pi * flux_ext
    cos_p = (u_phi * np.cos(x_vals)[None, :]) @ u_phi.T
    sin_p = (u_phi * np.sin(x_vals)[None, :]) @ u_phi.T
    cos_b = (u_phi * np.cos(x_vals + theta)[None, :]) @ u_phi.T
    if n_j_cos is not None:
        v_ind = (u_phi * (-(n_j_cos**2) * el * np.cos(x_vals / n_j_cos))[None, :]) @ u_phi.T
    else:
        v_ind = 0.5 * el * (phi @ phi)
    h = 4.0 * ec * (n_op @ n_op) + v_ind - ej * cos_b
    evals, evecs = eigh(0.5 * (h + h.conj().T))
    evals = evals - evals[0]
    n_mat = np.abs(evecs.conj().T @ n_op @ evecs)
    c_mat = np.abs(evecs.conj().T @ cos_p @ evecs)
    s_mat = np.abs(evecs.conj().T @ sin_p @ evecs)
    return {
        "f01_GHz": float(evals[1]),
        "f02_GHz": float(evals[2]),
        "n_01": float(n_mat[0, 1]),
        "n_02": float(n_mat[0, 2]),
        "n_12": float(n_mat[1, 2]),
        "cos_00": float(c_mat[0, 0]),
        "cos_01": float(c_mat[0, 1]),
        "cos_11": float(c_mat[1, 1]),
        "sin_00": float(s_mat[0, 0]),
        "sin_01": float(s_mat[0, 1]),
        "sin_11": float(s_mat[1, 1]),
    }


def _build_cos_sin_phi_mpos(mpo: cirten.MPO) -> tuple[cirten.MPO, cirten.MPO]:
    """Build exact string MPOs for ``cos(sum_i theta_i)`` and ``sin(sum_i theta_i)``."""
    sites = mpo.sites
    n_j = len(sites)
    b_cos = cirten.MPOBuilder(sites)
    b_cos.add_string([(i, "exp_ip") for i in range(n_j)], coeff=0.5)
    b_cos.add_string([(i, "exp_im") for i in range(n_j)], coeff=0.5)
    b_sin = cirten.MPOBuilder(sites)
    b_sin.add_string([(i, "exp_ip") for i in range(n_j)], coeff=-0.5j)
    b_sin.add_string([(i, "exp_im") for i in range(n_j)], coeff=0.5j)
    return b_cos.build(compress=False), b_sin.build(compress=False)


def single_mode_fluxonium_evals(
    ej: float,
    ec: float,
    el: float,
    flux_ext: float,
    *,
    n_j_cos: int | None = None,
    n_levels: int = 4,
    n_osc: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact single-mode fluxonium transition energies (GHz) and 2*pi-shift expectations <T>_k.

    When ``n_j_cos`` is ``None``, uses the quadratic inductive potential ``0.5 * E_L * phi^2``;
    when ``n_j_cos`` is set to ``N_J``, uses Di Paolo Eq. (4) ``-N_J^2 * E_L * cos(phi / N_J)``.
    Also returns diagonal expectations of ``T = exp(-i 2 pi n)`` for Eq. (6) CQPS dispersion.
    """
    a = np.diag(np.sqrt(np.arange(1, n_osc, dtype=np.float64)), k=1)
    adag = a.T
    phi_zpf = (2.0 * ec / el) ** 0.25
    phi = phi_zpf * (a + adag)
    p_real = (1.0 / (2.0 * phi_zpf)) * (adag - a)
    x_vals, u_phi = eigh(phi)
    theta = 2.0 * np.pi * flux_ext
    cos_b = (u_phi * np.cos(x_vals + theta)[None, :]) @ u_phi.T
    if n_j_cos is not None:
        v_ind = (u_phi * (-(n_j_cos**2) * el * np.cos(x_vals / n_j_cos))[None, :]) @ u_phi.T
    else:
        v_ind = 0.5 * el * (phi @ phi)
    h = -4.0 * ec * (p_real @ p_real) + v_ind - ej * cos_b
    evals, evecs = eigh(0.5 * (h + h.T))

    # Displacement operator T = exp(-i 2 pi n) where n = i * p_real ([phi, n] = i)
    n_ev, n_u = eigh(1j * p_real)
    t_mat = (n_u * np.exp(-1j * 2.0 * np.pi * n_ev)[None, :]) @ n_u.conj().T
    t_diag = np.array(
        [float(np.real(evecs[:, k].conj() @ t_mat @ evecs[:, k])) for k in range(n_levels)],
        dtype=np.float64,
    )
    return evals[:n_levels] - evals[0], t_diag


def eq6_single_mode_charge_disp_MHz(
    n_j: int, z: float, omega_p: float, ej_b: float, ec_b: float
) -> tuple[float, float]:
    """Di Paolo Eq. (6) total half-flux CQPS charge dispersion (MHz) via Eq. (4) single-mode states.

    Uses the standard Koch et al. (2007) / Manucharyan (2012) low-impedance array-junction
    phase-slip amplitude ``eps_0 = (8 * sqrt(2) / (pi * sqrt(z))) * omega_p * exp(-4 / (pi * z))``
    (which reproduces Di Paolo Fig. 3's plotted Eq. (6) dashed curve to < 0.1%).
    """
    ec_a = (np.pi * z / 4.0) * omega_p
    ej_a = omega_p / (2.0 * np.pi * z)
    ec_eff = 1.0 / (1.0 / ec_b + 1.0 / (n_j * ec_a))
    el_ren = (ej_a / n_j) * float(np.exp(-0.5 * (1.0 - 1.0 / n_j) * np.pi * z))
    _, t_diag = single_mode_fluxonium_evals(
        ej_b, ec_eff, el_ren, 0.5, n_j_cos=n_j, n_levels=3, n_osc=120
    )
    t_diff = abs(float(t_diag[1] - t_diag[0]))
    eps0_GHz = (
        (8.0 * np.sqrt(2.0) / (np.pi * np.sqrt(z))) * omega_p * float(np.exp(-4.0 / (np.pi * z)))
    )
    disp_MHz = 2.0 * n_j * eps0_GHz * t_diff * 1e3
    return float(disp_MHz), t_diff


def _run_parallel_job(job: tuple[Any, ...]) -> tuple[Any, ...]:
    """Unified worker executing one Fig. 2, Fig. 3, or Fig. 4 DMRG task."""
    t0 = time.perf_counter()
    kind = job[0]

    if kind == "fig2":
        _, flux, chi, n_states = job
        n_j = 120
        z, wp = 0.03, 25.0
        ec_a = (np.pi * z / 4.0) * wp
        ej_a = wp / (2.0 * np.pi * z)
        ec_b = EC_FF_GHZ / 40.0
        ej_b = 7.5
        mpo, _ = build_rui_mpo(
            n_j,
            ej_a=ej_a,
            ec_a=ec_a,
            ej_b=ej_b,
            ec_b=ec_b,
            eg_a=None,
            eg_b0=None,
            eg_bn=None,
            flux_ext=flux,
            ng=0.0,
            d_keep=9,
        )
        sp = cirten.dmrg(
            mpo,
            n_states=n_states,
            max_bond_dim=chi,
            max_sweeps=20,
            tol_energy=1e-7 if chi <= 24 else 1e-8,
            tol_entropy=1e-4,
            check_hermitian=False,
        )
        assert isinstance(sp, cirten.SpectrumResult)
        excs = [float(x) for x in sp.excitation_energies[1:]]
        stds = [float(s.std * 1e3) for s in sp.states]
        dt = time.perf_counter() - t0
        print(
            f"  [2b] Fig.2 NJ=120 flux={flux:.2f} chi={chi} done ({dt:.1f}s): "
            f"excs={[round(x, 4) for x in excs]} GHz (D={mpo.max_bond_dim}, "
            f"stds={[round(s, 2) for s in stds]} MHz)",
            flush=True,
        )
        return ("fig2", flux, chi, mpo.max_bond_dim, excs, stds, dt)

    if kind == "fig3":
        _, z, ng, d_keep, chi = job
        n_j = 40
        wp = 12.5
        ec_a = (np.pi * z / 4.0) * wp
        ej_a = wp / (2.0 * np.pi * z)
        ec_b = EC_FF_GHZ / 7.5
        ej_b = 8.9
        mpo, _ = build_rui_mpo(
            n_j,
            ej_a=ej_a,
            ec_a=ec_a,
            ej_b=ej_b,
            ec_b=ec_b,
            eg_a=None,
            eg_b0=None,
            eg_bn=None,
            flux_ext=0.5,
            ng=ng,
            d_keep=d_keep,
        )
        sp = cirten.dmrg(
            mpo,
            n_states=2,
            max_bond_dim=chi,
            max_sweeps=20,
            tol_energy=1e-10,
            tol_entropy=1e-4,
            check_hermitian=False,
        )
        assert isinstance(sp, cirten.SpectrumResult)
        f01 = float(sp.excitation_energies[1])
        stds = [float(s.std * 1e3) for s in sp.states]
        dt = time.perf_counter() - t0
        print(
            f"  [2b] Fig.3 CQPS z={z:.2f} ng={ng:.1f} d={d_keep} chi={chi} done ({dt:.1f}s): "
            f"f01={f01:.7f} GHz (stds={[round(s, 3) for s in stds]} MHz)",
            flush=True,
        )
        return ("fig3", z, ng, d_keep, chi, mpo.max_bond_dim, f01, stds, dt)

    if kind in ("fig4_sweep", "fig4_conv"):
        _, flux, d_keep, chi = job
        n_j = 40
        z, wp = 0.09, 12.5
        ec_a = (np.pi * z / 4.0) * wp
        ej_a = wp / (2.0 * np.pi * z)
        ec_b = EC_FF_GHZ / 7.5
        ej_b = 8.9
        mpo, _ = build_rui_mpo(
            n_j,
            ej_a=ej_a,
            ec_a=ec_a,
            ej_b=ej_b,
            ec_b=ec_b,
            eg_a=None,
            eg_b0=None,
            eg_bn=None,
            flux_ext=flux,
            ng=0.0,
            d_keep=d_keep,
        )
        sp = cirten.dmrg(
            mpo,
            n_states=3,
            max_bond_dim=chi,
            max_sweeps=22,
            tol_energy=1e-8,
            tol_entropy=1e-4,
            check_hermitian=False,
        )
        assert isinstance(sp, cirten.SpectrumResult)
        excs = [float(x) for x in sp.excitation_energies[1:3]]
        stds = [float(s.std * 1e3) for s in sp.states]
        dt = time.perf_counter() - t0
        print(
            f"  [2b] {kind} flux={flux:.2f} d={d_keep} chi={chi} done ({dt:.1f}s): "
            f"f01={excs[0]:.6f}, f02={excs[1]:.6f} GHz (stds={[round(s, 3) for s in stds]} MHz)",
            flush=True,
        )
        return (kind, flux, d_keep, chi, mpo.max_bond_dim, excs, stds, dt)

    if kind == "fig6":
        _, flux, chi = job
        n_j = 180
        z, wp = 0.03, 25.0
        ec_a = (np.pi * z / 4.0) * wp
        ej_a = wp / (2.0 * np.pi * z)
        ec_b = EC_FF_GHZ / 40.0
        ej_b = 7.5
        mpo, _ = build_rui_mpo(
            n_j,
            ej_a=ej_a,
            ec_a=ec_a,
            ej_b=ej_b,
            ec_b=ec_b,
            eg_a=None,
            eg_b0=None,
            eg_bn=None,
            flux_ext=flux,
            ng=0.0,
            d_keep=9,
        )
        sp = cirten.dmrg(
            mpo,
            n_states=3,
            max_bond_dim=chi,
            max_sweeps=20,
            tol_energy=1e-7 if chi <= 32 else 1e-8,
            tol_entropy=1e-4,
            check_hermitian=False,
        )
        assert isinstance(sp, cirten.SpectrumResult)
        coeffs = np.full(n_j, 1.0 / n_j, dtype=np.float64)
        n_01 = float(
            abs(cirten.transition_elements(sp.states[0], sp.states[1], "n_shift", coeffs=coeffs))
        )
        n_02 = float(
            abs(cirten.transition_elements(sp.states[0], sp.states[2], "n_shift", coeffs=coeffs))
        )
        n_12 = float(
            abs(cirten.transition_elements(sp.states[1], sp.states[2], "n_shift", coeffs=coeffs))
        )
        m_cos, m_sin = _build_cos_sin_phi_mpos(mpo)
        cos_00 = float(abs(m_cos.expectation(sp.states[0].psi)))
        cos_01 = float(abs(m_cos.expectation(sp.states[1].psi, bra=sp.states[0].psi)))
        cos_11 = float(abs(m_cos.expectation(sp.states[1].psi)))
        sin_00 = float(abs(m_sin.expectation(sp.states[0].psi)))
        sin_01 = float(abs(m_sin.expectation(sp.states[1].psi, bra=sp.states[0].psi)))
        sin_11 = float(abs(m_sin.expectation(sp.states[1].psi)))
        excs = [float(x) for x in sp.excitation_energies[1:3]]
        stds = [float(s.std * 1e3) for s in sp.states]
        dt = time.perf_counter() - t0
        me = {
            "n_01": n_01,
            "n_02": n_02,
            "n_12": n_12,
            "cos_00": cos_00,
            "cos_01": cos_01,
            "cos_11": cos_11,
            "sin_00": sin_00,
            "sin_01": sin_01,
            "sin_11": sin_11,
        }
        print(
            f"  [2b] Fig.6 NJ=180 flux={flux:.2f} chi={chi} done ({dt:.1f}s): "
            f"f01={excs[0]:.4f}, f02={excs[1]:.4f} GHz, |n|=({n_01:.4f},{n_02:.4f},{n_12:.4f}), "
            f"stds={[round(s, 2) for s in stds]} MHz",
            flush=True,
        )
        return ("fig6", flux, chi, mpo.max_bond_dim, excs, stds, me, dt)

    raise ValueError(f"Unknown job kind: {kind}")


def run(*, tier6_only: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Exact ED oracle at N_J = 4 (C_0 = 0, 4-state MTDMRG vs exact_diag + transition_elements)
    mpo_ed4, _ = build_rui_mpo(
        4,
        ej_a=22.1,
        ec_a=0.883,
        ej_b=8.9,
        ec_b=2.58,
        eg_a=None,
        eg_b0=None,
        eg_bn=None,
        flux_ext=0.35,
        ng=0.0,
        d_keep=5,
    )
    ed4 = cirten.exact_diag(mpo_ed4, n_states=4)
    mt4 = cirten.dmrg(mpo_ed4, n_states=4, multitarget=True, max_bond_dim=32, max_sweeps=25)
    assert isinstance(mt4, cirten.SpectrumResult)
    nj4_ed_err = float(np.max(np.abs(mt4.energies - ed4.energies)))
    c4 = np.full(4, 0.25, dtype=np.float64)
    nj4_n_me_err = max(
        abs(
            abs(cirten.transition_elements(mt4.states[i], mt4.states[j], "n_shift", coeffs=c4))
            - abs(cirten.transition_elements(ed4.states[i], ed4.states[j], "n_shift", coeffs=c4))
        )
        for i, j in ((0, 1), (0, 2), (1, 2))
    )

    # 2. Sorokanich, Hays & Warrington (PRB 2024) exact linearized array-mode dispersion (N_J = 20, E_J^b = 0)
    n_sor = 20
    ej_s, ec_s, eg_s = 400.0, 0.5, 40.0
    mpo_sor, modes_sor = build_rui_mpo(
        n_sor,
        ej_a=ej_s,
        ec_a=ec_s,
        ej_b=0.0,
        ec_b=1e9,
        eg_a=eg_s,
        eg_b0=eg_s,
        eg_bn=eg_s,
        flux_ext=0.0,
        d_keep=5,
    )
    omega_lin_sor = modes_sor["omega_bare"]
    k_idx = np.arange(1, n_sor + 1, dtype=np.float64)
    lam_k = 4.0 * np.sin(np.pi * k_idx / (2.0 * (n_sor + 1))) ** 2
    omega_p_s = np.sqrt(8.0 * ej_s * ec_s)
    omega_analytic_sor = omega_p_s * np.sqrt(lam_k / (lam_k + ec_s / eg_s))
    lin_vs_analytic_err = float(np.max(np.abs(omega_lin_sor - omega_analytic_sor)))
    gs_sor = cirten.dmrg(mpo_sor, max_bond_dim=16, tol_energy=1e-10)
    assert isinstance(gs_sor, cirten.StateResult)
    qea_sor = cirten.tangent_excitations(mpo_sor, gs_sor, n_excitations=4, tol=1e-7)
    sor_rel_err = float(
        np.max(
            np.abs(qea_sor.excitation_energies[:3] - omega_analytic_sor[:3])
            / omega_analytic_sor[:3]
        )
    )
    print(
        f"  [2b] ED (NJ=4 err={nj4_ed_err:.2e}) & Sorokanich (rel_err={sor_rel_err:.4f}) done.",
        flush=True,
    )

    # 3-5. Submit all Fig. 2, Fig. 3, and Fig. 4 DMRG solves into one unified worker pool
    # (heaviest jobs first so critical-path wall time is minimized across workers).
    fig2_fluxes = [0.0, 0.25, 0.4, 0.5]
    fig3_zs = [0.06, 0.08, 0.10, 0.12, 0.14]
    fig3_chi48_zs = [0.06, 0.10, 0.14]
    fig4_fluxes = [0.0, 0.25, 0.4, 0.5]
    fig6_fluxes = [0.0, 0.25, 0.4, 0.5]

    jobs: list[tuple[Any, ...]] = []
    if not tier6_only:
        # Heaviest first: Fig. 2 N_J=120 chi=48 (complex 0.25, 0.4 first, then real 0.5 (3 states), 0.0)
        jobs += [
            ("fig2", 0.25, 48, 2),
            ("fig2", 0.4, 48, 2),
            ("fig2", 0.5, 48, 3),
            ("fig2", 0.0, 48, 2),
            ("fig2", 0.25, 24, 2),
            ("fig2", 0.4, 24, 2),
            ("fig2", 0.5, 24, 3),
            ("fig2", 0.0, 24, 2),
        ]
        # Next heaviest: Fig. 4 Phi_ext=0 high-chi/high-d convergence & Fig. 3 chi=48 checks
        jobs += [
            ("fig4_conv", 0.0, 9, 64),
            ("fig4_conv", 0.0, 13, 32),
            ("fig4_conv", 0.0, 9, 48),
            ("fig4_conv", 0.0, 11, 32),
            ("fig4_conv", 0.0, 9, 24),
            ("fig4_conv", 0.0, 7, 32),
        ]
        for z in fig3_chi48_zs:
            for ng in (0.0, 0.5):
                jobs.append(("fig3", z, ng, 12, 48))
        # Remaining Fig. 3 chi=32 & Fig. 4 flux sweep
        for z in fig3_zs:
            for ng in (0.0, 0.5):
                jobs.append(("fig3", z, ng, 12, 32))
        for fl in fig4_fluxes:
            jobs.append(("fig4_sweep", fl, 9, 32))

    # Tier 6: Di Paolo Fig. 6 (N_J = 180 heavy fluxonium matrix elements |<i|n|j>|, |cos phi|, |sin phi|)
    jobs += [
        ("fig6", 0.25, 32),
        ("fig6", 0.4, 32),
        ("fig6", 0.5, 32),
        ("fig6", 0.0, 32),
        ("fig6", 0.25, 48),
        ("fig6", 0.4, 48),
    ]

    default_workers = min(16, os.cpu_count() or 1)
    n_workers = int(os.environ.get("CIRTEN_BENCH_WORKERS", str(default_workers)))
    print(f"  [2b] Launching {len(jobs)} DMRG jobs across {n_workers} workers...", flush=True)

    fig2_raw: dict[tuple[float, int], tuple[int, list[float], list[float]]] = {}
    fig3_raw: dict[tuple[float, float, int], tuple[int, float, list[float]]] = {}
    fig4_sweep_raw: dict[float, tuple[int, list[float], list[float]]] = {}
    fig4_conv_raw: dict[tuple[int, int], tuple[int, list[float], list[float]]] = {}
    fig6_raw: dict[tuple[float, int], tuple[int, list[float], list[float], dict[str, float]]] = {}

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_parallel_job, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            kind = res[0]
            if kind == "fig2":
                _, fl, ch, d_mpo, excs, stds, _ = res
                fig2_raw[(fl, ch)] = (d_mpo, excs, stds)
            elif kind == "fig3":
                _, z, ng, _d, ch, d_mpo, f01, stds, _ = res
                fig3_raw[(z, ng, ch)] = (d_mpo, f01, stds)
            elif kind == "fig4_sweep":
                _, fl, _d, _ch, d_mpo, excs, stds, _ = res
                fig4_sweep_raw[fl] = (d_mpo, excs, stds)
                if fl == 0.0:
                    fig4_conv_raw[(9, 32)] = (d_mpo, excs, stds)
            elif kind == "fig4_conv":
                _, _fl, d_keep, ch, d_mpo, excs, stds, _ = res
                fig4_conv_raw[(d_keep, ch)] = (d_mpo, excs, stds)
            elif kind == "fig6":
                _, fl, ch, d_mpo, excs, stds, me, _ = res
                fig6_raw[(fl, ch)] = (d_mpo, excs, stds, me)

    # Assemble Tier 6: Di Paolo Fig. 6 (N_J = 180 heavy fluxonium matrix elements)
    n_j180 = 180
    z180, wp180 = 0.03, 25.0
    ec_a180 = (np.pi * z180 / 4.0) * wp180
    ej_a180 = wp180 / (2.0 * np.pi * z180)
    ec_b180 = EC_FF_GHZ / 40.0
    ej_b180 = 7.5
    ec_eff_180 = 1.0 / (1.0 / ec_b180 + 1.0 / (n_j180 * ec_a180))
    el_ren_eq4_180 = (ej_a180 / n_j180) * float(np.exp(-0.5 * (1.0 - 1.0 / n_j180) * np.pi * z180))

    fig6_records: list[dict[str, Any]] = []
    for flux in fig6_fluxes:
        d_mpo, excs_32, stds_32, me_32 = fig6_raw[(flux, 32)]
        sm_180 = single_mode_fluxonium_matrix_elements(
            ej_b180, ec_eff_180, el_ren_eq4_180, flux, n_j_cos=n_j180
        )
        p_ref = FIG6_PAPER_DMRG[flux]
        # Compare all available published paper DMRG matrix elements
        me_diffs = {
            k: abs(me_32[k] - p_ref[k])
            for k in (
                "n_01",
                "n_02",
                "n_12",
                "cos_00",
                "cos_01",
                "cos_11",
                "sin_00",
                "sin_01",
                "sin_11",
            )
            if k in p_ref
        }
        rec6: dict[str, Any] = {
            "flux_ext": flux,
            "N_J": n_j180,
            "d_keep": 9,
            "chi": 32,
            "mpo_max_D": d_mpo,
            "dmrg_f01_GHz": excs_32[0],
            "dmrg_f02_GHz": excs_32[1],
            "paper_dmrg_f01_GHz": p_ref["f01_GHz"],
            "paper_dmrg_f02_GHz": p_ref["f02_GHz"],
            "diff_vs_paper_f01_MHz": abs(excs_32[0] - p_ref["f01_GHz"]) * 1e3,
            "diff_vs_paper_f02_MHz": abs(excs_32[1] - p_ref["f02_GHz"]) * 1e3,
            "matrix_elements_dmrg": {k: round(v, 6) for k, v in me_32.items()},
            "matrix_elements_paper_fig6": {k: p_ref[k] for k in me_diffs},
            "matrix_elements_single_mode_eqB12": {k: round(v, 6) for k, v in sm_180.items()},
            "max_me_abs_err_vs_paper": max(me_diffs.values()),
            "n_me_max_err_vs_paper": max(
                (me_diffs[k] for k in ("n_01", "n_02", "n_12") if k in me_diffs), default=0.0
            ),
            "stds_MHz": [round(s, 3) for s in stds_32],
        }
        if (flux, 48) in fig6_raw:
            _, excs_48, stds_48, me_48 = fig6_raw[(flux, 48)]
            rec6.update(
                {
                    "chi48_f01_GHz": excs_48[0],
                    "chi48_f02_GHz": excs_48[1],
                    "chi32_vs_48_f01_MHz": abs(excs_48[0] - excs_32[0]) * 1e3,
                    "chi32_vs_48_max_n_me_diff": max(
                        abs(me_48[k] - me_32[k]) for k in ("n_01", "n_02", "n_12")
                    ),
                    "chi48_stds_MHz": [round(s, 3) for s in stds_48],
                }
            )
        fig6_records.append(rec6)

    fig6_ok = nj4_n_me_err < 1e-11 and all(
        r["diff_vs_paper_f01_MHz"] < 10.0
        and r["diff_vs_paper_f02_MHz"] < 15.0
        and r["max_me_abs_err_vs_paper"] < 0.02
        for r in fig6_records
    )

    if tier6_only:
        res_path = (
            Path(__file__).resolve().parent
            / "results"
            / "bench_2b_dipaolo2021_fluxonium_array.json"
        )
        existing = json.loads(res_path.read_text(encoding="utf-8"))
        existing["nj4_transition_elements_ed_err"] = nj4_n_me_err
        existing["dipaolo_fig6_NJ180_matrix_elements"] = fig6_records
        existing["passed"] = bool(existing.get("passed", True) and fig6_ok)
        existing["tier6_wall_s"] = round(time.perf_counter() - t0, 2)
        save_result("bench_2b_dipaolo2021_fluxonium_array", existing)
        return existing

    # Assemble Tier 3: Di Paolo Fig. 4(a) flux sweep + Phi_ext=0 convergence study
    n_j40 = 40
    z40, wp40 = 0.09, 12.5
    ec_a40 = (np.pi * z40 / 4.0) * wp40
    ej_a40 = wp40 / (2.0 * np.pi * z40)
    ec_b40 = EC_FF_GHZ / 7.5
    ej_b40 = 8.9
    ec_eff_40 = 1.0 / (1.0 / ec_b40 + 1.0 / (n_j40 * ec_a40))
    el_bare_40 = ej_a40 / n_j40
    el_ren_40 = el_bare_40 * float(np.exp(-0.5 * np.pi * z40))
    el_ren_eq4_40 = el_bare_40 * float(np.exp(-0.5 * (1.0 - 1.0 / n_j40) * np.pi * z40))

    fig4_sweep: list[dict[str, Any]] = []
    for flux in fig4_fluxes:
        d_mpo, excs, stds = fig4_sweep_raw[flux]
        sm_bare, _ = single_mode_fluxonium_evals(ej_b40, ec_eff_40, el_bare_40, flux, n_levels=3)
        sm_ren, _ = single_mode_fluxonium_evals(ej_b40, ec_eff_40, el_ren_40, flux, n_levels=3)
        sm_eq4, _ = single_mode_fluxonium_evals(
            ej_b40, ec_eff_40, el_ren_eq4_40, flux, n_j_cos=n_j40, n_levels=3
        )
        p_f01, p_f02 = FIG4A_PAPER_DMRG_GHZ[flux]
        p_sm01, p_sm02 = FIG4A_PAPER_SM_GHZ[flux]
        fig4_sweep.append(
            {
                "flux_ext": flux,
                "mpo_max_D": d_mpo,
                "dmrg_f01_GHz": excs[0],
                "dmrg_f02_GHz": excs[1],
                "paper_dmrg_f01_GHz": p_f01,
                "paper_dmrg_f02_GHz": p_f02,
                "diff_vs_paper_f01_MHz": abs(excs[0] - p_f01) * 1e3,
                "diff_vs_paper_f02_MHz": abs(excs[1] - p_f02) * 1e3,
                "single_mode_bare_f01_GHz": float(sm_bare[1]),
                "single_mode_ren_f01_GHz": float(sm_ren[1]),
                "single_mode_ren_f02_GHz": float(sm_ren[2]),
                "single_mode_eq4_f01_GHz": float(sm_eq4[1]),
                "single_mode_eq4_f02_GHz": float(sm_eq4[2]),
                "paper_sm_f01_GHz": p_sm01,
                "paper_sm_f02_GHz": p_sm02,
                "diff_vs_eq4_f01_MHz": abs(excs[0] - float(sm_eq4[1])) * 1e3,
                "gs_std_MHz": stds[0],
                "e1_std_MHz": stds[1],
                "e2_std_MHz": stds[2],
            }
        )

    fig4_conv_records: list[dict[str, Any]] = []
    for d_keep, chi in [(7, 32), (9, 32), (11, 32), (13, 32), (9, 24), (9, 48), (9, 64)]:
        d_mpo, excs, stds = fig4_conv_raw[(d_keep, chi)]
        fig4_conv_records.append(
            {
                "d_keep": d_keep,
                "max_bond_dim": chi,
                "mpo_max_D": d_mpo,
                "dmrg_f01_GHz": excs[0],
                "dmrg_f02_GHz": excs[1],
                "diff_vs_paper_f01_MHz": abs(excs[0] - FIG4A_PAPER_DMRG_GHZ[0.0][0]) * 1e3,
                "diff_vs_paper_f02_MHz": abs(excs[1] - FIG4A_PAPER_DMRG_GHZ[0.0][1]) * 1e3,
                "gs_std_MHz": stds[0],
                "e1_std_MHz": stds[1],
                "e2_std_MHz": stds[2],
            }
        )
    f4_d9_c32 = fig4_conv_raw[(9, 32)][1][0]
    f4_d11_c32 = fig4_conv_raw[(11, 32)][1][0]
    f4_d13_c32 = fig4_conv_raw[(13, 32)][1][0]
    f4_d9_c48 = fig4_conv_raw[(9, 48)][1][0]
    f4_d9_c64 = fig4_conv_raw[(9, 64)][1][0]
    fig4_phi0_summary = {
        "paper_dmrg_f01_GHz": FIG4A_PAPER_DMRG_GHZ[0.0][0],
        "paper_dmrg_f02_GHz": FIG4A_PAPER_DMRG_GHZ[0.0][1],
        "paper_sm_f01_GHz": FIG4A_PAPER_SM_GHZ[0.0][0],
        "single_mode_ren_quad_f01_GHz": fig4_sweep[0]["single_mode_ren_f01_GHz"],
        "single_mode_eq4_f01_GHz": fig4_sweep[0]["single_mode_eq4_f01_GHz"],
        "d9_vs_d13_f01_MHz": abs(f4_d13_c32 - f4_d9_c32) * 1e3,
        "d11_vs_d13_f01_MHz": abs(f4_d13_c32 - f4_d11_c32) * 1e3,
        "chi32_vs_chi48_f01_MHz": abs(f4_d9_c48 - f4_d9_c32) * 1e3,
        "chi48_vs_chi64_f01_MHz": abs(f4_d9_c64 - f4_d9_c48) * 1e3,
        "chi64_gs_std_MHz": fig4_conv_raw[(9, 64)][2][0],
        "many_body_shift_vs_quad_ren_MHz": (fig4_sweep[0]["single_mode_ren_f01_GHz"] - f4_d13_c32)
        * 1e3,
        "many_body_shift_vs_eq4_MHz": (fig4_sweep[0]["single_mode_eq4_f01_GHz"] - f4_d13_c32) * 1e3,
        "records": fig4_conv_records,
    }

    # Assemble Tier 4: Di Paolo Fig. 3 (bottom panel) CQPS charge dispersion vs z
    fig3_records: list[dict[str, Any]] = []
    for z in fig3_zs:
        ec_az = (np.pi * z / 4.0) * wp40
        ej_az = wp40 / (2.0 * np.pi * z)
        d_mpo, f0, std0 = fig3_raw[(z, 0.0, 32)]
        _, f5, std5 = fig3_raw[(z, 0.5, 32)]
        disp_MHz = abs(f0 - f5) * 1e3
        eq6_MHz, t_diff = eq6_single_mode_charge_disp_MHz(n_j40, z, wp40, ej_b40, ec_b40)
        p_dmrg, p_eq6_d, p_eq6_s = FIG3_PAPER_CQPS_MHZ[z]
        rec: dict[str, Any] = {
            "z": z,
            "d_keep": 12,
            "mpo_max_D": d_mpo,
            "ej_a_GHz": round(ej_az, 4),
            "ec_a_GHz": round(ec_az, 5),
            "f01_ng0_GHz": f0,
            "f01_ng05_GHz": f5,
            "dmrg_charge_disp_MHz": disp_MHz,
            "paper_dmrg_charge_disp_MHz": p_dmrg,
            "diff_vs_paper_MHz": abs(disp_MHz - p_dmrg),
            "rel_err_vs_paper": abs(disp_MHz - p_dmrg) / p_dmrg,
            "eq6_single_mode_MHz": eq6_MHz,
            "eq6_abs_T1_minus_T0": t_diff,
            "paper_eq6_dmrg_MHz": p_eq6_d,
            "paper_eq6_sm_MHz": p_eq6_s,
            "eq6_rel_err_vs_paper": abs(eq6_MHz - p_eq6_s) / p_eq6_s,
            "gs_std_ng0_MHz": std0[0],
            "e1_std_ng0_MHz": std0[1],
            "gs_std_ng05_MHz": std5[0],
            "e1_std_ng05_MHz": std5[1],
        }
        if (z, 0.0, 48) in fig3_raw and (z, 0.5, 48) in fig3_raw:
            _, f0_48, std0_48 = fig3_raw[(z, 0.0, 48)]
            _, f5_48, std5_48 = fig3_raw[(z, 0.5, 48)]
            disp_48 = abs(f0_48 - f5_48) * 1e3
            rec.update(
                {
                    "dmrg_charge_disp_chi48_MHz": disp_48,
                    "chi32_vs_48_disp_MHz": abs(disp_48 - disp_MHz),
                    "diff_chi48_vs_paper_MHz": abs(disp_48 - p_dmrg),
                    "rel_err_chi48_vs_paper": abs(disp_48 - p_dmrg) / p_dmrg,
                    "gs_std_chi48_ng0_MHz": std0_48[0],
                    "e1_std_chi48_ng0_MHz": std0_48[1],
                    "gs_std_chi48_ng05_MHz": std5_48[0],
                    "e1_std_chi48_ng05_MHz": std5_48[1],
                }
            )
        fig3_records.append(rec)

    # Assemble Tier 5: Di Paolo Fig. 2(a) heavy-fluxonium scaling (N_J = 120, E_J^b = 7.5 GHz, C_J^b = 40 fF)
    n_j120 = 120
    z120, wp120 = 0.03, 25.0
    ec_a120 = (np.pi * z120 / 4.0) * wp120
    ej_a120 = wp120 / (2.0 * np.pi * z120)
    ec_b120 = EC_FF_GHZ / 40.0
    ej_b120 = 7.5
    ec_eff_120 = 1.0 / (1.0 / ec_b120 + 1.0 / (n_j120 * ec_a120))
    el_bare_120 = ej_a120 / n_j120
    el_ren_120 = el_bare_120 * float(np.exp(-0.5 * np.pi * z120))
    el_ren_eq4_120 = el_bare_120 * float(np.exp(-0.5 * (1.0 - 1.0 / n_j120) * np.pi * z120))

    fig2_120: list[dict[str, Any]] = []
    for flux in fig2_fluxes:
        d_mpo, excs_24, stds_24 = fig2_raw[(flux, 24)]
        _, excs_48, stds_48 = fig2_raw[(flux, 48)]
        f01_24, f01_48 = excs_24[0], excs_48[0]
        sm120_bare, _ = single_mode_fluxonium_evals(
            ej_b120, ec_eff_120, el_bare_120, flux, n_levels=3
        )
        sm120_ren, _ = single_mode_fluxonium_evals(
            ej_b120, ec_eff_120, el_ren_120, flux, n_levels=3
        )
        sm120_eq4, _ = single_mode_fluxonium_evals(
            ej_b120, ec_eff_120, el_ren_eq4_120, flux, n_j_cos=n_j120, n_levels=3
        )
        p_f01, p_f02 = FIG2A_PAPER_DMRG_GHZ[flux]
        rec2: dict[str, Any] = {
            "flux_ext": flux,
            "N_J": n_j120,
            "d_keep": 9,
            "mpo_max_D": d_mpo,
            "dmrg_f01_chi24_GHz": f01_24,
            "dmrg_f01_chi48_GHz": f01_48,
            "chi24_vs_48_MHz": abs(f01_48 - f01_24) * 1e3,
            "paper_dmrg_f01_GHz": p_f01,
            "diff_vs_paper_f01_MHz": abs(f01_48 - p_f01) * 1e3,
            "single_mode_bare_f01_GHz": float(sm120_bare[1]),
            "single_mode_ren_f01_GHz": float(sm120_ren[1]),
            "single_mode_eq4_f01_GHz": float(sm120_eq4[1]),
            "diff_vs_ren_MHz": abs(f01_48 - float(sm120_ren[1])) * 1e3,
            "diff_vs_eq4_MHz": abs(f01_48 - float(sm120_eq4[1])) * 1e3,
            "gs_std_chi24_MHz": stds_24[0],
            "gs_std_chi48_MHz": stds_48[0],
            "e1_std_chi48_MHz": stds_48[1],
        }
        if len(excs_48) >= 2:
            rec2.update(
                {
                    "dmrg_f02_chi24_GHz": excs_24[1],
                    "dmrg_f02_chi48_GHz": excs_48[1],
                    "paper_dmrg_f02_GHz": p_f02,
                    "diff_vs_paper_f02_MHz": abs(excs_48[1] - p_f02) * 1e3,
                    "single_mode_eq4_f02_GHz": float(sm120_eq4[2]),
                    "e2_std_chi48_MHz": stds_48[2],
                }
            )
        fig2_120.append(rec2)

    # Verification assertions across all five tiers
    fig3_disps = [r["dmrg_charge_disp_MHz"] for r in fig3_records]
    fig3_ok = (
        all(fig3_disps[i] < fig3_disps[i + 1] for i in range(len(fig3_disps) - 1))
        and fig3_records[0]["diff_vs_paper_MHz"] < 0.005
        and all(r["rel_err_vs_paper"] < 0.02 for r in fig3_records[1:])
        and all(r["eq6_rel_err_vs_paper"] < 0.01 for r in fig3_records)
        and fig3_records[-1]["dmrg_charge_disp_MHz"] < 0.6 * fig3_records[-1]["eq6_single_mode_MHz"]
        and all(
            r["chi32_vs_48_disp_MHz"] < 0.05 for r in fig3_records if "chi32_vs_48_disp_MHz" in r
        )
    )
    fig4_ok = (
        all(
            r["gs_std_MHz"] < 5.0
            and r["diff_vs_paper_f01_MHz"] < 2.0
            and r["diff_vs_paper_f02_MHz"] < 3.0
            for r in fig4_sweep
        )
        and fig4_phi0_summary["d9_vs_d13_f01_MHz"] < 0.1
        and fig4_phi0_summary["chi32_vs_chi48_f01_MHz"] < 0.01
        and fig4_phi0_summary["chi48_vs_chi64_f01_MHz"] < 0.01
        and fig4_phi0_summary["chi64_gs_std_MHz"] < 0.2
    )
    fig2_ok = all(
        r["chi24_vs_48_MHz"] < 5.0
        and r["diff_vs_paper_f01_MHz"] < 10.0
        and r["diff_vs_eq4_MHz"] < 15.0
        and r["gs_std_chi48_MHz"] < 10.0
        for r in fig2_120
    )

    passed = (
        nj4_ed_err < 1e-8
        and lin_vs_analytic_err < 1e-7
        and sor_rel_err < 0.02
        and fig4_ok
        and fig3_ok
        and fig2_ok
        and fig6_ok
    )
    payload = {
        "passed": bool(passed),
        "wall_s": round(time.perf_counter() - t0, 2),
        "paper_reference_provenance": PAPER_REFERENCE_PROVENANCE,
        "nj4_mtdmrg_ed_err_GHz": nj4_ed_err,
        "nj4_transition_elements_ed_err": nj4_n_me_err,
        "sorokanich_linear_oracle": {
            "lin_vs_analytic_err_GHz": lin_vs_analytic_err,
            "qea_vs_analytic_rel_err": sor_rel_err,
            "omega_analytic_first3_GHz": [round(float(x), 4) for x in omega_analytic_sor[:3]],
            "omega_qea_first3_GHz": [round(float(x), 4) for x in qea_sor.excitation_energies[:3]],
        },
        "dipaolo_fig4_NJ40": fig4_sweep,
        "dipaolo_fig4_phi0_convergence": fig4_phi0_summary,
        "dipaolo_fig3_NJ40_CQPS": fig3_records,
        "dipaolo_fig2_NJ120": fig2_120,
        "dipaolo_fig6_NJ180_matrix_elements": fig6_records,
    }
    save_result("bench_2b_dipaolo2021_fluxonium_array", payload)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier6-only", action="store_true")
    args = parser.parse_args()
    run(tier6_only=args.tier6_only)
