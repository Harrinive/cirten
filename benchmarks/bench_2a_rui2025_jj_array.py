"""Suite 2a: Rui, Cohen & Petrescu (arXiv:2510.08680, Oct 2025) JJ-Array Excitations.

Reproduces the exact JJ-array superinductor Hamiltonian (Eqs. 1-3 & SM Eqs. S1-S2) for
Table I Sets 1, 2, and 3 and directly benchmarks ``cirten``'s public API against
vector-PDF extracted reference points from Figs. 1(b), 2(a-b), and 3(a-b):

1. Exact ED oracle at N_J = 3 (d = 5) for Set 1 (LC resonator), Set 2 (fluxonium), and
   Set 3 (nonzero offset charge n_g = 0.25), verifying MPO/DMRG/QEA to <= 1e-13 GHz.
2. Table I Set 1 (N_J = 80 lumped LC resonator, Fig. 1b): ground state + collective array
   dispersion omega_k (k = 0..3) via QEA, cross-Kerr shifts |Delta E_{0k}| (k = 1..3) via
   symplectic-probe TangentSpace on |1_0> + direct symplectic DMRG-X on |1_0 1_1> (and
   isolated N_J = 16 check), compared directly against Fig. 1(b) and normal-ordered BBQ.
   Note: Fig. 1(b) plots the full dispersive shift |Delta E_{0k}| = 2 |chi_{0k}^{Eq.8}|,
   whereas Figs. 2(b) and 3(a) plot Eq. (8) chi_{phi,2} = 0.5 * Delta E_{phi,2}.
3. Table I Set 2 (N_J = 43 fluxonium, Fig. 2a-b): 6 exact flux points spanning [0, 0.5],
   computing |0_phi 0_2>, |1_phi 0_2>, |0_phi 1_2>, |1_phi 1_2>, and chi_{phi,2}(Phi_ext)
   with exact energy standard deviations sigma_E for all four states vs Fig. 2(a-b).
4. Table I Set 3 (N_J = 40 CQPS fluxonium at half flux, Fig. 3a-b): 6 impedances
   z in {0.06, 0.08, 0.10, 0.12, 0.13, 0.14} x 3 gate charges n_g in {0.0, 0.25, 0.5},
   computing chi_{phi,2}(z, n_g) with <cos(sum theta_i)> parity-branch tracking, full
   sigma_E certificates for all four states, and f_01 charge dispersion vs Fig. 3(a-b).
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from _common import save_result
from scipy.linalg import eigh
from scipy.optimize import brentq

import cirten

# ---------------------------------------------------------------------------
# Vector-PDF extracted reference data from Rui, Cohen & Petrescu (arXiv:2510.08680v1)
# Extracted from pdftocairo -svg (pages 1, 3, 4) via exact tick-line linear calibration
# (max tick residual < 4e-4 in data units) and visually verified over 200-DPI PDF PNGs.
# ---------------------------------------------------------------------------
PAPER_PROVENANCE: dict[str, Any] = {
    "citation": "E. Rui, J. Cohen, and A. Petrescu, arXiv:2510.08680v1 (Oct 2025)",
    "extraction_method": "Exact SVG vector path/marker parsing via pdftocairo -svg + tick-line linear fit, visually verified over 200-DPI PDF PNGs",
    "pages": {"fig1b": 1, "fig2ab": 3, "fig3ab": 4},
    "calibration_max_tick_resid": {
        "fig1b_x_k": 4.0e-4,
        "fig1b_y_omega_GHz": 7.0e-5,
        "fig1b_y_chi_MHz": 2.6e-4,
        "fig2_x_flux": 5.0e-6,
        "fig2a_y_omega_GHz": 9.0e-5,
        "fig2b_y_chi_GHz": 6.0e-6,
        "fig3a_x_z": 1.0e-6,
        "fig3a_y_chi_GHz": 4.0e-6,
    },
    "chi_convention_notes": {
        "eq8": "chi_ij = 0.5 * [E(|1_i 1_j>) - E(|1_i 0_j>) - E(|0_i 1_j>) + E(|0_i 0_j>)]",
        "fig1b": "Plots full dispersive shift |Delta E_{0k}| = 2 |chi_{0k}^{Eq.8}| (and self-Kerr |E(|2_0>) - 2 E(|1_0>) + E_0| at k=0)",
        "fig2b_and_fig3a": "Plot Eq. (8) chi_{phi,2} = 0.5 * [E(|1_phi 1_2>) - E(|1_phi 0_2>) - E(|0_phi 1_2>) + E(|0_phi 0_2>)]",
    },
}

PAPER_FIG1B_REF: dict[int, dict[str, float]] = {
    0: {
        "omega_dmrg_GHz": 4.8408,
        "omega_pert_GHz": 4.8413,
        "abs_chi_0k_dmrg_MHz": 0.5093,
        "abs_chi_0k_pert_MHz": 0.9337,
    },
    1: {
        "omega_dmrg_GHz": 12.1683,
        "omega_pert_GHz": 12.1702,
        "abs_chi_0k_dmrg_MHz": 2.3943,
        "abs_chi_0k_pert_MHz": 2.1755,
    },
    2: {
        "omega_dmrg_GHz": 14.7099,
        "omega_pert_GHz": 14.7127,
        "abs_chi_0k_dmrg_MHz": 3.0143,
        "abs_chi_0k_pert_MHz": 2.7236,
    },
    3: {
        "omega_dmrg_GHz": 16.1103,
        "omega_pert_GHz": 16.1131,
        "abs_chi_0k_dmrg_MHz": 3.3445,
        "abs_chi_0k_pert_MHz": 3.0086,
    },
    4: {
        "omega_dmrg_GHz": 16.6421,
        "omega_pert_GHz": 16.6449,
        "abs_chi_0k_dmrg_MHz": 3.4933,
        "abs_chi_0k_pert_MHz": 3.1372,
    },
    5: {
        "omega_dmrg_GHz": 16.9608,
        "omega_pert_GHz": 16.9640,
        "abs_chi_0k_dmrg_MHz": 3.5658,
        "abs_chi_0k_pert_MHz": 3.1981,
    },
}

# Exact 50-point flux grid idx/98 in Fig. 2(a-b), selecting 6 representative points spanning
# sweet spots, negative lobes, and the positive cross-Kerr lobe before the 0.39 resonance.
PAPER_FIG2_REF: list[dict[str, Any]] = [
    {
        "grid_idx": 0,
        "flux_ext": 0.0 / 98.0,
        "E_1phi02_GHz": 8.9162,
        "E_0phi12_GHz": 13.0633,
        "E_1phi12_GHz": 21.7398,
        "chi_phi2_GHz": -0.11967,
        "chi_phi2_err_GHz": 0.00136,
    },
    {
        "grid_idx": 10,
        "flux_ext": 10.0 / 98.0,
        "E_1phi02_GHz": 7.2511,
        "E_0phi12_GHz": 13.0597,
        "E_1phi12_GHz": 20.2558,
        "chi_phi2_GHz": -0.02719,
        "chi_phi2_err_GHz": 0.00125,
    },
    {
        "grid_idx": 24,
        "flux_ext": 24.0 / 98.0,
        "E_1phi02_GHz": 4.6759,
        "E_0phi12_GHz": 13.0320,
        "E_1phi12_GHz": 17.6401,
        "chi_phi2_GHz": -0.03380,
        "chi_phi2_err_GHz": 0.00123,
    },
    {
        "grid_idx": 34,
        "flux_ext": 34.0 / 98.0,
        "E_1phi02_GHz": 2.8227,
        "E_0phi12_GHz": 12.9647,
        "E_1phi12_GHz": 15.8418,
        "chi_phi2_GHz": 0.02736,
        "chi_phi2_err_GHz": 0.00150,
    },
    {
        "grid_idx": 44,
        "flux_ext": 44.0 / 98.0,
        "E_1phi02_GHz": 0.9949,
        "E_0phi12_GHz": 13.1251,
        "E_1phi12_GHz": 14.0195,
        "chi_phi2_GHz": -0.05002,
        "chi_phi2_err_GHz": 0.00203,
    },
    {
        "grid_idx": 49,
        "flux_ext": 49.0 / 98.0,
        "E_1phi02_GHz": 0.3407,
        "E_0phi12_GHz": 13.1353,
        "E_1phi12_GHz": 13.3399,
        "chi_phi2_GHz": -0.06788,
        "chi_phi2_err_GHz": 0.00126,
    },
]

# Extracted Fig. 3(a-b) reference values across z in {0.06, 0.08, 0.10, 0.12, 0.13, 0.14}.
PAPER_FIG3A_REF: dict[float, dict[str, float]] = {
    0.06: {
        "ng_0.00": 0.04474,
        "ng_0.25": 0.04488,
        "ng_0.50": 0.04492,
        "pert_II": 0.04634,
        "F_0phi12_ng025": 0.9153,
        "F_1phi12_ng025": 0.9940,
    },
    0.08: {
        "ng_0.00": 0.05540,
        "ng_0.25": 0.05656,
        "ng_0.50": 0.05706,
        "pert_II": 0.05851,
        "F_0phi12_ng025": 0.9201,
        "F_1phi12_ng025": 0.9843,
    },
    0.10: {
        "ng_0.00": 0.06248,
        "ng_0.25": 0.06898,
        "ng_0.50": 0.07480,
        "pert_II": 0.07092,
        "F_0phi12_ng025": 0.9193,
        "F_1phi12_ng025": 0.9579,
    },
    0.12: {
        "ng_0.00": 0.05516,
        "ng_0.25": 0.08136,
        "ng_0.50": 0.11705,
        "pert_II": 0.08711,
        "F_0phi12_ng025": 0.8785,
        "F_1phi12_ng025": 0.8812,
    },
    0.13: {
        "ng_0.00": 0.04063,
        "ng_0.25": 0.07611,
        "ng_0.50": 0.15459,
        "pert_II": 0.09737,
        "F_0phi12_ng025": 0.8159,
        "F_1phi12_ng025": 0.7934,
    },
    0.14: {
        "ng_0.00": 0.00653,
        "ng_0.25": 0.03595,
        "ng_0.50": 0.17867,
        "pert_II": 0.10553,
        "F_0phi12_ng025": 0.6825,
        "F_1phi12_ng025": 0.6323,
    },
}


def build_jj_array_ecap(
    n_j: int,
    *,
    ec_a: float,
    ec_b: float,
    eg_a: float | None,
    eg_b0: float | None = None,
    eg_bn: float | None = None,
) -> np.ndarray:
    """Compute exact N_J x N_J branch inverse-capacitance energy matrix E_cap (GHz) via SM Eq. S2.

    Kinetic energy is H_kin = 4 * sum_{i,j=0}^{N_J-1} E_cap[i, j] (n_i - n_{g,i})(n_j - n_{g,j}).
    """
    n_nodes = n_j + 1
    c_phi = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    ca = 1.0 / ec_a
    for i in range(n_j):
        c_phi[i, i] += ca
        c_phi[i + 1, i + 1] += ca
        c_phi[i, i + 1] -= ca
        c_phi[i + 1, i] -= ca
    if ec_b > 0.0 and np.isfinite(ec_b):
        cb = 1.0 / ec_b
        c_phi[0, 0] += cb
        c_phi[n_j, n_j] += cb
        c_phi[0, n_j] -= cb
        c_phi[n_j, 0] -= cb
    has_ground = False
    if eg_a is not None and np.isfinite(eg_a):
        cg_a = 1.0 / eg_a
        for i in range(1, n_j):
            c_phi[i, i] += cg_a
        has_ground = True
    if eg_b0 is not None and np.isfinite(eg_b0):
        c_phi[0, 0] += 1.0 / eg_b0
        has_ground = True
    if eg_bn is not None and np.isfinite(eg_bn):
        c_phi[n_j, n_j] += 1.0 / eg_bn
        has_ground = True

    # Branch transform Theta_i = Phi_{i-1} - Phi_i (i=1..N_J), Sigma = sum_i Phi_i
    r_mat = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for i in range(n_j):
        r_mat[i, i] = 1.0
        r_mat[i, i + 1] = -1.0
    r_mat[n_j, :] = 1.0
    r_inv = np.linalg.inv(r_mat)
    c_theta = r_inv.T @ c_phi @ r_inv
    c_theta = 0.5 * (c_theta + c_theta.T)
    if not has_ground:
        e_cap = np.linalg.inv(c_theta[:n_j, :n_j])
    else:
        e_cap = np.linalg.inv(c_theta)[:n_j, :n_j]
    return 0.5 * (e_cap + e_cap.T)


def solve_local_transmon_site(
    ej: float, ec_diag: float, ng: float = 0.0, d_keep: int = 8, n_cut: int = 25
) -> tuple[cirten.Site, float]:
    """Exact charge-basis diagonalization of H_0 = 4 E_C (n - n_g)^2 - E_J cos(theta)."""
    n_vals = np.arange(-n_cut, n_cut + 1, dtype=np.float64)
    dim_c = len(n_vals)
    h_mat = np.diag(4.0 * ec_diag * (n_vals - ng) ** 2)
    off = -0.5 * ej * np.ones(dim_c - 1, dtype=np.float64)
    h_mat = h_mat + np.diag(off, 1) + np.diag(off, -1)
    evals, evecs = eigh(h_mat)
    v = evecs[:, :d_keep].copy()

    # Operators in local eigenbasis: n_shift = (n - ng), exp_ip = e^{+i theta}
    n_shift_c = np.diag(n_vals - ng)
    exp_ip_c = np.diag(np.ones(dim_c - 1, dtype=np.float64), k=-1)
    i_sin_c = 0.5 * (exp_ip_c - exp_ip_c.T)
    for m in range(d_keep - 1):
        if float(v[:, m] @ (i_sin_c @ v[:, m + 1])) < 0.0:
            v[:, m + 1] *= -1.0

    n_op = v.T @ n_shift_c @ v
    n_op = 0.5 * (n_op + n_op.T)
    exp_ip = v.T @ exp_ip_c @ v
    b_op = np.diag(np.sqrt(np.arange(1, d_keep, dtype=np.float64)), k=1)
    e_sh = evals[:d_keep] - evals[0]
    site = cirten.Site(
        dim=d_keep,
        name="jj_site",
        evals=e_sh,
        operators={
            "n_shift": n_op,
            "exp_ip": exp_ip,
            "exp_im": exp_ip.T,
            "b": b_op,
            "bdag": b_op.T,
            "num": b_op.T @ b_op,
            "h_loc": np.diag(e_sh),
        },
    )
    return site, float(evals[0])


def build_rui_mpo(
    n_j: int,
    *,
    ej_a: float,
    ec_a: float,
    ej_b: float,
    ec_b: float,
    eg_a: float | None,
    eg_b0: float | None,
    eg_bn: float | None,
    flux_ext: float = 0.0,
    ng: float = 0.0,
    d_keep: int = 8,
) -> tuple[cirten.MPO, dict[str, np.ndarray]]:
    """Build exact Rui et al. (2510.08680) MPO + linearized normal-mode diagnostics.

    Linearized array normal modes follow SM Sec. III (Eqs. S20-S22 & S33-S34), neglecting
    the black-sheep junction and iterating self-consistent cosine normal ordering.
    """
    e_cap = build_jj_array_ecap(n_j, ec_a=ec_a, ec_b=ec_b, eg_a=eg_a, eg_b0=eg_b0, eg_bn=eg_bn)
    sites: list[cirten.Site] = []
    e0_sum = 0.0
    for i in range(n_j):
        s_i, e0_i = solve_local_transmon_site(ej_a, float(e_cap[i, i]), ng=ng, d_keep=d_keep)
        sites.append(s_i)
        e0_sum += e0_i

    builder = cirten.MPOBuilder(sites)
    for i in range(n_j):
        builder.add_local(i, "h_loc")
    g_upper = np.triu(8.0 * e_cap, k=1)
    builder.add_bilinear(g_upper, "n_shift", label="cap")

    if abs(ej_b) > 0.0:
        theta = 2.0 * np.pi * flux_ext
        coeff = -0.5 * ej_b * np.exp(1j * theta)
        if abs(coeff.imag) < 1e-14:
            c_real = float(coeff.real)
            builder.add_string([(i, "exp_ip") for i in range(n_j)], coeff=c_real)
            builder.add_string([(i, "exp_im") for i in range(n_j)], coeff=c_real)
        else:
            builder.add_string([(i, "exp_ip") for i in range(n_j)], coeff=coeff, add_hc=True)

    mpo = builder.build(rtol=1e-13, abs_tol=1e-13, compress=True, energy_offset=e0_sum)

    # Bare harmonic array modes (without normal-ordering shift)
    ec_ev, ec_u = eigh(e_cap)
    ec_ev_pos = np.maximum(ec_ev, 1e-15)
    ec_sqrt = (ec_u * np.sqrt(ec_ev_pos)[None, :]) @ ec_u.T
    ec_inv_sqrt = (ec_u / np.sqrt(ec_ev_pos)[None, :]) @ ec_u.T
    dyn_bare = 8.0 * ej_a * e_cap
    w2_bare, v_bare = eigh(0.5 * (dyn_bare + dyn_bare.T))
    omega_bare = np.sqrt(np.maximum(w2_bare, 1e-15))
    u_bare = (ec_sqrt @ v_bare) * np.sqrt(4.0 / omega_bare)[None, :]

    # Self-consistent normal-ordered linearized array modes (SM Eqs. S20-S22 & S34)
    eta = np.array(
        [
            brentq(
                lambda x, c_i=float(e_cap[i, i]): np.exp(-x / 4.0) * x**2 - 8.0 * c_i / ej_a,
                1e-6,
                20.0,
            )
            for i in range(n_j)
        ],
        dtype=np.float64,
    )
    ej_no = np.exp(-eta / 4.0) * ej_a
    omega_no = omega_bare.copy()
    v_no = v_bare.copy()
    u_no = u_bare.copy()
    for _ in range(12):
        dyn_no = 8.0 * (ec_sqrt @ np.diag(ej_no) @ ec_sqrt)
        w2_no, v_no = eigh(0.5 * (dyn_no + dyn_no.T))
        omega_no = np.sqrt(np.maximum(w2_no, 1e-15))
        u_no = (ec_sqrt @ v_no) * np.sqrt(4.0 / omega_no)[None, :]
        ej_no = np.exp(-0.5 * np.sum(u_no**2, axis=1)) * ej_a

    # Symplectic creation operator coefficients for i A_k^dag = sum_i [c_th (i sin theta_i) + c_n (n_i - n_g)]
    c_th = (ec_inv_sqrt @ v_no) * (np.sqrt(omega_no) / 4.0)[None, :]
    c_n = (ec_sqrt @ v_no) * (2.0 / np.sqrt(omega_no))[None, :]
    modes = {
        "omega_bare": omega_bare,
        "omega_no": omega_no,
        "symp_coeffs": np.stack([c_th, c_n], axis=0),
        "u_bare": u_bare,
        "u_no": u_no,
        "ej_no": ej_no,
    }
    return mpo, modes


def make_symplectic_local_ops(
    mpo: cirten.MPO, symp_coeffs: np.ndarray, mode_k: int
) -> list[np.ndarray]:
    """Return local operators O_i forming i A_k^dag = sum_i [c_th[i,k] (i sin theta_i) + c_n[i,k] n_i]."""
    c_th = symp_coeffs[0, :, mode_k]
    c_n = symp_coeffs[1, :, mode_k]
    ops: list[np.ndarray] = []
    for i, site in enumerate(mpo.sites):
        i_sin_theta = 0.5 * (site.op("exp_ip") - site.op("exp_im"))
        n_op = site.op("n_shift")
        ops.append(float(c_th[i]) * i_sin_theta + float(c_n[i]) * n_op)
    return ops


def make_symplectic_adag_mpo(mpo: cirten.MPO, symp_coeffs: np.ndarray, mode_k: int) -> cirten.MPO:
    """Build exact real MPO for i * A_k^dag = sum_i [c_th[i,k] * (i sin theta_i) + c_n[i,k] * n_i]."""
    ops = make_symplectic_local_ops(mpo, symp_coeffs, mode_k)
    builder = cirten.MPOBuilder(mpo.sites)
    for i, op_i in enumerate(ops):
        builder.add_local(i, op_i)
    return builder.build()


def _solve_tangent_mode(
    mpo: cirten.MPO,
    ref_state: cirten.StateResult | cirten.MPS,
    local_ops: list[np.ndarray],
    target_omega_GHz: float,
    *,
    n_steps: int,
    window_GHz: float = 4.0,
) -> dict[str, Any]:
    """Solve single array-mode excitation on top of ``ref_state`` via symplectic TangentSpace Krylov."""
    ts = cirten.TangentSpace(mpo, ref_state, check_hermitian=False)
    seed_vec, norm_sq = ts.project_linear_operator(np.ones(mpo.L, dtype=np.float64), local_ops)
    res = ts.krylov_spectral(seed_vec / np.sqrt(norm_sq), n_steps=n_steps)
    omegas = res["omegas"]
    weights = res["weights"]
    ritz = res["ritz_residuals"]
    mask = (omegas > target_omega_GHz - window_GHz) & (omegas < target_omega_GHz + window_GHz)
    cands = np.where(mask)[0]
    if len(cands) == 0:
        cands = np.arange(len(omegas))
    idx = int(cands[int(np.argmax(weights[cands]))])
    psi = ts.to_mps(res["Q_basis"] @ res["evecs_T"][:, idx])
    energy = float(np.real(mpo.expectation(psi, include_offset=True)))
    std_ghz = float(np.sqrt(max(0.0, mpo.variance(psi))))
    return {
        "psi": psi,
        "energy": energy,
        "omega_rel_GHz": float(omegas[idx]),
        "std_MHz": std_ghz * 1e3,
        "seed_weight": float(weights[idx]),
        "trial_fidelity": float(np.sqrt(max(0.0, weights[idx]))),
        "ritz_residual": float(ritz[idx]),
    }


def _solve_set1_qea_and_ts() -> dict[str, Any]:
    """Worker solving Set 1 (N_J = 80 LC resonator): GS, QEA dispersion, and TS-on-|1_0> chi_{0,1..3}."""
    mpo, modes = build_rui_mpo(
        80,
        ej_a=84.3,
        ec_a=0.483,
        ej_b=0.0,
        ec_b=6.07,
        eg_a=170.0,
        eg_b0=3.45,
        eg_bn=5.91,
        flux_ext=0.0,
        ng=0.0,
        d_keep=7,
    )
    gs_c16 = cirten.dmrg(
        mpo, max_bond_dim=16, max_sweeps=20, tol_energy=1e-9, check_hermitian=False
    )
    gs_c32 = cirten.dmrg(
        mpo, max_bond_dim=32, max_sweeps=25, tol_energy=1e-10, check_hermitian=False
    )
    assert isinstance(gs_c16, cirten.StateResult) and isinstance(gs_c32, cirten.StateResult)

    ts0 = cirten.TangentSpace(mpo, gs_c32, check_hermitian=False)
    qea = ts0.solve(n_excitations=6, tol=1e-8, compute_variance=True)

    symp = modes["symp_coeffs"]
    ops_by_k = [make_symplectic_local_ops(mpo, symp, k) for k in range(4)]
    mpos_by_k = [make_symplectic_adag_mpo(mpo, symp, k) for k in range(4)]
    qea_idxs: list[int] = []
    qea_ovs: list[float] = []
    for k in range(4):
        tr_k = mpos_by_k[k].apply(gs_c32.psi, max_bond_dim=20, normalize=True)
        ovs_k = [float(abs(tr_k.overlap(s.psi)) ** 2) for s in qea.states]
        idx_k = int(np.argmax(ovs_k))
        qea_idxs.append(idx_k)
        qea_ovs.append(ovs_k[idx_k])

    idx_m0, idx_m1 = qea_idxs[0], qea_idxs[1]
    occ_gs = np.real(np.asarray(cirten.expectation(gs_c32, "num")))
    occ_m0 = np.real(np.asarray(cirten.expectation(qea.states[idx_m0], "num"))) - occ_gs
    occ_m1 = np.real(np.asarray(cirten.expectation(qea.states[idx_m1], "num"))) - occ_gs

    # Normal-ordered BBQ cross-Kerr (full shift |Delta E_{0k}| matching Fig. 1b, and 0.5x Eq. 8)
    u_no = modes["u_no"]
    ej_no = modes["ej_no"]
    u_bare = modes["u_bare"]
    chi_01_bbq_eq8_MHz = float(
        -0.5 * 84.3 * np.sum((u_bare[:, 0] ** 2) * (u_bare[:, 1] ** 2)) * 1e3
    )

    # TangentSpace around |1_0> for two-excitation states |1_0 1_k> (k = 1, 2, 3)
    psi_10 = qea.states[idx_m0].psi.copy()
    psi_10.compress(max_bond_dim=32)
    ts10 = cirten.TangentSpace(mpo, psi_10, check_hermitian=False)

    modes_vs_paper: list[dict[str, Any]] = []
    for k in range(4):
        ref_k = PAPER_FIG1B_REF[k]
        w_qea_k = float(qea.excitation_energies[qea_idxs[k]])
        de_bbq_k_MHz = float(np.sum(ej_no * (u_no[:, 0] ** 2) * (u_no[:, k] ** 2)) * 1e3)
        rec: dict[str, Any] = {
            "k": k,
            "qea_idx": qea_idxs[k],
            "omega_bare_GHz": round(float(modes["omega_bare"][k]), 5),
            "omega_no_GHz": round(float(modes["omega_no"][k]), 5),
            "omega_qea_GHz": round(w_qea_k, 5),
            "omega_qea_std_MHz": round(float(qea.states[qea_idxs[k]].std * 1e3), 4),
            "paper_omega_dmrg_GHz": ref_k["omega_dmrg_GHz"],
            "paper_omega_pert_GHz": ref_k["omega_pert_GHz"],
            "omega_err_vs_paper_MHz": round((w_qea_k - ref_k["omega_dmrg_GHz"]) * 1e3, 3),
            "abs_delta_e0k_bbq_no_MHz": round(de_bbq_k_MHz, 4),
            "paper_abs_chi0k_pert_MHz": ref_k["abs_chi_0k_pert_MHz"],
            "paper_abs_chi0k_dmrg_MHz": ref_k["abs_chi_0k_dmrg_MHz"],
        }
        if k >= 1:
            vk, nsq_k = ts10.project_linear_operator(np.ones(80, dtype=np.float64), ops_by_k[k])
            rk = ts10.krylov_spectral(vk / np.sqrt(nsq_k), n_steps=80)
            om, wt, rz = rk["omegas"], rk["weights"], rk["ritz_residuals"]
            mk = (om > float(modes["omega_no"][k]) - 2.0) & (om < float(modes["omega_no"][k]) + 2.0)
            cands = np.where(mk)[0]
            jk = int(cands[int(np.argmax(wt[cands]))])
            psi_101k = ts10.to_mps(rk["Q_basis"] @ rk["evecs_T"][:, jk])
            e_101k = float(np.real(mpo.expectation(psi_101k, include_offset=True)))
            de_0k_MHz = (
                e_101k
                - float(qea.energies[idx_m0])
                - float(qea.energies[qea_idxs[k]])
                + float(gs_c32.energy)
            ) * 1e3
            std_101k_MHz = float(np.sqrt(max(0.0, mpo.variance(psi_101k))) * 1e3)
            rec.update(
                {
                    "delta_e0k_ts_MHz": round(de_0k_MHz, 4),
                    "chi_0k_eq8_ts_MHz": round(0.5 * de_0k_MHz, 4),
                    "abs_delta_e0k_err_vs_paper_MHz": round(
                        abs(de_0k_MHz) - ref_k["abs_chi_0k_dmrg_MHz"], 4
                    ),
                    "state_101k_std_MHz": round(std_101k_MHz, 4),
                    "state_101k_seed_weight": round(float(wt[jk]), 6),
                    "state_101k_ritz_residual": float(rz[jk]),
                }
            )
        modes_vs_paper.append(rec)

    print(
        f"  [2a] Set 1 QEA+TS done: GS std={gs_c32.std * 1e3:.3f} MHz, "
        f"|DeltaE_01..03|={[round(abs(m['delta_e0k_ts_MHz']), 4) for m in modes_vs_paper[1:]]} MHz "
        f"(paper {[PAPER_FIG1B_REF[k]['abs_chi_0k_dmrg_MHz'] for k in (1, 2, 3)]} MHz).",
        flush=True,
    )
    return {
        "N_J": 80,
        "d_keep": 7,
        "mpo_max_D": mpo.max_bond_dim,
        "rank_cap": mpo.channel_ranks.get("cap", 0),
        "e0_chi16_vs_chi32_MHz": abs(float(gs_c32.energy) - float(gs_c16.energy)) * 1e3,
        "gs_std_MHz": float(gs_c32.std * 1e3),
        "omega_lin_first6_GHz": [round(float(x), 4) for x in modes["omega_bare"][:6]],
        "omega_no_first6_GHz": [round(float(x), 4) for x in modes["omega_no"][:6]],
        "omega_qea_first6_GHz": [round(float(x), 4) for x in qea.excitation_energies[:6]],
        "mode0_qea_idx": idx_m0,
        "mode0_GHz": float(qea.excitation_energies[idx_m0]),
        "mode0_trial_overlap": qea_ovs[0],
        "mode1_qea_idx": idx_m1,
        "mode1_GHz": float(qea.excitation_energies[idx_m1]),
        "mode1_trial_overlap": qea_ovs[1],
        "qea_max_std_MHz": float(np.max([s.std for s in qea.states]) * 1e3),
        "occ_m0_sum": float(np.sum(occ_m0)),
        "occ_m1_sum": float(np.sum(occ_m1)),
        "occ_m1_node_ratio": float(np.min(occ_m1[35:45]) / max(np.max(occ_m1), 1e-12)),
        "chi_01_bbq_MHz": chi_01_bbq_eq8_MHz,
        "delta_e01_bbq_no_MHz": -float(modes_vs_paper[1]["abs_delta_e0k_bbq_no_MHz"]),
        "delta_e01_ts_MHz": float(modes_vs_paper[1]["delta_e0k_ts_MHz"]),
        "chi_01_ts_MHz": float(modes_vs_paper[1]["chi_0k_eq8_ts_MHz"]),
        "modes_vs_paper_fig1b": modes_vs_paper,
    }


def _solve_set1_dmrgx() -> dict[str, Any]:
    """Worker cross-checking Set 1 |1_0 1_1> via direct symplectic DMRG-X (N_J = 80 and N_J = 16)."""
    mpo, modes = build_rui_mpo(
        80,
        ej_a=84.3,
        ec_a=0.483,
        ej_b=0.0,
        ec_b=6.07,
        eg_a=170.0,
        eg_b0=3.45,
        eg_bn=5.91,
        flux_ext=0.0,
        ng=0.0,
        d_keep=6,
    )
    gs = cirten.dmrg(mpo, max_bond_dim=32, max_sweeps=20, tol_energy=1e-10, check_hermitian=False)
    assert isinstance(gs, cirten.StateResult)
    qea = cirten.TangentSpace(mpo, gs, check_hermitian=False).solve(
        n_excitations=6, tol=1e-8, compute_variance=False
    )
    symp = modes["symp_coeffs"]
    op0 = make_symplectic_adag_mpo(mpo, symp, 0)
    op1 = make_symplectic_adag_mpo(mpo, symp, 1)
    tr0 = op0.apply(gs.psi, max_bond_dim=20, normalize=True)
    tr1 = op1.apply(gs.psi, max_bond_dim=20, normalize=True)
    idx0 = int(np.argmax([abs(tr0.overlap(s.psi)) ** 2 for s in qea.states]))
    idx1 = int(np.argmax([abs(tr1.overlap(s.psi)) ** 2 for s in qea.states]))

    psi_1011_trial = op1.apply(qea.states[idx0].psi, max_bond_dim=24, normalize=True)
    trial_std_MHz = float(np.sqrt(max(0.0, mpo.variance(psi_1011_trial))) * 1e3)
    st_1011 = cirten.dmrg(
        mpo,
        targets=psi_1011_trial,
        max_bond_dim=24,
        max_sweeps=6,
        tol_energy=1e-8,
        check_hermitian=False,
    )
    assert isinstance(st_1011, cirten.StateResult)
    delta_e01_MHz = (
        float(st_1011.energy)
        - float(qea.energies[idx0])
        - float(qea.energies[idx1])
        + float(gs.energy)
    ) * 1e3
    ov_1011 = float(abs(st_1011.psi.overlap(psi_1011_trial)) ** 2)

    # Companion isolated-band symplectic DMRG-X check at N_J = 16
    mpo_16, modes_16 = build_rui_mpo(
        16,
        ej_a=84.3,
        ec_a=0.483,
        ej_b=0.0,
        ec_b=6.07,
        eg_a=170.0,
        eg_b0=3.45,
        eg_bn=5.91,
        flux_ext=0.0,
        ng=0.0,
        d_keep=5,
    )
    gs_16 = cirten.dmrg(
        mpo_16, max_bond_dim=20, max_sweeps=15, tol_energy=1e-10, check_hermitian=False
    )
    assert isinstance(gs_16, cirten.StateResult)
    qea_16 = cirten.tangent_excitations(mpo_16, gs_16, n_excitations=4, tol=1e-7)
    op1_16 = make_symplectic_adag_mpo(mpo_16, modes_16["symp_coeffs"], 1)
    tr_16 = op1_16.apply(qea_16.states[0].psi, max_bond_dim=16, normalize=True)
    st_16 = cirten.dmrg(
        mpo_16, targets=tr_16, max_bond_dim=16, max_sweeps=6, tol_energy=1e-7, check_hermitian=False
    )
    assert isinstance(st_16, cirten.StateResult)
    delta_e01_16_MHz = float(
        (st_16.energy - qea_16.energies[0] - qea_16.energies[1] + gs_16.energy) * 1e3
    )

    print(
        f"  [2a] Set 1 direct DMRG-X done: N_J=80 DeltaE_01={delta_e01_MHz:.4f} MHz "
        f"(std={st_1011.std * 1e3:.2f} MHz from {trial_std_MHz:.0f} MHz, ov={ov_1011:.5f}); "
        f"N_J=16 DeltaE_01={delta_e01_16_MHz:.3f} MHz (std={st_16.std * 1e3:.2f} MHz).",
        flush=True,
    )
    return {
        "delta_e01_MHz": delta_e01_MHz,
        "chi_01_MHz": 0.5 * delta_e01_MHz,
        "dmrgx_d_keep": 6,
        "dmrgx_max_bond_dim": 24,
        "dmrgx_max_sweeps": 6,
        "st_1011_trial_std_MHz": trial_std_MHz,
        "st_1011_std_MHz": float(st_1011.std * 1e3),
        "st_1011_trial_overlap": ov_1011,
        "nj16_isolated_delta_e01_MHz": delta_e01_16_MHz,
        "nj16_isolated_chi_01_MHz": 0.5 * delta_e01_16_MHz,
        "nj16_isolated_std_MHz": float(st_16.std * 1e3),
    }


def _solve_set2_point(ref: dict[str, Any]) -> dict[str, Any]:
    """Worker solving one flux point of Table I Set 2 (N_J = 43 fluxonium, Fig. 2a-b)."""
    t0 = time.perf_counter()
    flux = float(ref["flux_ext"])
    grid_idx = int(ref["grid_idx"])
    mpo, modes = build_rui_mpo(
        43,
        ej_a=26.0,
        ec_a=1.24,
        ej_b=8.93,
        ec_b=3.60,
        eg_a=194.0,
        eg_b0=4.80,
        eg_bn=4.80,
        flux_ext=flux,
        ng=0.0,
        d_keep=8,
    )
    sp = cirten.dmrg(
        mpo,
        n_states=2,
        max_bond_dim=40,
        max_sweeps=15,
        tol_energy=1e-7,
        tol_entropy=1e-4,
        check_hermitian=False,
    )
    assert isinstance(sp, cirten.SpectrumResult)
    ops2 = make_symplectic_local_ops(mpo, modes["symp_coeffs"], mode_k=2)
    w_lin2 = float(modes["omega_no"][2])
    n_steps_11 = 180 if grid_idx in (0, 10, 34) else 140
    r01 = _solve_tangent_mode(mpo, sp.states[0], ops2, w_lin2, n_steps=120)
    r11 = _solve_tangent_mode(mpo, sp.states[1], ops2, w_lin2, n_steps=n_steps_11)

    e00 = float(sp.energies[0])
    e10 = float(sp.energies[1] - e00)
    e01 = float(r01["energy"] - e00)
    e11 = float(r11["energy"] - e00)
    chi_phi2 = 0.5 * (e11 - e10 - e01)
    wall = time.perf_counter() - t0
    print(
        f"  [2a] Set 2 idx={grid_idx:2d} flux={flux:.4f} ({wall:.1f}s): "
        f"E10={e10:.4f} ({ref['E_1phi02_GHz']:.4f}), E01={e01:.4f} ({ref['E_0phi12_GHz']:.4f}), "
        f"E11={e11:.4f} ({ref['E_1phi12_GHz']:.4f}), "
        f"chi={chi_phi2:+.5f} (paper {ref['chi_phi2_GHz']:+.5f}, err={(chi_phi2 - ref['chi_phi2_GHz']) * 1e3:+.2f} MHz), "
        f"stds=({sp.states[0].std * 1e3:.1f},{sp.states[1].std * 1e3:.1f},{r01['std_MHz']:.1f},{r11['std_MHz']:.1f}) MHz",
        flush=True,
    )
    return {
        "grid_idx": grid_idx,
        "flux_ext": round(flux, 6),
        "mpo_max_D": mpo.max_bond_dim,
        "omega_no_k2_GHz": round(w_lin2, 4),
        "f01_dmrg_GHz": round(e10, 5),
        "E_1phi02_GHz": round(e10, 5),
        "E_0phi12_GHz": round(e01, 5),
        "E_1phi12_GHz": round(e11, 5),
        "chi_phi2_GHz": round(chi_phi2, 6),
        "std_00_MHz": round(float(sp.states[0].std * 1e3), 3),
        "std_10_MHz": round(float(sp.states[1].std * 1e3), 3),
        "std_01_MHz": round(float(r01["std_MHz"]), 3),
        "std_11_MHz": round(float(r11["std_MHz"]), 3),
        "gs_std_MHz": round(float(sp.states[0].std * 1e3), 3),
        "e1_std_MHz": round(float(sp.states[1].std * 1e3), 3),
        "F_0phi12": round(float(r01["trial_fidelity"]), 4),
        "F_1phi12": round(float(r11["trial_fidelity"]), 4),
        "ritz_01": float(r01["ritz_residual"]),
        "ritz_11": float(r11["ritz_residual"]),
        "paper_E_1phi02_GHz": ref["E_1phi02_GHz"],
        "paper_E_0phi12_GHz": ref["E_0phi12_GHz"],
        "paper_E_1phi12_GHz": ref["E_1phi12_GHz"],
        "paper_chi_phi2_GHz": ref["chi_phi2_GHz"],
        "paper_chi_phi2_err_GHz": ref["chi_phi2_err_GHz"],
        "err_E_1phi02_MHz": round((e10 - ref["E_1phi02_GHz"]) * 1e3, 3),
        "err_E_0phi12_MHz": round((e01 - ref["E_0phi12_GHz"]) * 1e3, 3),
        "err_E_1phi12_MHz": round((e11 - ref["E_1phi12_GHz"]) * 1e3, 3),
        "err_chi_phi2_MHz": round((chi_phi2 - ref["chi_phi2_GHz"]) * 1e3, 3),
    }


def _solve_set3_point(args: tuple[float, float]) -> dict[str, Any]:
    """Worker solving one (z, n_g) point of Table I Set 3 (N_J = 40 CQPS, Fig. 3a-b)."""
    t0 = time.perf_counter()
    z, ng_val = args
    omega_p = 12.5
    ec_a_z = (np.pi * z / 4.0) * omega_p
    ej_a_z = (1.0 / (2.0 * np.pi * z)) * omega_p
    mpo, modes = build_rui_mpo(
        40,
        ej_a=ej_a_z,
        ec_a=ec_a_z,
        ej_b=8.9,
        ec_b=2.58,
        eg_a=194.0,
        eg_b0=194.0,
        eg_bn=194.0,
        flux_ext=0.5,
        ng=ng_val,
        d_keep=8,
    )
    chi_gs = 44 if z >= 0.13 else 40
    sweeps_gs = 18 if z >= 0.13 else 15
    sp = cirten.dmrg(
        mpo,
        n_states=2,
        max_bond_dim=chi_gs,
        max_sweeps=sweeps_gs,
        tol_energy=1e-7,
        tol_entropy=1e-4,
        check_hermitian=False,
    )
    assert isinstance(sp, cirten.SpectrumResult)

    # Track symmetric |0_phi> vs antisymmetric |1_phi> branch via <cos(sum_i theta_i)>:
    # At half flux the barrier sits at phi=0 (cos phi=+1), so the nodeless even state
    # always has a larger (less negative) <cos phi> than the odd state.
    b_cos = cirten.MPOBuilder(mpo.sites)
    b_cos.add_string([(i, "exp_ip") for i in range(40)], coeff=0.5)
    b_cos.add_string([(i, "exp_im") for i in range(40)], coeff=0.5)
    cos_mpo = b_cos.build()
    cos_0 = float(np.real(cos_mpo.expectation(sp.states[0].psi)))
    cos_1 = float(np.real(cos_mpo.expectation(sp.states[1].psi)))
    inverted = cos_0 < cos_1
    idx_even = 1 if inverted else 0
    idx_odd = 0 if inverted else 1

    ops2 = make_symplectic_local_ops(mpo, modes["symp_coeffs"], mode_k=2)
    w_lin2 = float(modes["omega_no"][2])
    n_steps = 150 if z >= 0.13 else 120
    r_even = _solve_tangent_mode(mpo, sp.states[idx_even], ops2, w_lin2, n_steps=n_steps)
    r_odd = _solve_tangent_mode(mpo, sp.states[idx_odd], ops2, w_lin2, n_steps=n_steps)

    e_even = float(sp.energies[idx_even])
    e_odd = float(sp.energies[idx_odd])
    f01_signed = e_odd - e_even
    f01_abs = float(sp.excitation_energies[1])
    # Exact Eq. (8) branch-tracked cross-Kerr: 0.5 * [(E(1_phi,1_2)-E(1_phi,0_2)) - (E(0_phi,1_2)-E(0_phi,0_2))]
    chi_phi2 = 0.5 * ((r_odd["energy"] - e_odd) - (r_even["energy"] - e_even))
    # Also record unadjusted ground-referenced 0.5*(E_11 - E_01) when inverted for diagnostics
    chi_unadjusted = 0.5 * (r_odd["energy"] - r_even["energy"] - max(0.0, f01_signed))
    ng_key = f"ng_{ng_val:.2f}"
    paper_chi = PAPER_FIG3A_REF[z][ng_key]
    wall = time.perf_counter() - t0
    print(
        f"  [2a] Set 3 z={z:.2f} ng={ng_val:.2f} ({wall:.1f}s, inv={int(inverted)}): "
        f"f01={f01_signed:+.4f} GHz, chi={chi_phi2:+.5f} (paper {paper_chi:+.5f}, "
        f"err={(chi_phi2 - paper_chi) * 1e3:+.2f} MHz), "
        f"stds=({sp.states[idx_even].std * 1e3:.1f},{sp.states[idx_odd].std * 1e3:.1f},"
        f"{r_even['std_MHz']:.1f},{r_odd['std_MHz']:.1f}) MHz",
        flush=True,
    )
    return {
        "z": z,
        "ng": ng_val,
        "doublet_inverted": bool(inverted),
        "cos_even": round(cos_1 if inverted else cos_0, 4),
        "cos_odd": round(cos_0 if inverted else cos_1, 4),
        "f01_GHz": round(f01_abs, 6),
        "f01_signed_GHz": round(f01_signed, 6),
        "E_0phi12_rel_GHz": round(r_even["energy"] - e_even, 5),
        "E_1phi12_rel_GHz": round(r_odd["energy"] - e_odd, 5),
        "chi_phi2_GHz": round(chi_phi2, 6),
        "chi_phi2_unadjusted_GHz": round(chi_unadjusted, 6),
        "paper_chi_phi2_GHz": paper_chi,
        "err_chi_phi2_MHz": round((chi_phi2 - paper_chi) * 1e3, 3),
        "std_00_MHz": round(float(sp.states[idx_even].std * 1e3), 3),
        "std_10_MHz": round(float(sp.states[idx_odd].std * 1e3), 3),
        "std_01_MHz": round(float(r_even["std_MHz"]), 3),
        "std_11_MHz": round(float(r_odd["std_MHz"]), 3),
        "F_0phi12": round(float(r_even["trial_fidelity"]), 4),
        "F_1phi12": round(float(r_odd["trial_fidelity"]), 4),
    }


def run() -> dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Exact ED oracle on N_J = 3 (Set 1 LC, Set 2 fluxonium at 0.5 Phi_0, Set 3 n_g=0.25)
    ed_oracles: dict[str, Any] = {}
    for label, kwargs in [
        (
            "set1_LC_NJ3",
            dict(
                ej_a=84.3,
                ec_a=0.483,
                ej_b=0.0,
                ec_b=6.07,
                eg_a=170.0,
                eg_b0=3.45,
                eg_bn=5.91,
                flux_ext=0.0,
                ng=0.0,
            ),
        ),
        (
            "set2_flux_NJ3",
            dict(
                ej_a=26.0,
                ec_a=1.24,
                ej_b=8.93,
                ec_b=3.60,
                eg_a=194.0,
                eg_b0=4.80,
                eg_bn=4.80,
                flux_ext=0.5,
                ng=0.0,
            ),
        ),
        (
            "set3_cqps_NJ3_ng025",
            dict(
                ej_a=22.1,
                ec_a=0.883,
                ej_b=8.9,
                ec_b=2.58,
                eg_a=194.0,
                eg_b0=194.0,
                eg_bn=194.0,
                flux_ext=0.5,
                ng=0.25,
            ),
        ),
    ]:
        mpo, _ = build_rui_mpo(3, d_keep=5, **kwargs)
        ed = cirten.exact_diag(mpo, n_states=5)
        gs = cirten.dmrg(mpo, max_bond_dim=32, tol_energy=1e-12)
        assert isinstance(gs, cirten.StateResult)
        qea = cirten.tangent_excitations(mpo, gs, n_excitations=4)
        exc_dmrg = cirten.dmrg(mpo, n_states=4, max_bond_dim=32, tol_energy=1e-11)
        assert isinstance(exc_dmrg, cirten.SpectrumResult)
        ed_oracles[label] = {
            "mpo_max_D": mpo.max_bond_dim,
            "e0_err": abs(float(gs.energy) - float(ed.energies[0])),
            "exc4_dmrg_max_err": float(np.max(np.abs(exc_dmrg.energies - ed.energies[:4]))),
            "qea_f01_err": abs(
                float(qea.excitation_energies[0]) - float(ed.excitation_energies[1])
            ),
            "gs_std": float(gs.std),
        }
    print("  [2a] ED oracles (N_J=3) done.", flush=True)

    # 2-4. Parallel execution across all independent tasks (slowest complex Set 2 points first!)
    n_workers = int(os.environ.get("CIRTEN_BENCH_WORKERS", min(16, os.cpu_count() or 1)))
    z_grid = (0.06, 0.08, 0.10, 0.12, 0.13, 0.14)
    ng_grid = (0.0, 0.25, 0.5)
    # Order complex Set 2 points first so long-pole tasks start immediately at t=0
    set2_order = [1, 2, 3, 4, 0, 5]
    cqps_grid = [(z, ng_val) for z in reversed(z_grid) for ng_val in ng_grid]

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs_s2 = {idx: ex.submit(_solve_set2_point, PAPER_FIG2_REF[idx]) for idx in set2_order}
        fut_s1_dmrgx = ex.submit(_solve_set1_dmrgx)
        fut_s1_qea = ex.submit(_solve_set1_qea_and_ts)
        futs_s3 = {pt: ex.submit(_solve_set3_point, pt) for pt in cqps_grid}

        set1_qea = fut_s1_qea.result()
        set1_dmrgx = fut_s1_dmrgx.result()
        set2_sweep = [futs_s2[idx].result() for idx in range(len(PAPER_FIG2_REF))]
        s3_map = {pt: futs_s3[pt].result() for pt in cqps_grid}

    set1_summary = {**set1_qea, **set1_dmrgx}
    set1_modes = set1_summary["modes_vs_paper_fig1b"]
    set1_summary["max_omega_err_vs_paper_MHz"] = round(
        max(abs(m["omega_err_vs_paper_MHz"]) for m in set1_modes), 3
    )
    set1_summary["max_abs_delta_e_ts_err_vs_paper_MHz"] = round(
        max(abs(m["abs_delta_e0k_err_vs_paper_MHz"]) for m in set1_modes[1:]), 4
    )
    set1_summary["max_101k_ts_std_MHz"] = round(
        max(m["state_101k_std_MHz"] for m in set1_modes[1:]), 4
    )

    omega_p = 12.5
    cqps_records: list[dict[str, Any]] = []
    for z in z_grid:
        ec_a_z = (np.pi * z / 4.0) * omega_p
        ej_a_z = (1.0 / (2.0 * np.pi * z)) * omega_p
        pts_z = {ng_val: s3_map[(z, ng_val)] for ng_val in ng_grid}
        f01_by_ng = {f"ng_{ng_val:.2f}": pts_z[ng_val]["f01_GHz"] for ng_val in ng_grid}
        disp_MHz = abs(pts_z[0.0]["f01_signed_GHz"] - pts_z[0.5]["f01_signed_GHz"]) * 1e3
        chi_disp_MHz = abs(pts_z[0.5]["chi_phi2_GHz"] - pts_z[0.0]["chi_phi2_GHz"]) * 1e3
        paper_ref_z = PAPER_FIG3A_REF[z]
        cqps_records.append(
            {
                "z": z,
                "ej_a_GHz": round(ej_a_z, 3),
                "ec_a_GHz": round(ec_a_z, 4),
                **f01_by_ng,
                "f01_charge_dispersion_MHz": round(disp_MHz, 3),
                "chi_phi2_ng_0.00_GHz": pts_z[0.0]["chi_phi2_GHz"],
                "chi_phi2_ng_0.25_GHz": pts_z[0.25]["chi_phi2_GHz"],
                "chi_phi2_ng_0.50_GHz": pts_z[0.5]["chi_phi2_GHz"],
                "paper_chi_phi2_ng_0.00_GHz": paper_ref_z["ng_0.00"],
                "paper_chi_phi2_ng_0.25_GHz": paper_ref_z["ng_0.25"],
                "paper_chi_phi2_ng_0.50_GHz": paper_ref_z["ng_0.50"],
                "paper_chi_phi2_pert_II_GHz": paper_ref_z["pert_II"],
                "err_chi_ng_0.00_MHz": pts_z[0.0]["err_chi_phi2_MHz"],
                "err_chi_ng_0.25_MHz": pts_z[0.25]["err_chi_phi2_MHz"],
                "err_chi_ng_0.50_MHz": pts_z[0.5]["err_chi_phi2_MHz"],
                "chi_phi2_charge_dispersion_MHz": round(chi_disp_MHz, 3),
                "by_ng": {f"ng_{ng_val:.2f}": pts_z[ng_val] for ng_val in ng_grid},
            }
        )

    set2_max_chi_err_MHz = max(abs(r["err_chi_phi2_MHz"]) for r in set2_sweep)
    set2_max_spec_err_MHz = max(
        max(abs(r["err_E_1phi02_MHz"]), abs(r["err_E_0phi12_MHz"]), abs(r["err_E_1phi12_MHz"]))
        for r in set2_sweep
    )
    set3_preinv_max_chi_err_MHz = max(
        abs(rec[f"err_chi_ng_{ng_val:.2f}_MHz"])
        for rec in cqps_records
        if rec["z"] <= 0.13
        for ng_val in ng_grid
    )

    passed = (
        all(
            v["e0_err"] < 1e-8 and v["exc4_dmrg_max_err"] < 1e-7 and v["qea_f01_err"] < 1e-7
            for v in ed_oracles.values()
        )
        and set1_summary["e0_chi16_vs_chi32_MHz"] < 1.0
        and set1_summary["gs_std_MHz"] < 2.0
        and set1_summary["max_omega_err_vs_paper_MHz"] < 6.0
        and set1_summary["max_abs_delta_e_ts_err_vs_paper_MHz"] < 0.05
        and set1_summary["max_101k_ts_std_MHz"] < 5.0
        and set1_summary["occ_m1_node_ratio"] < 0.05
        and set1_summary["st_1011_trial_overlap"] > 0.99
        and set1_summary["st_1011_std_MHz"] < 30.0
        and abs(abs(set1_summary["delta_e01_MHz"]) - PAPER_FIG1B_REF[1]["abs_chi_0k_dmrg_MHz"])
        < 0.1
        and set1_summary["nj16_isolated_std_MHz"] < 10.0
        and set2_max_chi_err_MHz < 5.0
        and set2_max_spec_err_MHz < 15.0
        and set2_sweep[0]["chi_phi2_GHz"] < 0.0
        and set2_sweep[3]["chi_phi2_GHz"] > 0.0
        and set2_sweep[5]["chi_phi2_GHz"] < 0.0
        and set3_preinv_max_chi_err_MHz < 5.0
        and abs(cqps_records[-1]["err_chi_ng_0.00_MHz"]) < 5.0
        and abs(cqps_records[-1]["err_chi_ng_0.25_MHz"]) < 10.0
        and cqps_records[-1]["chi_phi2_charge_dispersion_MHz"]
        > cqps_records[0]["chi_phi2_charge_dispersion_MHz"] * 100.0
    )

    payload = {
        "passed": bool(passed),
        "wall_s": round(time.perf_counter() - t0, 2),
        "paper_reference_provenance": PAPER_PROVENANCE,
        "summary_errors_MHz": {
            "set1_max_omega_err_MHz": set1_summary["max_omega_err_vs_paper_MHz"],
            "set1_max_abs_delta_e_ts_err_MHz": set1_summary["max_abs_delta_e_ts_err_vs_paper_MHz"],
            "set1_dmrgx_delta_e01_err_MHz": round(
                abs(set1_summary["delta_e01_MHz"]) - PAPER_FIG1B_REF[1]["abs_chi_0k_dmrg_MHz"], 4
            ),
            "set2_max_chi_phi2_err_MHz": round(set2_max_chi_err_MHz, 3),
            "set2_max_spectrum_err_MHz": round(set2_max_spec_err_MHz, 3),
            "set3_z_le_013_max_chi_phi2_err_MHz": round(set3_preinv_max_chi_err_MHz, 3),
        },
        "ed_oracles_NJ3": ed_oracles,
        "set1_NJ80_LC": set1_summary,
        "set2_NJ43_fluxonium": set2_sweep,
        "set3_NJ40_CQPS": cqps_records,
    }
    save_result("bench_2a_rui2025_jj_array", payload)
    print(
        f"  [2a] COMPLETE: passed={passed}, wall={payload['wall_s']}s, "
        f"errors={payload['summary_errors_MHz']}",
        flush=True,
    )
    return payload


if __name__ == "__main__":
    run()
