"""Suite 3b: Spin-1/2 AF Heisenberg (Bethe ansatz), Spin-1 AKLT, and Spin-1 Haldane Chain.

Verifies ``cirten.dmrg`` (ground, MTDMRG, orthogonalized), ``cirten.tangent_excitations``,
``cirten.exact_diag``, ``cirten.entanglement_entropy``, ``cirten.correlator``, and
``cirten.spectral_function`` (TDVP) against exact/literature oracles:
1. Spin-1/2 AF Heisenberg: ED match (L=10) + Bethe ansatz e0 = 1/4 - ln(2) = -0.44314718.
2. Spin-1 AKLT chain: exact E0 = -2/3 (L-1), exact chi = 2, exact S = ln(2), 4-fold edge
   degeneracy, and exact two-site correlator <S^z_i S^z_{i+r}> = (4/3)(-1/3)^r.
3. Spin-1 AF Heisenberg (Haldane): White & Huse (PRB 1993) bulk e0 = -1.40148404, Haldane
   gap Delta_H = 0.41047925, Ornstein-Zernike correlation length xi = 6.03, and
   White & Affleck (PRB 2008, arXiv:0712.3785) dynamical structure factor S^{zz}(k, omega)
   single-magnon dispersion & SU(2) sum rule 2/3 via ``cirten.spectral_function``.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from _common import save_result

import cirten

BETHE_E0_SPIN_HALF = 0.25 - float(np.log(2.0))
WHITE_HUSE_E0_SPIN1 = -1.401484038
WHITE_HUSE_HALDANE_GAP = 0.41047925
WHITE_HUSE_CORR_LENGTH = 6.03
# White & Affleck (PRB 77, 134437 / arXiv:0712.3785, Table I & Eq. 14) single-magnon fit
WHITE_AFFLECK_TABLE1_AN = (1.96615, 21.20162, -1.61279, -0.04766, 0.02407)


def white_affleck_magnon_dispersion(k: float) -> float:
    """White & Affleck (PRB 2008, Eq. 14 & Table I) single-magnon dispersion ``eps(k)``."""
    q = np.pi - float(k)
    poly = 1.0 + sum(
        a_n * (1.0 - np.cos((n + 1) * q)) for n, a_n in enumerate(WHITE_AFFLECK_TABLE1_AN)
    )
    return float(WHITE_HUSE_HALDANE_GAP * np.sqrt(poly))


def _parabolic_peak(freqs: np.ndarray, spec: np.ndarray) -> float:
    """Sub-grid parabolic interpolation of the global peak frequency of ``spec``."""
    idx = int(np.argmax(spec))
    if 0 < idx < len(freqs) - 1:
        y0, y1, y2 = float(spec[idx - 1]), float(spec[idx]), float(spec[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-15:
            delta = 0.5 * (y0 - y2) / denom
            df = float(freqs[1] - freqs[0])
            return float(freqs[idx] + np.clip(delta, -0.5, 0.5) * df)
    return float(freqs[idx])


def build_heisenberg_mpo(
    L: int, spin: float, *, pin_edges: bool = False, h_pin: float = 0.0
) -> cirten.MPO:
    """Build OBC Heisenberg MPO H = sum S_i . S_{i+1} with optional spin-1/2 boundary sites."""
    if pin_edges:
        sites = (
            [cirten.Site.spin(0.5)]
            + [cirten.Site.spin(spin) for _ in range(L)]
            + [cirten.Site.spin(0.5)]
        )
        n_tot = L + 2
        j_mat = np.diag(np.ones(n_tot - 1, dtype=np.float64), k=1)
        # Edge spin-1/2 coupling J_end = 1.0 binds each S=1 edge spin-1/2 into a unique singlet!
    else:
        sites = [cirten.Site.spin(spin) for _ in range(L)]
        n_tot = L
        j_mat = np.diag(np.ones(n_tot - 1, dtype=np.float64), k=1)

    b = (
        cirten.MPOBuilder(sites)
        .add_bilinear(j_mat, "Sz", label="sz")
        .add_bilinear(j_mat, "Sp", "Sm", coeff=0.5, add_hc=True, label="xy")
    )
    if h_pin != 0.0:
        b.add_local(0, "Sz", coeff=h_pin)
        b.add_local(n_tot - 1, "Sz", coeff=-h_pin)
    return b.build()


def build_aklt_mpo(L: int) -> cirten.MPO:
    """Build exact OBC Spin-1 AKLT MPO: H = sum (S_i.S_{i+1} + 1/3 (S_i.S_{i+1})^2)."""
    sites = [cirten.Site.spin(1.0) for _ in range(L)]
    s0 = sites[0]
    sx, sy, sz = s0.op("Sx"), s0.op("Sy"), s0.op("Sz")
    s_dot_s = np.kron(sx, sx) + np.kron(sy, sy) + np.kron(sz, sz)
    h2 = np.real(s_dot_s + (1.0 / 3.0) * (s_dot_s @ s_dot_s))  # real symmetric (9, 9)
    # SVD-decompose 2-site operator h2(p1,p2; p1',p2') into sum_a A_a kron B_a
    mat = h2.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9)
    u, sv, vh = np.linalg.svd(mat, full_matrices=False)
    keep = sv > 1e-13
    b = cirten.MPOBuilder(sites)
    for k in range(int(np.sum(keep))):
        op_l = (u[:, k] * np.sqrt(sv[k])).reshape(3, 3)
        op_r = (vh[k, :] * np.sqrt(sv[k])).reshape(3, 3)
        for i in range(L - 1):
            b.add_string([(i, op_l), (i + 1, op_r)], coeff=1.0)
    return b.build(compress=True)


def run() -> dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Spin-1/2 AF Heisenberg: ED oracle (L=10) + Bethe ansatz bulk energy (L=64, 96)
    h10 = build_heisenberg_mpo(10, 0.5)
    ed10 = cirten.exact_diag(h10, n_states=4)
    gs10 = cirten.dmrg(h10, max_bond_dim=64, tol_energy=1e-12)
    assert isinstance(gs10, cirten.StateResult)
    spin_half_ed_err = abs(float(gs10.energy) - float(ed10.energies[0]))

    h64 = build_heisenberg_mpo(64, 0.5)
    h96 = build_heisenberg_mpo(96, 0.5)
    gs64 = cirten.dmrg(h64, max_bond_dim=128, max_sweeps=30, tol_energy=1e-10)
    gs96 = cirten.dmrg(h96, max_bond_dim=128, max_sweeps=30, tol_energy=1e-10)
    assert isinstance(gs64, cirten.StateResult) and isinstance(gs96, cirten.StateResult)
    # Bulk energy per bond via finite difference (E(96) - E(64)) / 32 cancels OBC boundary energy!
    e_bulk_half = (float(gs96.energy) - float(gs64.energy)) / 32.0
    bethe_rel_err = abs(e_bulk_half - BETHE_E0_SPIN_HALF) / abs(BETHE_E0_SPIN_HALF)

    # 2. Spin-1 AKLT: exact E0 = -2/3*(L-1), exact chi=2, S=ln(2), 4-fold degeneracy, exact correlator
    h_aklt_16 = build_aklt_mpo(16)
    e0_aklt_exact = -(2.0 / 3.0) * 15.0
    mt_aklt = cirten.dmrg(h_aklt_16, n_states=4, multitarget=True, max_bond_dim=24, max_sweeps=25)
    assert isinstance(mt_aklt, cirten.SpectrumResult)
    gs_aklt = cirten.dmrg(h_aklt_16, max_bond_dim=16, svd_min=1e-10, tol_energy=1e-12)
    assert isinstance(gs_aklt, cirten.StateResult)
    s_mid_aklt = float(cirten.entanglement_entropy(gs_aklt, bond=7))
    aklt_e0_err = abs(float(gs_aklt.energy) - e0_aklt_exact)
    aklt_deg_spread = float(np.max(np.abs(mt_aklt.energies - e0_aklt_exact)))
    psi_aklt_c2 = gs_aklt.psi.copy()
    psi_aklt_c2.compress(max_bond_dim=2)
    e_c2_err = abs(float(np.real(h_aklt_16.expectation(psi_aklt_c2))) - e0_aklt_exact)
    s_c2_mid = float(cirten.entanglement_entropy(psi_aklt_c2, bond=7))

    # Exact AKLT two-site correlator <S^z_i S^z_{i+r}> = (4/3) * (-1/3)^r in the L=32 bulk
    # (far from open spin-1/2 edge modes, whose boundary correction scales as (-1/3)^{L - r})
    h_aklt_32 = build_aklt_mpo(32)
    gs_aklt_32 = cirten.dmrg(h_aklt_32, max_bond_dim=16, svd_min=1e-10, tol_energy=1e-12)
    assert isinstance(gs_aklt_32, cirten.StateResult)
    psi_aklt_32_c2 = gs_aklt_32.psi.copy()
    psi_aklt_32_c2.compress(max_bond_dim=2)
    aklt_r = list(range(1, 9))
    aklt_pairs = [(12, 12 + r) for r in aklt_r]
    aklt_corr = np.asarray(
        cirten.correlator(psi_aklt_32_c2, "Sz", "Sz", pairs=aklt_pairs, connected=False),
        dtype=np.float64,
    )
    aklt_corr_exact = np.array(
        [(4.0 / 3.0) * ((-1.0 / 3.0) ** r) for r in aklt_r], dtype=np.float64
    )
    aklt_corr_max_err = float(np.max(np.abs(aklt_corr - aklt_corr_exact)))

    # 3. Spin-1 AF Heisenberg (Haldane): spin-1/2 boundary pinning lifts Kennedy triplet!
    h_hal_40 = build_heisenberg_mpo(40, 1.0, pin_edges=True)
    h_hal_64 = build_heisenberg_mpo(64, 1.0, pin_edges=True)
    gs_h40 = cirten.dmrg(h_hal_40, max_bond_dim=128, max_sweeps=30, tol_energy=1e-10)
    gs_h64 = cirten.dmrg(h_hal_64, max_bond_dim=128, max_sweeps=30, tol_energy=1e-10)
    assert isinstance(gs_h40, cirten.StateResult) and isinstance(gs_h64, cirten.StateResult)
    e_bulk_spin1 = (float(gs_h64.energy) - float(gs_h40.energy)) / 24.0
    haldane_e0_rel_err = abs(e_bulk_spin1 - WHITE_HUSE_E0_SPIN1) / abs(WHITE_HUSE_E0_SPIN1)

    # Haldane bulk magnon gap via finite-MPS QEA on top of spin-1/2-pinned L=40 & L=64 chains!
    qea_h40 = cirten.tangent_excitations(h_hal_40, gs_h40, n_excitations=4, tol=1e-8)
    qea_h64 = cirten.tangent_excitations(h_hal_64, gs_h64, n_excitations=4, tol=1e-8)
    gap_40 = float(qea_h40.excitation_energies[0])
    gap_64 = float(qea_h64.excitation_energies[0])
    gap_extrap = float((gap_64 * 64**2 - gap_40 * 40**2) / (64**2 - 40**2))
    haldane_gap_rel_err = abs(gap_extrap - WHITE_HUSE_HALDANE_GAP) / WHITE_HUSE_HALDANE_GAP

    # Haldane bulk two-site correlator & Ornstein-Zernike correlation length xi (White & Huse 1993: 6.03)
    i0_64 = 22  # bulk S=1 site well away from both boundaries (indices 1..64 are S=1)
    hal_r = list(range(1, 21))
    hal_pairs = [(i0_64, i0_64 + r) for r in hal_r]
    hal_corr = np.asarray(
        cirten.correlator(gs_h64, "Sz", "Sz", pairs=hal_pairs, connected=False),
        dtype=np.float64,
    )
    # Ornstein-Zernike asymptotic fit: ln(sqrt(r) * |C(r)|) = const - r / xi over r in [5, 18]
    r_arr = np.array(hal_r, dtype=np.float64)
    oz_mask = (r_arr >= 5) & (r_arr <= 18)
    oz_slope = float(
        np.polyfit(r_arr[oz_mask], np.log(np.sqrt(r_arr[oz_mask]) * np.abs(hal_corr[oz_mask])), 1)[
            0
        ]
    )
    xi_fit = -1.0 / oz_slope
    xi_rel_err = abs(xi_fit - WHITE_HUSE_CORR_LENGTH) / WHITE_HUSE_CORR_LENGTH

    # 4. White & Affleck (PRB 2008) dynamical structure factor S^{zz}(k, omega) via TDVP spectral_function
    # Use L = 40 bulk S=1 chain (42 sites total: 0 and 41 are spin-1/2 boundary spins; center bulk site = 20)
    n_tot_40 = 42
    i0_40 = 20
    seed_h = np.zeros(n_tot_40, dtype=np.float64)
    seed_h[i0_40] = 1.0
    sz_ops = ["Sz"] * n_tot_40
    k_fracs = [1.0, 0.90, 0.80, 0.70, 0.60, 0.50, 0.35]
    probes_h: dict[str, tuple[np.ndarray, list[str]]] = {"auto": (seed_h.copy(), sz_ops)}
    for kf in k_fracs:
        k_val = kf * np.pi
        vec = np.zeros(n_tot_40, dtype=np.float64)
        for j in range(1, n_tot_40 - 1):
            vec[j] = np.cos(k_val * (j - i0_40))
        probes_h[f"k_{kf:.2f}pi"] = (vec, sz_ops)

    # Evolve up to t_max = 14.0 (round-trip to L=40 edges takes 2*20/v_max ~ 16.1 > 14.0;
    # sigma_t = 5.0 suppresses negative-frequency Gaussian tail at Delta_H = 0.41 while keeping W(14) = 0.02)
    spec_h = cirten.spectral_function(
        h_hal_40,
        gs_h40,
        seed_h,
        sz_ops,
        probes_h,
        dt=0.1,
        t_max=14.0,
        max_bond_dim=96,
        svd_min=1e-9,
        two_site_warmup_steps=4,
        energy_scale=1.0,
        freq_max=8.0,
        n_freq=1601,
        window="gaussian",
        sigma_t=5.0,
    )
    freqs_h = spec_h.freqs
    df_h = float(freqs_h[1] - freqs_h[0])
    sum_rule_auto = float(np.trapezoid(np.real(spec_h.spectra["auto"]), dx=df_h))
    sum_rule_exact = 2.0 / 3.0  # Exact SU(2) spin-1 singlet sum rule <G|(S^z)^2|G> = S(S+1)/3 = 2/3
    sum_rule_rel_err = abs(sum_rule_auto - sum_rule_exact) / sum_rule_exact
    c0_auto = float(np.real(spec_h.correlators["auto"][0]))
    c0_rel_err = abs(c0_auto - sum_rule_exact) / sum_rule_exact

    # Restrict single-magnon peak search to [0, 4.5] (below the 2-magnon upper continuum)
    plot_mask = freqs_h <= 4.5 + 1e-9
    freqs_plot_arr = freqs_h[plot_mask]
    dispersion_rows: list[dict[str, Any]] = []
    for kf in k_fracs:
        key = f"k_{kf:.2f}pi"
        s_k = np.real(spec_h.spectra[key])[plot_mask]
        w_peak = _parabolic_peak(freqs_plot_arr, s_k)
        w_wa = white_affleck_magnon_dispersion(kf * np.pi)
        dispersion_rows.append(
            {
                "k_over_pi": kf,
                "omega_tdvp": round(w_peak, 5),
                "omega_white_affleck": round(w_wa, 5),
                "abs_err": round(abs(w_peak - w_wa), 5),
                "rel_err": round(abs(w_peak - w_wa) / w_wa, 5),
            }
        )
    max_disp_rel_err = max(r["rel_err"] for r in dispersion_rows)
    w_pi_tdvp = dispersion_rows[0]["omega_tdvp"]
    w_pi_vs_qea_diff = abs(w_pi_tdvp - gap_40)

    passed = (
        spin_half_ed_err < 1e-10
        and bethe_rel_err < 2e-3
        and aklt_e0_err < 1e-10
        and aklt_deg_spread < 1e-8
        and e_c2_err < 1e-10
        and abs(s_c2_mid - float(np.log(2.0))) < 1e-6
        and aklt_corr_max_err < 1e-4
        and haldane_e0_rel_err < 1e-3
        and haldane_gap_rel_err < 1e-2
        and xi_rel_err < 0.05
        and sum_rule_rel_err < 1e-2
        and c0_rel_err < 1e-8
        and max_disp_rel_err < 0.05
        and w_pi_vs_qea_diff < 0.03
    )
    payload = {
        "passed": bool(passed),
        "wall_s": round(time.perf_counter() - t0, 2),
        "spin_half": {
            "ed_err_L10": spin_half_ed_err,
            "e_bulk_dmrg": e_bulk_half,
            "e_bulk_bethe": BETHE_E0_SPIN_HALF,
            "bethe_rel_err": bethe_rel_err,
            "gs96_std": float(gs96.std),
        },
        "aklt": {
            "e0_exact": e0_aklt_exact,
            "e0_err": aklt_e0_err,
            "deg4_max_err": aklt_deg_spread,
            "chi2_energy_err": e_c2_err,
            "chi2_S_mid": s_c2_mid,
            "ln2": float(np.log(2.0)),
            "uncompressed_S_mid": s_mid_aklt,
            "corr_r_vals": aklt_r,
            "corr_mps": [round(float(v), 8) for v in aklt_corr],
            "corr_exact": [round(float(v), 8) for v in aklt_corr_exact],
            "corr_max_err": aklt_corr_max_err,
        },
        "haldane": {
            "e_bulk_dmrg": e_bulk_spin1,
            "e_bulk_white_huse": WHITE_HUSE_E0_SPIN1,
            "e_bulk_rel_err": haldane_e0_rel_err,
            "gap_L40_qea": gap_40,
            "gap_L64_qea": gap_64,
            "gap_extrap": gap_extrap,
            "gap_white_huse": WHITE_HUSE_HALDANE_GAP,
            "gap_rel_err": haldane_gap_rel_err,
            "qea_L64_std": float(qea_h64.states[0].std),
            "corr_r_vals": hal_r,
            "corr_mps": [round(float(v), 7) for v in hal_corr],
            "xi_oz_fit": round(xi_fit, 4),
            "xi_white_huse": WHITE_HUSE_CORR_LENGTH,
            "xi_rel_err": round(xi_rel_err, 5),
        },
        "haldane_dsf_white_affleck": {
            "L_bulk": 40,
            "dt": 0.1,
            "t_max": 14.0,
            "sigma_t": 5.0,
            "max_bond_dim": int(spec_h.max_bond_dim),
            "norm_drift": float(spec_h.norm_drift),
            "c0_auto": c0_auto,
            "c0_rel_err": c0_rel_err,
            "sum_rule_auto": sum_rule_auto,
            "sum_rule_exact": sum_rule_exact,
            "sum_rule_rel_err": sum_rule_rel_err,
            "w_pi_tdvp": w_pi_tdvp,
            "w_pi_vs_qea_L40_diff": w_pi_vs_qea_diff,
            "max_disp_rel_err": max_disp_rel_err,
            "dispersion": dispersion_rows,
            "freqs_plot": [round(float(w), 4) for w in freqs_plot_arr[::2]],
            "S_k_pi_plot": [
                round(float(v), 6) for v in np.real(spec_h.spectra["k_1.00pi"])[plot_mask][::2]
            ],
            "S_k_070pi_plot": [
                round(float(v), 6) for v in np.real(spec_h.spectra["k_0.70pi"])[plot_mask][::2]
            ],
            "S_k_050pi_plot": [
                round(float(v), 6) for v in np.real(spec_h.spectra["k_0.50pi"])[plot_mask][::2]
            ],
        },
    }
    save_result("bench_3b_heisenberg_aklt_haldane", payload)
    return payload


if __name__ == "__main__":
    run()
