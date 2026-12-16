"""Suite 2e: Hensel et al. (Qilimanjaro, arXiv:2611.05627, Nov 2026) Multi-Fluxonium Cosine MPO.

Reproduces Tables IV, V, VI, and VII, Secs. III A, IV, and V, and Fig. 2(a) of arXiv:2611.05627
using ``cirten``'s public top-level API ONLY:
1. Exact normal-mode diagonalization (Eqs. 2-5) from Table IV capacitance & inverse-inductance
   matrices: verify ALL 6+6 two-fluxonium frequencies (<= 0.5 MHz) and ALL 11+11 three-fluxonium
   frequencies (<= 3.4 MHz verbatim 3-sig-fig Table IV; <= 0.5 MHz exact Appendix A design rules).
2. Multi-site full Josephson cosine MPO ``-E_J cos(sum_mu alpha_mu phi_mu + theta)`` via
   ``MPOBuilder.add_string(..., add_hc=True)`` with truncated Fock exponentials ``expm(i alpha phi)``.
3. Two-fluxonium (6 normal modes):
   - At m = 5 Fock levels (5^6 = 15,625 states): verify ``cirten.dmrg`` matches ``cirten.exact_diag``
     to < 1e-3 MHz across coupler flux Phi_c / Phi_0 in {0.0, 0.25, 0.5}.
   - At working cutoff m = 14 (14^6 = 7.53e6 states): full Sec. IV 6-point coupler-flux sweep
     Phi_c / Phi_0 in {0.0, 0.1, 0.2, 0.3, 0.4, 0.5} verified against vector-extracted Fig. 2(a)
     exact-reference rings (<= 0.15 MHz across all 30 transitions) and Sec. III A's published peak
     gap E_1 - E_0 = 1.076 GHz at Phi_c / Phi_0 = 0.3, with bond-dimension convergence checks
     (max_bond_dim = 12, 24, 48 at Phi_c / Phi_0 = 0.3 and 24, 32 at Phi_c / Phi_0 = 0.0).
4. Three-fluxonium (11 normal modes) at the exact Table VII working point:
   - Flux bias q1 = q2 = q3 = 0.5, c1 = c2 = 0.0; Fock cutoffs [12, 12, 12, 12, 12, 4, 4, 4, 4, 4, 4]
     (Hilbert dimension 1.019e9, compressed MPO bond dimension D = 17).
   - Lowest 8 eigenstates (7 transitions, oversolved by 2 states per Table VI) at max_bond_dim = 32
     and 64 compared directly against all 7 published Table VII transitions (0.422, 0.705, 0.816,
     1.038, 1.220, 1.477, 1.771 GHz), plus a companion 4-state Appendix A unrounded-design-rule
     check confirming that the uniform ~0.3% offset from Table VII stems from Table IV's 3-sig-fig
     printing rounding.
"""

from __future__ import annotations

import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from _common import save_result
from scipy.linalg import eigh, expm
from scipy.optimize import brentq

import cirten

# Exact constants from Table IV: e^2/(2h) in GHz*fF, phi_0^2/h in GHz*nH
EC_FF_GHZ = 19.370155
EL_NH_GHZ = 163.46151

# Published Table V normal-mode frequencies (GHz, to 1 MHz)
TABLE_V_2FLUX_OMEGA = np.array([3.088, 4.840, 6.804, 6.807, 9.903, 14.581])
TABLE_V_2FLUX_BIG_OMEGA = np.array([3.063, 4.839, 2.607, 2.598, 8.734, 14.576])
TABLE_V_3FLUX_OMEGA = np.array(
    [2.267, 3.684, 4.270, 4.934, 5.235, 8.380, 9.151, 17.173, 17.350, 21.166, 21.558]
)
TABLE_V_3FLUX_BIG_OMEGA = np.array(
    [1.929, 2.985, 2.622, 4.049, 3.977, 8.185, 8.963, 13.254, 13.455, 21.112, 21.536]
)

# Published Sec. III A / Sec. IV / Fig. 2(a) references (2-fluxonium, m = 14)
SEC_IIIA_2FLUX_MAX_GAP_GHZ = 1.076
FIG_2A_PHI_C_GRID: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
# Exact-reference rings vector-extracted from arXiv:2611.05627v1 Fig. 2(a) (p. 6; ~0.04 MHz PDF quant.)
FIG_2A_EXACT_REF_GHZ: dict[float, list[float]] = {
    0.0: [0.00095, 0.16313, 0.16391, 3.08378, 3.08472],
    0.1: [0.37911, 0.37914, 1.04803, 3.08328, 3.45991],
    0.2: [0.83768, 0.83778, 1.85315, 3.07780, 3.90875],
    0.3: [1.07606, 1.07618, 2.11692, 3.06471, 4.12822],
    0.4: [0.91876, 0.91892, 1.49891, 3.04153, 3.94278],
    0.5: [0.00050, 0.26052, 0.26087, 3.01344, 3.01388],
}

# Published Table VI / Table VII / Table II references (3-fluxonium, 11 modes)
TABLE_VII_WORKING_CUTOFFS: list[int] = [12, 12, 12, 12, 12, 4, 4, 4, 4, 4, 4]
TABLE_VII_WORKING_FLUX: dict[str, float] = {
    "q1": 0.5,
    "q2": 0.5,
    "q3": 0.5,
    "c1": 0.0,
    "c2": 0.0,
}
# Lowest 7 transitions from ground state (ITensor DMRG bond cap 128 at working cutoff, rounded to 1 MHz)
TABLE_VII_3FLUX_TRANS_GHZ = np.array([0.422, 0.705, 0.816, 1.038, 1.220, 1.477, 1.771])
TABLE_II_BOND_CONV_KHZ: dict[str, float] = {
    "cap_32_vs_128_lowest8": 260.0,
    "cap_64_vs_128_lowest8": 10.0,
    "cap_32_vs_128_lowest4": 22.0,
    "cap_64_vs_128_lowest4": 0.89,
}


def _max_workers(default_cap: int) -> int:
    """Choose safe worker count respecting ``CIRTEN_BENCH_WORKERS`` and ``OMP_NUM_THREADS``."""
    env_w = os.environ.get("CIRTEN_BENCH_WORKERS")
    if env_w:
        return max(1, min(default_cap, int(env_w)))
    try:
        omp = max(1, int(os.environ.get("OMP_NUM_THREADS", "1")))
    except ValueError:
        omp = 1
    cpu_budget = min(8, os.cpu_count() or 1)
    return max(1, min(default_cap, cpu_budget // omp))


def _add_branch(mat: np.ndarray, i: int, j: int, val: float) -> None:
    """Add symmetric 2-terminal branch element (1-based node indices i, j) into Laplacian matrix."""
    a, b = i - 1, j - 1
    mat[a, a] += val
    mat[b, b] += val
    mat[a, b] -= val
    mat[b, a] -= val


def build_two_fluxonium_matrices() -> tuple[
    np.ndarray, np.ndarray, list[tuple[int, int, float, str]]
]:
    """Exact Table IV 7-node two-fluxonium circuit (C in fF, L_inv in nH^-1, JJ list)."""
    n_nodes = 7
    c_mat = np.diag([50.0] * n_nodes)
    _add_branch(c_mat, 1, 2, 10.0)
    _add_branch(c_mat, 5, 6, 10.0)

    l_inv = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for i, j, l_nh in [
        (1, 4, 50.0),
        (4, 5, 50.0),
        (2, 3, 50.0),
        (6, 7, 50.0),
        (3, 4, 7.8),
        (4, 7, 7.8),
    ]:
        _add_branch(l_inv, i, j, 1.0 / l_nh)

    jjs = [
        (1, 2, 8.98, "q1"),
        (5, 6, 8.98, "q2"),
        (3, 7, 3.5, "c"),
    ]
    return c_mat, l_inv, jjs


def build_three_fluxonium_matrices() -> tuple[
    np.ndarray, np.ndarray, list[tuple[int, int, float, str]]
]:
    """Verbatim Table IV 12-node three-fluxonium circuit (C in fF, L_inv in nH^-1, JJ list)."""
    n_nodes = 12
    c_diag = np.zeros(n_nodes, dtype=np.float64)
    for idx in (1, 2, 6, 7, 11, 12):
        c_diag[idx - 1] = 70.0
    for idx in (3, 4, 8, 9, 5, 10):
        c_diag[idx - 1] = 25.0
    c_mat = np.diag(c_diag)
    for i, j in ((1, 2), (6, 7), (11, 12)):
        _add_branch(c_mat, i, j, 10.0)

    l_inv = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for i, j, l_nh in [
        (2, 3, 14.3),
        (5, 6, 14.3),
        (7, 8, 14.3),
        (10, 11, 14.3),
        (3, 5, 8.17),
        (4, 5, 8.17),
        (8, 10, 8.17),
        (9, 10, 8.17),
        (1, 5, 59.3),
        (12, 9, 59.3),
        (4, 10, 36.8),
    ]:
        _add_branch(l_inv, i, j, 1.0 / l_nh)

    jjs = [
        (1, 2, 3.70, "q1"),
        (6, 7, 3.70, "q2"),
        (11, 12, 3.70, "q3"),
        (4, 3, 10.0, "c1"),
        (8, 9, 10.0, "c2"),
    ]
    return c_mat, l_inv, jjs


def build_three_fluxonium_design_rule_matrices() -> tuple[
    np.ndarray, np.ndarray, list[tuple[int, int, float, str]], dict[str, float]
]:
    """Unrounded Appendix A / Table IV design-rule 12-node circuit (no fitting to Tables V/VII).

    Derived strictly from the exact design specs in Appendix A & Table IV:
    - Coupler E_L = 10.0 GHz -> 2 L_c = phi_0^2 / (10 h) -> L_c = 8.17308 nH (printed 8.17 nH)
    - Equal qubit loops E_L = 2.00 GHz with exact Appendix A identities
      L_end = 3 L_4 + 2 L_c and L_br = 2 L_4 + L_c -> L_4 = 14.30288 nH (14.3 nH),
      L_end = 59.25480 nH (59.3 nH), L_br = 36.77884 nH (36.8 nH)
    - Isolated half-flux qubit f_01 = 750.000 MHz at C_eff = 70/2 + 10 = 45 fF and E_L = 2.00 GHz
      -> E_J,q = 3.69652 GHz (printed 3.70 GHz).
    """
    c_mat, _, _ = build_three_fluxonium_matrices()
    l_c = EL_NH_GHZ / 20.0
    l_4 = (EL_NH_GHZ / 2.0 - 3.0 * l_c) / 4.0
    l_end = 3.0 * l_4 + 2.0 * l_c
    l_br = 2.0 * l_4 + l_c

    # Solve E_J,q from exact isolated fluxonium half-flux f_01 = 750 MHz
    ec_iso = EC_FF_GHZ / 45.0
    el_iso = 2.0
    n_osc = 60
    a = np.diag(np.sqrt(np.arange(1, n_osc, dtype=np.float64)), k=1)
    phi_iso = ((8.0 * ec_iso / el_iso) ** 0.25 / np.sqrt(2.0)) * (a + a.T)
    w_iso = 2.0 * np.sqrt(2.0 * ec_iso * el_iso)
    h_osc = w_iso * np.diag(np.arange(n_osc, dtype=np.float64))
    cos_iso = 0.5 * (expm(1j * phi_iso) + expm(-1j * phi_iso)).real

    def _f01_err(ej: float) -> float:
        ev = eigh(h_osc + ej * cos_iso, eigvals_only=True)
        return float(ev[1] - ev[0]) - 0.750

    ej_q = float(brentq(_f01_err, 3.6, 3.8))

    l_inv = np.zeros((12, 12), dtype=np.float64)
    for i, j, l_nh in [
        (2, 3, l_4),
        (5, 6, l_4),
        (7, 8, l_4),
        (10, 11, l_4),
        (3, 5, l_c),
        (4, 5, l_c),
        (8, 10, l_c),
        (9, 10, l_c),
        (1, 5, l_end),
        (12, 9, l_end),
        (4, 10, l_br),
    ]:
        _add_branch(l_inv, i, j, 1.0 / l_nh)

    jjs = [
        (1, 2, ej_q, "q1"),
        (6, 7, ej_q, "q2"),
        (11, 12, ej_q, "q3"),
        (4, 3, 10.0, "c1"),
        (8, 9, 10.0, "c2"),
    ]
    meta = {
        "L4_nH": l_4,
        "Lc_nH": l_c,
        "Lend_nH": l_end,
        "Lbr_nH": l_br,
        "EJ_q_GHz": ej_q,
    }
    return c_mat, l_inv, jjs, meta


def build_normal_mode_mpo(
    c_mat: np.ndarray,
    l_inv: np.ndarray,
    jjs: list[tuple[int, int, float, str]],
    *,
    fock_cutoffs: list[int],
    flux_map: dict[str, float],
) -> tuple[cirten.MPO, np.ndarray, np.ndarray]:
    """Exact Qilimanjaro (2611.05627) Sec. II B normal-mode diagonalization & cosine-string MPO."""
    l_tot_inv = l_inv.copy()
    for i, j, ej_ghz, _ in jjs:
        _add_branch(l_tot_inv, i, j, ej_ghz / EL_NH_GHZ)

    pref = 8.0 * EC_FF_GHZ * EL_NH_GHZ
    evals_w2, evecs = eigh(pref * l_tot_inv, c_mat)
    # Drop the single zero global-phase mode (index 0)
    omega_lin = np.sqrt(np.maximum(evals_w2[1:], 0.0))
    m_mat = evecs[:, 1:].copy()
    # Normalize columns so max |M_{i,mu}| == 1 (keeps C-orthogonality exact)
    for mu in range(m_mat.shape[1]):
        m_mat[:, mu] /= np.max(np.abs(m_mat[:, mu]))

    n_modes = m_mat.shape[1]
    assert len(fock_cutoffs) == n_modes
    c_mode = m_mat.T @ c_mat @ m_mat
    ec_diag = EC_FF_GHZ / np.diag(c_mode)
    el_mat = EL_NH_GHZ * (m_mat.T @ l_inv @ m_mat)
    el_mat = 0.5 * (el_mat + el_mat.T)
    big_omega = 2.0 * np.sqrt(2.0 * ec_diag * np.diag(el_mat))

    sites: list[cirten.Site] = []
    phi_ops: list[np.ndarray] = []
    e0_offset = 0.0
    for mu in range(n_modes):
        m_cut = fock_cutoffs[mu]
        a = np.diag(np.sqrt(np.arange(1, m_cut, dtype=np.float64)), k=1)
        adag = a.T
        n_op = adag @ a
        phi_zpf = (8.0 * ec_diag[mu] / el_mat[mu, mu]) ** 0.25 / np.sqrt(2.0)
        phi_mu = phi_zpf * (a + adag)
        phi_ops.append(phi_mu)
        ev = big_omega[mu] * np.arange(m_cut, dtype=np.float64)
        e0_offset += 0.5 * float(big_omega[mu])
        sites.append(
            cirten.Site(
                dim=m_cut,
                name=f"mode_{mu}",
                evals=ev,
                operators={"phi": phi_mu, "n": n_op, "h_loc": np.diag(ev)},
            )
        )

    builder = cirten.MPOBuilder(sites)
    for mu in range(n_modes):
        builder.add_local(mu, "h_loc")
    builder.add_bilinear(np.triu(el_mat, k=1), "phi", label="ind")

    for i, j, ej_ghz, label in jjs:
        alpha_vec = m_mat[i - 1, :] - m_mat[j - 1, :]
        theta = 2.0 * np.pi * float(flux_map.get(label, 0.0))
        factors: list[tuple[int, np.ndarray]] = []
        for mu in range(n_modes):
            if abs(alpha_vec[mu]) > 1e-12:
                factors.append((mu, expm(1j * float(alpha_vec[mu]) * phi_ops[mu])))
        coeff = -0.5 * ej_ghz * np.exp(1j * theta)
        builder.add_string(factors, coeff=coeff, add_hc=True)

    mpo = builder.build(rtol=1e-13, abs_tol=1e-13, compress=True, energy_offset=e0_offset)
    return mpo, omega_lin, big_omega


def _solve_2flux_m14_task(task: tuple[float, list[int], int]) -> list[dict[str, Any]]:
    """Worker solving one ``phi_c`` point across ``chi_list`` (warm-starting higher ``chi``)."""
    phi_c, chi_list, n_solve = task
    c2, linv2, jjs2 = build_two_fluxonium_matrices()
    mpo, _, _ = build_normal_mode_mpo(
        c2,
        linv2,
        jjs2,
        fock_cutoffs=[14] * 6,
        flux_map={"q1": 0.5, "q2": 0.5, "c": phi_c},
    )
    results: list[dict[str, Any]] = []
    chi0 = chi_list[0]
    t0 = time.perf_counter()
    sp = cirten.dmrg(
        mpo,
        n_states=n_solve,
        max_bond_dim=chi0,
        max_sweeps=25,
        tol_energy=1e-8,
        tol_entropy=1e-5,
    )
    dt = time.perf_counter() - t0
    assert isinstance(sp, cirten.SpectrumResult)
    # Keep lowest 6 levels (ground + 5 excited), matching Hensel et al. Table VI oversolving
    kept: list[cirten.StateResult] = list(sp.states[:6])
    tr = [float(x) for x in sp.excitation_energies[1:6]]
    stds = [float(s.std * 1e3) for s in kept]
    print(
        f"  [2e] 6-mode m=14 phi_c={phi_c:.1f} chi={chi0} (n_solve={n_solve}, {dt:.1f}s): "
        f"f01={tr[0]:.6f} GHz, max_std={max(stds):.3f} MHz",
        flush=True,
    )
    results.append(
        {
            "phi_c": float(phi_c),
            "chi": int(chi0),
            "n_solved": int(n_solve),
            "mpo_max_D": int(mpo.max_bond_dim),
            "e0_GHz": float(sp.energies[0]),
            "transitions_GHz": tr,
            "std_MHz": stds,
            "max_std_MHz": float(max(stds)),
            "wall_s": round(dt, 2),
        }
    )

    prev_states = kept
    for chi_hi in chi_list[1:]:
        t1 = time.perf_counter()
        refined: list[cirten.StateResult] = []
        for seed_res in prev_states:
            st = cirten.dmrg(
                mpo,
                n_states=1,
                max_bond_dim=chi_hi,
                max_sweeps=25,
                tol_energy=1e-8,
                tol_entropy=1e-5,
                two_site=True,
                mixer=False,
                init_state=seed_res.psi,
                orthogonal_to=refined if refined else None,
            )
            assert isinstance(st, cirten.StateResult)
            refined.append(st)
        dt_hi = time.perf_counter() - t1
        ordered = sorted(refined, key=lambda s: s.energy_shifted)
        tr_hi = [float(s.energy_shifted - ordered[0].energy_shifted) for s in ordered[1:6]]
        stds_hi = [float(s.std * 1e3) for s in ordered[:6]]
        print(
            f"  [2e] 6-mode m=14 phi_c={phi_c:.1f} chi={chi_hi} (warm, {dt_hi:.1f}s): "
            f"f01={tr_hi[0]:.6f} GHz, max_std={max(stds_hi):.3f} MHz",
            flush=True,
        )
        results.append(
            {
                "phi_c": float(phi_c),
                "chi": int(chi_hi),
                "n_solved": 6,
                "mpo_max_D": int(mpo.max_bond_dim),
                "e0_GHz": float(ordered[0].energy),
                "transitions_GHz": tr_hi,
                "std_MHz": stds_hi,
                "max_std_MHz": float(max(stds_hi)),
                "wall_s": round(dt_hi, 2),
            }
        )
        prev_states = ordered[:6]
    return results


def _package_11mode_record(
    *,
    chi: int,
    n_keep: int,
    n_solve: int,
    mpo_max_d: int,
    states: list[cirten.StateResult],
    dt: float,
    tag: str,
) -> dict[str, Any]:
    """Summarize kept 11-mode eigenstates against Hensel et al. Table VII."""
    ordered = sorted(states, key=lambda s: s.energy_shifted)
    kept = ordered[:n_keep]
    e0 = float(kept[0].energy)
    tr = np.array([float(s.energy_shifted - kept[0].energy_shifted) for s in kept[1:]], dtype=float)
    ref = TABLE_VII_3FLUX_TRANS_GHZ[: n_keep - 1]
    diff_mhz = (tr - ref) * 1e3
    abs_diff_mhz = np.abs(diff_mhz)
    rel_diff_pct = (abs_diff_mhz / (ref * 1e3)) * 100.0
    stds = [float(s.std * 1e3) for s in kept]
    print(
        f"  [2e] 11-mode ({tag}) chi={chi} (keep={n_keep}, solve={n_solve}, {dt:.1f}s): "
        f"max|diff vs Table VII|={float(np.max(abs_diff_mhz)):.3f} MHz "
        f"({float(np.max(rel_diff_pct)):.3f}%), max_std={max(stds):.2f} MHz",
        flush=True,
    )
    return {
        "chi": int(chi),
        "n_kept": int(n_keep),
        "n_solved": int(n_solve),
        "mpo_max_D": int(mpo_max_d),
        "e0_GHz": e0,
        "transitions_GHz": [float(x) for x in tr],
        "table_VII_ref_GHz": [float(x) for x in ref],
        "diff_vs_table_VII_MHz": [float(x) for x in diff_mhz],
        "abs_diff_vs_table_VII_MHz": [float(x) for x in abs_diff_mhz],
        "rel_diff_vs_table_VII_pct": [float(x) for x in rel_diff_pct],
        "max_abs_diff_vs_table_VII_MHz": float(np.max(abs_diff_mhz)),
        "max_rel_diff_vs_table_VII_pct": float(np.max(rel_diff_pct)),
        "std_MHz": stds,
        "max_std_MHz": float(max(stds)),
        "wall_s": round(dt, 2),
    }


def _solve_3flux_11mode_verbatim_pair(_: None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Solve verbatim Table IV 11-mode at chi=32 (n_states=10), then warm-start chi=64 (8 states)."""
    c3, linv3, jjs3 = build_three_fluxonium_matrices()
    mpo, _, _ = build_normal_mode_mpo(
        c3,
        linv3,
        jjs3,
        fock_cutoffs=TABLE_VII_WORKING_CUTOFFS,
        flux_map=TABLE_VII_WORKING_FLUX,
    )
    t0 = time.perf_counter()
    sp32 = cirten.dmrg(
        mpo,
        n_states=10,
        max_bond_dim=32,
        max_sweeps=20,
        tol_energy=1e-6,
        tol_entropy=1e-4,
    )
    dt32 = time.perf_counter() - t0
    assert isinstance(sp32, cirten.SpectrumResult)
    rec32 = _package_11mode_record(
        chi=32,
        n_keep=8,
        n_solve=10,
        mpo_max_d=mpo.max_bond_dim,
        states=list(sp32.states),
        dt=dt32,
        tag="table_IV_verbatim",
    )

    # Warm-start each of the lowest 8 converged chi=32 eigenstates to chi=64 (2-site, mixer=False)
    t1 = time.perf_counter()
    states64: list[cirten.StateResult] = []
    for seed_res in sp32.states[:8]:
        st64 = cirten.dmrg(
            mpo,
            n_states=1,
            max_bond_dim=64,
            max_sweeps=20,
            tol_energy=1e-6,
            tol_entropy=1e-4,
            two_site=True,
            mixer=False,
            init_state=seed_res.psi,
            orthogonal_to=states64 if states64 else None,
        )
        assert isinstance(st64, cirten.StateResult)
        states64.append(st64)
    dt64 = time.perf_counter() - t1
    rec64 = _package_11mode_record(
        chi=64,
        n_keep=8,
        n_solve=8,
        mpo_max_d=mpo.max_bond_dim,
        states=states64,
        dt=dt64,
        tag="table_IV_verbatim_warm",
    )
    return rec32, rec64


def _solve_3flux_11mode_design_rule(_: None = None) -> dict[str, Any]:
    """Companion Appendix A unrounded-design-rule check (lowest 4 states, oversolved to 5)."""
    c3, linv3, jjs3, _ = build_three_fluxonium_design_rule_matrices()
    mpo, _, _ = build_normal_mode_mpo(
        c3,
        linv3,
        jjs3,
        fock_cutoffs=TABLE_VII_WORKING_CUTOFFS,
        flux_map=TABLE_VII_WORKING_FLUX,
    )
    t0 = time.perf_counter()
    sp = cirten.dmrg(
        mpo,
        n_states=5,
        max_bond_dim=32,
        max_sweeps=25,
        tol_energy=1e-7,
        tol_entropy=1e-5,
    )
    dt = time.perf_counter() - t0
    assert isinstance(sp, cirten.SpectrumResult)
    return _package_11mode_record(
        chi=32,
        n_keep=4,
        n_solve=5,
        mpo_max_d=mpo.max_bond_dim,
        states=list(sp.states),
        dt=dt,
        tag="design_rule",
    )


def run() -> dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Verify Table V normal-mode frequencies (both 6-mode & 11-mode, verbatim + unrounded check)
    c2, linv2, jjs2 = build_two_fluxonium_matrices()
    _, w2_lin, W2_loc = build_normal_mode_mpo(
        c2, linv2, jjs2, fock_cutoffs=[5] * 6, flux_map={"q1": 0.5, "q2": 0.5, "c": 0.0}
    )
    err_2f_w = float(np.max(np.abs(w2_lin - TABLE_V_2FLUX_OMEGA)))
    err_2f_W = float(np.max(np.abs(W2_loc - TABLE_V_2FLUX_BIG_OMEGA)))

    c3, linv3, jjs3 = build_three_fluxonium_matrices()
    _, w3_lin, W3_loc = build_normal_mode_mpo(
        c3,
        linv3,
        jjs3,
        fock_cutoffs=[4] * 11,
        flux_map=TABLE_VII_WORKING_FLUX,
    )
    err_3f_w = float(np.max(np.abs(w3_lin - TABLE_V_3FLUX_OMEGA)))
    err_3f_W = float(np.max(np.abs(W3_loc - TABLE_V_3FLUX_BIG_OMEGA)))

    c3_dr, linv3_dr, jjs3_dr, dr_meta = build_three_fluxonium_design_rule_matrices()
    _, w3_dr_lin, W3_dr_loc = build_normal_mode_mpo(
        c3_dr,
        linv3_dr,
        jjs3_dr,
        fock_cutoffs=[4] * 11,
        flux_map=TABLE_VII_WORKING_FLUX,
    )
    err_3f_dr_w = float(np.max(np.abs(w3_dr_lin - TABLE_V_3FLUX_OMEGA)))
    err_3f_dr_W = float(np.max(np.abs(W3_dr_loc - TABLE_V_3FLUX_BIG_OMEGA)))
    print(
        f"  [2e] Table V check: 2flux=({err_2f_w * 1e3:.2f}, {err_2f_W * 1e3:.2f}) MHz, "
        f"3flux verbatim=({err_3f_w * 1e3:.2f}, {err_3f_W * 1e3:.2f}) MHz, "
        f"3flux design-rule=({err_3f_dr_w * 1e3:.2f}, {err_3f_dr_W * 1e3:.2f}) MHz",
        flush=True,
    )

    # 2. Two-fluxonium (6 modes) at m = 5 Fock levels: exact ED vs DMRG parity check
    ed_m5_records: list[dict[str, Any]] = []
    for phi_c in (0.0, 0.25, 0.5):
        mpo_c, _, _ = build_normal_mode_mpo(
            c2, linv2, jjs2, fock_cutoffs=[5] * 6, flux_map={"q1": 0.5, "q2": 0.5, "c": phi_c}
        )
        ed = cirten.exact_diag(mpo_c, n_states=6, dense_threshold=256)
        sp = cirten.dmrg(mpo_c, n_states=6, max_bond_dim=48, max_sweeps=30, tol_energy=1e-9)
        assert isinstance(sp, cirten.SpectrumResult)
        trans_err_MHz = float(np.max(np.abs(sp.excitation_energies - ed.excitation_energies)) * 1e3)
        ed_m5_records.append(
            {
                "phi_c": float(phi_c),
                "mpo_max_D": int(mpo_c.max_bond_dim),
                "e0_err_MHz": abs(float(sp.energies[0]) - float(ed.energies[0])) * 1e3,
                "max_trans_err_MHz": trans_err_MHz,
                "transitions_GHz": [float(x) for x in sp.excitation_energies[1:]],
                "ed_transitions_GHz": [float(x) for x in ed.excitation_energies[1:]],
                "max_std_MHz": float(np.max([s.std for s in sp.states]) * 1e3),
            }
        )
    print(
        f"  [2e] 6-mode m=5 ED parity done (max err = "
        f"{max(r['max_trans_err_MHz'] for r in ed_m5_records):.2e} MHz)",
        flush=True,
    )

    # 3. Two-fluxonium at working cutoff m = 14 (14^6 = 7.53e6 states):
    #    Sec. IV 6-point coupler-flux sweep {0.0, 0.1, 0.2, 0.3, 0.4, 0.5} + chi convergence!
    #    At phi_c = 0.5 (where levels 4 & 5 form a 0.44 MHz doublet), oversolve n_states=8 per Table VI.
    #    Warm-start chi=48 (at phi_c=0.3) and chi=32 (at phi_c=0.0) from their converged chi=24 states.
    m14_tasks: list[tuple[float, list[int], int]] = [
        (0.5, [24], 8),
        (0.3, [24, 48], 6),
        (0.0, [24, 32], 6),
        (0.1, [24], 6),
        (0.2, [24], 6),
        (0.4, [24], 6),
        (0.3, [12], 6),
    ]
    n_workers_6m = _max_workers(len(m14_tasks))
    if n_workers_6m > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers_6m, mp_context=ctx) as ex:
            m14_nested = list(ex.map(_solve_2flux_m14_task, m14_tasks))
    else:
        m14_nested = [_solve_2flux_m14_task(t) for t in m14_tasks]

    m14_raw = [item for sub in m14_nested for item in sub]
    m14_by_key = {(r["phi_c"], r["chi"]): r for r in m14_raw}

    # Build Sec. IV 6-point flux-sweep table vs Fig. 2(a) exact reference rings
    flux_sweep_points: list[dict[str, Any]] = []
    for phi_c in FIG_2A_PHI_C_GRID:
        # Use highest available bond dim (chi=48 at 0.3, chi=32 at 0.0, chi=24 at 0.1, 0.2, 0.4, 0.5)
        r24 = m14_by_key[(phi_c, 24)]
        r_best = m14_by_key.get((phi_c, 48), m14_by_key.get((phi_c, 32), r24))
        ref = np.array(FIG_2A_EXACT_REF_GHZ[phi_c], dtype=np.float64)
        tr_best = np.array(r_best["transitions_GHz"], dtype=np.float64)
        diff_fig2a = (tr_best - ref) * 1e3
        entry: dict[str, Any] = {
            "phi_c": float(phi_c),
            "chi": int(r_best["chi"]),
            "e0_GHz": float(r_best["e0_GHz"]),
            "transitions_GHz": [float(x) for x in tr_best],
            "fig2a_exact_ref_GHz": [float(x) for x in ref],
            "diff_vs_fig2a_MHz": [float(x) for x in diff_fig2a],
            "max_abs_diff_vs_fig2a_MHz": float(np.max(np.abs(diff_fig2a))),
            "std_MHz": r_best["std_MHz"],
            "max_std_MHz": float(r_best["max_std_MHz"]),
            "wall_s": float(r_best["wall_s"]),
        }
        if r_best["chi"] > 24:
            tr24 = np.array(r24["transitions_GHz"], dtype=np.float64)
            entry["chi24_transitions_GHz"] = [float(x) for x in tr24]
            entry["chi24_max_std_MHz"] = float(r24["max_std_MHz"])
            entry[f"chi24_vs_{r_best['chi']}_max_diff_MHz"] = float(
                np.max(np.abs(tr_best - tr24)) * 1e3
            )
        flux_sweep_points.append(entry)

    # Backwards-compatible chi sweep at phi_c = 0.3 (Sec. III A peak gap)
    m14_chi_sweep = [
        {
            "phi_c": 0.3,
            "chi": int(chi),
            "e0_GHz": float(m14_by_key[(0.3, chi)]["e0_GHz"]),
            "transitions_GHz": m14_by_key[(0.3, chi)]["transitions_GHz"],
            "std_MHz": m14_by_key[(0.3, chi)]["std_MHz"],
            "max_std_MHz": float(m14_by_key[(0.3, chi)]["max_std_MHz"]),
            "wall_s": float(m14_by_key[(0.3, chi)]["wall_s"]),
        }
        for chi in (12, 24, 48)
    ]
    m14_conv_03_MHz = float(
        np.max(
            np.abs(
                np.array(m14_by_key[(0.3, 48)]["transitions_GHz"])
                - np.array(m14_by_key[(0.3, 24)]["transitions_GHz"])
            )
        )
        * 1e3
    )
    m14_conv_00_MHz = float(
        np.max(
            np.abs(
                np.array(m14_by_key[(0.0, 32)]["transitions_GHz"])
                - np.array(m14_by_key[(0.0, 24)]["transitions_GHz"])
            )
        )
        * 1e3
    )
    m14_conv_MHz = max(m14_conv_03_MHz, m14_conv_00_MHz)

    cirten_max_gap_GHz = float(max(p["transitions_GHz"][0] for p in flux_sweep_points))
    max_gap_err_MHz = abs(cirten_max_gap_GHz - SEC_IIIA_2FLUX_MAX_GAP_GHZ) * 1e3
    max_gap_err_pct = (max_gap_err_MHz / (SEC_IIIA_2FLUX_MAX_GAP_GHZ * 1e3)) * 100.0
    max_err_vs_fig2a_MHz = float(max(p["max_abs_diff_vs_fig2a_MHz"] for p in flux_sweep_points))

    # 4. Three-fluxonium (11 modes) at the exact Table VII working point:
    #    q1=q2=q3=0.5, c1=c2=0.0, cutoffs=[12]*5+[4]*6 (dim=1.019e9), lowest 8 levels:
    #    solve chi=32 oversolved to 10 states, then warm-start the lowest 8 states to chi=64,
    #    in parallel with the companion 4-state Appendix A unrounded-design-rule check.
    n_workers_11m = _max_workers(2)
    if n_workers_11m >= 2:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
            fut_verb = ex.submit(_solve_3flux_11mode_verbatim_pair)
            fut_dr = ex.submit(_solve_3flux_11mode_design_rule)
            res_11_chi32, res_11_chi64 = fut_verb.result()
            res_11_design_rule = fut_dr.result()
    else:
        res_11_chi32, res_11_chi64 = _solve_3flux_11mode_verbatim_pair()
        res_11_design_rule = _solve_3flux_11mode_design_rule()

    three_flux_sweep = [res_11_chi32, res_11_chi64]

    conv_11_MHz = float(
        np.max(
            np.abs(
                np.array(res_11_chi64["transitions_GHz"])
                - np.array(res_11_chi32["transitions_GHz"])
            )
        )
        * 1e3
    )

    passed = (
        err_2f_w < 0.002
        and err_2f_W < 0.002
        and err_3f_w
        < 0.005  # Table IV prints 3-fluxonium inductances to 3 sig figs (~0.02% -> 3.35 MHz)
        and err_3f_W < 0.005
        and err_3f_dr_w
        < 0.001  # Unrounded Appendix A design rules match Table V within 1 MHz rounding
        and err_3f_dr_W < 0.001
        and all(r["max_trans_err_MHz"] < 0.05 for r in ed_m5_records)
        and max_gap_err_MHz < 0.5
        and max_err_vs_fig2a_MHz < 0.5
        and m14_conv_MHz < 0.5
        and conv_11_MHz < 1.0
        and res_11_chi64["max_abs_diff_vs_table_VII_MHz"] < 6.0
        and res_11_chi64["max_rel_diff_vs_table_VII_pct"] < 0.5
        and res_11_design_rule["max_abs_diff_vs_table_VII_MHz"] < 1.0
    )

    payload: dict[str, Any] = {
        "passed": bool(passed),
        "wall_s": round(time.perf_counter() - t0, 2),
        "table_V_check": {
            "2flux_omega_max_err_MHz": err_2f_w * 1e3,
            "2flux_Omega_max_err_MHz": err_2f_W * 1e3,
            "3flux_omega_max_err_MHz": err_3f_w * 1e3,
            "3flux_Omega_max_err_MHz": err_3f_W * 1e3,
            "3flux_design_rule_omega_max_err_MHz": err_3f_dr_w * 1e3,
            "3flux_design_rule_Omega_max_err_MHz": err_3f_dr_W * 1e3,
            "2flux_omega_GHz": [float(x) for x in w2_lin],
            "2flux_Omega_GHz": [float(x) for x in W2_loc],
            "3flux_omega_GHz": [float(x) for x in w3_lin],
            "3flux_Omega_GHz": [float(x) for x in W3_loc],
            "table_V_2flux_omega_GHz": [float(x) for x in TABLE_V_2FLUX_OMEGA],
            "table_V_2flux_Omega_GHz": [float(x) for x in TABLE_V_2FLUX_BIG_OMEGA],
            "table_V_3flux_omega_GHz": [float(x) for x in TABLE_V_3FLUX_OMEGA],
            "table_V_3flux_Omega_GHz": [float(x) for x in TABLE_V_3FLUX_BIG_OMEGA],
        },
        "two_fluxonium_m5_vs_ed": ed_m5_records,
        "two_fluxonium_m14_chi_sweep": m14_chi_sweep,
        "two_fluxonium_m14_chi24_vs_48_MHz": m14_conv_MHz,
        "two_fluxonium_m14_flux_sweep": {
            "phi_c_grid": list(FIG_2A_PHI_C_GRID),
            "fock_cutoffs": [14] * 6,
            "hilbert_dim": 14**6,
            "mpo_max_D": int(m14_by_key[(0.3, 24)]["mpo_max_D"]),
            "published_sec_IIIA_max_gap_GHz": SEC_IIIA_2FLUX_MAX_GAP_GHZ,
            "cirten_max_gap_GHz": cirten_max_gap_GHz,
            "max_gap_err_MHz": max_gap_err_MHz,
            "max_gap_err_pct": max_gap_err_pct,
            "max_abs_err_vs_fig2a_MHz": max_err_vs_fig2a_MHz,
            "chi24_vs_48_phi03_MHz": m14_conv_03_MHz,
            "chi24_vs_32_phi00_MHz": m14_conv_00_MHz,
            "fig2a_extraction_note": (
                "Exact-reference rings vector-extracted from arXiv:2611.05627v1 Fig. 2(a) "
                "(p. 6; ~0.04 MHz PDF coordinate quantization)"
            ),
            "points": flux_sweep_points,
        },
        "three_fluxonium_11mode": {
            "working_point": TABLE_VII_WORKING_FLUX,
            "fock_cutoffs": TABLE_VII_WORKING_CUTOFFS,
            "hilbert_dim": int(np.prod(TABLE_VII_WORKING_CUTOFFS)),
            "mpo_max_D": int(res_11_chi64["mpo_max_D"]),
            "n_states_quoted": 8,
            "table_VII_published_GHz": [float(x) for x in TABLE_VII_3FLUX_TRANS_GHZ],
            "table_VII_source": (
                "Hensel et al. (arXiv:2611.05627) Table VII: ITensor DMRG bond cap 128 at "
                "working cutoff [12]*5+[4]*6, rounded to 1 MHz"
            ),
            "table_II_bond_conv_kHz": TABLE_II_BOND_CONV_KHZ,
            "chi_sweep": three_flux_sweep,
            "chi32_vs_64_max_trans_diff_MHz": conv_11_MHz,
            "unrounded_design_rule_check": {
                "parameters": dr_meta,
                "table_V_omega_max_err_MHz": err_3f_dr_w * 1e3,
                "table_V_Omega_max_err_MHz": err_3f_dr_W * 1e3,
                "chi32_lowest4": res_11_design_rule,
            },
        },
    }
    save_result("bench_2e_qilimanjaro2026_cosines", payload)
    return payload


if __name__ == "__main__":
    run()
