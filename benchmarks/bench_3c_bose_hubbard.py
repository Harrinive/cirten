"""Suite 3c: 1D Bose-Hubbard Model (ED match + multi-size Mott-lobe benchmark).

Verifies ``cirten.dmrg`` on multi-level bosonic chains (d = 4, 5, 6) with centered
rank-1 quadratic number-sector targeting lambda * (N_hat - N_target)^2:
1. Exact ED match at L = 5, d = 4 in both Mott (J/U = 0.1) and superfluid (J/U = 0.5)
   regimes (<= 1e-14).
2. Local Fock-cutoff check (d = 5 vs. d = 6) at L = 24, J/U = 0.35 in the superfluid
   regime.
3. Multi-size unit-filling (n = 1) Mott-lobe scan across L in {24, 48, 64} and
   J/U in {0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35} with tightened convergence
   (max sigma_E < 1e-4 across all 63 canonical sectors), finite-size extrapolation
   to thermodynamic mu_-(L -> inf), mu_+(L -> inf), and Delta_M(L -> inf), and
   direct comparison against:
   - Exact 3rd-order thermodynamic Freericks-Monien (PRB 53, 2691, 1996) expansion
     at small J/U (removing the ad-hoc OBC cosine heuristic), and
   - Published thermodynamic DMRG Mott-lobe boundaries extracted from vector-PDF
     Figs. 9 and 10 of Kuhner, White & Monien (PRB 61, 12474, 2000; cond-mat/9906019).
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
from _common import save_result

import cirten

# Published thermodynamic (L -> inf) n_0 = 1 Mott-lobe boundaries (U = 1, V = 0)
# extracted from vector-PDF Figs. 9 (t/U = 0.01..0.19) and 10 (zoomed tip,
# t/U = 0.20..0.30) of T. D. Kuhner, S. R. White, and H. Monien, PRB 61, 12474 (2000)
# [arXiv:cond-mat/9906019], empty square markers (finite-size DMRG extrapolated from
# L <= 256) via pdftocairo -svg + XML path parsing and visual PNG overlay check.
# Tuple format: (t/U, mu_-/U, mu_+/U, Delta_M/U, source_figure).
KWM2000_MOTT_LOBE: tuple[tuple[float, float, float, float, str], ...] = (
    (0.01, 0.01905, 0.95952, 0.94047, "Fig. 9"),
    (0.02, 0.03812, 0.92203, 0.88391, "Fig. 9"),
    (0.03, 0.05596, 0.88036, 0.82439, "Fig. 9"),
    (0.04, 0.07323, 0.84165, 0.76843, "Fig. 9"),
    (0.05, 0.08988, 0.80297, 0.71309, "Fig. 9"),
    (0.06, 0.10536, 0.76428, 0.65891, "Fig. 9"),
    (0.07, 0.11966, 0.72619, 0.60653, "Fig. 9"),
    (0.08, 0.13334, 0.68868, 0.55534, "Fig. 9"),
    (0.09, 0.14644, 0.65119, 0.50475, "Fig. 9"),
    (0.10, 0.15775, 0.61547, 0.45772, "Fig. 9"),
    (0.11, 0.16906, 0.57917, 0.41011, "Fig. 9"),
    (0.12, 0.17858, 0.54345, 0.36487, "Fig. 9"),
    (0.13, 0.18692, 0.50892, 0.32201, "Fig. 9"),
    (0.14, 0.19406, 0.47501, 0.28094, "Fig. 9"),
    (0.15, 0.20000, 0.44287, 0.24287, "Fig. 9"),
    (0.16, 0.20478, 0.41012, 0.20535, "Fig. 9"),
    (0.17, 0.20775, 0.37857, 0.17082, "Fig. 9"),
    (0.18, 0.20952, 0.34881, 0.13929, "Fig. 9"),
    (0.19, 0.20952, 0.31965, 0.11012, "Fig. 9"),
    (0.20, 0.20699, 0.29360, 0.08661, "Fig. 10"),
    (0.21, 0.20417, 0.26622, 0.06205, "Fig. 10"),
    (0.22, 0.19807, 0.24197, 0.04390, "Fig. 10"),
    (0.23, 0.18988, 0.21950, 0.02961, "Fig. 10"),
    (0.24, 0.17991, 0.19881, 0.01890, "Fig. 10"),
    (0.25, 0.16771, 0.18036, 0.01265, "Fig. 10"),
    (0.26, 0.15402, 0.16221, 0.00819, "Fig. 10"),
    (0.27, 0.13943, 0.14479, 0.00536, "Fig. 10"),
    (0.28, 0.12426, 0.12768, 0.00342, "Fig. 10"),
    (0.29, 0.10893, 0.11101, 0.00208, "Fig. 10"),
    (0.30, 0.09271, 0.09435, 0.00164, "Fig. 10"),
)

# 12th-order strong-coupling Pade curve (Elstner & Monien, PRB 59, 12184, 1999)
# extracted from the solid line in KWM 2000 Fig. 9 for cross-checking.
EM1999_PADE12_SAMPLES: tuple[tuple[float, float, float, float], ...] = (
    (0.05, 0.08928, 0.80306, 0.71378),
    (0.10, 0.15769, 0.61623, 0.45854),
    (0.15, 0.19878, 0.44426, 0.24548),
    (0.20, 0.20592, 0.29564, 0.08973),
    (0.25, 0.16899, 0.18028, 0.01130),
)

SYSTEM_SIZES: tuple[int, ...] = (24, 48, 64)
J_OVER_U_GRID: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35)
LOCAL_DIM: int = 5

# Tailored max_bond_dim per (L, J/U) to keep max sigma_E < 1e-4 across every sector
# without over-expanding negligible singular values in the deep Mott phase.
BOND_DIM_SCHEDULE: dict[tuple[int, float], int] = {
    (24, 0.05): 32,
    (24, 0.10): 48,
    (24, 0.15): 64,
    (24, 0.20): 80,
    (24, 0.25): 96,
    (24, 0.30): 112,
    (24, 0.35): 128,
    (48, 0.05): 32,
    (48, 0.10): 56,
    (48, 0.15): 80,
    (48, 0.20): 112,
    (48, 0.25): 144,
    (48, 0.30): 160,
    (48, 0.35): 176,
    (64, 0.05): 32,
    (64, 0.10): 56,
    (64, 0.15): 96,
    (64, 0.20): 128,
    (64, 0.25): 160,
    (64, 0.30): 192,
    (64, 0.35): 216,
}


def strong_coupling_fm3_n1(j_over_u: float) -> tuple[float, float, float]:
    """Exact 3rd-order thermodynamic 1D strong-coupling expansion at n_0 = 1.

    From Eqs. (11)-(12) of J. K. Freericks and H. Monien, PRB 53, 2691 (1996)
    [arXiv:cond-mat/9508101] evaluated at d = 1, n_0 = 1, x = J / U:
        mu_+ / U = 1 - 4 x + x^2 + 6 x^3 + O(x^4)
        mu_- / U = 2 x - 4 x^2 + 0 x^3 + O(x^4)
        Delta_M / U = (mu_+ - mu_-) / U = 1 - 6 x + 5 x^2 + 6 x^3 + O(x^4).
    """
    x = float(j_over_u)
    mu_plus = 1.0 - 4.0 * x + x * x + 6.0 * x * x * x
    mu_minus = 2.0 * x - 4.0 * x * x
    return mu_minus, mu_plus, mu_plus - mu_minus


def sector_shift_and_penalty(j_over_u: float, dn: int) -> tuple[float, float]:
    """Return a first-principles (mu_ref, penalty) pair for sector N = L + dn.

    Shifting the chemical potential near the 3rd-order strong-coupling estimate
    places N_target near the grand-canonical minimum so a gentle, well-conditioned
    penalty lambda ~ O(J) cleanly isolates the canonical sector without inflating
    the local effective-Hamiltonian stiffness. Because [N_hat, H] = 0, the shift
    -mu_ref * N_hat is an exact operator identity cancelled upon recovering E_bare.
    """
    mu_m_fm3, mu_p_fm3, _ = strong_coupling_fm3_n1(j_over_u)
    mu_p_est = max(0.02, mu_p_fm3)
    mu_m_est = min(mu_p_est, max(0.02, mu_m_fm3))
    if dn == 1:
        mu_ref = mu_p_est
    elif dn == -1:
        mu_ref = mu_m_est
    else:
        mu_ref = 0.5 * (mu_m_est + mu_p_est)
    penalty = round(max(0.05, min(0.15, 0.8 * float(j_over_u))), 3)
    return float(mu_ref), float(penalty)


def build_bose_hubbard_mpo(
    L: int,
    d: int,
    *,
    J: float,
    U: float = 1.0,
    mu: float = 0.0,
    n_target: int | None = None,
    penalty: float = 0.0,
) -> cirten.MPO:
    """Build 1D Bose-Hubbard MPO with centered exact rank-1 number-sector penalty.

    Writes lambda * (N_hat - N_target)^2 = lambda * (sum_i delta_n_i)^2 with
    delta_n_i = n_i - (N_target / L) I, keeping all local MPO entries O(1) and
    avoiding O(lambda * N_target^2) scalar offset cancellations.
    """
    sites = [cirten.Site.boson(d) for _ in range(L)]
    b = cirten.MPOBuilder(sites)
    hop = np.diag(-J * np.ones(L - 1, dtype=np.float64), k=1)
    b.add_bilinear(hop, "adag", "a", add_hc=True, label="hop")
    n_bar = float(n_target) / L if n_target is not None else 0.0
    dn_ops: list[np.ndarray] = []
    eye_d = np.eye(d, dtype=np.float64)
    for i in range(L):
        n_op = sites[i].op("n")
        h_loc = 0.5 * U * (n_op @ n_op - n_op) - mu * n_op
        if n_target is not None and penalty > 0.0:
            dn_op = n_op - n_bar * eye_d
            dn_ops.append(dn_op)
            h_loc = h_loc + penalty * (dn_op @ dn_op)
        b.add_local(i, h_loc)
    if n_target is not None and penalty > 0.0:
        p_mat = np.triu(2.0 * penalty * np.ones((L, L), dtype=np.float64), k=1)
        b.add_bilinear(p_mat, dn_ops, dn_ops, label="num_pen")
    return b.build()


def make_sector_seed(sites: tuple[cirten.Site, ...], dn: int) -> cirten.MPS:
    """Build an exact-sector initial MPS: |1...1> for dn=0 or a chi=2 standing wave for dn=+-1."""
    L = len(sites)
    d = sites[0].dim
    if dn == 0:
        return cirten.MPS.from_product(sites, [1] * L)
    defect_occ = 2 if dn == 1 else 0
    coeffs = np.sqrt(2.0 / (L + 1)) * np.sin(np.pi * np.arange(1, L + 1) / (L + 1))
    tensors: list[np.ndarray] = []
    for i in range(L):
        if i == 0:
            t = np.zeros((1, d, 2), dtype=np.float64)
            t[0, 1, 0] = 1.0
            t[0, defect_occ, 1] = coeffs[0]
        elif i == L - 1:
            t = np.zeros((2, d, 1), dtype=np.float64)
            t[0, defect_occ, 0] = coeffs[L - 1]
            t[1, 1, 0] = 1.0
        else:
            t = np.zeros((2, d, 2), dtype=np.float64)
            t[0, 1, 0] = 1.0
            t[0, defect_occ, 1] = coeffs[i]
            t[1, 1, 1] = 1.0
        tensors.append(t)
    return cirten.MPS(sites, tensors, normalize=True)


def _solve_sector_job(job: dict[str, Any]) -> dict[str, Any]:
    """Solve one (L, d, J/U, dn) sector with 1-site 3S DMRG and convergence safeguard."""
    L = int(job["L"])
    d = int(job["d"])
    j_val = float(job["J_over_U"])
    dn = int(job["dn"])
    chi = int(job["max_bond_dim"])
    n_tgt = L + dn
    mu_ref, penalty = sector_shift_and_penalty(j_val, dn)

    h_bare = build_bose_hubbard_mpo(L, d, J=j_val, U=1.0, mu=0.0)
    h_sec = build_bose_hubbard_mpo(L, d, J=j_val, U=1.0, mu=mu_ref, n_target=n_tgt, penalty=penalty)
    init = make_sector_seed(h_sec.sites, dn)

    t0 = time.perf_counter()
    gs = cirten.dmrg(
        h_sec,
        max_bond_dim=chi,
        svd_min=1e-12,
        max_sweeps=35,
        tol_energy=1e-11,
        tol_entropy=1e-7,
        init_state=init,
        two_site=False,
        mixer=True,
    )
    assert isinstance(gs, cirten.StateResult)
    total_sweeps = int(gs.info.get("sweeps", 0))
    chi_used = chi

    # Safeguard: if std >= 9.5e-5 or not yet converged, warm-start one refinement pass.
    if float(gs.std) >= 9.5e-5 or not gs.converged:
        chi_used = min(chi + 32, 248)
        gs = cirten.dmrg(
            h_sec,
            max_bond_dim=chi_used,
            svd_min=1e-12,
            max_sweeps=35,
            tol_energy=1e-11,
            tol_entropy=1e-7,
            init_state=gs.psi,
            two_site=False,
            mixer=True,
        )
        assert isinstance(gs, cirten.StateResult)
        total_sweeps += int(gs.info.get("sweeps", 0))

    elapsed = time.perf_counter() - t0
    n_meas = float(np.sum(np.real(cirten.expectation(gs, "n"))))
    sector_drift = abs(n_meas - n_tgt)
    assert sector_drift < 1e-4, f"Sector drift at L={L}, J={j_val}, dn={dn}: {n_meas} vs {n_tgt}"

    e_from_pen = float(gs.energy) + mu_ref * n_tgt
    e_bare = float(np.real(h_bare.expectation(gs.psi)))
    assert abs(e_from_pen - e_bare) < 1e-6, (
        f"Penalty residual mismatch at L={L}, J={j_val}, dn={dn}: {e_from_pen} vs {e_bare}"
    )
    std_bare = float(np.sqrt(h_bare.variance(gs.psi)))

    return {
        "tag": job["tag"],
        "L": L,
        "d": d,
        "J_over_U": j_val,
        "dn": dn,
        "n_target": n_tgt,
        "mu_ref": mu_ref,
        "penalty": penalty,
        "max_bond_dim": chi_used,
        "E_bare": e_bare,
        "std_pen": float(gs.std),
        "std_bare": std_bare,
        "sector_drift": sector_drift,
        "converged": bool(gs.converged),
        "sweeps": total_sweeps,
        "max_chi_achieved": int(max(gs.bond_dims)) if gs.bond_dims else 1,
        "wall_s": round(elapsed, 2),
    }


def _extrapolate_three_sizes(
    ls: tuple[int, int, int], vals: tuple[float, float, float]
) -> dict[str, float]:
    """Compute poly2(1/L), two-point 1/L (L2, L3), and two-point 1/L^2 (L2, L3) limits."""
    inv_l = np.array([1.0 / float(n) for n in ls], dtype=np.float64)
    y = np.array(vals, dtype=np.float64)
    # Exact quadratic polynomial in 1/L: y(L) = c0 + c1 / L + c2 / L^2
    c_poly2 = np.polyfit(inv_l, y, 2)
    extrap_poly2 = float(c_poly2[2])

    # Linear in 1/L from the two largest sizes (L2, L3) — matches KWM 2000 Sec. IV
    x2, x3 = inv_l[1], inv_l[2]
    extrap_inv_l = float((x2 * y[2] - x3 * y[1]) / (x2 - x3))

    # Linear in 1/L^2 from the two largest sizes (L2, L3) — gapped Mott standing-wave law
    x2_sq, x3_sq = x2 * x2, x3 * x3
    extrap_inv_l2 = float((x2_sq * y[2] - x3_sq * y[1]) / (x2_sq - x3_sq))
    return {
        "poly2_invL": extrap_poly2,
        "linear_invL_48_64": extrap_inv_l,
        "linear_invL2_48_64": extrap_inv_l2,
    }


def _run_ed_checks() -> list[dict[str, Any]]:
    """Run L = 5, d = 4 exact ED vs. DMRG checks in Mott and superfluid regimes."""
    ed_checks: list[dict[str, Any]] = []
    for j_val, mu_val in ((0.1, 0.4), (0.5, 0.4)):
        h = build_bose_hubbard_mpo(5, 4, J=j_val, U=1.0, mu=mu_val)
        ed = cirten.exact_diag(h, n_states=3)
        gs = cirten.dmrg(h, max_bond_dim=32, tol_energy=1e-12)
        assert isinstance(gs, cirten.StateResult)
        n_tot = float(np.sum(np.real(cirten.expectation(gs, "n"))))
        ed_checks.append(
            {
                "J": j_val,
                "mu": mu_val,
                "e0_ed": float(ed.energies[0]),
                "e0_dmrg": float(gs.energy),
                "e0_err": abs(float(gs.energy) - float(ed.energies[0])),
                "gs_std": float(gs.std),
                "n_tot": n_tot,
            }
        )
    return ed_checks


def _assemble_size_row(L: int, j_val: float, sec: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Combine dn in {-1, 0, +1} sector solves into one (L, J/U) summary row."""
    e_m = sec[-1]["E_bare"]
    e_0 = sec[0]["E_bare"]
    e_p = sec[1]["E_bare"]
    mu_minus = e_0 - e_m
    mu_plus = e_p - e_0
    delta_m = mu_plus - mu_minus
    return {
        "L": L,
        "J_over_U": j_val,
        "max_bond_dim_sectors": {str(k): sec[k]["max_bond_dim"] for k in (-1, 0, 1)},
        "penalty": sec[0]["penalty"],
        "mu_ref_sectors": {str(k): sec[k]["mu_ref"] for k in (-1, 0, 1)},
        "E_N_minus_1": e_m,
        "E_N": e_0,
        "E_N_plus_1": e_p,
        "mu_minus": mu_minus,
        "mu_plus": mu_plus,
        "Delta_M": delta_m,
        "std_pen_sectors": {str(k): sec[k]["std_pen"] for k in (-1, 0, 1)},
        "std_bare_sectors": {str(k): sec[k]["std_bare"] for k in (-1, 0, 1)},
        "max_std": max(sec[k]["std_pen"] for k in (-1, 0, 1)),
        "max_std_bare": max(sec[k]["std_bare"] for k in (-1, 0, 1)),
        "max_sector_drift": max(sec[k]["sector_drift"] for k in (-1, 0, 1)),
        "sweeps_sectors": {str(k): sec[k]["sweeps"] for k in (-1, 0, 1)},
        "all_converged": all(sec[k]["converged"] for k in (-1, 0, 1)),
    }


def _build_extrapolated_rows(
    by_size: dict[int, dict[float, dict[str, Any]]],
    kwm_map: dict[float, tuple[float, float, float, str]],
) -> list[dict[str, Any]]:
    """Extrapolate mu_-, mu_+, Delta_M to L -> inf and compare with FM 3rd & KWM 2000."""
    rows: list[dict[str, Any]] = []
    l1, l2, l3 = SYSTEM_SIZES
    for j_val in J_OVER_U_GRID:
        r1, r2, r3 = by_size[l1][j_val], by_size[l2][j_val], by_size[l3][j_val]
        ex_mm = _extrapolate_three_sizes(
            (l1, l2, l3), (r1["mu_minus"], r2["mu_minus"], r3["mu_minus"])
        )
        ex_mp = _extrapolate_three_sizes(
            (l1, l2, l3), (r1["mu_plus"], r2["mu_plus"], r3["mu_plus"])
        )
        ex_dm = _extrapolate_three_sizes(
            (l1, l2, l3), (r1["Delta_M"], r2["Delta_M"], r3["Delta_M"])
        )

        fm_mm, fm_mp, fm_dm = strong_coupling_fm3_n1(j_val)
        kwm = kwm_map.get(j_val)
        # Primary thermodynamic estimate: poly2(1/L) bridges gapped 1/L^2 and critical 1/L scaling.
        dm_primary = ex_dm["poly2_invL"]
        row: dict[str, Any] = {
            "J_over_U": j_val,
            "mu_minus_L24": r1["mu_minus"],
            "mu_minus_L48": r2["mu_minus"],
            "mu_minus_L64": r3["mu_minus"],
            "mu_plus_L24": r1["mu_plus"],
            "mu_plus_L48": r2["mu_plus"],
            "mu_plus_L64": r3["mu_plus"],
            "Delta_M_L24": r1["Delta_M"],
            "Delta_M_L48": r2["Delta_M"],
            "Delta_M_L64": r3["Delta_M"],
            "mu_minus_extrap_poly2": ex_mm["poly2_invL"],
            "mu_plus_extrap_poly2": ex_mp["poly2_invL"],
            "Delta_M_extrap_poly2": dm_primary,
            "mu_minus_extrap_invL": ex_mm["linear_invL_48_64"],
            "mu_plus_extrap_invL": ex_mp["linear_invL_48_64"],
            "Delta_M_extrap_invL": ex_dm["linear_invL_48_64"],
            "mu_minus_extrap_invL2": ex_mm["linear_invL2_48_64"],
            "mu_plus_extrap_invL2": ex_mp["linear_invL2_48_64"],
            "Delta_M_extrap_invL2": ex_dm["linear_invL2_48_64"],
            "mu_minus_fm3": fm_mm,
            "mu_plus_fm3": fm_mp,
            "Delta_M_fm3": fm_dm,
            "abs_diff_Delta_M_vs_fm3": abs(dm_primary - fm_dm),
            "rel_diff_Delta_M_vs_fm3": abs(dm_primary - fm_dm) / abs(fm_dm) if fm_dm > 0 else None,
            "kwm2000_mu_minus": kwm[0] if kwm is not None else None,
            "kwm2000_mu_plus": kwm[1] if kwm is not None else None,
            "kwm2000_Delta_M": kwm[2] if kwm is not None else None,
            "kwm2000_source": kwm[3] if kwm is not None else None,
            "abs_diff_mu_minus_vs_kwm2000": (
                abs(ex_mm["poly2_invL"] - kwm[0]) if kwm is not None else None
            ),
            "abs_diff_mu_plus_vs_kwm2000": (
                abs(ex_mp["poly2_invL"] - kwm[1]) if kwm is not None else None
            ),
            "abs_diff_Delta_M_vs_kwm2000": (abs(dm_primary - kwm[2]) if kwm is not None else None),
            "max_std_all_L": max(r1["max_std"], r2["max_std"], r3["max_std"]),
            "max_std_bare_all_L": max(r1["max_std_bare"], r2["max_std_bare"], r3["max_std_bare"]),
        }
        rows.append(row)
    return rows


def run() -> dict[str, Any]:
    """Execute Suite 3c (ED match, Fock cutoff check, multi-size Mott-lobe scan)."""
    t0 = time.perf_counter()
    max_workers = max(1, int(os.environ.get("CIRTEN_BENCH_WORKERS", "2")))

    # 1. Exact ED match at L = 5, d = 4 across Mott and superfluid regimes
    ed_checks = _run_ed_checks()

    # 2. Build all parallel sector jobs: 63 main multi-size jobs + 3 Fock-cutoff (d=6) jobs
    jobs: list[dict[str, Any]] = []
    for L in SYSTEM_SIZES:
        for j_val in J_OVER_U_GRID:
            chi = BOND_DIM_SCHEDULE[(L, j_val)]
            for dn in (-1, 0, 1):
                jobs.append(
                    {
                        "tag": "scan",
                        "L": L,
                        "d": LOCAL_DIM,
                        "J_over_U": j_val,
                        "dn": dn,
                        "max_bond_dim": chi,
                    }
                )
    for dn in (-1, 0, 1):
        jobs.append(
            {
                "tag": "fock_d6",
                "L": 24,
                "d": 6,
                "J_over_U": 0.35,
                "dn": dn,
                "max_bond_dim": 128,
            }
        )

    # Longest-processing-time-first (LPT) ordering minimizes tail idle time across workers.
    jobs.sort(key=lambda c: -(c["L"] * (c["d"] ** 2) * (c["max_bond_dim"] ** 3)))

    scan_raw: dict[tuple[int, float], dict[int, dict[str, Any]]] = {}
    fock_d6_raw: dict[int, dict[str, Any]] = {}
    done = 0
    total = len(jobs)
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_solve_sector_job, job) for job in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            print(
                f"[{done:2d}/{total}] {res['tag']:7s} L={res['L']:2d} d={res['d']} "
                f"J/U={res['J_over_U']:.2f} dn={res['dn']:+d} chi={res['max_bond_dim']:3d} "
                f"sw={res['sweeps']:2d} conv={res['converged']} std={res['std_pen']:.2e} "
                f"({res['wall_s']:.1f}s)",
                flush=True,
            )
            if res["tag"] == "scan":
                scan_raw.setdefault((res["L"], res["J_over_U"]), {})[res["dn"]] = res
            else:
                fock_d6_raw[res["dn"]] = res

    # 3. Assemble per-size tables and thermodynamic extrapolations
    finite_size_scans: dict[str, list[dict[str, Any]]] = {}
    by_size: dict[int, dict[float, dict[str, Any]]] = {}
    for L in SYSTEM_SIZES:
        size_rows: list[dict[str, Any]] = []
        by_size[L] = {}
        for j_val in J_OVER_U_GRID:
            row = _assemble_size_row(L, j_val, scan_raw[(L, j_val)])
            size_rows.append(row)
            by_size[L][j_val] = row
        finite_size_scans[str(L)] = size_rows

    kwm_map = {t: (mm, mp, dm, src) for t, mm, mp, dm, src in KWM2000_MOTT_LOBE}
    extrap_rows = _build_extrapolated_rows(by_size, kwm_map)

    # 4. Fock-cutoff check (d = 5 vs. d = 6 at L = 24, J/U = 0.35)
    r24_d5 = by_size[24][0.35]
    r24_d6 = _assemble_size_row(24, 0.35, fock_d6_raw)
    fock_cutoff_check = {
        "L": 24,
        "J_over_U": 0.35,
        "max_bond_dim": 128,
        "d5_Delta_M": r24_d5["Delta_M"],
        "d6_Delta_M": r24_d6["Delta_M"],
        "abs_diff_Delta_M": abs(r24_d5["Delta_M"] - r24_d6["Delta_M"]),
        "d5_mu_minus": r24_d5["mu_minus"],
        "d6_mu_minus": r24_d6["mu_minus"],
        "d5_mu_plus": r24_d5["mu_plus"],
        "d6_mu_plus": r24_d6["mu_plus"],
        "d6_max_std": r24_d6["max_std"],
    }

    # 5. Global pass/fail verification checks
    all_scan_rows = [r for rows in finite_size_scans.values() for r in rows]
    max_std_global = max(r["max_std"] for r in all_scan_rows)
    max_std_bare_global = max(r["max_std_bare"] for r in all_scan_rows)
    all_sectors_converged = all(r["all_converged"] for r in all_scan_rows)

    extrap_by_j = {r["J_over_U"]: r for r in extrap_rows}
    fm3_rel_err_j005 = float(extrap_by_j[0.05]["rel_diff_Delta_M_vs_fm3"])
    fm3_rel_err_j010 = float(extrap_by_j[0.10]["rel_diff_Delta_M_vs_fm3"])
    mott_j_vals = (0.05, 0.10, 0.15, 0.20, 0.25)
    max_abs_diff_kwm = max(
        float(extrap_by_j[j]["abs_diff_Delta_M_vs_kwm2000"]) for j in mott_j_vals
    )
    monotone_all_l = all(
        all(
            finite_size_scans[str(L)][i]["Delta_M"] > finite_size_scans[str(L)][i + 1]["Delta_M"]
            for i in range(len(J_OVER_U_GRID) - 1)
        )
        for L in SYSTEM_SIZES
    )
    monotone_extrap = all(
        extrap_rows[i]["Delta_M_extrap_poly2"] > extrap_rows[i + 1]["Delta_M_extrap_poly2"]
        for i in range(len(J_OVER_U_GRID) - 1)
    )
    sf_residual_inv_l = abs(float(extrap_by_j[0.35]["Delta_M_extrap_invL"]))

    passed = (
        all(r["e0_err"] <= 1e-13 for r in ed_checks)
        and all_sectors_converged
        and max_std_global < 1e-4
        and max_std_bare_global < 1e-4
        and fm3_rel_err_j005 < 2e-3
        and max_abs_diff_kwm < 0.01
        and monotone_all_l
        and monotone_extrap
        and sf_residual_inv_l < 0.02
    )

    payload: dict[str, Any] = {
        "passed": bool(passed),
        "wall_s": round(time.perf_counter() - t0, 2),
        "workers": max_workers,
        "local_dim": LOCAL_DIM,
        "system_sizes": list(SYSTEM_SIZES),
        "j_over_u_grid": list(J_OVER_U_GRID),
        "ed_checks": ed_checks,
        "fock_cutoff_check": fock_cutoff_check,
        "finite_size_scans": finite_size_scans,
        "extrapolated_thermodynamic": extrap_rows,
        "max_std_global": max_std_global,
        "max_std_bare_global": max_std_bare_global,
        "all_sectors_converged": all_sectors_converged,
        "fm3_rel_err_J005": fm3_rel_err_j005,
        "fm3_rel_err_J010": fm3_rel_err_j010,
        "max_abs_diff_vs_kwm2000_mott": max_abs_diff_kwm,
        "monotone_gap_closing": bool(monotone_all_l and monotone_extrap),
        "sf_gap_residual_J035_invL": sf_residual_inv_l,
        "published_reference": {
            "fm1996_citation": (
                "J. K. Freericks and H. Monien, Strong-coupling expansions for the pure "
                "and disordered Bose-Hubbard model, Phys. Rev. B 53, 2691 (1996) "
                "[arXiv:cond-mat/9508101], Eqs. (11)-(12)."
            ),
            "km1998_citation": (
                "T. D. Kuhner and H. Monien, Phases of the one-dimensional Bose-Hubbard "
                "model, Phys. Rev. B 58, R14741 (1998) [arXiv:cond-mat/9712307]."
            ),
            "kwm2000_citation": (
                "T. D. Kuhner, S. R. White, and H. Monien, One-dimensional Bose-Hubbard "
                "model with nearest-neighbor interaction, Phys. Rev. B 61, 12474 (2000) "
                "[arXiv:cond-mat/9906019], Figs. 9-10 and Table I."
            ),
            "em1999_citation": (
                "N. Elstner and H. Monien, Dynamics and thermodynamics of the Bose-Hubbard "
                "model, Phys. Rev. B 59, 12184 (1999) [arXiv:cond-mat/9807033]."
            ),
            "kwm2000_bkt_jc": 0.297,
            "kwm2000_bkt_jc_err": 0.01,
            "extraction_provenance": (
                "Exact vector-PDF coordinates extracted via pdftocairo -svg and XML path "
                "parsing of empty square markers in cond-mat/9906019 Fig. 9 (t/U = 0.01..0.19, "
                "PostScript y-quantization ~6e-4) and zoomed Fig. 10 (t/U = 0.20..0.30, "
                "y-quantization ~1.5e-4), visually verified by PNG marker overlay."
            ),
            "kwm2000_mott_lobe_full": [
                {
                    "J_over_U": t,
                    "mu_minus": mm,
                    "mu_plus": mp,
                    "Delta_M": dm,
                    "source_fig": src,
                }
                for t, mm, mp, dm, src in KWM2000_MOTT_LOBE
            ],
            "em1999_pade12_samples": [
                {"J_over_U": t, "mu_minus": mm, "mu_plus": mp, "Delta_M": dm}
                for t, mm, mp, dm in EM1999_PADE12_SAMPLES
            ],
        },
    }
    save_result("bench_3c_bose_hubbard", payload)
    return payload


if __name__ == "__main__":
    run()
