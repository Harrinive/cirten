"""Suite 3a: 1D Transverse-Field Ising Model (TFIM) vs exact Jordan-Wigner & CFT c = 1/2.

Verifies ``cirten.dmrg``, ``cirten.tangent_excitations``, ``cirten.exact_diag``, and
``cirten.entanglement_entropy`` against:
1. Exact open-boundary Jordan-Wigner free-fermion ground energy and gap up to L = 100.
2. Calabrese-Cardy CFT entanglement scaling at g = 1.0, L = 100 yielding central charge c = 1/2.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from _common import save_result

import cirten


def exact_obc_tfim_jw(L: int, g: float) -> tuple[float, float]:
    """Exact OBC TFIM ground energy and single-fermion excitation gap via Lieb-Schultz-Mattis."""
    # H = -sum_{i=0}^{L-2} Z_i Z_{i+1} - g sum_{i=0}^{L-1} X_i
    # Singular values of B = g * I + upper_diag(1) give 2 * eps_k -> E0 = -sum_k eps_k,
    # gap in even/odd parity sector = 2 * min(eps_k) (first excitation from parity flip = 2*eps_min).
    b_mat = g * np.eye(L, dtype=np.float64) + np.diag(np.ones(L - 1, dtype=np.float64), k=1)
    svals = np.linalg.svd(b_mat, compute_uv=False)
    e0 = -float(np.sum(svals))
    # First excited state above E0 has energy E0 + 2 * min(svals)
    gap = 2.0 * float(np.min(svals))
    return e0, gap


def build_tfim_mpo(L: int, g: float) -> cirten.MPO:
    """Build exact OBC TFIM MPO with J = 1 and transverse field g."""
    sites = [cirten.Site.spin(0.5) for _ in range(L)]
    j_mat = np.diag(-np.ones(L - 1, dtype=np.float64), k=1)
    builder = cirten.MPOBuilder(sites).add_bilinear(j_mat, "Z", label="zz")
    for i in range(L):
        builder.add_local(i, "X", coeff=-g)
    return builder.build()


def run() -> dict[str, Any]:
    t0 = time.perf_counter()
    checks: list[dict[str, Any]] = []

    # 1. Exact ED & JW check on L = 10 across ferromagnetic, critical, paramagnetic regimes
    for g in (0.5, 1.0, 1.5):
        h = build_tfim_mpo(10, g)
        e0_jw, gap_jw = exact_obc_tfim_jw(10, g)
        ed = cirten.exact_diag(h, n_states=4)
        gs = cirten.dmrg(h, max_bond_dim=32, tol_energy=1e-12)
        assert isinstance(gs, cirten.StateResult)
        qea = cirten.tangent_excitations(h, gs, n_excitations=3)
        checks.append(
            {
                "L": 10,
                "g": g,
                "e0_jw": e0_jw,
                "e0_ed": float(ed.energies[0]),
                "e0_dmrg": float(gs.energy),
                "e0_err_vs_jw": abs(float(gs.energy) - e0_jw),
                "gap_jw": gap_jw,
                "gap_ed": float(ed.excitation_energies[1]),
                "gap_qea": float(qea.excitation_energies[0]),
                "gap_err_qea": abs(float(qea.excitation_energies[0]) - gap_jw),
                "gs_std": float(gs.std),
            }
        )

    # 2. Large-L scaling up to L = 100 and Calabrese-Cardy CFT central charge at g = 1.0
    cft_records: list[dict[str, Any]] = []
    c_fitted = float("nan")
    for L in (32, 64, 100):
        h = build_tfim_mpo(L, 1.0)
        e0_jw, gap_jw = exact_obc_tfim_jw(L, 1.0)
        chi_sweep: list[dict[str, Any]] = []
        gs_best: cirten.StateResult | None = None
        for chi in (16, 32, 64):
            gs = cirten.dmrg(h, max_bond_dim=chi, tol_energy=1e-11, max_sweeps=40)
            assert isinstance(gs, cirten.StateResult)
            gs_best = gs
            chi_sweep.append(
                {
                    "chi": chi,
                    "e0_err": abs(float(gs.energy) - e0_jw),
                    "gs_std": float(gs.std),
                    "max_S": float(gs.max_entropy),
                }
            )
        assert gs_best is not None
        # Fit Calabrese-Cardy S(l) = (c/6) ln((2L/pi) sin(pi*l/L)) + s0 on bulk bonds
        s_bonds = np.asarray(cirten.entanglement_entropy(gs_best), dtype=np.float64)
        ell = np.arange(1, L, dtype=np.float64)
        mask = (ell >= L // 6) & (ell <= L - L // 6)
        x_cc = np.log((2.0 * L / np.pi) * np.sin(np.pi * ell[mask] / L))
        slope, intercept = np.polyfit(x_cc, s_bonds[mask], 1)
        c_est = float(6.0 * slope)
        if L == 100:
            c_fitted = c_est
        qea_big = cirten.tangent_excitations(h, gs_best, n_excitations=2, tol=1e-9)
        cft_records.append(
            {
                "L": L,
                "e0_jw": e0_jw,
                "e0_dmrg": float(gs_best.energy),
                "e0_err": abs(float(gs_best.energy) - e0_jw),
                "gap_jw": gap_jw,
                "gap_qea": float(qea_big.excitation_energies[0]),
                "gap_rel_err": abs(float(qea_big.excitation_energies[0]) - gap_jw) / gap_jw,
                "c_fit": c_est,
                "c_err": abs(c_est - 0.5),
                "intercept": float(intercept),
                "chi_sweep": chi_sweep,
            }
        )

    # Richardson 1/L extrapolation eliminates the known O(1/L) OBC boundary shift in c_fit(L)
    c64 = float(cft_records[1]["c_fit"])
    c100 = float(cft_records[2]["c_fit"])
    c_extrap_inf = float((100.0 * c100 - 64.0 * c64) / (100.0 - 64.0))

    passed = (
        all(r["e0_err_vs_jw"] < 1e-10 and r["gap_err_qea"] < 1e-8 for r in checks)
        and all(r["e0_err"] < 1e-8 and r["gap_rel_err"] < 1e-3 for r in cft_records)
        and abs(c_fitted - 0.5) < 0.015
        and abs(c_extrap_inf - 0.5) < 0.002
    )
    payload = {
        "passed": bool(passed),
        "wall_s": round(time.perf_counter() - t0, 2),
        "small_L_checks": checks,
        "large_L_cft": cft_records,
        "c_fitted_L100": c_fitted,
        "c_extrap_inf": c_extrap_inf,
        "c_exact": 0.5,
    }
    save_result("bench_3a_tfim_cft", payload)
    return payload


if __name__ == "__main__":
    run()
