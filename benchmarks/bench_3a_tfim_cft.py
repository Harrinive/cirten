"""Suite 3a: 1D Transverse-Field Ising Model (TFIM) vs exact Jordan-Wigner & CFT c = 1/2.

Verifies ``cirten.dmrg``, ``cirten.tangent_excitations``, ``cirten.exact_diag``,
``cirten.entanglement_entropy``, ``cirten.correlator``, and ``cirten.spectral_function``
(which drives ``cirten.tdvp``) against exact open-boundary Jordan-Wigner free-fermion
solutions and Ising CFT predictions:
1. Small-chain ED & Jordan-Wigner checks at L = 10 across FM, critical, and PM phases.
2. Critical scaling up to L = 100: ground energy, QEA gap, and Calabrese-Cardy central
   charge c = 1/2.
3. Exact finite-chain Jordan-Wigner two-site correlators <X_i X_j>_c and <Z_i Z_j>
   (including critical scaling dimension 2 Delta_sigma = 1/4) at L = 100.
4. Exact finite-chain Jordan-Wigner unequal-time correlators C^{xx}(t) and dynamical
   spectral functions S^{xx}(k, omega) via ``cirten.spectral_function`` (TDVP) at L = 32
   in both critical (g = 1.0) and gapped paramagnetic (g = 1.5) phases.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from _common import save_result

import cirten


def exact_obc_tfim_jw_factors(L: int, g: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact OBC Jordan-Wigner SVD factors ``(Phi, svals, Psi)`` for ``B = g I + U``."""
    b_mat = g * np.eye(L, dtype=np.float64) + np.diag(np.ones(L - 1, dtype=np.float64), k=1)
    phi, svals, psi_t = np.linalg.svd(b_mat)
    return phi, svals, psi_t.T


def exact_obc_tfim_jw(L: int, g: float) -> tuple[float, float]:
    """Exact OBC TFIM ground energy and single-fermion excitation gap via Lieb-Schultz-Mattis."""
    _, svals, _ = exact_obc_tfim_jw_factors(L, g)
    e0 = -float(np.sum(svals))
    gap = 2.0 * float(np.min(svals))
    return e0, gap


def exact_obc_tfim_correlators_jw(
    L: int, g: float, i0: int, r_vals: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Exact OBC Jordan-Wigner ``<X_{i0} X_{i0+r}>_c`` and ``<Z_{i0} Z_{i0+r}>``."""
    phi, _, psi = exact_obc_tfim_jw_factors(L, g)
    g_mat = psi @ phi.T
    cxx = np.array([-g_mat[i0, i0 + r] * g_mat[i0 + r, i0] for r in r_vals], dtype=np.float64)
    czz = np.array(
        [float(np.linalg.det(g_mat[i0 + 1 : i0 + r + 1, i0 : i0 + r])) for r in r_vals],
        dtype=np.float64,
    )
    return cxx, czz


def exact_obc_tfim_xx_correlator_t_jw(
    L: int,
    g: float,
    seed_coeffs: np.ndarray,
    probe_coeffs: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    """Exact OBC Jordan-Wigner unequal-time connected correlator ``<G| A_c e^{-i(H-E0)t} B_c |G>``."""
    phi, svals, psi = exact_obc_tfim_jw_factors(L, g)
    ek = 2.0 * svals
    # M_{kq}(c) = sum_i c_i (Phi_{ik} Psi_{iq} - Phi_{iq} Psi_{ik}) for k < q
    a_phi = (probe_coeffs[:, None] * phi).T @ psi
    b_phi = (seed_coeffs[:, None] * phi).T @ psi
    m_a = a_phi - a_phi.T
    m_b = b_phi - b_phi.T
    iu = np.triu_indices(L, k=1)
    weights = np.conj(m_a[iu]) * m_b[iu]
    freqs = ek[iu[0]] + ek[iu[1]]
    phases = np.exp(-1j * np.outer(times, freqs))
    return phases @ weights


def build_tfim_mpo(L: int, g: float) -> cirten.MPO:
    """Build exact OBC TFIM MPO with J = 1 and transverse field g."""
    sites = [cirten.Site.spin(0.5) for _ in range(L)]
    j_mat = np.diag(-np.ones(L - 1, dtype=np.float64), k=1)
    builder = cirten.MPOBuilder(sites).add_bilinear(j_mat, "Z", label="zz")
    for i in range(L):
        builder.add_local(i, "X", coeff=-g)
    return builder.build()


def _run_tfim_spectral_jw_check(
    L: int, g: float, *, dt: float = 0.1, t_max: float = 10.0, chi: int = 48
) -> dict[str, Any]:
    """Verify ``cirten.spectral_function`` (TDVP) against exact Jordan-Wigner C^{xx}(t) & S^{xx}."""
    h = build_tfim_mpo(L, g)
    gs = cirten.dmrg(h, max_bond_dim=chi, tol_energy=1e-11, max_sweeps=30)
    assert isinstance(gs, cirten.StateResult)

    i0 = L // 2
    seed_c = np.zeros(L, dtype=np.float64)
    seed_c[i0] = 1.0
    x_ops = ["X"] * L

    j_idx = np.arange(L, dtype=np.float64)
    k_grid = [0.0, 0.25, 0.5, 0.75, 1.0]
    probe_vectors: dict[str, np.ndarray] = {"auto": seed_c.copy()}
    for k_frac in k_grid:
        k_val = k_frac * np.pi
        probe_vectors[f"k_{k_frac:.2f}pi"] = np.cos(k_val * (j_idx - i0))
    probes = {name: (vec, x_ops) for name, vec in probe_vectors.items()}

    spec = cirten.spectral_function(
        h,
        gs,
        seed_c,
        x_ops,
        probes,
        dt=dt,
        t_max=t_max,
        max_bond_dim=chi,
        svd_min=1e-11,
        two_site_warmup_steps=4,
        energy_scale=1.0,
        freq_max=12.0,
        n_freq=1201,
        window="gaussian",
    )

    # Compare TDVP time-domain correlators & windowed spectra directly against exact JW
    times = spec.times
    freqs = spec.freqs
    sigma_t = t_max / 4.0
    win = np.exp(-0.5 * (times / sigma_t) ** 2)
    trapz_w = np.ones_like(times) * float(dt)
    trapz_w[0] *= 0.5
    trapz_w[-1] *= 0.5
    exp_wt = np.exp(1j * np.outer(freqs, times))

    max_corr_err = 0.0
    max_spec_err = 0.0
    probe_metrics: dict[str, dict[str, Any]] = {}
    auto_jw_spec: np.ndarray | None = None
    for name, p_vec in probe_vectors.items():
        c_tdvp = spec.correlators[name]
        c_jw = exact_obc_tfim_xx_correlator_t_jw(L, g, seed_c, p_vec, times)
        corr_err = float(np.max(np.abs(c_tdvp - c_jw)))
        s_tdvp = np.real(spec.spectra[name])
        s_jw = (1.0 / np.pi) * np.real(exp_wt @ (win * trapz_w * c_jw))
        spec_err = float(np.max(np.abs(s_tdvp - s_jw)))
        max_corr_err = max(max_corr_err, corr_err)
        max_spec_err = max(max_spec_err, spec_err)
        peak_tdvp = float(freqs[int(np.argmax(s_tdvp))])
        peak_jw = float(freqs[int(np.argmax(s_jw))])
        probe_metrics[name] = {
            "max_corr_err": corr_err,
            "max_spec_err": spec_err,
            "peak_omega_tdvp": peak_tdvp,
            "peak_omega_jw": peak_jw,
            "peak_err": abs(peak_tdvp - peak_jw),
        }
        if name == "auto":
            auto_jw_spec = s_jw

    df = float(freqs[1] - freqs[0])
    sum_rule_tdvp = float(np.trapezoid(np.real(spec.spectra["auto"]), dx=df))
    x_i0 = float(np.real(cirten.expectation(gs, "X", site=i0)))
    sum_rule_exact = float(1.0 - x_i0**2)
    sum_rule_rel_err = abs(sum_rule_tdvp - sum_rule_exact) / sum_rule_exact

    # Subsample curves for compact JSON plotting
    step_f = 2
    assert auto_jw_spec is not None
    return {
        "L": L,
        "g": g,
        "dt": dt,
        "t_max": t_max,
        "max_bond_dim": int(spec.max_bond_dim),
        "norm_drift": float(spec.norm_drift),
        "max_corr_err_vs_jw": max_corr_err,
        "max_spec_err_vs_jw": max_spec_err,
        "sum_rule_tdvp": sum_rule_tdvp,
        "sum_rule_exact": sum_rule_exact,
        "sum_rule_rel_err": sum_rule_rel_err,
        "probe_metrics": probe_metrics,
        "freqs_plot": [round(float(w), 4) for w in freqs[::step_f]],
        "auto_spec_tdvp": [round(float(v), 6) for v in np.real(spec.spectra["auto"][::step_f])],
        "auto_spec_jw": [round(float(v), 6) for v in auto_jw_spec[::step_f]],
    }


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
    gs_l100: cirten.StateResult | None = None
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
        if L == 100:
            gs_l100 = gs_best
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

    # 3. Exact Jordan-Wigner two-site correlators <X_i X_j>_c and <Z_i Z_j> at L = 100, g = 1.0
    assert gs_l100 is not None
    i0_100 = 49
    r_vals = list(range(1, 21))
    pairs = [(i0_100, i0_100 + r) for r in r_vals]
    cxx_mps = np.asarray(
        cirten.correlator(gs_l100, "X", "X", pairs=pairs, connected=True), dtype=np.float64
    )
    czz_mps = np.asarray(
        cirten.correlator(gs_l100, "Z", "Z", pairs=pairs, connected=False), dtype=np.float64
    )
    cxx_jw, czz_jw = exact_obc_tfim_correlators_jw(100, 1.0, i0_100, r_vals)
    cxx_max_err = float(np.max(np.abs(cxx_mps - cxx_jw)))
    czz_max_err = float(np.max(np.abs(czz_mps - czz_jw)))
    # Fit bulk power-law exponent <Z_i Z_{i+r}> ~ r^{-eta} over r in [3, 14] vs Ising CFT eta = 1/4
    fit_mask = (np.array(r_vals) >= 3) & (np.array(r_vals) <= 14)
    eta_fit = float(
        -np.polyfit(np.log(np.array(r_vals)[fit_mask]), np.log(czz_mps[fit_mask]), 1)[0]
    )
    correlator_check = {
        "L": 100,
        "i0": i0_100,
        "r_vals": r_vals,
        "cxx_max_err_vs_jw": cxx_max_err,
        "czz_max_err_vs_jw": czz_max_err,
        "eta_fit_bulk": eta_fit,
        "eta_exact_cft": 0.25,
        "czz_mps": [round(float(v), 7) for v in czz_mps],
        "czz_jw": [round(float(v), 7) for v in czz_jw],
    }

    # 4. Exact Jordan-Wigner dynamical spectral function S^{xx}(k, omega) via TDVP at L = 32
    spec_crit = _run_tfim_spectral_jw_check(32, 1.0, dt=0.1, t_max=10.0, chi=48)
    spec_pm = _run_tfim_spectral_jw_check(32, 1.5, dt=0.1, t_max=10.0, chi=48)

    passed = (
        all(r["e0_err_vs_jw"] < 1e-10 and r["gap_err_qea"] < 1e-8 for r in checks)
        and all(r["e0_err"] < 1e-8 and r["gap_rel_err"] < 1e-3 for r in cft_records)
        and abs(c_fitted - 0.5) < 0.015
        and abs(c_extrap_inf - 0.5) < 0.002
        and cxx_max_err < 1e-5
        and czz_max_err < 1e-5
        and spec_crit["max_corr_err_vs_jw"] < 1e-3
        and spec_crit["max_spec_err_vs_jw"] < 1e-3
        and spec_crit["sum_rule_rel_err"] < 1e-2
        and spec_pm["max_corr_err_vs_jw"] < 1e-3
        and spec_pm["max_spec_err_vs_jw"] < 1e-3
        and spec_pm["sum_rule_rel_err"] < 1e-2
    )
    payload = {
        "passed": bool(passed),
        "wall_s": round(time.perf_counter() - t0, 2),
        "small_L_checks": checks,
        "large_L_cft": cft_records,
        "c_fitted_L100": c_fitted,
        "c_extrap_inf": c_extrap_inf,
        "c_exact": 0.5,
        "correlator_L100_jw": correlator_check,
        "spectral_L32_critical_jw": spec_crit,
        "spectral_L32_paramagnetic_jw": spec_pm,
    }
    save_result("bench_3a_tfim_cft", payload)
    return payload


if __name__ == "__main__":
    run()
