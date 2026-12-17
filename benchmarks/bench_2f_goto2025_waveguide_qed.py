"""Suite 2f: Goto (2025, arXiv:2505.19424) — Superconducting Waveguide-QED TDVP Dynamics.

Reproduces real-space matrix-product-state (MPS) spontaneous emission, boundary-reflection
revivals, propagating microwave photon wavepackets, and collective Dicke superradiance of
superconducting qubits coupled inductively to a discretized LC transmission line using ONLY
``cirten``'s public top-level API:
1. Small-system exact oracle (N = 3 waveguide + 1 qubit, d = 5, dim = 250): verifies
   ``cirten.dmrg`` vs ``exact_diag`` and ``cirten.tdvp`` vs dense ``scipy.linalg.expm``
   for both qubit population P_1(t) and Heisenberg decay rate gamma_1(t).
2. Bare discrete LC transmission line (N = 200, d = 13): verifies ``cirten.dmrg``
   Bogoliubov vacuum energy and ``cirten.tangent_excitations`` linear waveguide dispersion
   omega_n = 2 omega sin(k_n dx / 2) against Goto Eqs. (4)-(10).
3. Goto Fig. 4 (N = 200, d = 13 [N_max = 12], N_q = 1 at site 100, dim > 10^222,
   t omega_q in [0, 40]): full real-time TDVP comparing P_1(t), non-Markovian decay rate
   gamma_1(t), plateau average gamma/omega_q (Goto: 0.0136; FGR: 0.01387), and exact
   round-trip boundary-reflection revival time t_r = N/omega = 10 pi / omega_q against
   vector-PDF extracted Fig. 4(a)-(b), plus real-space photon wavepacket snapshots
   Delta n_i(t) across all 200 waveguide nodes.
4. Goto Fig. 6 & Eqs. (25)-(26) (collective Dicke superradiance, N_q = 1, 2, 3 qubits,
   t omega_q in [0, 30] inside the reflection-free causal light cone): compares averaged
   populations P_{N_q}(t) and decay rates gamma_{N_q}(t) against vector-PDF Fig. 6(a)-(b),
   exact analytical Markovian N_q = 2 superradiance, and N_q = 3 linear scaling collapse.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
from _common import save_result
from scipy.linalg import expm

import cirten

PAPER_REFERENCE_PROVENANCE: dict[str, Any] = {
    "source": "S. Goto, Matrix-product-state approach for qubits-waveguide systems in real space, arXiv:2505.19424v2 (2025)",
    "extraction_method": (
        "Exact vector-PDF SVG path parsing via pdftocairo -svg on pages 5 (Fig. 4) and "
        "6 (Fig. 6), linearly calibrated to major axis ticks/gridlines."
    ),
    "calibration_residuals": {
        "fig4_t": 4.40e-4,
        "fig4a_P": 5.19e-6,
        "fig4b_gamma": 8.62e-7,
        "fig6_t": 4.30e-4,
        "fig6a_log10P": 6.06e-6,
        "fig6b_gamma": 4.05e-7,
    },
}

# Vector-PDF extracted Goto Fig. 4 (N = 200, N_max = 12, g = 0.07 omega_q, omega = 40 omega_q / 2pi)
FIG4A_PAPER_NMAX12: dict[float, float] = {
    0.0: 0.99600,
    5.0: 0.93300,
    10.0: 0.87387,
    15.0: 0.81759,
    20.0: 0.76330,
    25.0: 0.71257,
    30.0: 0.66814,
    32.0: 0.65909,
    35.0: 0.69058,
    40.0: 0.74476,
}
FIG4B_PAPER_NMAX12: dict[float, float] = {
    0.0: 0.00001,
    5.0: 0.013583,
    10.0: 0.015049,
    15.0: 0.013579,
    20.0: 0.012241,
    25.0: 0.013931,
    30.0: 0.011563,
    32.0: -0.001347,
    35.0: -0.022054,
    40.0: -0.011754,
}
FIG4B_PAPER_MEAN_10_20 = 0.013576  # Goto printed value: 1.36e-2

# Vector-PDF extracted Goto Fig. 6 (superradiance N_q = 1, 2, 3; N_max = 12)
FIG6A_PAPER_P: dict[int, dict[float, float]] = {
    1: {0.0: 0.99600, 10.0: 0.87447, 20.0: 0.76327, 30.0: 0.66784},
    2: {0.0: 0.99572, 10.0: 0.86727, 20.0: 0.74008, 30.0: 0.62657},
    3: {0.0: 0.99545, 10.0: 0.86049, 20.0: 0.71671, 30.0: 0.58459},
}
FIG6B_PAPER_GAMMA: dict[int, dict[float, float]] = {
    1: {10.0: 0.015043, 20.0: 0.012385, 30.0: 0.014025},
    2: {10.0: 0.016814, 20.0: 0.015639, 30.0: 0.017670},
    3: {10.0: 0.018537, 20.0: 0.018650, 30.0: 0.021087},
}


def exact_wg_bogoliubov(n_wg: int, omega: float) -> tuple[float, np.ndarray]:
    """Exact bare transmission-line Bogoliubov ground energy and mode energies (Goto Eqs. 4-10)."""
    kn_dx = np.pi * np.arange(1, n_wg + 1, dtype=np.float64) / (n_wg + 1)
    mode_energies = 2.0 * omega * np.sin(0.5 * kn_dx)
    # H_WG = sqrt(2)*omega*sum(n_i) - (sqrt(2)/4)*omega*sum((a_i+a_i^dag)(a_{i+1}+a_{i+1}^dag))
    #      = sum_n mode_energies[n] * (alpha_n^dag alpha_n + 1/2) - (sqrt(2)/2) * omega * N
    e0_wg = float(0.5 * np.sum(mode_energies) - 0.5 * np.sqrt(2.0) * omega * n_wg)
    return e0_wg, mode_energies


def fgr_spontaneous_emission_rate(omega_q: float, omega: float, g: float) -> float:
    """Analytical Fermi's-Golden-Rule decay rate for a single qubit coupled to the discrete LC line."""
    # Exact dispersion: omega(k) = 2 omega sin(k dx / 2), v_g(k) = omega dx cos(k dx / 2),
    # coupling matrix element squared |g sqrt(2/(N+1)) sin(k i0 dx) e^{-r_k}|^2 with e^{-2r_k} = 1/(sqrt(2) sin(k dx/2)).
    sin_half = omega_q / (2.0 * omega)
    cos_half = float(np.sqrt(max(1e-15, 1.0 - sin_half**2)))
    return float(2.0 * np.sqrt(2.0) * (g**2) / (omega_q * cos_half))


def build_waveguide_qubit_mpo(
    n_wg: int,
    d_boson: int,
    *,
    omega_q: float = 1.0,
    omega: float | None = None,
    g: float = 0.07,
    qubit_wg_indices: list[int] | None = None,
) -> tuple[cirten.MPO, list[int], list[int]]:
    """Build exact upper-triangular MPO for discrete LC waveguide + ``N_q`` inductively coupled qubits.

    Inserts each qubit immediately before its coupled waveguide node ``i_n`` (0-based),
    keeping coupling bandwidth <= 2 and MPO bond dimension <= 4 (Goto Eqs. 4, 16-17).
    Returns ``(mpo, q_positions, wg_positions)``.
    """
    if omega is None:
        omega = 40.0 * omega_q / (2.0 * np.pi)
    q_targets = sorted(qubit_wg_indices) if qubit_wg_indices else []
    q_set = set(q_targets)

    sites: list[cirten.Site] = []
    q_positions: list[int] = []
    wg_positions: list[int] = []
    for k in range(n_wg):
        if k in q_set:
            q_positions.append(len(sites))
            sites.append(cirten.Site.spin(0.5, name=f"q_{len(q_positions) - 1}"))
        wg_positions.append(len(sites))
        sites.append(cirten.Site.boson(d_boson, name=f"wg_{k}"))

    n_tot = len(sites)
    a_plus_adag = sites[wg_positions[0]].op("a") + sites[wg_positions[0]].op("adag")
    ops_x = [sites[i].op("X") if i in set(q_positions) else a_plus_adag for i in range(n_tot)]

    coupling = np.zeros((n_tot, n_tot), dtype=np.float64)
    hop = -np.sqrt(2.0) * omega / 4.0
    for k in range(n_wg - 1):
        coupling[wg_positions[k], wg_positions[k + 1]] = hop
    for q_pos, wg_idx in zip(q_positions, q_targets, strict=True):
        coupling[q_pos, wg_positions[wg_idx]] = g

    builder = cirten.MPOBuilder(sites)
    q_pos_set = set(q_positions)
    for i in range(n_tot):
        if i in q_pos_set:
            builder.add_local(i, "Z", coeff=0.5 * omega_q)
        else:
            builder.add_local(i, "n", coeff=np.sqrt(2.0) * omega)
    builder.add_bilinear(coupling, ops_x, label="wg_q")
    # Preserve upper-triangular automaton form (D = 3-4) for fast 1-site 3S DMRG & 1-site TDVP
    mpo = builder.build(compress=False)
    return mpo, q_positions, wg_positions


def _run_goto_tdvp_worker(job: tuple[Any, ...]) -> dict[str, Any]:
    """Run one Goto 2025 DMRG + pi-pulse + TDVP trajectory (optionally recording photon snapshots)."""
    tag, n_wg, d_boson, q_wg_indices, chi, dt, t_max, warmup_steps, snapshot_interval = job
    t0 = time.perf_counter()
    omega_q = 1.0
    omega = 40.0 * omega_q / (2.0 * np.pi)
    g = 0.07 * omega_q

    mpo, q_positions, wg_positions = build_waveguide_qubit_mpo(
        n_wg,
        d_boson,
        omega_q=omega_q,
        omega=omega,
        g=g,
        qubit_wg_indices=q_wg_indices,
    )
    sites = list(mpo.sites)
    n_q = len(q_positions)

    # 1. Ground state (entangled Bogoliubov vacuum dressed by qubits) via 1-site 3S DMRG
    gs = cirten.dmrg(
        mpo,
        max_bond_dim=chi,
        svd_min=1e-10,
        max_sweeps=14,
        tol_energy=1e-8,
        tol_entropy=1e-5,
        check_hermitian=False,
    )
    assert isinstance(gs, cirten.StateResult)
    t_dmrg = time.perf_counter() - t0

    # 2. Apply local pi-pulse prod_n exp(-i pi/2 Y_n) = prod_n (-i Y_n) to excite all qubits
    pulse_factors = [(qp, -1j * sites[qp].op("Y")) for qp in q_positions]
    pulse_mpo = cirten.MPOBuilder(sites).add_string(pulse_factors).build()
    psi_cur = pulse_mpo.apply(gs.psi, max_bond_dim=chi, normalize=True)
    e_init = float(np.real(mpo.expectation(psi_cur)))

    # Baseline waveguide occupation profile right after pi-pulse (for Delta n_i(t) wavepacket!)
    n_vac_profile = np.array(
        [float(np.real(cirten.expectation(psi_cur, "n", site=wpos))) for wpos in wg_positions],
        dtype=np.float64,
    )

    # Observables: Z_n and Heisenberg dP_n/dt = g Y_n (a_{i_n}^dag + a_{i_n})
    a_plus_adag = sites[wg_positions[0]].op("a") + sites[wg_positions[0]].op("adag")
    obs_mpos: dict[str, cirten.MPO] = {}
    for idx, (qp, wg_idx) in enumerate(zip(q_positions, q_wg_indices, strict=True)):
        obs_mpos[f"Z_{idx}"] = cirten.MPOBuilder(sites).add_local(qp, "Z").build()
        obs_mpos[f"dP_{idx}"] = (
            cirten.MPOBuilder(sites)
            .add_string([(qp, "Y"), (wg_positions[wg_idx], a_plus_adag)], coeff=g)
            .build()
        )

    # 3. Evolve in segments (recording snapshots and live progress checkpoints) using cirten.tdvp
    t_tdvp_start = time.perf_counter()
    seg_dt = snapshot_interval if snapshot_interval is not None else 5.0
    n_segs = max(1, round(t_max / seg_dt))
    steps_per_seg = round(seg_dt / dt)

    all_times: list[float] = []
    all_p_avg: list[float] = []
    all_g_avg: list[float] = []
    snapshots_t: list[float] = [0.0]
    snapshots_dn: list[list[float]] = [np.zeros(n_wg, dtype=np.float64).tolist()]
    max_chi_seen = int(psi_cur.max_bond_dim)
    max_norm_drift = 0.0

    for seg in range(n_segs):
        t_start = seg * steps_per_seg * dt
        seg_times = np.arange(steps_per_seg + 1, dtype=np.float64) * dt
        w_steps = warmup_steps if seg == 0 else 0
        res = cirten.tdvp(
            mpo,
            psi_cur,
            seg_times,
            max_bond_dim=chi,
            svd_min=1e-8,
            two_site_warmup_steps=w_steps,
            energy_scale=1.0,
            energy_shift=float(gs.energy_shifted),
            observables=obs_mpos,
            store_states=False,
            check_hermitian=False,
        )
        psi_cur = res.states[-1]
        max_chi_seen = max(max_chi_seen, int(res.max_bond_dim))
        max_norm_drift = max(max_norm_drift, float(res.norm_drift))

        start_idx = 0 if seg == 0 else 1
        for k in range(start_idx, len(seg_times)):
            p_vals = [
                0.5 * (float(np.real(res.expectations[f"Z_{q}"][k])) + 1.0) for q in range(n_q)
            ]
            g_vals = [
                -float(np.real(res.expectations[f"dP_{q}"][k])) / max(p_vals[q], 1e-12)
                for q in range(n_q)
            ]
            all_times.append(round(float(t_start + seg_times[k]), 6))
            all_p_avg.append(float(np.mean(p_vals)))
            all_g_avg.append(float(np.mean(g_vals)))

        if snapshot_interval is not None:
            t_now = (seg + 1) * steps_per_seg * dt
            n_now = np.array(
                [
                    float(np.real(cirten.expectation(psi_cur, "n", site=wpos)))
                    for wpos in wg_positions
                ],
                dtype=np.float64,
            )
            snapshots_t.append(round(float(t_now), 3))
            snapshots_dn.append([round(float(v), 6) for v in (n_now - n_vac_profile)])
        if (seg + 1) % max(1, round(5.0 / seg_dt)) == 0:
            t_now = (seg + 1) * steps_per_seg * dt
            print(
                f"    [2f] {tag} t={t_now:4.1f}/{t_max:.0f}: "
                f"P={all_p_avg[-1]:.5f}, gamma={all_g_avg[-1]:.5f}, "
                f"elapsed={time.perf_counter() - t_tdvp_start:.0f}s",
                flush=True,
            )

    t_tdvp = time.perf_counter() - t_tdvp_start
    e_final = float(np.real(mpo.expectation(psi_cur)))
    e_drift = abs(e_final - e_init)
    ts_arr = np.array(all_times, dtype=np.float64)
    p_arr = np.array(all_p_avg, dtype=np.float64)
    g_arr = np.array(all_g_avg, dtype=np.float64)

    mask_plat = (ts_arr >= 10.0) & (ts_arr <= 20.0)
    mean_g_10_20 = (
        float(np.trapezoid(g_arr[mask_plat], ts_arr[mask_plat]) / 10.0)
        if np.any(mask_plat)
        else float("nan")
    )
    print(
        f"  [2f] {tag} (N={n_wg}, N_q={n_q}, d={d_boson}, chi={chi}) done: "
        f"dmrg={t_dmrg:.1f}s, tdvp={t_tdvp:.1f}s, P(end)={p_arr[-1]:.5f}, "
        f"mean_g[10,20]={mean_g_10_20:.5f}, dE={e_drift:.2e}, norm_drift={max_norm_drift:.2e}",
        flush=True,
    )
    out: dict[str, Any] = {
        "tag": tag,
        "N_wg": n_wg,
        "N_q": n_q,
        "d_boson": d_boson,
        "chi": chi,
        "dt": dt,
        "t_max": t_max,
        "mpo_max_D": int(mpo.max_bond_dim),
        "dmrg_s": round(t_dmrg, 2),
        "tdvp_s": round(t_tdvp, 2),
        "gs_energy": float(gs.energy),
        "gs_std": float(gs.std),
        "energy_drift": float(e_drift),
        "norm_drift": float(max_norm_drift),
        "max_bond_dim_seen": max_chi_seen,
        "mean_gamma_10_20": mean_g_10_20,
        "times": [round(float(x), 4) for x in ts_arr],
        "P_avg": [round(float(x), 6) for x in p_arr],
        "gamma_avg": [round(float(x), 6) for x in g_arr],
    }
    if snapshot_interval is not None:
        out["wavepacket_times"] = snapshots_t
        out["wavepacket_delta_n"] = snapshots_dn
    return out


def run() -> dict[str, Any]:
    t0 = time.perf_counter()
    omega_q = 1.0
    omega = 40.0 * omega_q / (2.0 * np.pi)
    g = 0.07 * omega_q

    # 1. Exact small-system ED & expm oracle (N = 3 waveguide + 1 qubit, d = 5, dim = 250)
    mpo_ed, q_pos_ed, wg_pos_ed = build_waveguide_qubit_mpo(
        3, 5, omega_q=omega_q, omega=omega, g=g, qubit_wg_indices=[1]
    )
    ed = cirten.exact_diag(mpo_ed, n_states=4, dense_threshold=512)
    gs_ed = cirten.dmrg(mpo_ed, max_bond_dim=32, tol_energy=1e-12)
    assert isinstance(gs_ed, cirten.StateResult)
    ed_e0_err = abs(float(gs_ed.energy) - float(ed.energies[0]))

    sites_ed = list(mpo_ed.sites)
    q0 = q_pos_ed[0]
    a_p_ed = sites_ed[wg_pos_ed[0]].op("a") + sites_ed[wg_pos_ed[0]].op("adag")
    pulse_ed = cirten.MPOBuilder(sites_ed).add_string([(q0, -1j * sites_ed[q0].op("Y"))]).build()
    psi0_ed = pulse_ed.apply(gs_ed.psi, max_bond_dim=32, normalize=True)
    z_ed = cirten.MPOBuilder(sites_ed).add_local(q0, "Z").build()
    dp_ed = (
        cirten.MPOBuilder(sites_ed).add_string([(q0, "Y"), (wg_pos_ed[1], a_p_ed)], coeff=g).build()
    )
    t_ed = np.linspace(0.0, 2.0, 41)
    tdvp_ed = cirten.tdvp(
        mpo_ed,
        psi0_ed,
        t_ed,
        max_bond_dim=32,
        svd_min=1e-12,
        two_site_warmup_steps=4,
        energy_scale=1.0,
        observables={"Z": z_ed, "dP": dp_ed},
    )
    h_mat = mpo_ed.to_dense_matrix()
    z_mat = z_ed.to_dense_matrix()
    dp_mat = dp_ed.to_dense_matrix()
    v0 = psi0_ed.to_statevector()
    p_expm = []
    g_expm = []
    for t_val in t_ed:
        vt = expm(-1j * h_mat * t_val) @ v0
        pt = 0.5 * (float(np.real(np.vdot(vt, z_mat @ vt))) + 1.0)
        dpt = float(np.real(np.vdot(vt, dp_mat @ vt)))
        p_expm.append(pt)
        g_expm.append(-dpt / pt)
    p_tdvp_ed = 0.5 * (np.real(tdvp_ed.expectations["Z"]) + 1.0)
    g_tdvp_ed = -np.real(tdvp_ed.expectations["dP"]) / p_tdvp_ed
    ed_tdvp_p_err = float(np.max(np.abs(p_tdvp_ed - np.array(p_expm))))
    ed_tdvp_g_err = float(np.max(np.abs(g_tdvp_ed - np.array(g_expm))))
    print(
        f"  [2f] ED/expm oracle (N=3, dim=250): E0_err={ed_e0_err:.2e}, "
        f"P_err={ed_tdvp_p_err:.2e}, gamma_err={ed_tdvp_g_err:.2e}",
        flush=True,
    )

    # 2. Bare LC transmission line Bogoliubov vacuum (N = 200) & QEA dispersion check (N = 40)
    mpo_wg, _, _ = build_waveguide_qubit_mpo(200, 13, omega_q=omega_q, omega=omega, g=0.0)
    gs_wg = cirten.dmrg(
        mpo_wg,
        max_bond_dim=32,
        svd_min=1e-10,
        max_sweeps=14,
        tol_energy=1e-8,
        check_hermitian=False,
    )
    assert isinstance(gs_wg, cirten.StateResult)
    e0_wg_exact, _ = exact_wg_bogoliubov(200, omega)
    wg_e0_rel_err = abs(float(gs_wg.energy) - e0_wg_exact) / abs(e0_wg_exact)

    mpo_wg40, _, _ = build_waveguide_qubit_mpo(40, 13, omega_q=omega_q, omega=omega, g=0.0)
    gs_wg40 = cirten.dmrg(
        mpo_wg40,
        max_bond_dim=24,
        svd_min=1e-10,
        max_sweeps=14,
        tol_energy=1e-8,
        check_hermitian=False,
    )
    assert isinstance(gs_wg40, cirten.StateResult)
    _, wg40_modes_exact = exact_wg_bogoliubov(40, omega)
    # Exact sorted lowest bosonic excitations of Eq. (10): 1-photon modes w_1, w_2 and 2-photon 2*w_1
    wg40_exc_exact = sorted(
        [
            float(wg40_modes_exact[0]),
            float(wg40_modes_exact[1]),
            2.0 * float(wg40_modes_exact[0]),
            float(wg40_modes_exact[2]),
        ]
    )[:3]
    qea_wg = cirten.tangent_excitations(
        mpo_wg40, gs_wg40, n_excitations=4, tol=1e-6, compute_variance=False
    )
    wg_mode_rel_errs = [
        abs(float(qea_wg.excitation_energies[k]) - wg40_exc_exact[k]) / wg40_exc_exact[k]
        for k in range(3)
    ]
    print(
        f"  [2f] Bare N=200 LC line: E0={gs_wg.energy:.5f} vs exact {e0_wg_exact:.5f} "
        f"(rel_err={wg_e0_rel_err:.2e}); N=40 QEA excitations="
        f"{[round(float(x), 4) for x in qea_wg.excitation_energies[:3]]} "
        f"vs exact [w1, w2, 2w1] {[round(x, 4) for x in wg40_exc_exact]}",
        flush=True,
    )

    # 3 & 4. Parallel TDVP trajectories (Goto Fig. 4 single-qubit revival + Fig. 6 superradiance)
    # Note: on N = 200, the open-boundary round-trip revival arrives at t_r = N/omega = 10 pi = 31.416.
    # For t <= 30, N = 200 is causally identical to Goto Fig. 6's N = 400 (Fig 4a vs 6a diff = 3e-5 at t=20).
    jobs = [
        # (tag, N_wg, d_boson, q_wg_indices, chi, dt, t_max, warmup_steps, snapshot_interval)
        ("fig4_Nq1_chi32", 200, 13, [99], 32, 0.1, 40.0, 0, 2.0),
        ("fig4_Nq1_chi24", 200, 13, [99], 24, 0.1, 40.0, 0, None),
        ("fig6_Nq2_chi40", 200, 13, [99, 100], 40, 0.1, 30.0, 0, None),
        ("fig6_Nq3_chi48", 200, 13, [99, 100, 101], 48, 0.1, 30.0, 0, None),
    ]
    n_workers = min(len(jobs), int(os.environ.get("CIRTEN_BENCH_WORKERS", str(len(jobs)))))
    print(f"  [2f] Launching {len(jobs)} TDVP runs across {n_workers} workers...", flush=True)
    results_by_tag: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_goto_tdvp_worker, j) for j in jobs]
        for fut in as_completed(futs):
            rec = fut.result()
            results_by_tag[rec["tag"]] = rec

    # Analyze Fig. 4 single-qubit results vs Goto Fig. 4(a-b) & analytical FGR / revival time
    r1 = results_by_tag["fig4_Nq1_chi32"]
    r1_24 = results_by_tag["fig4_Nq1_chi24"]
    t1 = np.array(r1["times"], dtype=np.float64)
    p1 = np.array(r1["P_avg"], dtype=np.float64)
    g1 = np.array(r1["gamma_avg"], dtype=np.float64)
    p1_24 = np.array(r1_24["P_avg"], dtype=np.float64)

    fig4a_diffs = {
        str(tv): abs(float(np.interp(tv, t1, p1)) - pv) for tv, pv in FIG4A_PAPER_NMAX12.items()
    }
    fig4b_diffs = {
        str(tv): abs(float(np.interp(tv, t1, g1)) - gv) for tv, gv in FIG4B_PAPER_NMAX12.items()
    }
    t_min_revival = float(t1[int(np.argmin(p1))])
    t_revival_exact = float(200.0 / omega)  # 10 * pi = 31.4159265
    gamma_fgr = fgr_spontaneous_emission_rate(omega_q, omega, g)
    chi24_vs_32_p_max_diff = float(np.max(np.abs(p1 - p1_24)))
    chi24_vs_32_gamma_rel_diff = abs(
        float(r1["mean_gamma_10_20"]) - float(r1_24["mean_gamma_10_20"])
    ) / abs(float(r1["mean_gamma_10_20"]))

    # Analyze Fig. 6 superradiance results vs Goto Fig. 6(a-b) & analytical Markovian Eqs. (25-26)
    r2 = results_by_tag["fig6_Nq2_chi40"]
    r3 = results_by_tag["fig6_Nq3_chi48"]
    t2 = np.array(r2["times"], dtype=np.float64)
    p2 = np.array(r2["P_avg"], dtype=np.float64)
    g2 = np.array(r2["gamma_avg"], dtype=np.float64)
    t3 = np.array(r3["times"], dtype=np.float64)
    p3 = np.array(r3["P_avg"], dtype=np.float64)
    g3 = np.array(r3["gamma_avg"], dtype=np.float64)

    gamma_ref = float(r1["mean_gamma_10_20"])
    p2_markov = (1.0 + gamma_ref * t2) * np.exp(-2.0 * gamma_ref * t2)
    g2_markov = gamma_ref * (2.0 - 1.0 / (1.0 + gamma_ref * t2))

    # Superradiant scaling collapse (Goto Eqs. 27-29): (gamma_3(t) - B(t)) / A(t) ~ 3 on [10, 28]
    g1_on_t3 = np.interp(t3, t1, g1)
    g2_on_t3 = np.interp(t3, t2, g2)
    mask_sr = (t3 >= 10.0) & (t3 <= 28.0)
    a_t = g2_on_t3[mask_sr] - g1_on_t3[mask_sr]
    b_t = 2.0 * g1_on_t3[mask_sr] - g2_on_t3[mask_sr]
    rescaled_n3 = (g3[mask_sr] - b_t) / a_t
    mean_rescaled_n3 = float(np.median(rescaled_n3))

    fig6_p_diffs: dict[str, float] = {}
    for nq, arr_t, arr_p in ((1, t1, p1), (2, t2, p2), (3, t3, p3)):
        fig6_p_diffs[f"Nq{nq}_max_P_diff"] = max(
            abs(float(np.interp(tv, arr_t, arr_p)) - pv) for tv, pv in FIG6A_PAPER_P[nq].items()
        )

    # Check monotonic superradiant acceleration: P_3(25) < P_2(25) < P_1(25) and mean_g_3 > mean_g_2 > mean_g_1
    sr_monotonic = (
        float(np.interp(25.0, t3, p3))
        < float(np.interp(25.0, t2, p2))
        < float(np.interp(25.0, t1, p1))
        and r3["mean_gamma_10_20"] > r2["mean_gamma_10_20"] > r1["mean_gamma_10_20"]
    )

    passed = (
        ed_e0_err < 1e-12
        and ed_tdvp_p_err < 1e-5
        and ed_tdvp_g_err < 1e-4
        and wg_e0_rel_err < 5e-4
        and max(wg_mode_rel_errs) < 5e-2
        and max(fig4a_diffs.values()) < 0.015
        and abs(r1["mean_gamma_10_20"] - FIG4B_PAPER_MEAN_10_20) / FIG4B_PAPER_MEAN_10_20 < 0.05
        and abs(t_min_revival - t_revival_exact) < 2.0
        and chi24_vs_32_gamma_rel_diff < 0.02
        and r1["norm_drift"] < 1e-10
        and sr_monotonic
        and max(fig6_p_diffs.values()) < 0.025
        and abs(mean_rescaled_n3 - 3.0) < 0.5
    )

    payload = {
        "passed": bool(passed),
        "wall_s": round(time.perf_counter() - t0, 2),
        "paper_reference_provenance": PAPER_REFERENCE_PROVENANCE,
        "ed_expm_oracle_N3": {
            "e0_err": ed_e0_err,
            "tdvp_P_max_err": ed_tdvp_p_err,
            "tdvp_gamma_max_err": ed_tdvp_g_err,
            "norm_drift": float(tdvp_ed.norm_drift),
        },
        "bare_waveguide_N200_bogoliubov": {
            "N_wg": 200,
            "N_wg_qea": 40,
            "d_boson": 13,
            "e0_dmrg": float(gs_wg.energy),
            "e0_exact": e0_wg_exact,
            "e0_rel_err": wg_e0_rel_err,
            "qea_modes_first3": [round(float(x), 5) for x in qea_wg.excitation_energies[:3]],
            "exact_modes_first3": [round(x, 5) for x in wg40_exc_exact],
            "mode_rel_errs_first3": [round(x, 5) for x in wg_mode_rel_errs],
        },
        "fig4_single_qubit_summary": {
            "t_revival_tdvp": t_min_revival,
            "t_revival_exact_10pi": t_revival_exact,
            "mean_gamma_10_20_tdvp": r1["mean_gamma_10_20"],
            "mean_gamma_10_20_paper": FIG4B_PAPER_MEAN_10_20,
            "gamma_fgr_analytic": gamma_fgr,
            "max_P_diff_vs_paper": max(fig4a_diffs.values()),
            "max_gamma_diff_vs_paper": max(fig4b_diffs.values()),
            "chi24_vs_32_gamma_rel_diff": chi24_vs_32_gamma_rel_diff,
            "chi24_vs_32_max_P_diff_full_revival": chi24_vs_32_p_max_diff,
            "paper_fig4a_ref": FIG4A_PAPER_NMAX12,
            "paper_fig4b_ref": FIG4B_PAPER_NMAX12,
        },
        "fig6_superradiance_summary": {
            "monotonic_acceleration": sr_monotonic,
            "mean_gamma_10_20_by_Nq": {
                "1": r1["mean_gamma_10_20"],
                "2": r2["mean_gamma_10_20"],
                "3": r3["mean_gamma_10_20"],
            },
            "median_rescaled_Nq3": round(mean_rescaled_n3, 4),
            "fig6_P_diffs_vs_paper": fig6_p_diffs,
            "paper_fig6a_ref": {str(k): v for k, v in FIG6A_PAPER_P.items()},
            "paper_fig6b_ref": {str(k): v for k, v in FIG6B_PAPER_GAMMA.items()},
            "Nq2_markov_max_P_diff": float(np.max(np.abs(p2 - p2_markov))),
            "Nq2_markov_P_curve": [round(float(x), 6) for x in p2_markov[::5]],
            "Nq2_markov_gamma_curve": [round(float(x), 6) for x in g2_markov[::5]],
        },
        "trajectories": {
            "fig4_Nq1_chi32": r1,
            "fig4_Nq1_chi24": {
                k: v for k, v in r1_24.items() if k not in ("times", "P_avg", "gamma_avg")
            },
            "fig6_Nq2_chi40": r2,
            "fig6_Nq3_chi48": r3,
        },
    }
    save_result("bench_2f_goto2025_waveguide_qed", payload)
    return payload


if __name__ == "__main__":
    run()
