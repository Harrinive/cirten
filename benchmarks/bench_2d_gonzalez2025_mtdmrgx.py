"""Suite 2d: Gonzalez-Garcia et al. (Google Quantum AI, arXiv:2506.24109, Jun 2025) MTDMRG-X.

Branch B (1D-adapted transmon-coupler chain + digitized 2D reference scales):
Inspection of ``arXiv:2506.24109`` (Sec. V A-C, Figs. 4-6 & 13, Appendices D-E) confirms
that the 2D Hamiltonian cannot be quantitatively reconstructed verbatim: no numerical values
are reported for coupling efficiencies ``k_ij`` / strengths ``g_ij`` (Fig. 4a specifies them
only qualitatively by line transparency), anharmonicities ``eta_q, eta_c``, or the Fig. 6
bare/coupler frequencies (and Fig. 13 displays the 25 random Sec. V C 1 qubit frequencies
only as a continuous blue colormap with unlabelled coupler squares).

This benchmark matches all specifications explicitly reported in ``2506.24109`` — the Kerr
transmon + capacitive bilinear Hamiltonian (Eqs. 16-19, D11), local dimensions ``d_q = 4``,
``d_c = 3`` (Appendix E), multi-target bond-dimension scaling ``max_bond_dim = chi_state * |S|``
(Appendix E), Table II resonant subspaces, exchange/ZZ definitions (Eqs. 22-23), and
aggressor-target detuning sweep across ``[-280, +280] MHz`` (cf. Fig. 6b-c) — on an
interleaved 1D transmon-coupler chain:

1. Exact ED oracle on a 4-qubit + 3-coupler (7-site, ``dim = 648``) chain at baseline
   detuning ``Delta = +20 MHz`` AND across the full 12-point detuning sweep
   ``Delta = (omega_a - omega_t)/2pi in [-280, +280] MHz``, verifying 4-state doubly
   resonant manifolds, ``g(0)``, ``g(2)``, ``Delta g``, ``zeta(0)``, ``zeta(2)``, and
   ``Delta zeta`` against ``exact_diag`` to machine precision.
2. Monotonic ``max_bond_dim`` convergence (``chi_per_state in {6, 8, 12, 16}``) on a
   6-qubit + 5-coupler (11-site, ``d_q = 4, d_c = 3, dim = 995,328``) chain at ``d = 1``.
3. Distance scaling across all three Fig. 6a hop separations on the 11-site chain
   (``d = 1``: 0 idle qubits; ``d = 2``: 1 idle qubit; ``d = 3``: 2 idle qubits).
4. Full 12-point detuning sweep at ``d = 1`` and ``d = 2`` on the 11-site chain, capturing
   the avoided-crossing peak near ``Delta = 0`` and the anharmonicity resonances near
   ``Delta = +/- eta_q`` (``+/- 220 MHz``), alongside digitized Fig. 5b and Fig. 6b-c
   reference scales from ``2506.24109``.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from _common import save_result

import cirten

# Shared 1D-adapted transmon-coupler circuit parameters (GHz)
ETA_Q = 0.22
ETA_C = 0.25
G_QC = 0.085
G_QQ = 0.008
W_TARGET = 5.20
W_C_ON = 5.95
W_C_IDLE = 7.60
# Spectator frequencies chosen to avoid the accidental 4-excitation bare degeneracy
# (3*5.20 - 3*0.22 + 5.90 = 20.8400 GHz = 2*5.22 + 2*5.20) present at Q5 = 5.90 GHz.
W_SPECTATORS = (5.63, 5.81)

DETUNING_GRID_MHZ: list[int] = [
    -280,
    -240,
    -180,
    -100,
    -40,
    -15,
    15,
    40,
    100,
    180,
    240,
    280,
]

# Digitized from native 1874-DPI embedded PNGs of arXiv:2506.24109 Figs. 5b and 6b-c
# (verified against visual overlay plots).
PAPER_2506_24109_REFERENCE: dict[str, Any] = {
    "arxiv_id": "2506.24109",
    "branch": "B_1d_adapted_with_digitized_2d_scales",
    "two_d_parameters_reconstructible": False,
    "omitted_2d_parameters_evidence": {
        "couplings_kij_gij_and_stray": (
            "Sec. V A (p. 7, Eqs. 17-18) defines 2 g_ij = k_ij sqrt(omega_i omega_j) and "
            "Fig. 4a (p. 7) states line transparency indicates coupling strength qualitatively; "
            "no numerical values of k_ij, g_ij, or diagonal stray couplings appear in the paper."
        ),
        "anharmonicities_eta": (
            "Sec. V A (p. 6, Eq. 16) and Appendix D 1 (p. 16, Eqs. D4-D5) define eta_i "
            "without numerical values for qubits or couplers."
        ),
        "bare_and_coupler_frequencies": (
            "Sec. V C 1 (p. 8) samples 25 qubit frequencies randomly in 6-6.6 GHz and plots "
            "them only as a continuous blue colormap in Fig. 13 (p. 17) with unlabelled black "
            "coupler squares. Sec. V C 2 (Fig. 6, p. 10) and Appendix E (p. 17) omit bare "
            "qubit and ON/OFF coupler frequencies, reporting only the swept detuning range "
            "(omega_a - omega_t)/2pi in [-320, +320] MHz."
        ),
    },
    "directly_matched_specifications": {
        "hamiltonian_form": "Eqs. (16)-(19) and Eq. (D11): Kerr transmons + capacitive x_i x_j",
        "local_dims": {"d_q": 4, "d_c": 3, "source": "Appendix E (p. 17)"},
        "bond_dim_scaling": "max_bond_dim = chi_per_state * |S| (paper uses 20*|S|, App. E)",
        "target_subspaces": "Table II (p. 10) for n_exc in {0, 1, 2}",
        "observables": "Exchange g (Eq. 22, p. 9) and ZZ coupling zeta (Eq. 23, p. 9)",
        "detuning_window_MHz": [-320, 320],
        "reported_mtdmrgx_variance_range_GHz2": [1e-10, 1e-8],
    },
    "fig6b_delta_g_kHz_digitized": {
        "d1": {
            "p5_kHz": 0.071,
            "median_kHz": 0.934,
            "near_zero_p10_p90_kHz": [0.657, 15.82],
            "peak_kHz": 44.8,
            "peak_detuning_MHz": 227.6,
        },
        "d2": {
            "p5_kHz": 4.9e-6,
            "median_kHz": 4.14e-5,
            "near_zero_p10_p90_kHz": [2.0e-6, 2.18e-4],
            "peak_kHz": 1.95e-2,
            "peak_detuning_MHz": 318.4,
        },
        "d3": {
            "p5_kHz": 1.3e-7,
            "median_kHz": 7.1e-7,
            "near_zero_p10_p90_kHz": [3.0e-7, 1.8e-6],
            "peak_kHz": 2.0e-6,
            "peak_detuning_MHz": 176.8,
        },
    },
    "fig6c_delta_zeta_kHz_digitized": {
        "d1": {
            "p5_kHz": 0.115,
            "median_kHz": 2.24,
            "near_zero_p10_p90_kHz": [0.821, 16.01],
            "peak_kHz": 25.3,
            "peak_detuning_MHz": 190.3,
        },
        "d2": {
            "p5_kHz": 3.4e-6,
            "median_kHz": 4.88e-5,
            "near_zero_p10_p90_kHz": [7.4e-6, 6.77e-5],
            "peak_kHz": 1.40e-3,
            "peak_detuning_MHz": 316.5,
        },
        "d3": {
            "p5_kHz": 1.8e-6,
            "median_kHz": 1.01e-5,
            "near_zero_p10_p90_kHz": [8.7e-6, 3.48e-5],
            "peak_kHz": 2.8e-5,
            "peak_detuning_MHz": -0.9,
        },
        "note": (
            "Fig. 6c y-axis is in kHz with d=1 peaks at ~25 kHz (p. 10 prose prints '10 MHz', "
            "an apparent unit typo relative to Fig. 6c)."
        ),
    },
    "fig5b_localization_log10_varsigma_digitized": {
        "qubit_mean_by_d": {
            "0": -0.02,
            "1": -2.30,
            "2": -2.93,
            "3": -5.18,
            "4": -3.51,
            "5": -6.13,
            "6": -8.26,
            "7": -10.60,
            "8": -9.73,
            "9": -12.09,
            "10": -11.14,
            "11": -12.52,
            "12": -12.69,
        },
        "coupler_mean_by_d": {
            "0": -0.14,
            "1": -2.59,
            "2": -0.81,
            "3": -3.33,
            "4": -1.03,
            "5": -3.73,
            "6": -1.95,
            "7": -4.46,
            "8": -2.25,
            "9": -5.11,
            "10": -3.15,
            "11": -5.95,
            "12": -3.06,
            "13": -5.73,
        },
    },
}


def build_transmon_coupler_chain_d11(
    qubit_freqs: list[float],
    coupler_freqs: list[float],
    *,
    eta_q: float = ETA_Q,
    eta_c: float = ETA_C,
    g_qc: float = G_QC,
    g_qq: float = G_QQ,
    d_q: int = 4,
    d_c: int = 3,
) -> cirten.MPO:
    """Build interleaved Q0-C0-Q1-C1-...-Q_{N-1} transmon chain (2506.24109 Eq. D11)."""
    n_q = len(qubit_freqs)
    assert len(coupler_freqs) == n_q - 1
    n_sites = 2 * n_q - 1
    sites: list[cirten.Site] = []
    for k in range(n_sites):
        is_q = (k % 2) == 0
        d = d_q if is_q else d_c
        w = qubit_freqs[k // 2] if is_q else coupler_freqs[k // 2]
        eta = eta_q if is_q else eta_c
        a = np.diag(np.sqrt(np.arange(1, d, dtype=np.float64)), k=1)
        adag = a.T
        n_op = adag @ a
        h_loc = w * n_op - 0.5 * eta * (n_op @ n_op - n_op)
        x_op = a + adag
        sites.append(
            cirten.Site(
                dim=d,
                name="Q" if is_q else "C",
                evals=np.diag(h_loc).copy(),
                operators={"x": x_op, "h_loc": h_loc, "n": n_op},
            )
        )

    b = cirten.MPOBuilder(sites)
    for k in range(n_sites):
        b.add_local(k, "h_loc")
    g_mat = np.zeros((n_sites, n_sites), dtype=np.float64)
    for q in range(n_q - 1):
        i_q1 = 2 * q
        i_c = 2 * q + 1
        i_q2 = 2 * q + 2
        g_mat[i_q1, i_c] = g_qc
        g_mat[i_c, i_q2] = g_qc
        g_mat[i_q1, i_q2] = g_qq
    b.add_bilinear(g_mat, "x", label="xx")
    return b.build()


def _embed_q_cfg(n_sites: int, q_map: dict[int, int]) -> tuple[int, ...]:
    cfg = [0] * n_sites
    for q_idx, lvl in q_map.items():
        cfg[2 * q_idx] = lvl
    return tuple(cfg)


def _chain_layout_11site(
    distance: int, delta_mhz: float
) -> tuple[list[float], list[float], tuple[int, int]]:
    """Return ``(qubit_freqs, coupler_freqs, tgt_pair)`` for distance ``d in {1, 2, 3}``.

    Matches the Fig. 6a hop count of arXiv:2506.24109 on the 6-qubit + 5-coupler chain
    with fixed aggressor ``(Q0, Q1)``:
    - ``d = 1``: target ``(Q2, Q3)`` (0 intervening idle qubits, 1 idle coupler)
    - ``d = 2``: target ``(Q3, Q4)`` (1 intervening idle qubit, 2 idle couplers)
    - ``d = 3``: target ``(Q4, Q5)`` (2 intervening idle qubits, 3 idle couplers)
    """
    wa = W_TARGET + delta_mhz * 1e-3
    wt = W_TARGET
    ws0, ws1 = W_SPECTATORS
    if distance == 1:
        return [wa, wa, wt, wt, ws0, ws1], [W_C_ON, W_C_IDLE, W_C_ON, W_C_IDLE, W_C_IDLE], (2, 3)
    if distance == 2:
        return [wa, wa, ws0, wt, wt, ws1], [W_C_ON, W_C_IDLE, W_C_IDLE, W_C_ON, W_C_IDLE], (3, 4)
    if distance == 3:
        return [wa, wa, ws0, ws1, wt, wt], [W_C_ON, W_C_IDLE, W_C_IDLE, W_C_IDLE, W_C_ON], (4, 5)
    raise ValueError(f"Unsupported pair distance d={distance}; expected 1, 2, or 3")


def measure_target_pair_couplings(
    mpo: cirten.MPO,
    agg_pair: tuple[int, int],
    tgt_pair: tuple[int, int],
    *,
    chi_per_state: int = 16,
    max_sweeps: int = 14,
    tol_energy: float = 1e-10,
    svd_min: float = 1e-10,
    include_4res: bool = True,
) -> dict[str, Any]:
    """Compute target-pair exchange g and ZZ zeta for aggressor n_exc = 0, 2 (and optional 4-state n_exc = 1)."""
    n_sites = mpo.L
    a0, a1 = agg_pair
    t0, t1 = tgt_pair

    def cfg(va0: int, va1: int, vt0: int, vt1: int) -> tuple[int, ...]:
        return _embed_q_cfg(n_sites, {a0: va0, a1: va1, t0: vt0, t1: vt1})

    def solve_group(cfgs: list[tuple[int, ...]]) -> tuple[np.ndarray, float]:
        chi = max(6, chi_per_state * len(cfgs))
        if len(cfgs) == 1:
            st = cirten.dmrg(
                mpo,
                targets=cfgs[0],
                max_bond_dim=chi,
                svd_min=svd_min,
                max_sweeps=max_sweeps,
                tol_energy=tol_energy,
            )
            assert isinstance(st, cirten.StateResult)
            return np.array([float(st.energy)]), float(st.variance)
        sp = cirten.dmrg(
            mpo,
            targets=cfgs,
            max_bond_dim=chi,
            svd_min=svd_min,
            max_sweeps=max_sweeps,
            tol_energy=tol_energy,
        )
        assert isinstance(sp, cirten.SpectrumResult)
        return np.sort(sp.energies), float(np.max(sp.variances))

    e00_0, v1 = solve_group([cfg(0, 0, 0, 0)])
    e1_0, v2 = solve_group([cfg(0, 0, 1, 0), cfg(0, 0, 0, 1)])
    e11_0, v3 = solve_group([cfg(0, 0, 1, 1)])
    g_0 = 0.5 * float(e1_0[1] - e1_0[0])
    zeta_0 = float(e11_0[0] - (e1_0[0] + e1_0[1]) + e00_0[0])

    e00_2, v4 = solve_group([cfg(1, 1, 0, 0)])
    e1_2, v5 = solve_group([cfg(1, 1, 1, 0), cfg(1, 1, 0, 1)])
    e11_2, v6 = solve_group([cfg(1, 1, 1, 1)])
    g_2 = 0.5 * float(e1_2[1] - e1_2[0])
    zeta_2 = float(e11_2[0] - (e1_2[0] + e1_2[1]) + e00_2[0])

    variances = [v1, v2, v3, v4, v5, v6]
    out: dict[str, Any] = {
        "chi_per_state": int(chi_per_state),
        "g_nexc0_MHz": g_0 * 1e3,
        "g_nexc2_MHz": g_2 * 1e3,
        "delta_g_nexc2_MHz": abs(g_2 - g_0) * 1e3,
        "delta_g_nexc2_kHz": abs(g_2 - g_0) * 1e6,
        "zeta_nexc0_MHz": zeta_0 * 1e3,
        "zeta_nexc2_MHz": zeta_2 * 1e3,
        "delta_zeta_nexc2_MHz": abs(zeta_2 - zeta_0) * 1e3,
        "delta_zeta_nexc2_kHz": abs(zeta_2 - zeta_0) * 1e6,
    }
    if include_4res:
        cfgs_4res = [cfg(1, 0, 1, 0), cfg(0, 1, 1, 0), cfg(1, 0, 0, 1), cfg(0, 1, 0, 1)]
        e_4res, v_4res = solve_group(cfgs_4res)
        variances.append(v_4res)
        out["e_4res_GHz"] = [float(x) for x in e_4res]
    out["max_var_GHz2"] = float(max(variances))
    return out


def _ed_extract_7site(mpo_ed: cirten.MPO, wa: float, wt: float) -> dict[str, Any]:
    """Compute exact 7-site ED reference energies, g, zeta, and 4-state manifold."""
    ed_full = cirten.exact_diag(mpo_ed, n_states=648, dense_threshold=1024)
    energies = np.asarray(ed_full.energies, dtype=np.float64)

    def pick_subspace(cfgs: list[tuple[int, ...]], bare_e: float) -> np.ndarray:
        # Filter to eigenstates within +/- 0.50 GHz of bare energy for fast exact overlap matching
        cand = np.where(np.abs(energies - bare_e) <= 0.50)[0]
        ov_mat = np.vstack(
            [np.asarray(cirten.bare_overlaps(ed_full.states[int(i)], cfgs)) for i in cand]
        )
        sub_weight = np.sum(ov_mat, axis=1)
        top_local = np.argsort(sub_weight)[-len(cfgs) :]
        top_idx = cand[top_local]
        return np.sort(energies[top_idx])

    def cfg(va0: int, va1: int, vt0: int, vt1: int) -> tuple[int, ...]:
        return _embed_q_cfg(7, {0: va0, 1: va1, 2: vt0, 3: vt1})

    e00_0 = pick_subspace([cfg(0, 0, 0, 0)], 0.0)
    e1_0 = pick_subspace([cfg(0, 0, 1, 0), cfg(0, 0, 0, 1)], wt)
    e11_0 = pick_subspace([cfg(0, 0, 1, 1)], 2.0 * wt)
    e00_2 = pick_subspace([cfg(1, 1, 0, 0)], 2.0 * wa)
    e1_2 = pick_subspace([cfg(1, 1, 1, 0), cfg(1, 1, 0, 1)], 2.0 * wa + wt)
    e11_2 = pick_subspace([cfg(1, 1, 1, 1)], 2.0 * wa + 2.0 * wt)
    e_4res = pick_subspace(
        [cfg(1, 0, 1, 0), cfg(0, 1, 1, 0), cfg(1, 0, 0, 1), cfg(0, 1, 0, 1)],
        wa + wt,
    )

    g_0 = 0.5 * float(e1_0[1] - e1_0[0])
    g_2 = 0.5 * float(e1_2[1] - e1_2[0])
    zeta_0 = float(e11_0[0] - (e1_0[0] + e1_0[1]) + e00_0[0])
    zeta_2 = float(e11_2[0] - (e1_2[0] + e1_2[1]) + e00_2[0])

    return {
        "g_nexc0_MHz": g_0 * 1e3,
        "g_nexc2_MHz": g_2 * 1e3,
        "delta_g_nexc2_kHz": abs(g_2 - g_0) * 1e6,
        "zeta_nexc0_MHz": zeta_0 * 1e3,
        "zeta_nexc2_MHz": zeta_2 * 1e3,
        "delta_zeta_nexc2_kHz": abs(zeta_2 - zeta_0) * 1e6,
        "e_4res_GHz": [float(x) for x in e_4res],
    }


def _worker_7site_point(delta_mhz: float) -> dict[str, Any]:
    wa = W_TARGET + delta_mhz * 1e-3
    mpo_ed = build_transmon_coupler_chain_d11(
        [wa, wa, W_TARGET, W_TARGET],
        [W_C_ON, W_C_IDLE, W_C_ON],
        d_q=3,
        d_c=2,
    )
    ed = _ed_extract_7site(mpo_ed, wa, W_TARGET)
    mt = measure_target_pair_couplings(
        mpo_ed, (0, 1), (2, 3), chi_per_state=16, max_sweeps=16, include_4res=True
    )
    e4_err = float(np.max(np.abs(np.array(mt["e_4res_GHz"]) - np.array(ed["e_4res_GHz"]))))
    return {
        "detuning_MHz": float(delta_mhz),
        "g0_ed_MHz": ed["g_nexc0_MHz"],
        "g0_mtdmrgx_MHz": mt["g_nexc0_MHz"],
        "g0_err_MHz": abs(mt["g_nexc0_MHz"] - ed["g_nexc0_MHz"]),
        "zeta0_ed_MHz": ed["zeta_nexc0_MHz"],
        "zeta0_mtdmrgx_MHz": mt["zeta_nexc0_MHz"],
        "zeta0_err_MHz": abs(mt["zeta_nexc0_MHz"] - ed["zeta_nexc0_MHz"]),
        "delta_g_ed_kHz": ed["delta_g_nexc2_kHz"],
        "delta_g_mtdmrgx_kHz": mt["delta_g_nexc2_kHz"],
        "delta_g_err_kHz": abs(mt["delta_g_nexc2_kHz"] - ed["delta_g_nexc2_kHz"]),
        "delta_zeta_ed_kHz": ed["delta_zeta_nexc2_kHz"],
        "delta_zeta_mtdmrgx_kHz": mt["delta_zeta_nexc2_kHz"],
        "delta_zeta_err_kHz": abs(mt["delta_zeta_nexc2_kHz"] - ed["delta_zeta_nexc2_kHz"]),
        "e_4res_ed_GHz": ed["e_4res_GHz"],
        "e_4res_mtdmrgx_GHz": mt["e_4res_GHz"],
        "e_4res_max_err_GHz": e4_err,
        "max_var_GHz2": mt["max_var_GHz2"],
    }


def _worker_11site_chi(chi_ps: int) -> dict[str, Any]:
    qf, cf, tgt = _chain_layout_11site(distance=1, delta_mhz=20.0)
    mpo = build_transmon_coupler_chain_d11(qf, cf, d_q=4, d_c=3)
    return measure_target_pair_couplings(
        mpo, (0, 1), tgt, chi_per_state=chi_ps, max_sweeps=14, include_4res=True
    )


def _worker_11site_distance(distance: int) -> tuple[int, dict[str, Any]]:
    qf, cf, tgt = _chain_layout_11site(distance=distance, delta_mhz=20.0)
    mpo = build_transmon_coupler_chain_d11(qf, cf, d_q=4, d_c=3)
    res = measure_target_pair_couplings(
        mpo, (0, 1), tgt, chi_per_state=16, max_sweeps=14, include_4res=True
    )
    res["distance"] = int(distance)
    res["target_pair"] = list(tgt)
    return distance, res


def _worker_11site_detuning(args: tuple[int, float]) -> dict[str, Any]:
    distance, delta_mhz = args
    qf, cf, tgt = _chain_layout_11site(distance=distance, delta_mhz=delta_mhz)
    mpo = build_transmon_coupler_chain_d11(qf, cf, d_q=4, d_c=3)
    res = measure_target_pair_couplings(
        mpo, (0, 1), tgt, chi_per_state=12, max_sweeps=14, include_4res=False
    )
    return {
        "distance": int(distance),
        "detuning_MHz": float(delta_mhz),
        "g_nexc0_MHz": res["g_nexc0_MHz"],
        "g_nexc2_MHz": res["g_nexc2_MHz"],
        "delta_g_nexc2_kHz": res["delta_g_nexc2_kHz"],
        "zeta_nexc0_MHz": res["zeta_nexc0_MHz"],
        "zeta_nexc2_MHz": res["zeta_nexc2_MHz"],
        "delta_zeta_nexc2_kHz": res["delta_zeta_nexc2_kHz"],
        "max_var_GHz2": res["max_var_GHz2"],
    }


def run() -> dict[str, Any]:
    t0 = time.perf_counter()
    max_workers = max(1, min(4, int(os.environ.get("CIRTEN_BENCH_WORKERS", "2"))))

    # 1. Fixed 7-site ED oracle at Delta = +20 MHz + 12-point 7-site ED-checked detuning sweep
    ed_oracle = _worker_7site_point(20.0)

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        ed_sweep = list(ex.map(_worker_7site_point, DETUNING_GRID_MHZ))
        chi_sweep = list(ex.map(_worker_11site_chi, [6, 8, 12, 16]))
        dist_extra = dict(ex.map(_worker_11site_distance, [2, 3]))
        det_tasks = [(d, float(delta)) for d in (1, 2) for delta in DETUNING_GRID_MHZ]
        det_rows_all = list(ex.map(_worker_11site_detuning, det_tasks))

    # Assemble 11-site distance scaling at Delta = +20 MHz, chi_per_state = 16
    res_d1_c12 = next(r for r in chi_sweep if r["chi_per_state"] == 12)
    res_d1_c16 = dict(next(r for r in chi_sweep if r["chi_per_state"] == 16))
    res_d1_c16["distance"] = 1
    res_d1_c16["target_pair"] = [2, 3]
    res_d2_c16 = dist_extra[2]
    res_d3_c16 = dist_extra[3]

    det_11_d1 = [r for r in det_rows_all if r["distance"] == 1]
    det_11_d2 = [r for r in det_rows_all if r["distance"] == 2]

    # Convergence and verification metrics
    chi_vars = [r["max_var_GHz2"] for r in chi_sweep]
    chi_var_monotonic = all(chi_vars[i + 1] <= chi_vars[i] for i in range(len(chi_vars) - 1))
    chi_conv_g_mhz = abs(res_d1_c16["g_nexc0_MHz"] - res_d1_c12["g_nexc0_MHz"])
    chi_conv_z_mhz = abs(res_d1_c16["zeta_nexc0_MHz"] - res_d1_c12["zeta_nexc0_MHz"])
    chi_conv_dg_khz = abs(res_d1_c16["delta_g_nexc2_kHz"] - res_d1_c12["delta_g_nexc2_kHz"])
    chi_conv_dz_khz = abs(res_d1_c16["delta_zeta_nexc2_kHz"] - res_d1_c12["delta_zeta_nexc2_kHz"])

    ed_sweep_max_e4_err = max(r["e_4res_max_err_GHz"] for r in ed_sweep)
    ed_sweep_max_dg_err = max(r["delta_g_err_kHz"] for r in ed_sweep)
    ed_sweep_max_dz_err = max(r["delta_zeta_err_kHz"] for r in ed_sweep)
    ed_sweep_max_var = max(r["max_var_GHz2"] for r in ed_sweep)

    det_11_max_var = max(r["max_var_GHz2"] for r in det_rows_all)
    det_11_d2_always_below_d1 = all(
        r2["delta_g_nexc2_kHz"] < r1["delta_g_nexc2_kHz"]
        and r2["delta_zeta_nexc2_kHz"] < r1["delta_zeta_nexc2_kHz"]
        for r1, r2 in zip(det_11_d1, det_11_d2, strict=True)
    )
    # Peak contrast on 11-site d=1: anharmonicity peaks (|Delta|=240 MHz) exceed off-resonance valley (Delta=+40 MHz)
    d1_by_det = {int(r["detuning_MHz"]): r for r in det_11_d1}
    d1_peak_dg_khz = max(r["delta_g_nexc2_kHz"] for r in det_11_d1)
    d1_peak_dz_khz = max(r["delta_zeta_nexc2_kHz"] for r in det_11_d1)
    d2_peak_dg_khz = max(r["delta_g_nexc2_kHz"] for r in det_11_d2)
    d2_peak_dz_khz = max(r["delta_zeta_nexc2_kHz"] for r in det_11_d2)
    resonance_peaks_resolved = (
        d1_by_det[240]["delta_g_nexc2_kHz"] > 5.0 * d1_by_det[40]["delta_g_nexc2_kHz"]
        and d1_by_det[-240]["delta_g_nexc2_kHz"] > 5.0 * d1_by_det[40]["delta_g_nexc2_kHz"]
        and d1_by_det[240]["delta_zeta_nexc2_kHz"] > 10.0 * d1_by_det[40]["delta_zeta_nexc2_kHz"]
        and d1_by_det[-15]["delta_g_nexc2_kHz"] > 3.0 * d1_by_det[40]["delta_g_nexc2_kHz"]
    )

    passed = (
        ed_oracle["e_4res_max_err_GHz"] < 1e-11
        and ed_oracle["g0_err_MHz"] < 1e-7
        and ed_oracle["max_var_GHz2"] < 1e-11
        and ed_sweep_max_e4_err < 1e-11
        and ed_sweep_max_dg_err < 1e-5
        and ed_sweep_max_dz_err < 1e-5
        and ed_sweep_max_var < 1e-10
        and chi_var_monotonic
        and chi_conv_g_mhz < 1e-6
        and chi_conv_z_mhz < 1e-6
        and chi_conv_dg_khz < 1e-3
        and chi_conv_dz_khz < 1e-2
        and res_d1_c16["max_var_GHz2"] < 1e-9
        and res_d2_c16["max_var_GHz2"] < 1e-9
        and res_d3_c16["max_var_GHz2"] < 1e-11
        and res_d3_c16["delta_g_nexc2_kHz"]
        < res_d2_c16["delta_g_nexc2_kHz"]
        < res_d1_c16["delta_g_nexc2_kHz"]
        and res_d3_c16["delta_zeta_nexc2_kHz"]
        < res_d2_c16["delta_zeta_nexc2_kHz"]
        < res_d1_c16["delta_zeta_nexc2_kHz"]
        and det_11_max_var < 1e-7
        and det_11_d2_always_below_d1
        and resonance_peaks_resolved
    )

    payload: dict[str, Any] = {
        "passed": bool(passed),
        "wall_s": round(time.perf_counter() - t0, 2),
        "max_workers": max_workers,
        "model_parameters": {
            "eta_q_GHz": ETA_Q,
            "eta_c_GHz": ETA_C,
            "g_qc_GHz": G_QC,
            "g_qq_GHz": G_QQ,
            "w_target_GHz": W_TARGET,
            "w_c_on_GHz": W_C_ON,
            "w_c_idle_GHz": W_C_IDLE,
            "w_spectators_GHz": list(W_SPECTATORS),
            "detuning_grid_MHz": DETUNING_GRID_MHZ,
            "svd_min": 1e-10,
            "tol_energy_GHz": 1e-10,
        },
        "paper_2506_24109_reference": PAPER_2506_24109_REFERENCE,
        "ed_7site_oracle": ed_oracle,
        "detuning_sweep_7site_ed_check": {
            "points": ed_sweep,
            "max_e_4res_err_GHz": ed_sweep_max_e4_err,
            "max_delta_g_err_kHz": ed_sweep_max_dg_err,
            "max_delta_zeta_err_kHz": ed_sweep_max_dz_err,
            "max_var_GHz2": ed_sweep_max_var,
        },
        "array_11site_chi_sweep_d1": chi_sweep,
        "chi_convergence": {
            "chi_per_state_values": [6, 8, 12, 16],
            "max_var_monotonic_decreasing": bool(chi_var_monotonic),
            "delta_g0_12_vs_16_MHz": chi_conv_g_mhz,
            "delta_zeta0_12_vs_16_MHz": chi_conv_z_mhz,
            "delta_dg_12_vs_16_kHz": chi_conv_dg_khz,
            "delta_dz_12_vs_16_kHz": chi_conv_dz_khz,
        },
        "array_11site_d1_chi12": res_d1_c12,
        "array_11site_d1_chi16": res_d1_c16,
        "array_11site_d2_chi16": res_d2_c16,
        "array_11site_d3_chi16": res_d3_c16,
        "detuning_sweep_11site": {
            "chi_per_state": 12,
            "d1": det_11_d1,
            "d2": det_11_d2,
            "max_var_GHz2": det_11_max_var,
            "d2_strictly_below_d1_all_points": bool(det_11_d2_always_below_d1),
            "d1_peak_delta_g_kHz": d1_peak_dg_khz,
            "d1_peak_delta_zeta_kHz": d1_peak_dz_khz,
            "d2_peak_delta_g_kHz": d2_peak_dg_khz,
            "d2_peak_delta_zeta_kHz": d2_peak_dz_khz,
            "resonance_peaks_resolved": bool(resonance_peaks_resolved),
        },
    }
    save_result("bench_2d_gonzalez2025_mtdmrgx", payload)
    return payload


if __name__ == "__main__":
    run()
