"""Suite 2c: Lange et al. (arXiv:2504.10298v2, Dec 2025) Crosstalk & MBL in Qubit Ladders.

Quantitatively reproduces all three superconducting ladder architectures of Lange et al.
(arXiv:2504.10298v2) using ONLY ``cirten``'s public top-level API against vector-PDF points
extracted from Figs. 2(a-b), 3, 4(a) (incl. inset), 7, and 8(a-b):

1. Exact ED oracle on a 4-qubit (2x2) Aubry-Andre transmon ladder (d=4, T=5 MHz): all 16
   Walsh-Hadamard Pauli-Z weights w_n match ``exact_diag`` to < 1e-12 GHz.
2. Full 8-qubit (4x2) static Aubry-Andre transmon ladder at the paper's exact cutoff d=6
   (6^8 = 1,679,616 dim, Table I / Eq. 9): all 256 computational states across T in {2, 5, 10}
   MHz solved via hybrid single-target DMRG-X (128 non-resonant n3=n6 states) and 2-target
   MTDMRG-X (64 near-resonant q3-q6 pairs, delta_nu = 1.29 MHz), verified against Fig. 2(a-b)
   (all 10 NN |w_n|, NNN diagonal, 3-body plaquette, resonant q3-q6 purple/orange weights, and
   3-way exact IPR for all / n3!=n6 / n3=n6).
3. Sec. III.B transmon qubits + floating tunable transmon couplers (E_C,c = 0.15 GHz,
   T_c^2 / T = 1.2 GHz, opposite-sign s = -1, d = 6):
   - All 10 isolated dimers across T in {2, 4, 6, 8, 10, 12, 16, 20} MHz verified via
     ``exact_diag`` against Fig. 4(a) inset g_c and static-coupling baseline.
   - Full 18-site (8 qubits + 10 couplers, 6^18 ~ 1.02e14 dim) ladder across T in {2, 4, 6, 10}
     MHz solving Eq. (21) nearest-neighbor zeta_ij and strength-3 extended-Hamming OA16 IPR via
     DMRG-X / 2-target MTDMRG-X, verified directly against Figs. 3 and 4(a).
4. Sec. IV Table II half-flux fluxonium qubits (d=8) + same-sign (s=+1) transmon couplers (d=6):
   - All 10 isolated dimers across T in {100, 120, 140, 160, 180} MHz verified via ``exact_diag``
     against Fig. 7 optimal T_c(T) and Fig. 8(a) decoupled-pair ZZ curve.
   - Full 18-site (8 fluxoniums + 10 transmon couplers, 8^8 * 6^10 ~ 1.01e15 dim) ladder across
     T in {100, 120, 140, 160, 180} MHz solving Eq. (21) zeta_ij and OA16 IPR via DMRG-X,
     verified directly against Figs. 8(a) and 8(b).
"""

from __future__ import annotations

import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from _common import save_result
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar

import cirten

# ---------------------------------------------------------------------------
# Paper layout, Table I / Eq. (9), Table II, and vector-extracted references
# ---------------------------------------------------------------------------
# Fig. 1 qubit numbering (0-indexed 0..7 for q1..q8):
#   Top leg (y=2): q1(0) - q2(1) - q3(2) - q4(3)
#   Bot leg (y=1): q5(4) - q6(5) - q7(6) - q8(7)
# 10 nearest-neighbor edges ordered identically to Table II couplers c_ij:
LADDER_EDGES: list[tuple[int, int]] = [
    (0, 1),  # c12
    (0, 4),  # c15
    (1, 5),  # c26
    (4, 5),  # c56
    (1, 2),  # c23
    (2, 6),  # c37
    (5, 6),  # c67
    (2, 3),  # c34
    (3, 7),  # c48
    (6, 7),  # c78
]
# 6 diagonal next-nearest-neighbor pairs (Fig. 2a green curves):
LADDER_NNN_DIAG: list[tuple[int, int]] = [(0, 5), (4, 1), (1, 6), (5, 2), (2, 7), (6, 3)]
# 12 three-body L-shaped plaquette triples (Fig. 2a blue curves):
LADDER_PLAQUETTE_TRIPLES: list[tuple[int, int, int]] = [
    (0, 1, 4),
    (0, 1, 5),
    (0, 4, 5),
    (1, 4, 5),
    (1, 2, 5),
    (1, 2, 6),
    (1, 5, 6),
    (2, 5, 6),
    (2, 3, 6),
    (2, 3, 7),
    (2, 6, 7),
    (3, 6, 7),
]

# Column-major bandwidth-2 MPS order for 8-site ladder: (q1, q5, q2, q6, q3, q7, q4, q8).
# Resonant diagonal pair (q6, q3) = raw (5, 2) occupies adjacent MPS sites (3, 4).
MPS8_TO_Q: list[int] = [0, 4, 1, 5, 2, 6, 3, 7]
Q_TO_MPS8: dict[int, int] = {q: m for m, q in enumerate(MPS8_TO_Q)}

# Column-major MPS order for 18-site ladder (8 qubits idx 0..7 + 10 couplers idx 8..17):
#   col0: q1(0), c15(9), q5(4), c12(8), c56(11)
#   col1: q2(1), c26(10), q6(5), c23(12), c67(14)
#   col2: q3(2), c37(13), q7(6), c34(15), c78(17)
#   col3: q4(3), c48(16), q8(7)
# Yields uniform MPO bond dimension 4 across the interior.
ORDER18: list[int] = [0, 9, 4, 8, 11, 1, 10, 5, 12, 14, 2, 13, 6, 15, 17, 3, 16, 7]
INV_ORDER18: dict[int, int] = {raw: pos for pos, raw in enumerate(ORDER18)}
QPOS18: list[int] = [INV_ORDER18[q] for q in range(8)]

# Extended Hamming [8, 4, 4] strength-3 orthogonal array (16 balanced computational states):
# every 1-, 2-, and 3-qubit marginal is exactly uniform, estimating the 256-state mean IPR
# accurately on 18-site ladders.
_HAMMING84_GEN = np.array(
    [
        [1, 0, 0, 0, 0, 1, 1, 1],
        [0, 1, 0, 0, 1, 0, 1, 1],
        [0, 0, 1, 0, 1, 1, 0, 1],
        [0, 0, 0, 1, 1, 1, 1, 0],
    ],
    dtype=int,
)
OA16_QBITS: list[tuple[int, ...]] = [
    tuple(((np.array([(m >> k) & 1 for k in range(4)]) @ _HAMMING84_GEN) % 2).tolist())
    for m in range(16)
]

# Table II: Fluxonium qubits (EC, EJ, EL, paper_nu, paper_alpha) in GHz at Phi_ext = 0.5 Phi_0
TABLE2_FLUXONIUMS: list[tuple[float, float, float, float, float]] = [
    (1.05, 5.54, 0.93, 0.254, 4.270),  # q1
    (1.18, 5.36, 1.35, 0.635, 3.649),  # q2
    (0.92, 4.57, 0.98, 0.352, 3.272),  # q3
    (0.97, 4.97, 1.31, 0.512, 3.231),  # q4
    (1.05, 5.02, 1.21, 0.505, 3.449),  # q5
    (0.86, 4.48, 0.94, 0.302, 3.207),  # q6
    (1.14, 5.29, 1.29, 0.573, 3.638),  # q7
    (0.82, 4.11, 0.79, 0.261, 3.059),  # q8
]
# Table II: Transmon couplers (q_u, q_v, EC, EJ, paper_nu) in GHz
TABLE2_COUPLERS: list[tuple[int, int, float, float, float]] = [
    (0, 1, 0.33, 17.8, 6.525),  # c12
    (0, 4, 0.28, 17.7, 6.017),  # c15
    (1, 5, 0.32, 18.8, 6.617),  # c26
    (4, 5, 0.29, 17.6, 6.100),  # c56
    (1, 2, 0.27, 19.2, 6.170),  # c23
    (2, 6, 0.28, 19.7, 6.363),  # c37
    (5, 6, 0.31, 15.1, 5.809),  # c67
    (2, 3, 0.29, 20.3, 6.573),  # c34
    (3, 7, 0.31, 15.5, 5.890),  # c48
    (6, 7, 0.29, 17.3, 6.045),  # c78
]

# Vector-PDF reference data extracted via `pdftocairo -svg` from arXiv:2504.10298v2
# and visually verified via sub-pixel 200-DPI PNG overlays.
PAPER_FIG2A: dict[float, dict[str, Any]] = {
    2.0: {
        "nn_min_MHz": 0.003843,
        "nn_median_MHz": 0.004705,
        "nn_max_MHz": 0.016223,
        "nnn_diag_max_MHz": 0.000019,
        "three_body_max_MHz": 0.000010,
        "res_36_w2_MHz": [1.603e-6, 1.870e-6],
        "res_36_w3_MHz": [2.32e-8, 2.33e-8],
    },
    5.0: {
        "nn_min_MHz": 0.022167,
        "nn_median_MHz": 0.029330,
        "nn_max_MHz": 0.097828,
        "nnn_diag_max_MHz": 0.000720,
        "three_body_max_MHz": 0.000367,
        "res_36_w2_MHz": [0.000380, 0.000429],
        "res_36_w3_MHz": [0.000033, 0.000033],
    },
    10.0: {
        "nn_min_MHz": 0.071838,
        "nn_median_MHz": 0.121544,
        "nn_max_MHz": 0.415043,
        "nnn_diag_max_MHz": 0.009607,
        "three_body_max_MHz": 0.004937,
        "res_36_w2_MHz": [0.015817, 0.016017],
        "res_36_w3_MHz": [0.003206, 0.003207],
    },
}
PAPER_FIG2B: dict[float, dict[str, float]] = {
    2.0: {"ipr_all": 0.99832, "ipr_n3_ne_n6": 0.99795, "ipr_n3_eq_n6": 0.99869},
    5.0: {"ipr_all": 0.97757, "ipr_n3_ne_n6": 0.96400, "ipr_n3_eq_n6": 0.99113},
    10.0: {"ipr_all": 0.84190, "ipr_n3_ne_n6": 0.72857, "ipr_n3_eq_n6": 0.95521},
}
PAPER_FIG3_FIG4: dict[float, dict[str, float]] = {
    2.0: {
        "nn_min_MHz": 0.000532,
        "nn_med_MHz": 0.000558,
        "nn_max_MHz": 0.000662,
        "ipr": 0.95579,
        "gc_MHz": 85.934,
    },
    4.0: {
        "nn_min_MHz": 0.002066,
        "nn_med_MHz": 0.002207,
        "nn_max_MHz": 0.002604,
        "ipr": 0.91427,
        "gc_MHz": 121.591,
    },
    6.0: {
        "nn_min_MHz": 0.004461,
        "nn_med_MHz": 0.004932,
        "nn_max_MHz": 0.005767,
        "ipr": 0.87419,
        "gc_MHz": 148.991,
    },
    8.0: {
        "nn_min_MHz": 0.007480,
        "nn_med_MHz": 0.008823,
        "nn_max_MHz": 0.010103,
        "ipr": 0.83389,
        "gc_MHz": 172.118,
    },
    10.0: {
        "nn_min_MHz": 0.010746,
        "nn_med_MHz": 0.014120,
        "nn_max_MHz": 0.015570,
        "ipr": 0.78833,
        "gc_MHz": 192.511,
    },
    12.0: {
        "nn_min_MHz": 0.013743,
        "nn_med_MHz": 0.020654,
        "nn_max_MHz": 0.022139,
        "ipr": 0.73129,
        "gc_MHz": 210.992,
    },
    16.0: {
        "nn_min_MHz": 0.018113,
        "nn_med_MHz": 0.035694,
        "nn_max_MHz": 0.043603,
        "ipr": 0.58884,
        "gc_MHz": 243.843,
    },
    20.0: {
        "nn_min_MHz": 0.035308,
        "nn_med_MHz": 0.057324,
        "nn_max_MHz": 0.125825,
        "ipr": 0.50345,
        "gc_MHz": 272.869,
    },
}
PAPER_FIG7_FIG8: dict[float, dict[str, float]] = {
    100.0: {
        "Tc_opt_MHz": 487.073,
        "decoupled_zz_kHz": 0.74960,
        "full_zz_kHz": 0.73731,
        "ipr": 0.96316,
    },
    120.0: {
        "Tc_opt_MHz": 533.535,
        "decoupled_zz_kHz": 1.07731,
        "full_zz_kHz": 1.05587,
        "ipr": 0.95576,
    },
    140.0: {
        "Tc_opt_MHz": 576.250,
        "decoupled_zz_kHz": 1.46334,
        "full_zz_kHz": 1.42921,
        "ipr": 0.94829,
    },
    160.0: {
        "Tc_opt_MHz": 616.010,
        "decoupled_zz_kHz": 1.90740,
        "full_zz_kHz": 1.85631,
        "ipr": 0.94101,
    },
    180.0: {
        "Tc_opt_MHz": 653.333,
        "decoupled_zz_kHz": 2.40919,
        "full_zz_kHz": 2.33612,
        "ipr": 0.93349,
    },
}


# ---------------------------------------------------------------------------
# Site & MPO builders (strictly public top-level `cirten` API)
# ---------------------------------------------------------------------------
def aubry_andre_freqs(nx: int, ny: int, w_bar: float = 5.8, delta: float = 0.33) -> np.ndarray:
    """Lange et al. Eq. (9) quasi-periodic qubit frequencies matching Fig. 1 / Table I.

    Top leg (q1..q_nx) has y = 2; bottom leg (q_{nx+1}..q_{2nx}) has y = 1.
    """
    freqs: list[float] = []
    for y in range(ny, 0, -1):
        for x in range(1, nx + 1):
            arg = np.pi * x * (y + np.sqrt(y * y + 4.0))
            freqs.append(w_bar + delta * np.sqrt(2.0) * np.sin(arg))
    return np.array(freqs, dtype=np.float64)


def transmon_site_from_ej(
    ej_ghz: float, ec_ghz: float = 0.2, d: int = 6, name: str = "T"
) -> cirten.Site:
    """Duffing transmon site (Lange Eqs. 7-8) with real antisymmetric p_real = n_zpf (b^dag - b).

    Since n_q = i * p_real, every capacitive term T n_i n_j = -T p_real_i p_real_j is
    strictly real symmetric with zero loop gauge error on closed ladder plaquettes.
    """
    nu = float(np.sqrt(8.0 * ec_ghz * ej_ghz) - ec_ghz)
    n_zpf = float((ej_ghz / (32.0 * ec_ghz)) ** 0.25)
    b = np.diag(np.sqrt(np.arange(1, d, dtype=np.float64)), k=1)
    bdag = b.T
    num = bdag @ b
    h_loc = nu * num - 0.5 * ec_ghz * (num @ num - num)
    p_real = n_zpf * (bdag - b)
    return cirten.Site(
        dim=d,
        name=name,
        evals=np.diag(h_loc).copy(),
        operators={"p_real": p_real, "n_num": num, "h_loc": h_loc},
    )


def transmon_site(freq_ghz: float, ec_ghz: float = 0.2, d: int = 6, name: str = "T") -> cirten.Site:
    """Duffing transmon site specified by qubit transition frequency nu = sqrt(8 E_J E_C) - E_C."""
    ej = (freq_ghz + ec_ghz) ** 2 / (8.0 * ec_ghz)
    return transmon_site_from_ej(ej, ec_ghz=ec_ghz, d=d, name=name)


def fluxonium_site(
    ej_ghz: float,
    ec_ghz: float,
    el_ghz: float,
    *,
    flux_ext: float = 0.5,
    d: int = 8,
    n_osc: int = 60,
    name: str = "F",
) -> tuple[cirten.Site, np.ndarray]:
    """Single fluxonium H = 4 E_C n^2 + (E_L/2) phi^2 - E_J cos(phi + 2*pi*flux_ext) (Eq. 22)."""
    a = np.diag(np.sqrt(np.arange(1, n_osc, dtype=np.float64)), k=1)
    adag = a.T
    phi_zpf = (2.0 * ec_ghz / el_ghz) ** 0.25
    phi_ho = phi_zpf * (a + adag)
    p_real_ho = (1.0 / (2.0 * phi_zpf)) * (adag - a)  # n = i * p_real
    x_vals, u_phi = eigh(phi_ho)
    cos_mat = (u_phi * np.cos(x_vals + 2.0 * np.pi * flux_ext)[None, :]) @ u_phi.T
    h_ho = (
        -4.0 * ec_ghz * (p_real_ho @ p_real_ho)
        + 0.5 * el_ghz * (phi_ho @ phi_ho)
        - ej_ghz * cos_mat
    )
    h_ho = 0.5 * (h_ho + h_ho.T)
    evals, evecs = eigh(h_ho)
    v = evecs[:, :d].copy()
    phi_loc = v.T @ phi_ho @ v
    for k in range(1, d):
        if phi_loc[k, 0] < 0.0:
            v[:, k] *= -1.0
    p_loc = 0.5 * ((v.T @ p_real_ho @ v) - (v.T @ p_real_ho @ v).T)
    e_shifted = evals[:d] - evals[0]
    site = cirten.Site(
        dim=d,
        name=name,
        evals=e_shifted,
        operators={"p_real": p_loc, "h_loc": np.diag(e_shifted)},
    )
    return site, evals[:d]


def build_static_ladder_mpo(
    nx: int, ny: int, t_ghz: float, *, d: int = 6, w_bar: float = 5.8, delta: float = 0.33
) -> tuple[cirten.MPO, list[tuple[int, int]], dict[int, int]]:
    """Build static-coupled nx x ny transmon ladder in column-major bandwidth-2 MPS order."""
    freqs = aubry_andre_freqs(nx, ny, w_bar=w_bar, delta=delta)
    # Raw idx: top leg (y=2) = 0..nx-1, bottom leg (y=1) = nx..2*nx-1
    mps_to_q: list[int] = []
    for x in range(nx):
        for row in range(ny):
            mps_to_q.append(row * nx + x)
    q_to_mps = {q: m for m, q in enumerate(mps_to_q)}
    n_q = nx * ny
    sites = [transmon_site(float(freqs[q]), ec_ghz=0.2, d=d, name=f"q{q + 1}") for q in mps_to_q]

    edges_q: list[tuple[int, int]] = []
    for row in range(ny):
        for x in range(nx - 1):
            edges_q.append((row * nx + x, row * nx + x + 1))
    for x in range(nx):
        for row in range(ny - 1):
            edges_q.append((row * nx + x, (row + 1) * nx + x))

    mat = np.zeros((n_q, n_q), dtype=np.float64)
    for u, v in edges_q:
        mu, mv = q_to_mps[u], q_to_mps[v]
        mat[min(mu, mv), max(mu, mv)] = -t_ghz

    builder = cirten.MPOBuilder(sites)
    for i in range(n_q):
        builder.add_local(i, "h_loc")
    builder.add_bilinear(mat, "p_real", label="cap")
    return builder.build(), edges_q, q_to_mps


def build_dimer_coupler_mpo(
    q1: cirten.Site,
    c_site: cirten.Site,
    q2: cirten.Site,
    t_ghz: float,
    tc_ghz: float,
    *,
    sign_s: float,
) -> cirten.MPO:
    """Build 3-site (Q1, C, Q2) MPO with H_int = T n1 n2 + Tc (n1 nc + s n2 nc)."""
    mat = np.zeros((3, 3), dtype=np.float64)
    mat[0, 2] = -t_ghz
    mat[0, 1] = -tc_ghz
    mat[1, 2] = -sign_s * tc_ghz
    builder = cirten.MPOBuilder([q1, c_site, q2])
    for i in range(3):
        builder.add_local(i, "h_loc")
    builder.add_bilinear(mat, "p_real", label="cap")
    return builder.build()


def build_18site_ladder_mpo(
    q_sites: list[cirten.Site],
    c_sites: list[cirten.Site],
    t_ghz: float,
    tc_ghz: float,
    *,
    sign_s: float,
) -> cirten.MPO:
    """Build full 18-site (8 qubits + 10 couplers) Lange Fig. 1 ladder MPO (bond dim 4)."""
    raw_sites = list(q_sites) + list(c_sites)
    mat_raw = np.zeros((18, 18), dtype=np.float64)
    for c_idx, (u, v) in enumerate(LADDER_EDGES):
        c_node = 8 + c_idx
        mat_raw[u, v] = mat_raw[v, u] = -t_ghz
        mat_raw[u, c_node] = mat_raw[c_node, u] = -tc_ghz
        mat_raw[v, c_node] = mat_raw[c_node, v] = -sign_s * tc_ghz

    ordered_sites = [raw_sites[i] for i in ORDER18]
    mat = np.zeros((18, 18), dtype=np.float64)
    for i in range(18):
        for j in range(i + 1, 18):
            if mat_raw[i, j] != 0.0:
                a, b_ = INV_ORDER18[i], INV_ORDER18[j]
                mat[min(a, b_), max(a, b_)] = mat_raw[i, j]

    builder = cirten.MPOBuilder(ordered_sites)
    for i in range(18):
        builder.add_local(i, "h_loc")
    builder.add_bilinear(mat, "p_real", label="cap")
    return builder.build()


# ---------------------------------------------------------------------------
# Parallel worker routines (top-level picklable)
# ---------------------------------------------------------------------------
_WORKER_MPO: cirten.MPO | None = None


def _init_worker_mpo(mpo: cirten.MPO) -> None:
    global _WORKER_MPO
    _WORKER_MPO = mpo


def _solve_ladder8_task(
    task: tuple[str, tuple[tuple[int, ...], ...], int, int],
) -> list[tuple[tuple[int, ...], float, float, float, bool]]:
    """Solve a single non-resonant state or a resonant (q3, q6) pair on the 4x2 d=6 ladder.

    Uses exact energy variance ``st.std`` to trigger one adaptive bond-dimension escalation
    (``chi + 8``, ``sweeps + 6``) whenever a targeted interior state exceeds ``1.0 MHz``.
    """
    assert _WORKER_MPO is not None
    kind, cfgs, chi, sweeps = task
    refined = False
    if kind == "single":
        cfg = cfgs[0]
        st = cirten.dmrg(
            _WORKER_MPO,
            targets=cfg,
            max_bond_dim=chi,
            max_sweeps=sweeps,
            tol_energy=1e-9,
            check_hermitian=False,
        )
        assert isinstance(st, cirten.StateResult)
        if st.std > 1e-3:
            st_hi = cirten.dmrg(
                _WORKER_MPO,
                targets=cfg,
                max_bond_dim=chi + 8,
                max_sweeps=sweeps + 6,
                tol_energy=1e-9,
                check_hermitian=False,
            )
            assert isinstance(st_hi, cirten.StateResult)
            if st_hi.std < st.std:
                st = st_hi
                refined = True
        ov_res = cirten.bare_overlaps(st, exact_dim_limit=2_000_000)
        assert isinstance(ov_res, dict)
        return [(cfg, float(st.energy), float(ov_res["ipr"]), float(st.std), refined)]

    sp = cirten.dmrg(
        _WORKER_MPO,
        targets=list(cfgs),
        max_bond_dim=chi,
        max_sweeps=sweeps,
        tol_energy=1e-9,
        check_hermitian=False,
    )
    assert isinstance(sp, cirten.SpectrumResult)
    if max(s.std for s in sp.states) > 1e-3:
        sp_hi = cirten.dmrg(
            _WORKER_MPO,
            targets=list(cfgs),
            max_bond_dim=chi + 8,
            max_sweeps=sweeps + 6,
            tol_energy=1e-9,
            check_hermitian=False,
        )
        assert isinstance(sp_hi, cirten.SpectrumResult)
        if max(s.std for s in sp_hi.states) < max(s.std for s in sp.states):
            sp = sp_hi
            refined = True
    matched = cirten.match_bare_states(sp, list(cfgs))
    out: list[tuple[tuple[int, ...], float, float, float, bool]] = []
    for s_i, c_i in zip(matched["state_indices"], matched["config_indices"], strict=True):
        st = sp.states[int(s_i)]
        ov_res = cirten.bare_overlaps(st, exact_dim_limit=2_000_000)
        assert isinstance(ov_res, dict)
        out.append((cfgs[int(c_i)], float(st.energy), float(ov_res["ipr"]), float(st.std), refined))
    return out


def _solve_18site_task(
    task: tuple[str, tuple[tuple[int, ...], ...], int, int, bool],
) -> list[tuple[tuple[int, ...], float, float | None, float]]:
    """Solve one state or one resonant (q3, q6) pair on an 18-site qubit+coupler ladder."""
    assert _WORKER_MPO is not None
    kind, qbit_list, chi, sweeps, need_ipr = task
    cfgs_18: list[tuple[int, ...]] = []
    for qb in qbit_list:
        c = [0] * 18
        for qi, bit in enumerate(qb):
            c[QPOS18[qi]] = bit
        cfgs_18.append(tuple(c))

    if kind == "single":
        st = cirten.dmrg(
            _WORKER_MPO,
            targets=cfgs_18[0],
            max_bond_dim=chi,
            max_sweeps=sweeps,
            tol_energy=1e-10,
            check_hermitian=False,
        )
        assert isinstance(st, cirten.StateResult)
        ipr_val: float | None = None
        if need_ipr:
            ov_res = cirten.bare_overlaps(st, n_samples=8192, seed=42)
            assert isinstance(ov_res, dict)
            ipr_val = float(ov_res["ipr"])
        return [(qbit_list[0], float(st.energy), ipr_val, float(st.std))]

    sp = cirten.dmrg(
        _WORKER_MPO,
        targets=cfgs_18,
        max_bond_dim=chi,
        max_sweeps=sweeps,
        tol_energy=1e-10,
        check_hermitian=False,
    )
    assert isinstance(sp, cirten.SpectrumResult)
    matched = cirten.match_bare_states(sp, cfgs_18)
    out: list[tuple[tuple[int, ...], float, float | None, float]] = []
    for s_i, c_i in zip(matched["state_indices"], matched["config_indices"], strict=True):
        st = sp.states[int(s_i)]
        ipr_val = None
        if need_ipr:
            ov_res = cirten.bare_overlaps(st, n_samples=8192, seed=42)
            assert isinstance(ov_res, dict)
            ipr_val = float(ov_res["ipr"])
        out.append((qbit_list[int(c_i)], float(st.energy), ipr_val, float(st.std)))
    return out


# ---------------------------------------------------------------------------
# Dimer optimization helpers (verified through `cirten.exact_diag`)
# ---------------------------------------------------------------------------
def _dimer_w11_exact_diag(
    q1: cirten.Site,
    c_site: cirten.Site,
    q2: cirten.Site,
    t_ghz: float,
    tc_ghz: float,
    *,
    sign_s: float,
    n_states_ed: int,
) -> float:
    """Compute exact isolated-dimer |w_11| = |E101 - E100 - E001 + E000| / 4 via cirten.exact_diag."""
    mpo = build_dimer_coupler_mpo(q1, c_site, q2, t_ghz, tc_ghz, sign_s=sign_s)
    ed = cirten.exact_diag(mpo, n_states=n_states_ed, dense_threshold=512, check_hermitian=False)
    cfgs = [(0, 0, 0), (0, 0, 1), (1, 0, 0), (1, 0, 1)]
    matched = cirten.match_bare_states(ed, cfgs, min_overlap=0.5)
    assert len(matched["unmatched_config_indices"]) == 0
    e_map = {
        cfgs[int(c)]: float(ed.energies[int(s)])
        for s, c in zip(matched["state_indices"], matched["config_indices"], strict=True)
    }
    return 0.25 * abs(e_map[(1, 0, 1)] - e_map[(1, 0, 0)] - e_map[(0, 0, 1)] + e_map[(0, 0, 0)])


def _optimize_sec3b_dimers(
    q_sites: list[cirten.Site], t_mhz: float, *, ec_c: float = 0.15, d: int = 6
) -> tuple[list[float], list[float], list[float], float]:
    """Optimize floating transmon coupler EJ_c (s=-1, Tc^2/T=1.2 GHz) for all 10 Table I edges."""
    t_ghz = t_mhz * 1e-3
    tc_ghz = float(np.sqrt(1.2 * t_ghz))
    eye_d = np.eye(d, dtype=np.float64)

    ej_opts: list[float] = []
    nu_opts: list[float] = []
    w11_opts_mhz: list[float] = []
    gcs_mhz: list[float] = []

    for u, v in LADDER_EDGES:
        h1, p1 = q_sites[u].op("h_loc"), q_sites[u].op("p_real")
        h2, p2 = q_sites[v].op("h_loc"), q_sites[v].op("p_real")
        nz1 = float(abs(p1[1, 0]))
        nz2 = float(abs(p2[1, 0]))
        h_q = np.kron(np.kron(h1, eye_d), eye_d) + np.kron(np.kron(eye_d, eye_d), h2)
        v_qq = -t_ghz * np.kron(np.kron(p1, eye_d), p2)

        def _obj(
            ej_c: float,
            _h_q: np.ndarray = h_q,
            _v_qq: np.ndarray = v_qq,
            _p1: np.ndarray = p1,
            _p2: np.ndarray = p2,
        ) -> float:
            cs = transmon_site_from_ej(ej_c, ec_ghz=ec_c, d=d)
            hc, pc = cs.op("h_loc"), cs.op("p_real")
            h_tot = (
                _h_q
                + np.kron(np.kron(eye_d, hc), eye_d)
                + _v_qq
                - tc_ghz * (np.kron(np.kron(_p1, pc), eye_d) - np.kron(np.kron(eye_d, pc), _p2))
            )
            ev, vec = eigh(h_tot)
            e_cfg = {
                (c1, c2): float(ev[int(np.argmax(np.abs(vec[c1 * d * d + c2, :]) ** 2))])
                for c1 in (0, 1)
                for c2 in (0, 1)
            }
            return 0.25 * abs(e_cfg[(1, 1)] - e_cfg[(1, 0)] - e_cfg[(0, 1)] + e_cfg[(0, 0)])

        res = minimize_scalar(_obj, bounds=(4.0, 20.0), method="bounded", options={"xatol": 1e-4})
        ej_opt = float(res.x)
        c_opt = transmon_site_from_ej(ej_opt, ec_ghz=ec_c, d=d, name=f"c{u + 1}{v + 1}")
        # Verify optimum directly through cirten.exact_diag on the 3-site MPO
        w11_ed = _dimer_w11_exact_diag(
            q_sites[u], c_opt, q_sites[v], t_ghz, tc_ghz, sign_s=-1.0, n_states_ed=d**3
        )
        assert abs(w11_ed - float(res.fun)) < 1e-11
        nzc = float(abs(c_opt.op("p_real")[1, 0]))
        ej_opts.append(ej_opt)
        nu_opts.append(float(c_opt.evals[1] - c_opt.evals[0]))
        w11_opts_mhz.append(w11_ed * 1e3)
        gcs_mhz.append(tc_ghz * nzc * nz1 * 1e3)
        gcs_mhz.append(tc_ghz * nzc * nz2 * 1e3)

    return ej_opts, nu_opts, w11_opts_mhz, float(np.mean(gcs_mhz))


def _static_dimer_max_w11(q_sites: list[cirten.Site], t_mhz: float) -> float:
    """Maximum isolated static-coupled 2-transmon |w_11| across all 10 Table I edges (in MHz)."""
    t_ghz = t_mhz * 1e-3
    w_vals: list[float] = []
    for u, v in LADDER_EDGES:
        b = cirten.MPOBuilder([q_sites[u], q_sites[v]]).add_local(0, "h_loc").add_local(1, "h_loc")
        b.add_bilinear(np.array([[0.0, -t_ghz], [0.0, 0.0]]), "p_real")
        ed = cirten.exact_diag(b.build(), n_states=36, dense_threshold=512, check_hermitian=False)
        cfgs = [(0, 0), (0, 1), (1, 0), (1, 1)]
        m = cirten.match_bare_states(ed, cfgs, min_overlap=0.7)
        em = {
            cfgs[int(c)]: float(ed.energies[int(s)])
            for s, c in zip(m["state_indices"], m["config_indices"], strict=True)
        }
        w_vals.append(0.25 * abs(em[(1, 1)] - em[(1, 0)] - em[(0, 1)] + em[(0, 0)]) * 1e3)
    return max(w_vals)


def _optimize_sec4_fluxonium_dimers(
    f_sites: list[cirten.Site], fc_sites: list[cirten.Site], t_mhz: float
) -> tuple[float, float, list[float]]:
    """Optimize uniform T_c (MHz) minimizing average isolated-dimer |w_11| for Table II fluxoniums."""
    t_ghz = t_mhz * 1e-3
    df, dc = f_sites[0].dim, fc_sites[0].dim
    eye_f = np.eye(df, dtype=np.float64)
    eye_c = np.eye(dc, dtype=np.float64)

    precomp: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for ci, (u, v) in enumerate(LADDER_EDGES):
        h1, p1 = f_sites[u].op("h_loc"), f_sites[u].op("p_real")
        hc, pc = fc_sites[ci].op("h_loc"), fc_sites[ci].op("p_real")
        h2, p2 = f_sites[v].op("h_loc"), f_sites[v].op("p_real")
        h0 = (
            np.kron(np.kron(h1, eye_c), eye_f)
            + np.kron(np.kron(eye_f, hc), eye_f)
            + np.kron(np.kron(eye_f, eye_c), h2)
        )
        v_qq = -np.kron(np.kron(p1, eye_c), p2)
        v_qc = -(np.kron(np.kron(p1, pc), eye_f) + np.kron(np.kron(eye_f, pc), p2))
        precomp.append((h0, v_qq, v_qc))

    def _avg_w11_ghz(tc_mhz: float) -> float:
        tc_ghz = tc_mhz * 1e-3
        vals: list[float] = []
        for h0, v_qq, v_qc in precomp:
            ev, vec = eigh(h0 + t_ghz * v_qq + tc_ghz * v_qc)
            e_cfg = {
                (c1, c2): float(ev[int(np.argmax(np.abs(vec[c1 * dc * df + c2, :]) ** 2))])
                for c1 in (0, 1)
                for c2 in (0, 1)
            }
            vals.append(0.25 * abs(e_cfg[(1, 1)] - e_cfg[(1, 0)] - e_cfg[(0, 1)] + e_cfg[(0, 0)]))
        return float(np.mean(vals))

    res = minimize_scalar(
        _avg_w11_ghz, bounds=(350.0, 800.0), method="bounded", options={"xatol": 1e-2}
    )
    tc_opt_mhz = float(res.x)

    # Verify all 10 optimal isolated dimers via cirten.exact_diag on the 3-site MPO
    w11_per_edge_khz: list[float] = []
    for ci, (u, v) in enumerate(LADDER_EDGES):
        w11_ed = _dimer_w11_exact_diag(
            f_sites[u],
            fc_sites[ci],
            f_sites[v],
            t_ghz,
            tc_opt_mhz * 1e-3,
            sign_s=+1.0,
            n_states_ed=16,
        )
        w11_per_edge_khz.append(w11_ed * 1e6)
    avg_khz = float(np.mean(w11_per_edge_khz))
    assert abs(avg_khz - float(res.fun) * 1e6) < 1e-6
    return tc_opt_mhz, avg_khz, w11_per_edge_khz


# ---------------------------------------------------------------------------
# Task builders for full 4x2 static and 18-site coupler ladders
# ---------------------------------------------------------------------------
def _make_ladder8_tasks(
    chi_single: int, chi_pair: int, sweeps: int
) -> list[tuple[str, tuple[tuple[int, ...], ...], int, int]]:
    """Build 128 single-target (n3=n6) + 64 2-target (n3!=n6) tasks, longest-job-first."""
    tasks: list[tuple[int, int, str, tuple[tuple[int, ...], ...], int, int]] = []
    for bits6 in itertools.product((0, 1), repeat=6):
        wt6 = sum(bits6)
        # 64 near-resonant pairs (MPS sites 3, 4 = q6, q3)
        c01 = (*bits6[:3], 0, 1, *bits6[3:])
        c10 = (*bits6[:3], 1, 0, *bits6[3:])
        tasks.append((0, -(wt6 + 1), "pair", (c01, c10), chi_pair, sweeps))
        # 128 non-resonant states (b3 == b4)
        for eq_b in (0, 1):
            cfg = (*bits6[:3], eq_b, eq_b, *bits6[3:])
            tasks.append((1, -(wt6 + 2 * eq_b), "single", (cfg,), chi_single, sweeps))
    # Sort: pairs first, then descending Hamming weight -> eliminates straggler tail latency
    tasks.sort(key=lambda t: (t[0], t[1]))
    return [(k, cfgs, chi, sw) for _, _, k, cfgs, chi, sw in tasks]


def _eq21_qbits() -> list[tuple[int, ...]]:
    """19 computational qubit bitstrings required for Eq. (21) nearest-neighbor zeta_ij."""
    cfgs: list[tuple[int, ...]] = [(0,) * 8]
    for i in range(8):
        c = [0] * 8
        c[i] = 1
        cfgs.append(tuple(c))
    for u, v in LADDER_EDGES:
        c = [0] * 8
        c[u] = 1
        c[v] = 1
        cfgs.append(tuple(c))
    return cfgs


def _make_18site_tasks(
    *,
    pair_resonant_36: bool,
    include_oa16: bool,
    chi_single: int,
    chi_pair: int,
    sweeps: int,
) -> list[tuple[str, tuple[tuple[int, ...], ...], int, int, bool]]:
    """Build Eq. (21) (and optional OA16) tasks for an 18-site ladder, longest-job-first."""
    eq21_set = set(_eq21_qbits())
    oa16_set = set(OA16_QBITS) if include_oa16 else set()
    all_req = eq21_set | oa16_set
    raw_tasks: list[tuple[int, int, str, tuple[tuple[int, ...], ...], int, int, bool]] = []
    seen: set[tuple[int, ...]] = set()
    for qb in sorted(all_req):
        if qb in seen:
            continue
        if pair_resonant_36 and qb[2] != qb[5]:
            partner_list = list(qb)
            partner_list[2], partner_list[5] = partner_list[5], partner_list[2]
            partner = tuple(partner_list)
            seen.add(qb)
            seen.add(partner)
            need_ipr = (qb in oa16_set) or (partner in oa16_set)
            raw_tasks.append((0, -sum(qb), "pair", (qb, partner), chi_pair, sweeps, need_ipr))
        else:
            seen.add(qb)
            need_ipr = qb in oa16_set
            raw_tasks.append((1, -sum(qb), "single", (qb,), chi_single, sweeps, need_ipr))
    raw_tasks.sort(key=lambda t: (t[0], t[1]))
    return [(k, qbs, chi, sw, nipr) for _, _, k, qbs, chi, sw, nipr in raw_tasks]


def _pauli_weight_for_qubits(
    w_map: dict[str, float], qubits_0idx: tuple[int, ...] | list[int], q_to_mps: dict[int, int]
) -> float:
    """Look up |w_P| in MHz for a subset of 0-indexed logical qubits."""
    p = ["I"] * len(q_to_mps)
    for q in qubits_0idx:
        p[q_to_mps[q]] = "Z"
    return abs(w_map["".join(p)]) * 1e3


def _pauli_weight_for_bitstr(
    w_map: dict[str, float], bitstr_q1_to_q8: str, q_to_mps: dict[int, int]
) -> float:
    """Look up |w_n| in MHz for an 8-bit Lange bitstring n = n1..n8."""
    qs = [qi for qi, ch in enumerate(bitstr_q1_to_q8) if ch == "1"]
    return _pauli_weight_for_qubits(w_map, qs, q_to_mps)


# ---------------------------------------------------------------------------
# Main benchmark driver
# ---------------------------------------------------------------------------
def run() -> dict[str, Any]:
    t0_total = time.perf_counter()
    n_workers = min(int(os.environ.get("CIRTEN_BENCH_WORKERS", "24")), os.cpu_count() or 1)
    print(
        f"[2c] Running Lange et al. (2504.10298v2) benchmark with max_workers={n_workers}",
        flush=True,
    )

    # =======================================================================
    # 1. Exact ED oracle on 2x2 (4-qubit) Aubry-Andre transmon ladder (d=4, T=5 MHz)
    # =======================================================================
    mpo_2x2, edges_2x2, _ = build_static_ladder_mpo(2, 2, t_ghz=0.005, d=4)
    cfgs_4 = list(itertools.product((0, 1), repeat=4))
    ed_2x2 = cirten.exact_diag(mpo_2x2, n_states=256, dense_threshold=512)
    ed_match = cirten.match_bare_states(ed_2x2, cfgs_4, min_overlap=0.8)
    assert (
        len(ed_match["unmatched_config_indices"]) == 0
        and float(np.min(ed_match["overlaps"])) >= 0.8
    )
    e_ed_map = {
        cfgs_4[int(c)]: float(ed_2x2.energies[int(s)])
        for s, c in zip(ed_match["state_indices"], ed_match["config_indices"], strict=True)
    }
    w_ed = cirten.effective_pauli_hamiltonian(e_ed_map)

    e_dmrgx_map: dict[tuple[int, ...], float] = {}
    ipr_dmrgx: list[float] = []
    for cfg in cfgs_4:
        st = cirten.dmrg(mpo_2x2, targets=cfg, max_bond_dim=16, max_sweeps=15, tol_energy=1e-10)
        assert isinstance(st, cirten.StateResult)
        e_dmrgx_map[cfg] = float(st.energy)
        ov_res = cirten.bare_overlaps(st)
        assert isinstance(ov_res, dict)
        ipr_dmrgx.append(float(ov_res["ipr"]))
    w_dmrgx = cirten.effective_pauli_hamiltonian(e_dmrgx_map)
    w_max_err = max(abs(w_dmrgx[k] - w_ed[k]) for k in w_ed)
    print(f"  [2c-1] 2x2 ED oracle max |w_DMRG-X - w_ED| = {w_max_err:.2e} GHz", flush=True)

    # =======================================================================
    # 2. Full 4x2 static Aubry-Andre transmon ladder at paper cutoff d=6 (Fig. 2a-b)
    # =======================================================================
    ladder8_records: list[dict[str, Any]] = []
    static_schedule = [
        (2.0, 14, 18, 12),
        (5.0, 16, 22, 14),
        (10.0, 18, 24, 12),
    ]
    for t_mhz, chi_s, chi_p, sweeps in static_schedule:
        t_start = time.perf_counter()
        mpo_8, _, q_to_mps8 = build_static_ladder_mpo(4, 2, t_ghz=t_mhz * 1e-3, d=6)
        tasks_8 = _make_ladder8_tasks(chi_s, chi_p, sweeps)
        e_map_8: dict[tuple[int, ...], float] = {}
        ipr_all: list[float] = []
        ipr_ne: list[float] = []
        ipr_eq: list[float] = []
        stds_mhz: list[float] = []
        n_refined = 0

        if n_workers > 1:
            with ProcessPoolExecutor(
                max_workers=n_workers, initializer=_init_worker_mpo, initargs=(mpo_8,)
            ) as ex:
                for batch in ex.map(_solve_ladder8_task, tasks_8, chunksize=1):
                    for cfg, en, ipr, sd, ref in batch:
                        e_map_8[cfg] = en
                        ipr_all.append(ipr)
                        if cfg[3] != cfg[4]:
                            ipr_ne.append(ipr)
                        else:
                            ipr_eq.append(ipr)
                        stds_mhz.append(sd * 1e3)
                        n_refined += int(ref)
        else:
            _init_worker_mpo(mpo_8)
            for tsk in tasks_8:
                for cfg, en, ipr, sd, ref in _solve_ladder8_task(tsk):
                    e_map_8[cfg] = en
                    ipr_all.append(ipr)
                    if cfg[3] != cfg[4]:
                        ipr_ne.append(ipr)
                    else:
                        ipr_eq.append(ipr)
                    stds_mhz.append(sd * 1e3)
                    n_refined += int(ref)

        assert len(e_map_8) == 256
        w8 = cirten.effective_pauli_hamiltonian(e_map_8, max_weight=3)
        nn_vals = sorted(_pauli_weight_for_qubits(w8, e, q_to_mps8) for e in LADDER_EDGES)
        nnn_vals = sorted(_pauli_weight_for_qubits(w8, e, q_to_mps8) for e in LADDER_NNN_DIAG)
        plaq_w3_vals = sorted(
            _pauli_weight_for_qubits(w8, tri, q_to_mps8) for tri in LADDER_PLAQUETTE_TRIPLES
        )
        all_w2 = [abs(v) * 1e3 for k, v in w8.items() if k.count("Z") == 2]
        all_w3 = [abs(v) * 1e3 for k, v in w8.items() if k.count("Z") == 3]
        res36_w2 = {
            "00101000": _pauli_weight_for_bitstr(w8, "00101000", q_to_mps8),
            "00010100": _pauli_weight_for_bitstr(w8, "00010100", q_to_mps8),
        }
        res36_w3 = {
            "00111000": _pauli_weight_for_bitstr(w8, "00111000", q_to_mps8),
            "00011100": _pauli_weight_for_bitstr(w8, "00011100", q_to_mps8),
        }

        m_ipr_all = float(np.mean(ipr_all))
        m_ipr_ne = float(np.mean(ipr_ne))
        m_ipr_eq = float(np.mean(ipr_eq))
        med_std = float(np.median(stds_mhz))
        p95_std = float(np.percentile(stds_mhz, 95))
        max_std = float(np.max(stds_mhz))
        dt_s = round(time.perf_counter() - t_start, 2)

        p2a = PAPER_FIG2A[t_mhz]
        p2b = PAPER_FIG2B[t_mhz]
        errs_2 = {
            "nn_max_abs_MHz": abs(nn_vals[-1] - p2a["nn_max_MHz"]),
            "nn_max_rel": abs(nn_vals[-1] - p2a["nn_max_MHz"]) / p2a["nn_max_MHz"],
            "nn_min_abs_MHz": abs(nn_vals[0] - p2a["nn_min_MHz"]),
            "nn_min_rel": abs(nn_vals[0] - p2a["nn_min_MHz"]) / p2a["nn_min_MHz"],
            "ipr_all_abs": abs(m_ipr_all - p2b["ipr_all"]),
            "ipr_n3_ne_n6_abs": abs(m_ipr_ne - p2b["ipr_n3_ne_n6"]),
            "ipr_n3_eq_n6_abs": abs(m_ipr_eq - p2b["ipr_n3_eq_n6"]),
        }
        print(
            f"  [2c-2] 4x2 static d=6 T={t_mhz:4.1f} MHz ({dt_s:5.1f}s): "
            f"NN=[{nn_vals[0]:.5f}, {nn_vals[-1]:.5f}] (Fig2a [{p2a['nn_min_MHz']:.5f}, {p2a['nn_max_MHz']:.5f}]), "
            f"IPR={m_ipr_all:.5f} (Fig2b {p2b['ipr_all']:.5f}), "
            f"med/max std={med_std:.4f}/{max_std:.3f} MHz",
            flush=True,
        )
        ladder8_records.append(
            {
                "T_MHz": t_mhz,
                "d_local": 6,
                "chi_single": chi_s,
                "chi_pair": chi_p,
                "max_sweeps": sweeps,
                "n_refined_states": n_refined,
                "wall_s": dt_s,
                # Legacy keys preserved for plotting scripts
                "max_w2_MHz": max(all_w2),
                "median_w2_MHz": float(np.median(all_w2)),
                "max_w3_MHz": max(all_w3),
                "mean_IPR": m_ipr_all,
                "median_std_MHz": med_std,
                "p95_std_MHz": p95_std,
                "max_std_MHz": max_std,
                # Detailed Fig. 2(a-b) breakdown
                "nn_w2_min_MHz": nn_vals[0],
                "nn_w2_median_MHz": float(np.median(nn_vals)),
                "nn_w2_max_MHz": nn_vals[-1],
                "nn_w2_all_MHz": nn_vals,
                "nnn_diag_max_w2_MHz": nnn_vals[-1],
                "three_body_plaquette_max_w3_MHz": plaq_w3_vals[-1],
                "resonant_36_w2_MHz": res36_w2,
                "resonant_36_w3_MHz": res36_w3,
                "mean_IPR_all": m_ipr_all,
                "mean_IPR_n3_ne_n6": m_ipr_ne,
                "mean_IPR_n3_eq_n6": m_ipr_eq,
                "paper_fig2a": p2a,
                "paper_fig2b": p2b,
                "errors_vs_paper": errs_2,
            }
        )

    # =======================================================================
    # 3. Sec. III.B: Transmon qubits + floating tunable transmon couplers (Figs. 3 & 4)
    # =======================================================================
    freqs_tab1 = aubry_andre_freqs(4, 2)
    q_sites_transmon = [
        transmon_site(float(freqs_tab1[q]), ec_ghz=0.2, d=6, name=f"q{q + 1}") for q in range(8)
    ]
    sec3b_dimer_records: list[dict[str, Any]] = []
    sec3b_opt_ej_by_t: dict[float, list[float]] = {}
    for t_mhz in (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0):
        ej_opts, nu_opts, w11_dimer, mean_gc = _optimize_sec3b_dimers(
            q_sites_transmon, t_mhz, ec_c=0.15, d=6
        )
        sec3b_opt_ej_by_t[t_mhz] = ej_opts
        static_max = _static_dimer_max_w11(q_sites_transmon, t_mhz)
        p34 = PAPER_FIG3_FIG4[t_mhz]
        gc_rel_err = abs(mean_gc - p34["gc_MHz"]) / p34["gc_MHz"]
        sec3b_dimer_records.append(
            {
                "T_MHz": t_mhz,
                "Tc_MHz": float(np.sqrt(1.2 * t_mhz * 1e-3) * 1e3),
                "mean_gc_MHz": mean_gc,
                "paper_fig4a_inset_gc_MHz": p34["gc_MHz"],
                "gc_rel_err": gc_rel_err,
                "nu_c_min_GHz": min(nu_opts),
                "nu_c_max_GHz": max(nu_opts),
                "nu_c_mean_GHz": float(np.mean(nu_opts)),
                "dimer_w11_min_MHz": min(w11_dimer),
                "dimer_w11_max_MHz": max(w11_dimer),
                "static_dimer_w11_max_MHz": static_max,
                "suppression_vs_static_dimer": static_max / max(w11_dimer),
            }
        )
    print(
        f"  [2c-3a] Sec. III.B 10-dimer sweep done (max g_c rel err vs Fig. 4a inset = "
        f"{max(r['gc_rel_err'] for r in sec3b_dimer_records):.4%})",
        flush=True,
    )

    sec3b_ladder18_records: list[dict[str, Any]] = []
    static_nn_max_by_t = {r["T_MHz"]: r["nn_w2_max_MHz"] for r in ladder8_records}
    eq21_set = set(_eq21_qbits())
    oa16_set = set(OA16_QBITS)
    for t_mhz, chi_s, chi_p, do_oa16 in [
        (2.0, 16, 20, True),
        (4.0, 16, 20, True),
        (6.0, 18, 22, True),
        (10.0, 20, 26, False),
    ]:
        t_start = time.perf_counter()
        t_ghz = t_mhz * 1e-3
        tc_ghz = float(np.sqrt(1.2 * t_ghz))
        c_sites_t = [
            transmon_site_from_ej(ej_c, ec_ghz=0.15, d=6, name=f"c{u + 1}{v + 1}")
            for (u, v), ej_c in zip(LADDER_EDGES, sec3b_opt_ej_by_t[t_mhz], strict=True)
        ]
        mpo_18_t = build_18site_ladder_mpo(q_sites_transmon, c_sites_t, t_ghz, tc_ghz, sign_s=-1.0)
        tasks_18_t = _make_18site_tasks(
            pair_resonant_36=True,
            include_oa16=do_oa16,
            chi_single=chi_s,
            chi_pair=chi_p,
            sweeps=10,
        )
        es_18: dict[tuple[int, ...], float] = {}
        iprs_oa16: dict[tuple[int, ...], float] = {}
        stds_by_qb: dict[tuple[int, ...], float] = {}
        if n_workers > 1:
            with ProcessPoolExecutor(
                max_workers=min(n_workers, len(tasks_18_t)),
                initializer=_init_worker_mpo,
                initargs=(mpo_18_t,),
            ) as ex:
                for batch in ex.map(_solve_18site_task, tasks_18_t, chunksize=1):
                    for qb, en, ipr_v, sd in batch:
                        es_18[qb] = en
                        if ipr_v is not None:
                            iprs_oa16[qb] = ipr_v
                        stds_by_qb[qb] = sd * 1e3
        else:
            _init_worker_mpo(mpo_18_t)
            for tsk in tasks_18_t:
                for qb, en, ipr_v, sd in _solve_18site_task(tsk):
                    es_18[qb] = en
                    if ipr_v is not None:
                        iprs_oa16[qb] = ipr_v
                    stds_by_qb[qb] = sd * 1e3

        e0 = es_18[(0,) * 8]
        zeta_per_edge: dict[str, float] = {}
        for u, v in LADDER_EDGES:
            cu = [0] * 8
            cu[u] = 1
            cv = [0] * 8
            cv[v] = 1
            cuv = [0] * 8
            cuv[u] = 1
            cuv[v] = 1
            zeta_mhz = (
                0.25 * abs(es_18[tuple(cuv)] - es_18[tuple(cu)] - es_18[tuple(cv)] + e0) * 1e3
            )
            zeta_per_edge[f"q{u + 1}-q{v + 1}"] = float(zeta_mhz)

        z_vals = sorted(zeta_per_edge.values())
        eq21_stds = [stds_by_qb[qb] for qb in eq21_set]
        p34 = PAPER_FIG3_FIG4[t_mhz]
        dt_s = round(time.perf_counter() - t_start, 2)
        ipr_oa16_val: float | None = (
            float(np.mean([iprs_oa16[qb] for qb in OA16_QBITS])) if do_oa16 else None
        )
        oa16_stds = [stds_by_qb[qb] for qb in oa16_set] if do_oa16 else []
        ipr_msg = (
            f"OA16 IPR={ipr_oa16_val:.5f} (Fig4a {p34['ipr']:.5f})"
            if ipr_oa16_val is not None
            else f"Eq21-only (Fig4a {p34['ipr']:.5f})"
        )
        print(
            f"  [2c-3b] 18-site transmon+coupler T={t_mhz:4.1f} MHz ({dt_s:5.1f}s): "
            f"zeta=[{z_vals[0]:.6f}, {z_vals[-1]:.6f}] (Fig3 [{p34['nn_min_MHz']:.6f}, {p34['nn_max_MHz']:.6f}]), "
            f"{ipr_msg}, eq21 med/max std={float(np.median(eq21_stds)):.4f}/{float(np.max(eq21_stds)):.3f} MHz",
            flush=True,
        )
        rec3b: dict[str, Any] = {
            "T_MHz": t_mhz,
            "Tc_MHz": float(tc_ghz * 1e3),
            "chi_single": chi_s,
            "chi_pair": chi_p,
            "wall_s": dt_s,
            "zeta_nn_min_MHz": z_vals[0],
            "zeta_nn_median_MHz": float(np.median(z_vals)),
            "zeta_nn_max_MHz": z_vals[-1],
            "zeta_nn_per_edge_MHz": zeta_per_edge,
            "paper_fig3_nn_min_MHz": p34["nn_min_MHz"],
            "paper_fig3_nn_median_MHz": p34["nn_med_MHz"],
            "paper_fig3_nn_max_MHz": p34["nn_max_MHz"],
            "nn_max_abs_err_MHz": abs(z_vals[-1] - p34["nn_max_MHz"]),
            "nn_max_rel_err": abs(z_vals[-1] - p34["nn_max_MHz"]) / p34["nn_max_MHz"],
            "nn_min_rel_err": abs(z_vals[0] - p34["nn_min_MHz"]) / p34["nn_min_MHz"],
            "ipr_oa16": ipr_oa16_val,
            "paper_fig4a_ipr": p34["ipr"],
            "ipr_abs_err": abs(ipr_oa16_val - p34["ipr"]) if ipr_oa16_val is not None else None,
            "eq21_median_std_MHz": float(np.median(eq21_stds)),
            "eq21_max_std_MHz": float(np.max(eq21_stds)),
            "oa16_median_std_MHz": float(np.median(oa16_stds)) if oa16_stds else None,
            "oa16_max_std_MHz": float(np.max(oa16_stds)) if oa16_stds else None,
        }
        if t_mhz in static_nn_max_by_t:
            rec3b["suppression_vs_static_ladder"] = static_nn_max_by_t[t_mhz] / z_vals[-1]
        sec3b_ladder18_records.append(rec3b)

    # =======================================================================
    # 4. Sec. IV: Table II Fluxonium qubits + tunable transmon couplers (Figs. 7 & 8)
    # =======================================================================
    f_sites: list[cirten.Site] = []
    tab2_nu_max_err = 0.0
    tab2_alpha_max_err = 0.0
    for idx, (ec, ej, el, nu_p, al_p) in enumerate(TABLE2_FLUXONIUMS):
        fs, ev = fluxonium_site(ej, ec, el, flux_ext=0.5, d=8, n_osc=60, name=f"q{idx + 1}")
        f_sites.append(fs)
        nu = float(ev[1] - ev[0])
        al = float((ev[2] - ev[1]) - (ev[1] - ev[0]))
        tab2_nu_max_err = max(tab2_nu_max_err, abs(nu - nu_p))
        tab2_alpha_max_err = max(tab2_alpha_max_err, abs(al - al_p))

    fc_sites = [
        transmon_site_from_ej(ejc, ec_ghz=ecc, d=6, name=f"c{u + 1}{v + 1}")
        for u, v, ecc, ejc, _ in TABLE2_COUPLERS
    ]

    sec4_dimer_records: list[dict[str, Any]] = []
    sec4_ladder18_records: list[dict[str, Any]] = []
    for t_mhz in (100.0, 120.0, 140.0, 160.0, 180.0):
        tc_opt_mhz, dec_avg_khz, _ = _optimize_sec4_fluxonium_dimers(f_sites, fc_sites, t_mhz)
        p78 = PAPER_FIG7_FIG8[t_mhz]
        sec4_dimer_records.append(
            {
                "T_MHz": t_mhz,
                "opt_Tc_MHz": tc_opt_mhz,
                "paper_fig7_Tc_MHz": p78["Tc_opt_MHz"],
                "Tc_abs_err_MHz": abs(tc_opt_mhz - p78["Tc_opt_MHz"]),
                "avg_nn_w11_kHz": dec_avg_khz,
                "paper_fig8a_decoupled_kHz": p78["decoupled_zz_kHz"],
                "decoupled_abs_err_kHz": abs(dec_avg_khz - p78["decoupled_zz_kHz"]),
                "decoupled_rel_err": abs(dec_avg_khz - p78["decoupled_zz_kHz"])
                / p78["decoupled_zz_kHz"],
            }
        )

        # Full 18-site fluxonium + transmon coupler ladder (8^8 * 6^10 ~ 1.01e15 dim)
        t_start = time.perf_counter()
        mpo_18_f = build_18site_ladder_mpo(
            f_sites, fc_sites, t_mhz * 1e-3, tc_opt_mhz * 1e-3, sign_s=+1.0
        )
        tasks_18_f = _make_18site_tasks(
            pair_resonant_36=False, include_oa16=True, chi_single=20, chi_pair=20, sweeps=10
        )
        es_f: dict[tuple[int, ...], float] = {}
        iprs_f_oa16: dict[tuple[int, ...], float] = {}
        stds_f_mhz: list[float] = []
        if n_workers > 1:
            with ProcessPoolExecutor(
                max_workers=min(n_workers, len(tasks_18_f)),
                initializer=_init_worker_mpo,
                initargs=(mpo_18_f,),
            ) as ex:
                for batch in ex.map(_solve_18site_task, tasks_18_f, chunksize=1):
                    for qb, en, ipr_v, sd in batch:
                        es_f[qb] = en
                        if ipr_v is not None:
                            iprs_f_oa16[qb] = ipr_v
                        stds_f_mhz.append(sd * 1e3)
        else:
            _init_worker_mpo(mpo_18_f)
            for tsk in tasks_18_f:
                for qb, en, ipr_v, sd in _solve_18site_task(tsk):
                    es_f[qb] = en
                    if ipr_v is not None:
                        iprs_f_oa16[qb] = ipr_v
                    stds_f_mhz.append(sd * 1e3)

        e0_f = es_f[(0,) * 8]
        zeta_f_per_edge: dict[str, float] = {}
        for u, v in LADDER_EDGES:
            cu = [0] * 8
            cu[u] = 1
            cv = [0] * 8
            cv[v] = 1
            cuv = [0] * 8
            cuv[u] = 1
            cuv[v] = 1
            z_khz = 0.25 * abs(es_f[tuple(cuv)] - es_f[tuple(cu)] - es_f[tuple(cv)] + e0_f) * 1e6
            zeta_f_per_edge[f"q{u + 1}-q{v + 1}"] = float(z_khz)

        avg_full_khz = float(np.mean(list(zeta_f_per_edge.values())))
        ipr_f_val = float(np.mean([iprs_f_oa16[qb] for qb in OA16_QBITS]))
        dt_s = round(time.perf_counter() - t_start, 2)
        print(
            f"  [2c-4] 18-site fluxonium+coupler T={t_mhz:5.1f} MHz ({dt_s:5.1f}s): "
            f"Tc={tc_opt_mhz:.2f} (Fig7 {p78['Tc_opt_MHz']:.2f}), "
            f"dec={dec_avg_khz:.4f} (Fig8a {p78['decoupled_zz_kHz']:.4f}), "
            f"full={avg_full_khz:.4f} kHz (Fig8a {p78['full_zz_kHz']:.4f}), "
            f"IPR={ipr_f_val:.5f} (Fig8b {p78['ipr']:.5f}), "
            f"med/max std={float(np.median(stds_f_mhz)):.3f}/{float(np.max(stds_f_mhz)):.3f} MHz",
            flush=True,
        )
        sec4_ladder18_records.append(
            {
                "T_MHz": t_mhz,
                "Tc_MHz": tc_opt_mhz,
                "chi": 20,
                "wall_s": dt_s,
                "avg_nn_zeta_kHz": avg_full_khz,
                "zeta_per_edge_kHz": zeta_f_per_edge,
                "paper_fig8a_full_kHz": p78["full_zz_kHz"],
                "full_abs_err_kHz": abs(avg_full_khz - p78["full_zz_kHz"]),
                "full_rel_err": abs(avg_full_khz - p78["full_zz_kHz"]) / p78["full_zz_kHz"],
                "ipr_oa16": ipr_f_val,
                "paper_fig8b_ipr": p78["ipr"],
                "ipr_abs_err": abs(ipr_f_val - p78["ipr"]),
                "median_std_MHz": float(np.median(stds_f_mhz)),
                "max_std_MHz": float(np.max(stds_f_mhz)),
            }
        )

    # =======================================================================
    # 5. Summary coupler comparison (at paper's full-ladder operating points)
    # =======================================================================
    rec_static_10 = next(r for r in ladder8_records if r["T_MHz"] == 10.0)
    rec_tc_6 = next(r for r in sec3b_ladder18_records if r["T_MHz"] == 6.0)
    rec_tc_10 = next(r for r in sec3b_ladder18_records if r["T_MHz"] == 10.0)
    rec_tc_dimer_10 = next(r for r in sec3b_dimer_records if r["T_MHz"] == 10.0)
    rec_flux_120 = next(r for r in sec4_ladder18_records if r["T_MHz"] == 120.0)

    coupler_comparison = {
        "basis_note": (
            "Full-ladder nearest-neighbor |w_NN| (MHz) and computational IPR comparing the "
            "4x2 static transmon ladder (T=10 MHz), 18-site transmon + floating tunable transmon "
            "coupler ladder (Sec. III.B, s=-1: zeta at T=10 MHz, OA16 IPR at T=6 MHz), and "
            "18-site Table II fluxonium + transmon coupler ladder at the Ref. [14] CZ-gate "
            "operating point (Sec. IV, T=120 MHz, s=+1)."
        ),
        "zz_static_transmon_MHz": rec_static_10["nn_w2_max_MHz"],
        "opt_wc_transmon_GHz": rec_tc_dimer_10["nu_c_mean_GHz"],
        "zz_tunable_transmon_MHz": rec_tc_10["zeta_nn_max_MHz"],
        "ipr_tunable_transmon": rec_tc_6["ipr_oa16"],
        "ipr_tunable_transmon_T_MHz": 6.0,
        "zz_fluxonium_transmon_coupler_MHz": rec_flux_120["avg_nn_zeta_kHz"] * 1e-3,
        "ipr_fluxonium_transmon_coupler": rec_flux_120["ipr_oa16"],
        "suppression_tunable_vs_static_T10": rec_tc_10["suppression_vs_static_ladder"],
        "suppression_fluxonium_T120_vs_tunable_transmon_T10": (
            rec_tc_10["zeta_nn_max_MHz"] / (rec_flux_120["avg_nn_zeta_kHz"] * 1e-3)
        ),
    }

    # Strict quantitative verification checks against Lange et al.
    passed = bool(
        w_max_err < 1e-12
        # 4x2 static d=6 ladder vs Fig. 2(a-b)
        and all(r["errors_vs_paper"]["nn_max_rel"] < 0.01 for r in ladder8_records)
        and all(r["errors_vs_paper"]["ipr_all_abs"] < 0.005 for r in ladder8_records)
        and all(r["errors_vs_paper"]["ipr_n3_ne_n6_abs"] < 0.005 for r in ladder8_records)
        and all(r["errors_vs_paper"]["ipr_n3_eq_n6_abs"] < 0.005 for r in ladder8_records)
        and all(r["median_std_MHz"] < 0.1 for r in ladder8_records)
        and all(r["max_std_MHz"] < 10.0 for r in ladder8_records)
        # Sec. III.B tunable transmon coupler vs Figs. 3 & 4(a)
        and all(r["gc_rel_err"] < 0.005 for r in sec3b_dimer_records)
        and all(r["nn_max_rel_err"] < 0.01 for r in sec3b_ladder18_records)
        and all(r["eq21_max_std_MHz"] < 2.0 for r in sec3b_ladder18_records)
        and all(
            r["ipr_abs_err"] < 0.005 for r in sec3b_ladder18_records if r["ipr_abs_err"] is not None
        )
        and rec_tc_10["suppression_vs_static_ladder"] > 20.0
        # Sec. IV fluxonium + transmon coupler vs Table II, Figs. 7 & 8(a-b)
        and tab2_nu_max_err < 0.001
        and tab2_alpha_max_err < 0.001
        and all(r["Tc_abs_err_MHz"] < 0.5 for r in sec4_dimer_records)
        and all(r["decoupled_rel_err"] < 0.005 for r in sec4_dimer_records)
        and all(r["full_rel_err"] < 0.005 for r in sec4_ladder18_records)
        and all(r["ipr_abs_err"] < 0.005 for r in sec4_ladder18_records)
        and all(r["max_std_MHz"] < 2.0 for r in sec4_ladder18_records)
        # Architectural scaling comparison
        and coupler_comparison["ipr_fluxonium_transmon_coupler"]
        > coupler_comparison["ipr_tunable_transmon"]
        and coupler_comparison["zz_fluxonium_transmon_coupler_MHz"]
        < 0.1 * coupler_comparison["zz_tunable_transmon_MHz"]
    )

    payload: dict[str, Any] = {
        "passed": passed,
        "wall_s": round(time.perf_counter() - t0_total, 2),
        "n_workers": n_workers,
        "paper_reference": {
            "citation": "F. Lange, L. Heunisch, H. Fehske, D. P. DiVincenzo, and M. J. Hartmann, arXiv:2504.10298v2 (Dec 2025)",
            "extraction_method": "pdftocairo -svg vector XML path parsing mapped to exact PGFPlots/matplotlib ticks, visually verified via 200-DPI PNG overlays",
            "conventions": {
                "pauli_weight_eq4": "w_n = (1/2^N) sum_{n'} (-1)^{n.n'} E_{n'}, matching cirten.effective_pauli_hamiltonian and Eq. (21) zeta = |E11-E10-E01+E00|/4",
                "transmon_coupler_sign_sec3b": "s = -1 (floating coupler below qubit band, E_C,c = 0.15 GHz, T_c^2 / T = 1.2 GHz)",
                "fluxonium_coupler_sign_sec4": "s = +1 (same-sign transmon coupler above fluxonium band, Table II)",
            },
        },
        "ed_2x2_oracle": {
            "n_edges": len(edges_2x2),
            "d_local": 4,
            "T_MHz": 5.0,
            "walsh_hadamard_max_err_GHz": w_max_err,
            "mean_IPR_2x2": float(np.mean(ipr_dmrgx)),
        },
        "ladder_4x2_256states": ladder8_records,
        "transmon_tunable_coupler_sec3b": {
            "parameters": {
                "EC_q_GHz": 0.2,
                "EC_c_GHz": 0.15,
                "Tc2_over_T_GHz": 1.2,
                "sign_s": -1,
                "d_local": 6,
                "hilbert_dim_18site": 6**18,
            },
            "isolated_dimer_sweep": sec3b_dimer_records,
            "ladder_18site_sweep": sec3b_ladder18_records,
        },
        "fluxonium_transmon_coupler_sec4": {
            "parameters": {
                "d_fluxonium": 8,
                "d_coupler": 6,
                "flux_ext": 0.5,
                "sign_s": 1,
                "hilbert_dim_18site": (8**8) * (6**10),
                "table2_nu_max_err_GHz": tab2_nu_max_err,
                "table2_alpha_max_err_GHz": tab2_alpha_max_err,
            },
            "isolated_dimer_sweep": sec4_dimer_records,
            "ladder_18site_sweep": sec4_ladder18_records,
        },
        "coupler_comparison": coupler_comparison,
    }
    save_result("bench_2c_lange2025_crosstalk", payload)
    print(f"[2c] DONE: passed={passed}, total wall_s={payload['wall_s']}s", flush=True)
    return payload


if __name__ == "__main__":
    run()
