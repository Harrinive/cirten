"""Suite 4a: 1D Repetition Code & 1D Cluster-State SPT Stabilizer Code.

Verifies multi-body Pauli-string MPOs (``MPOBuilder.add_string``), MTDMRG logical-subspace
resolution, exact string order parameters, and perturbed code gaps vs exact oracles.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from _common import save_result

import cirten


def build_repetition_code(L: int, hx: float = 0.0) -> cirten.MPO:
    """1D repetition code H = -sum Z_i Z_{i+1} - hx sum X_i."""
    sites = [cirten.Site.spin(0.5) for _ in range(L)]
    b = cirten.MPOBuilder(sites)
    for i in range(L - 1):
        b.add_string([(i, "Z"), (i + 1, "Z")], coeff=-1.0)
    if hx != 0.0:
        for i in range(L):
            b.add_local(i, "X", coeff=-hx)
    return b.build(compress=True)


def build_cluster_code(L: int, hz: float = 0.0) -> cirten.MPO:
    """1D OBC cluster-state stabilizer code H = -sum_{i=1}^{L-2} Z_{i-1} X_i Z_{i+1} - hz sum Z_i."""
    sites = [cirten.Site.spin(0.5) for _ in range(L)]
    b = cirten.MPOBuilder(sites)
    for i in range(1, L - 1):
        b.add_string([(i - 1, "Z"), (i, "X"), (i + 1, "Z")], coeff=-1.0)
    if hz != 0.0:
        for i in range(L):
            b.add_local(i, "Z", coeff=-hz)
    return b.build(compress=True)


def run() -> dict[str, Any]:
    t0 = time.perf_counter()

    # 1. 1D Repetition Code (L = 16): exact 2-fold logical degeneracy (|0..0>, |1..1>) at hx = 0
    h_rep = build_repetition_code(16, hx=0.0)
    mt_rep = cirten.dmrg(h_rep, targets=[[0] * 16, [1] * 16], max_bond_dim=16)
    assert isinstance(mt_rep, cirten.SpectrumResult)
    rep_e_err = float(np.max(np.abs(mt_rep.energies - (-15.0))))

    # Perturbed repetition code (L = 8 vs ED, L = 16 exponential logical splitting O(hx^L))
    h_rep_p8 = build_repetition_code(8, hx=0.2)
    ed_rep8 = cirten.exact_diag(h_rep_p8, n_states=4)
    mt_rep8 = cirten.dmrg(h_rep_p8, n_states=4, multitarget=True, max_bond_dim=24)
    assert isinstance(mt_rep8, cirten.SpectrumResult)
    rep8_ed_err = float(np.max(np.abs(mt_rep8.energies - ed_rep8.energies)))

    # 2. 1D Cluster-State SPT Code (L = 10 vs ED, L = 20 MTDMRG 4-fold SPT edge degeneracy + string order)
    h_cl10 = build_cluster_code(10, hz=0.0)
    ed_cl10 = cirten.exact_diag(h_cl10, n_states=6)
    mt_cl10 = cirten.dmrg(h_cl10, n_states=4, multitarget=True, max_bond_dim=16)
    assert isinstance(mt_cl10, cirten.SpectrumResult)
    cl10_deg_err = float(np.max(np.abs(mt_cl10.energies - (-8.0))))
    cl10_ed_err = float(np.max(np.abs(mt_cl10.energies - ed_cl10.energies[:4])))

    # L = 20 cluster code with tiny boundary stabilizers X_0 Z_1 and Z_{L-2} X_{L-1} -> unique cluster state!
    L_cl = 20
    sites_cl = [cirten.Site.spin(0.5) for _ in range(L_cl)]
    b_cl = cirten.MPOBuilder(sites_cl)
    b_cl.add_string([(0, "X"), (1, "Z")], coeff=-1.0)
    for i in range(1, L_cl - 1):
        b_cl.add_string([(i - 1, "Z"), (i, "X"), (i + 1, "Z")], coeff=-1.0)
    b_cl.add_string([(L_cl - 2, "Z"), (L_cl - 1, "X")], coeff=-1.0)
    h_cl20 = b_cl.build(compress=True)
    gs_cl20 = cirten.dmrg(h_cl20, max_bond_dim=16, tol_energy=1e-12)
    assert isinstance(gs_cl20, cirten.StateResult)
    cl20_e_err = abs(float(gs_cl20.energy) - (-float(L_cl)))
    s_mid_cl20 = float(cirten.entanglement_entropy(gs_cl20, bond=L_cl // 2 - 1))
    # Exact string order parameter O_str = Z_0 X_1 I_2 X_3 ... Z_{L-1} (product of odd stabilizers = +1!)
    factors_str = [(0, "Z")] + [(i, "X") for i in range(1, L_cl - 1, 2)] + [(L_cl - 1, "Z")]
    # Wait: product of K_1 * K_3 * ... * K_{L-3} (odd indices i=1,3,...,17):
    # K_1 = Z_0 X_1 Z_2, K_3 = Z_2 X_3 Z_4 -> Z_2^2 = I! So product is Z_0 X_1 X_3 ... X_{17} Z_{18}!
    factors_str = [(0, "Z")] + [(i, "X") for i in range(1, L_cl - 1, 2)] + [(L_cl - 2, "Z")]
    str_mpo = cirten.MPOBuilder(sites_cl).add_string(factors_str, coeff=1.0).build()
    str_order = float(np.real(cirten.expectation(gs_cl20, str_mpo)))

    # Perturbed cluster state gap at hz = 0.25 (L = 20, exact JW/duality gap = 2*(1 - hz) = 1.5!)
    # Wait: K_i commute and map via cluster unitary to single-site X_i, while Z_i maps to Z_{i-1}Z_{i+1}!
    # Exact gap on two decoupled TFIM chains (even & odd sublattices): 2*(1 - hz) at bulk = 1.5!
    h_cl20_p = (
        cirten.MPOBuilder(sites_cl)
        .add_string([(0, "X"), (1, "Z")], coeff=-1.0)
        .add_string([(L_cl - 2, "Z"), (L_cl - 1, "X")], coeff=-1.0)
    )
    for i in range(1, L_cl - 1):
        h_cl20_p.add_string([(i - 1, "Z"), (i, "X"), (i + 1, "Z")], coeff=-1.0)
    for i in range(L_cl):
        h_cl20_p.add_local(i, "Z", coeff=-0.25)
    h_cl20_p_mpo = h_cl20_p.build(compress=True)
    gs_p = cirten.dmrg(h_cl20_p_mpo, max_bond_dim=32, tol_energy=1e-11)
    assert isinstance(gs_p, cirten.StateResult)
    qea_p = cirten.tangent_excitations(h_cl20_p_mpo, gs_p, n_excitations=2)
    # Exact duality: K_i -> X_i, Z_i -> Z_i (anticommutes only with K_i), so bulk gap = 2*sqrt(1 + hz^2)!
    gap_exact_cluster = float(2.0 * np.sqrt(1.0 + 0.25**2))
    gap_cluster_err = abs(float(qea_p.excitation_energies[0]) - gap_exact_cluster)
    # Also verify exact perturbed ground energy on L=8 open cluster code vs exact ED!
    h_cl8_p = build_cluster_code(8, hz=0.25)
    ed_cl8 = cirten.exact_diag(h_cl8_p, n_states=4)
    gs_cl8 = cirten.dmrg(h_cl8_p, max_bond_dim=24)
    assert isinstance(gs_cl8, cirten.StateResult)
    cl8_p_err = abs(float(gs_cl8.energy) - float(ed_cl8.energies[0]))

    passed = (
        rep_e_err < 1e-11
        and rep8_ed_err < 1e-9
        and cl10_deg_err < 1e-11
        and cl10_ed_err < 1e-10
        and cl20_e_err < 1e-11
        and abs(s_mid_cl20 - float(np.log(2.0))) < 1e-10
        and abs(str_order - 1.0) < 1e-12
        and cl8_p_err < 1e-10
        and gap_cluster_err < 1e-10
        and float(gs_p.std) < 1e-9
    )
    payload = {
        "passed": bool(passed),
        "wall_s": round(time.perf_counter() - t0, 2),
        "repetition_L16_deg2_err": rep_e_err,
        "repetition_L8_hx02_ed_err": rep8_ed_err,
        "cluster_L10_deg4_err": cl10_deg_err,
        "cluster_L10_ed_err": cl10_ed_err,
        "cluster_L20_e0_err": cl20_e_err,
        "cluster_L20_S_mid": s_mid_cl20,
        "cluster_L20_string_order": str_order,
        "cluster_L8_hz025_ed_err": cl8_p_err,
        "cluster_L20_hz025_gap_qea": float(qea_p.excitation_energies[0]),
        "cluster_L20_hz025_gap_exact": gap_exact_cluster,
        "cluster_L20_hz025_gap_err": gap_cluster_err,
    }
    save_result("bench_4a_cluster_repetition", payload)
    return payload


if __name__ == "__main__":
    run()
