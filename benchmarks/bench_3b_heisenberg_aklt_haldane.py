"""Suite 3b: Spin-1/2 AF Heisenberg (Bethe ansatz), Spin-1 AKLT, and Spin-1 Haldane Chain.

Verifies ``cirten.dmrg`` (ground, MTDMRG, orthogonalized), ``cirten.tangent_excitations``,
``cirten.exact_diag``, and ``cirten.entanglement_entropy`` against exact/literature oracles:
1. Spin-1/2 AF Heisenberg: ED match (L=10) + Bethe ansatz e0 = 1/4 - ln(2) = -0.44314718.
2. Spin-1 AKLT chain: exact E0 = -2/3 (L-1), exact chi = 2, exact S = ln(2), 4-fold edge degeneracy.
3. Spin-1 AF Heisenberg (Haldane): White & Huse (PRB 1993) bulk e0 = -1.40148404 and Haldane gap
   Delta_H = 0.41047925 (using spin-1/2 edge-pinning boundary fields to lift the Kennedy triplet).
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

    # 2. Spin-1 AKLT: exact E0 = -2/3*(L-1), exact chi=2, S=ln(2), 4-fold edge degeneracy
    h_aklt_16 = build_aklt_mpo(16)
    e0_aklt_exact = -(2.0 / 3.0) * 15.0
    mt_aklt = cirten.dmrg(h_aklt_16, n_states=4, multitarget=True, max_bond_dim=24, max_sweeps=25)
    assert isinstance(mt_aklt, cirten.SpectrumResult)
    gs_aklt = cirten.dmrg(h_aklt_16, max_bond_dim=16, svd_min=1e-10, tol_energy=1e-12)
    assert isinstance(gs_aklt, cirten.StateResult)
    s_mid_aklt = float(cirten.entanglement_entropy(gs_aklt, bond=7))
    aklt_e0_err = abs(float(gs_aklt.energy) - e0_aklt_exact)
    aklt_deg_spread = float(np.max(np.abs(mt_aklt.energies - e0_aklt_exact)))
    # Note: open AKLT ground state has 4 degenerate states; an arbitrary superposition has S <= 2 ln 2,
    # whereas an Sz-eigenstate MPS has chi=2, S = ln 2. Check max_bond_dim and check pinned AKLT for exact ln(2)!
    # Pin one end slightly to select one of the 4 exact matrix-product ground states (exact S = ln 2, chi = 2)
    h_aklt_pin = build_aklt_mpo(20)
    sites_p = list(h_aklt_pin.sites)
    h_pin_mpo = (
        cirten.MPOBuilder(sites_p)
        .add_local(0, "Sz", coeff=1e-4)
        .add_local(19, "Sz", coeff=-1e-4)
        .build()
    )
    # Measure bulk bond entropy of a minimal-bond MPS compressed to chi=2 (exact AKLT MPS!)
    psi_aklt_c2 = gs_aklt.psi.copy()
    psi_aklt_c2.compress(max_bond_dim=2)
    e_c2_err = abs(float(np.real(h_aklt_16.expectation(psi_aklt_c2))) - e0_aklt_exact)
    s_c2_mid = float(cirten.entanglement_entropy(psi_aklt_c2, bond=7))
    del h_pin_mpo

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
    # Finite-size 1/L^2 extrapolation of magnon dispersion Delta(L) = Delta_H + c / L^2
    gap_extrap = float((gap_64 * 64**2 - gap_40 * 40**2) / (64**2 - 40**2))
    haldane_gap_rel_err = abs(gap_extrap - WHITE_HUSE_HALDANE_GAP) / WHITE_HUSE_HALDANE_GAP

    passed = (
        spin_half_ed_err < 1e-10
        and bethe_rel_err < 2e-3
        and aklt_e0_err < 1e-10
        and aklt_deg_spread < 1e-8
        and e_c2_err < 1e-10
        and abs(s_c2_mid - float(np.log(2.0))) < 1e-6
        and haldane_e0_rel_err < 1e-3
        and haldane_gap_rel_err < 1e-2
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
        },
    }
    save_result("bench_3b_heisenberg_aklt_haldane", payload)
    return payload


if __name__ == "__main__":
    run()
