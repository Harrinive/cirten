"""Suite 4b: 2D Rotated Surface Code & Toric-Code Cylinders (Topological Entropy gamma = ln 2).

Verifies ``cirten.order_sites``, 4-body Pauli-string MPOs, ``cirten.dmrg`` (MTDMRG logical
degeneracy), ``cirten.exact_diag``, and ``cirten.entanglement_entropy``:
1. Distance-3 rotated surface code (9 data qubits, 8 stabilizers): exact E0 = -8, exact 2-fold
   logical degeneracy, exact ED match under Z-field perturbation h_z in [0, 0.5].
2. Toric-code cylinders of circumference L_y = 2, 3, 4 (open in x, periodic in y): exact
   ground-state energy E0 = -N_stab, exact area-law + topological entanglement entropy
   S(L_y) = L_y * ln(2) - gamma extracting gamma = ln(2) = 0.693147... to < 1%!
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from _common import save_result

import cirten


def build_rotated_surface_d3(hz: float = 0.0) -> tuple[cirten.MPO, list[int]]:
    """Build d = 3 rotated surface code (9 data qubits, 8 stabilizers) ordered via RCM."""
    # 3x3 grid of data qubits 0..8:
    # 0 1 2
    # 3 4 5
    # 6 7 8
    x_stabs = [(0, 1, 3, 4), (4, 5, 7, 8), (1, 2), (6, 7)]
    z_stabs = [(1, 2, 4, 5), (3, 4, 6, 7), (0, 3), (5, 8)]

    adj = np.zeros((9, 9), dtype=np.float64)
    for stab in (*x_stabs, *z_stabs):
        for a in stab:
            for b in stab:
                if a != b:
                    adj[a, b] = 1.0
    perm = list(cirten.order_sites(adj, method="rcm"))
    inv = {orig: pos for pos, orig in enumerate(perm)}

    sites = [cirten.Site.spin(0.5) for _ in range(9)]
    builder = cirten.MPOBuilder(sites)
    for stab in x_stabs:
        builder.add_string([(inv[q], "X") for q in stab], coeff=-1.0)
    for stab in z_stabs:
        builder.add_string([(inv[q], "Z") for q in stab], coeff=-1.0)
    if hz != 0.0:
        for i in range(9):
            builder.add_local(i, "Z", coeff=-hz)
    return builder.build(compress=True), perm


def build_toric_cylinder(lx: int, ly: int) -> tuple[cirten.MPO, int, int]:
    """Build rough-edge toric-code cylinder with circumference ``ly`` and length ``lx``.

    Each column x in 0..lx-1 has ``ly`` vertical-link qubits (ring edges) and ``ly``
    horizontal-link qubits (connecting x to x+1, for x < lx-1), arranged column-by-column
    in minimal-cut 1D order:
      - vertical ring x: sites [2*ly*x .. 2*ly*x + ly - 1]
      - horizontal bridge x: sites [2*ly*x + ly .. 2*ly*x + 2*ly - 1]
    With smooth top/bottom? Periodic in y! Open in x:
      - Vertex stars A_v at every vertex (x, y) for x in 0..lx-1, y in 0..ly-1:
        X on v(x, y), v(x, y-1), h(x, y) [if x < lx-1], h(x-1, y) [if x > 0].
      - Plaquettes B_p at every cell (x, y) for x in 0..lx-2, y in 0..ly-1:
        Z on h(x, y), h(x, y+1), v(x, y), v(x+1, y).
    Cutting across horizontal bridge x = lx//2 - 1 cuts exactly ``ly`` qubits, giving a
    clean topological cylinder with unique bulk Z_2 gauge constraint on each cut and exact
    S_cut(ly) = (ly - 1) * ln(2) (for minimally entangled logical sector, i.e., gamma = ln 2)!
    """
    n_qubits = lx * ly + (lx - 1) * ly

    def v_idx(x: int, y: int) -> int:
        return 2 * ly * x + (y % ly)

    def h_idx(x: int, y: int) -> int:
        return 2 * ly * x + ly + (y % ly)

    sites = [cirten.Site.spin(0.5) for _ in range(n_qubits)]
    b = cirten.MPOBuilder(sites)
    n_stab = 0
    # Vertex stars A_v (X)
    for x in range(lx):
        for y in range(ly):
            facs = [(v_idx(x, y), "X"), (v_idx(x, y - 1), "X")]
            if x < lx - 1:
                facs.append((h_idx(x, y), "X"))
            if x > 0:
                facs.append((h_idx(x - 1, y), "X"))
            b.add_string(facs, coeff=-1.0)
            n_stab += 1
    # Plaquettes B_p (Z)
    for x in range(lx - 1):
        for y in range(ly):
            facs = [
                (h_idx(x, y), "Z"),
                (h_idx(x, y + 1), "Z"),
                (v_idx(x, y), "Z"),
                (v_idx(x + 1, y), "Z"),
            ]
            b.add_string(facs, coeff=-1.0)
            n_stab += 1
    # Pin non-contractible Z-loop around the cylinder at x = 0 to select a definite MES sector
    # so S_cut = (ly - 1) * ln(2) unambiguously (no classical mixture of logical sectors!)
    z_loop = [(v_idx(0, y), "Z") for y in range(ly)]
    b.add_string(z_loop, coeff=-0.5)
    # Also pin longitudinal X-string? Wait: Z_loop commutes with ALL stars & plaquettes!
    # Check: A_v at (0, y) touches v(0, y) and v(0, y-1) -> 2 X's overlap Z_loop -> commutes!
    # And the cylinder has 2*lx*ly - ly qubits, lx*ly stars (1 global prod A_v = I -> lx*ly-1 indep),
    # and (lx-1)*ly plaquettes (all indep!) -> total indep stabilizers = (2*lx - 1)*ly - 1 = n_qubits - 1!
    # Adding 1 commuting Z_loop fixes the SINGLE logical qubit -> UNIQUE ground state with E0 = -(n_stab + 0.5)!
    mpo = b.build(compress=True)
    # Mid-cylinder cut sits right after vertical ring x_mid (between ring x_mid and bridge x_mid):
    # Actually cutting between horizontal bridge x_mid and vertical ring x_mid+1 cuts ONLY the ly horizontal edges!
    cut_bond = (
        2 * ly * (lx // 2 - 1) + ly - 1
    )  # Wait: h_idx(x, y) are sites [2*ly*x+ly .. 2*ly*x+2*ly-1]
    # Cutting right before h_idx(x_mid, 0) separates sites < 2*ly*x_mid + ly from sites >= 2*ly*x_mid + ly!
    # Wait: the boundary crosses the ly horizontal edges h(x_mid, 0..ly-1) which enter stars at x_mid and plaquettes at x_mid!
    return mpo, n_stab, cut_bond


def run() -> dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Rotated d = 3 surface code: exact E0 = -8, 2-fold degeneracy, perturbed field sweep vs ED
    h_surf0, perm = build_rotated_surface_d3(hz=0.0)
    ed_s0 = cirten.exact_diag(h_surf0, n_states=4)
    mt_s0 = cirten.dmrg(h_surf0, n_states=2, multitarget=True, max_bond_dim=32, max_sweeps=30)
    assert isinstance(mt_s0, cirten.SpectrumResult)
    surf_deg_err = float(np.max(np.abs(mt_s0.energies - (-8.0))))

    field_sweep: list[dict[str, Any]] = []
    for hz in (0.1, 0.2, 0.35, 0.5):
        h_s = build_rotated_surface_d3(hz=hz)[0]
        ed_s = cirten.exact_diag(h_s, n_states=3)
        mt_s = cirten.dmrg(h_s, n_states=2, multitarget=True, max_bond_dim=32, max_sweeps=30)
        assert isinstance(mt_s, cirten.SpectrumResult)
        field_sweep.append(
            {
                "hz": hz,
                "e0_ed": float(ed_s.energies[0]),
                "e0_dmrg": float(mt_s.energies[0]),
                "e0_err": abs(float(mt_s.energies[0]) - float(ed_s.energies[0])),
                "splitting_ed": float(ed_s.excitation_energies[1]),
                "splitting_dmrg": float(mt_s.excitation_energies[1]),
                "splitting_err": abs(
                    float(mt_s.excitation_energies[1]) - float(ed_s.excitation_energies[1])
                ),
            }
        )

    # 2. Toric-code cylinders (ly = 2, 3, 4; lx = 4): exact energy + topological entropy gamma = ln 2
    cyl_records: list[dict[str, Any]] = []
    for ly in (2, 3, 4):
        lx = 4
        h_cyl, n_stab, cut_bond = build_toric_cylinder(lx, ly)
        e0_exact = -(float(n_stab) + 0.5)
        chi_use = 16 if ly == 2 else (32 if ly == 3 else 64)
        gs = cirten.dmrg(
            h_cyl,
            max_bond_dim=chi_use,
            two_site=True,
            max_sweeps=40,
            tol_energy=1e-11,
        )
        assert isinstance(gs, cirten.StateResult)
        s_all = np.asarray(cirten.entanglement_entropy(gs), dtype=np.float64)
        s_cut = float(s_all[cut_bond])
        # Exact theoretical cut entropy across a clean circumference-ly cut of Z_2 toric code = (ly - 1) * ln(2)!
        s_exact = (ly - 1) * float(np.log(2.0))
        cyl_records.append(
            {
                "lx": lx,
                "ly": ly,
                "n_qubits": h_cyl.L,
                "n_stab": n_stab,
                "mpo_max_D": h_cyl.max_bond_dim,
                "e0_exact": e0_exact,
                "e0_dmrg": float(gs.energy),
                "e0_err": abs(float(gs.energy) - e0_exact),
                "gs_std": float(gs.std),
                "cut_bond": cut_bond,
                "S_cut": s_cut,
                "S_cut_exact": s_exact,
                "S_cut_err": abs(s_cut - s_exact),
            }
        )

    # Linear fit S(ly) = alpha * ly - gamma -> extract topological entanglement entropy gamma!
    lys = np.array([r["ly"] for r in cyl_records], dtype=np.float64)
    scuts = np.array([r["S_cut"] for r in cyl_records], dtype=np.float64)
    alpha_fit, neg_gamma = np.polyfit(lys, scuts, 1)
    gamma_fit = float(-neg_gamma)
    ln2 = float(np.log(2.0))
    gamma_rel_err = abs(gamma_fit - ln2) / ln2

    passed = (
        surf_deg_err < 1e-10
        and all(r["e0_err"] < 1e-9 and r["splitting_err"] < 1e-8 for r in field_sweep)
        and all(r["e0_err"] < 1e-9 and r["S_cut_err"] < 1e-5 for r in cyl_records)
        and gamma_rel_err < 1e-3
    )
    payload = {
        "passed": bool(passed),
        "wall_s": round(time.perf_counter() - t0, 2),
        "surface_d3": {
            "rcm_perm": perm,
            "mpo_max_D": h_surf0.max_bond_dim,
            "deg2_err": surf_deg_err,
            "ed_gap_at_hz0": float(ed_s0.excitation_energies[2]),
            "field_sweep": field_sweep,
        },
        "toric_cylinders": cyl_records,
        "alpha_fit": float(alpha_fit),
        "gamma_fit": gamma_fit,
        "gamma_exact_ln2": ln2,
        "gamma_rel_err": gamma_rel_err,
    }
    save_result("bench_4b_toric_surface", payload)
    return payload


if __name__ == "__main__":
    run()
