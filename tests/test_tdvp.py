"""Unit tests for ``cirten.tdvp`` (real-time TDVP and dynamical spectral functions)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm

from cirten.dmrg import dmrg
from cirten.excitations import TangentSpace
from cirten.mpo import MPOBuilder
from cirten.mps import MPS
from cirten.results import StateResult
from cirten.site import Site
from cirten.tdvp import spectral_function, tdvp


@pytest.mark.unit
def test_tdvp_matches_exact_expm_l1_l2_l3_shift_offset_and_unnormalized() -> None:
    """Pattern E+C: tdvp matches exact expm on L=1, L=2, L=3, compressed+shifted MPO, offsets, & unnormalized state."""
    # L == 1 exact check with unnormalized complex initial state
    s1 = [Site.spin(0.5)]
    h1 = MPOBuilder(s1).add_local(0, "X", 0.7).add_local(0, "Z", 0.3).build(energy_offset=2.0)
    z1 = MPOBuilder(s1).add_local(0, "Z").build(energy_offset=5.0)
    psi1 = MPS.from_product(s1, [np.array([1.2, 0.5j])], normalize=False)
    times = np.linspace(0.0, 1.0, 21)
    res1 = tdvp(h1, psi1, times, observables={"z": z1}, energy_scale=1.0, store_states=True)
    assert len(res1.states) == len(times)
    assert res1.states[-1].norm == pytest.approx(psi1.norm, abs=1e-12)
    h1_mat = h1.to_dense_matrix(include_offset=False)
    z1_mat = z1.to_dense_matrix(include_offset=True)
    v0 = psi1.to_statevector()
    # Observable includes energy_offset * <psi|psi>
    ref1 = np.array(
        [
            np.vdot(expm(-1j * h1_mat * t) @ v0, z1_mat @ (expm(-1j * h1_mat * t) @ v0))
            for t in times
        ]
    )
    assert np.allclose(res1.expectations["z"], ref1, atol=1e-12)

    # L == 2 check
    s2 = [Site.spin(0.5), Site.spin(0.5)]
    h2 = (
        MPOBuilder(s2)
        .add_bilinear(np.array([[0.0, -0.7], [0.0, 0.0]]), "Z")
        .add_local(0, "X", -0.5)
        .add_local(1, "X", -0.5)
        .build()
    )
    z2_0 = MPOBuilder(s2).add_local(0, "Z").build()
    psi2 = MPS.from_product(s2, [0, 1])
    res2 = tdvp(h2, psi2, times, observables={"z0": z2_0}, energy_scale=1.0)
    h2_mat = h2.to_dense_matrix()
    z2_mat = z2_0.to_dense_matrix()
    v2 = psi2.to_statevector()
    ref2 = np.array(
        [
            np.vdot(expm(-1j * h2_mat * t) @ v2, z2_mat @ (expm(-1j * h2_mat * t) @ v2))
            for t in times
        ]
    )
    assert np.allclose(res2.expectations["z0"], ref2, atol=1e-5)

    # L == 3 TFIM on COMPRESSED non-triangular MPO with non-zero energy_shift, offset observable, & norm != 1
    sites = [Site.spin(0.5) for _ in range(3)]
    h = (
        MPOBuilder(sites)
        .add_bilinear(np.diag([1.0, 1.0], 1), "Z", coeff=-0.8)
        .add_local(0, "X", -0.6)
        .add_local(1, "X", -0.6)
        .add_local(2, "X", -0.6)
        .build(compress=True, energy_offset=1.5)
    )
    z0_off = MPOBuilder(sites).add_local(0, "Z").build(energy_offset=5.0)
    psi0 = MPS.from_statevector(
        sites, 2.0 * MPS.from_product(sites, [0, 1, 0]).to_statevector(), normalize=False
    )
    res = tdvp(
        h,
        psi0,
        times,
        max_bond_dim=16,
        two_site_warmup_steps=4,
        observables={"z0": z0_off, "H": h},
        energy_scale=1.0,
        energy_shift=-0.9,
    )
    assert res.states[-1].norm == pytest.approx(2.0, abs=1e-11)
    h_mat = h.to_dense_matrix(include_offset=False)
    z0_mat = z0_off.to_dense_matrix(include_offset=True)
    v0_3 = psi0.to_statevector()
    ref = np.array(
        [
            np.vdot(expm(-1j * h_mat * t) @ v0_3, z0_mat @ (expm(-1j * h_mat * t) @ v0_3))
            for t in times
        ]
    )
    assert np.allclose(res.expectations["z0"], ref, atol=1e-5)
    e_series = np.real(res.expectations["H"])
    assert np.max(np.abs(e_series - e_series[0])) < 1e-5

    # Product-state 1-site TDVP (warmup=0) emits warning
    with pytest.warns(UserWarning, match="two_site_warmup_steps=0"):
        tdvp(h, MPS.from_product(sites, [0, 1, 0]), times[:5], two_site_warmup_steps=0)


@pytest.mark.unit
@pytest.mark.parametrize("window", ["gaussian", "hann"])
@pytest.mark.parametrize("energy_scale", [2.0 * np.pi, 1.0])
def test_spectral_function_correlator_sum_rule_and_measured_fwhm(
    window: str, energy_scale: float
) -> None:
    """Pattern E+C+B: spectral_function matches exact expm, sum rule for any scale, and measured FWHM."""
    # Single-site 2-level system gives an isolated delta line -> exact measured FWHM oracle!
    s1 = [Site.spin(0.5)]
    h1 = MPOBuilder(s1).add_local(0, "X", -1.0).build(energy_offset=1.0)
    gs1 = dmrg(h1)
    assert isinstance(gs1, StateResult)
    t_max = 10.0 / (energy_scale / (2.0 * np.pi))
    dt = t_max / 200.0
    spec1 = spectral_function(
        h1,
        gs1,
        seed_coeffs=[1.0],
        seed_ops=["Z"],
        probes={"auto": ([1.0], ["Z"])},
        dt=dt,
        t_max=t_max,
        energy_scale=energy_scale,
        freq_max=4.0,
        n_freq=4001,
        window=window,  # type: ignore[arg-type]
    )
    peak_curve = spec1.spectra["auto"]
    above = spec1.freqs[peak_curve >= 0.5 * float(np.max(peak_curve))]
    measured_fwhm = float(above[-1] - above[0])
    assert measured_fwhm == pytest.approx(spec1.window_fwhm, rel=0.03)
    df1 = float(spec1.freqs[1] - spec1.freqs[0])
    assert float(np.trapezoid(peak_curve, dx=df1)) == pytest.approx(spec1.seed_norm_sq, rel=0.01)

    # L == 3 spin chain with auto + complex non-Hermitian cross probe (S+ vs S-)
    sites = [Site.spin(0.5) for _ in range(3)]
    h = (
        MPOBuilder(sites)
        .add_bilinear(np.diag([1.0, 1.0], 1), "Z", coeff=-0.4)
        .add_local(0, "X", -1.2)
        .add_local(1, "X", -1.2)
        .add_local(2, "X", -1.2)
        .add_local(1, "Y", 0.25)
        .build(energy_offset=0.5)
    )
    gs = dmrg(h, max_bond_dim=16)
    assert isinstance(gs, StateResult)

    coeffs = np.array([0.0, 1.0, 0.0])
    dt3 = 0.05 if energy_scale > 2.0 else 0.25
    t_max3 = 4.0 if energy_scale > 2.0 else 20.0
    spec = spectral_function(
        h,
        gs,
        seed_coeffs=coeffs,
        seed_ops=["Sm"] * 3,
        probes={"auto": (coeffs, ["Sm"] * 3), "cross": (coeffs, ["Sp"] * 3)},
        dt=dt3,
        t_max=t_max3,
        max_bond_dim=16,
        two_site_warmup_steps=4,
        energy_scale=energy_scale,
        freq_max=6.0,
        n_freq=601,
        window=window,  # type: ignore[arg-type]
        hermitian_cross=False,
    )

    h_mat = h.to_dense_matrix(include_offset=False)
    evals, evecs = np.linalg.eigh(h_mat)
    v_gs = evecs[:, 0]
    e0 = evals[0]
    sm_mat = np.kron(np.kron(np.eye(2), sites[1].op("Sm")), np.eye(2))
    sp_mat = np.kron(np.kron(np.eye(2), sites[1].op("Sp")), np.eye(2))
    sm_c = sm_mat - complex(np.vdot(v_gs, sm_mat @ v_gs)) * np.eye(8)
    sp_c = sp_mat - complex(np.vdot(v_gs, sp_mat @ v_gs)) * np.eye(8)
    b_vec = sm_c @ v_gs
    a_vec = sp_c @ v_gs
    ref_cross = np.array(
        [
            np.vdot(a_vec, expm(-1j * energy_scale * (h_mat - e0 * np.eye(8)) * t) @ b_vec)
            for t in spec.times
        ]
    )
    assert np.allclose(spec.correlators["cross"], ref_cross, atol=1e-5)
    assert np.iscomplexobj(spec.spectra["cross"])
    df = float(spec.freqs[1] - spec.freqs[0])
    area = float(np.trapezoid(spec.spectra["auto"], dx=df))
    assert area == pytest.approx(spec.seed_norm_sq, rel=0.05)


@pytest.mark.unit
def test_tdvp_and_spectral_validation_errors() -> None:
    """Pattern D: invalid time grids, Nyquist violations, and mismatched tangent space raise ValueError."""
    s = [Site.spin(0.5), Site.spin(0.5)]
    h = MPOBuilder(s).add_local(0, "X", -1.0).add_local(1, "X", -1.0).build()
    h_other = MPOBuilder(s).add_local(0, "Z", 1.0).build()
    psi = MPS.from_product(s, [0, 0])

    with pytest.raises(ValueError, match=r"start at 0\.0"):
        tdvp(h, psi, np.array([0.1, 0.2, 0.3]))
    with pytest.raises(ValueError, match="uniform"):
        tdvp(h, psi, np.array([0.0, 0.1, 0.3]))
    with pytest.raises(ValueError, match="Nyquist"):
        spectral_function(
            h,
            psi,
            [1.0, 0.0],
            ["Z", "Z"],
            {"a": ([1.0, 0.0], ["Z", "Z"])},
            dt=1.0,
            t_max=5.0,
            freq_max=2.0,
        )
    ts_other = TangentSpace(h_other, dmrg(h_other))
    with pytest.raises(ValueError, match="different Hamiltonian"):
        spectral_function(
            h,
            dmrg(h),
            [1.0, 0.0],
            ["Z", "Z"],
            {"a": ([1.0, 0.0], ["Z", "Z"])},
            dt=0.1,
            t_max=1.0,
            freq_max=2.0,
            tangent_space=ts_other,
        )
