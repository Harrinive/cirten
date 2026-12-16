"""Unit tests for ``cirten.site.Site`` and ``cirten.results``."""

from __future__ import annotations

import numpy as np
import pytest

from cirten.mps import MPS
from cirten.results import StateResult
from cirten.site import Site


@pytest.mark.unit
def test_site_spin_half_and_spin_one_commutators() -> None:
    """Pattern C: SU(2) commutation relations [Sx, Sy] = i Sz and Casimir S^2 = S(S+1) I."""
    for spin in (0.5, 1.0, 1.5):
        s = Site.spin(spin)
        sx, sy, sz = s.op("Sx"), s.op("Sy"), s.op("Sz")
        assert np.allclose(sx @ sy - sy @ sx, 1j * sz, atol=1e-14)
        assert np.allclose(sy @ sz - sz @ sy, 1j * sx, atol=1e-14)
        assert np.allclose(sz @ sx - sx @ sz, 1j * sy, atol=1e-14)
        s2 = sx @ sx + sy @ sy + sz @ sz
        assert np.allclose(s2, spin * (spin + 1.0) * np.eye(s.dim), atol=1e-14)
        assert "sz2" in s.charges

    s_half = Site.spin(0.5)
    assert np.allclose(s_half.op("X") @ s_half.op("Y"), 1j * s_half.op("Z"), atol=1e-14)
    assert np.array_equal(s_half.charges["parity"], np.array([0, 1]))


@pytest.mark.unit
def test_site_boson_commutator_and_quadratures() -> None:
    """Pattern C: [a, adag] = I on truncated subspace and [x, p] = i."""
    d = 8
    b = Site.boson(d)
    a, adag, x, p, p_real = b.op("a"), b.op("adag"), b.op("x"), b.op("p"), b.op("p_real")
    comm = a @ adag - adag @ a
    assert np.allclose(comm[: d - 1, : d - 1], np.eye(d - 1), atol=1e-14)
    assert np.allclose(adag @ a, b.op("n"), atol=1e-14)
    assert np.allclose(1j * p, p_real, atol=1e-14)
    xp_comm = x @ p - p @ x
    assert np.allclose(xp_comm[: d - 1, : d - 1], 1j * np.eye(d - 1), atol=1e-14)


@pytest.mark.unit
def test_site_metadata_and_validation() -> None:
    """Pattern D: charge/leg_dims metadata propagation, immutability, and error checks."""
    s = Site(
        4,
        operators={"op": np.diag([1.0, 2.0, 3.0, 4.0])},
        evals=np.array([0.0, 0.2, 4.0, 4.5]),
        name="vec_q",
        charges={"parity": np.array([0, 1, 0, 1])},
        leg_dims=(2, 2),
    )
    assert s.leg_dims == (2, 2)
    assert s.has_op("h_loc") and s.has_op("I") and s.has_op("num")
    assert np.allclose(s.op("h_loc"), np.diag([0.0, 0.2, 4.0, 4.5]))

    # Returned arrays are defensive copies.
    m = s.op("op")
    m[0, 0] = -99.0
    assert s.op("op")[0, 0] == 1.0

    s2 = s.with_operators({"extra": np.eye(4)})
    assert s2.has_op("extra") and not s.has_op("extra")
    assert s2.leg_dims == (2, 2)

    with pytest.raises(ValueError):
        Site(4, leg_dims=(2, 3))
    with pytest.raises(ValueError):
        Site(4, charges={"bad": np.array([0, 1])})
    with pytest.raises(KeyError):
        s.op("nonexistent")


@pytest.mark.unit
def test_state_result_high_energy_error_bound() -> None:
    """Pattern B+D: StateResult.high_energy_error_bound computes sigma^2 / delta_e_high."""
    sites = [Site.spin(0.5), Site.spin(0.5)]
    psi = MPS.from_product(sites, [0, 0])
    res = StateResult(
        psi=psi,
        energy=-1.0,
        energy_shifted=-1.0,
        energy_offset=0.0,
        variance=0.04,
        std=0.2,
        truncation_error=0.0,
        bond_dims=(1,),
        entanglement_entropy=np.array([0.0]),
        max_entropy=0.0,
        converged=True,
    )
    assert res.max_bond_dim == 1
    assert res.high_energy_error_bound(50.0) == pytest.approx(0.04 / 50.0)
    with pytest.raises(ValueError):
        res.high_energy_error_bound(0.0)
