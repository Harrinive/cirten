"""Unit tests for ``cirten.ed.exact_diag``."""

from __future__ import annotations

import numpy as np
import pytest

from cirten.ed import exact_diag
from cirten.mpo import MPOBuilder
from cirten.site import Site


@pytest.mark.unit
@pytest.mark.parametrize("dense_threshold", [512, 4])
def test_exact_diag_dense_and_lanczos_vs_eigh(dense_threshold: int) -> None:
    """Pattern E: exact_diag matches numpy.linalg.eigh on dense and matrix-free Lanczos paths."""
    n = 4
    sites = [Site.spin(0.5) for _ in range(n)]
    builder = MPOBuilder(sites)
    j_mat = np.diag(np.ones(n - 1), k=1)
    builder.add_bilinear(j_mat, "X", "X", coeff=0.5)
    builder.add_bilinear(j_mat, "Y", "Y", coeff=0.5)
    builder.add_bilinear(j_mat, "Z", "Z", coeff=0.7)
    for i in range(n):
        builder.add_local(i, "Z", coeff=0.2 * (i + 1))
        builder.add_local(i, "Y", coeff=0.15)
    ham = builder.build(energy_offset=1.25)

    h_dense = ham.to_dense_matrix(include_offset=False)
    evals_ref, _ = np.linalg.eigh(h_dense)

    spec = exact_diag(ham, n_states=5, dense_threshold=dense_threshold)
    assert spec.n_states == 5
    assert np.allclose(spec.energies_shifted, evals_ref[:5], atol=1e-11)
    assert np.allclose(spec.energies, evals_ref[:5] + 1.25, atol=1e-11)
    assert np.all(spec.variances < 1e-13)
    assert all(st.converged for st in spec.states)

    for i in range(5):
        for j in range(5):
            ov = spec.states[i].psi.overlap(spec.states[j].psi)
            assert ov == pytest.approx(1.0 if i == j else 0.0, abs=1e-11)


@pytest.mark.unit
def test_exact_diag_truncation_certificate_and_edge_cases() -> None:
    """Pattern B+D: max_bond_dim truncation reports nonzero error and converged=False."""
    sites = [Site.spin(0.5) for _ in range(4)]
    j_mat = np.diag(np.ones(3), k=1)
    ham = (
        MPOBuilder(sites)
        .add_bilinear(j_mat, "X", "X")
        .add_bilinear(j_mat, "Y", "Y")
        .add_bilinear(j_mat, "Z", "Z")
        .build()
    )
    spec_trunc = exact_diag(ham, n_states=2, max_bond_dim=1)
    assert spec_trunc.states[0].truncation_error > 0.05
    assert not spec_trunc.states[0].converged

    # L == 1 closed form
    s = Site.spin(0.5)
    h1 = MPOBuilder([s]).add_local(0, "X", coeff=1.5).add_local(0, "Z", coeff=2.0).build()
    spec1 = exact_diag(h1, n_states=2)
    assert np.allclose(spec1.energies, [-2.5, 2.5], atol=1e-13)

    # Validation guards
    with pytest.raises(ValueError, match="n_states"):
        exact_diag(h1, n_states=0)
    nh = MPOBuilder([s]).add_local(0, "Sp", coeff=1.0).build()
    with pytest.raises(ValueError, match="Hermitian"):
        exact_diag(nh)
