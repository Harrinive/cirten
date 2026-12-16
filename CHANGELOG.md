# Changelog

All notable changes to **CirTeN** (`cirten`) are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-16

Initial public release of **CirTeN** (`cirten`), a focused Python tensor-network
package for many-body Hamiltonians in superconducting circuits and quantum error
correction (QEC).

### Added
- **Canonical dense tensor-network IR:** `Site`, `MPS`, `MPO`, and `MPOBuilder`
  supporting local operators, SVD-compressed dense bilinear couplings with dual
  relative/absolute roundoff floors, multi-site operator strings (`+ h.c.`),
  intra-cell block MPOs, non-Hermitian/complex operators, and versioned HDF5
  checkpoints (`schema_version = 1`).
- **Unified many-body eigensolvers & dynamics:**
  - `dmrg`: 1-site strictly single-site (3S) subspace-expansion and 2-site DMRG,
    orthogonalized low-lying eigenstates (`n_states`, `orthogonal_to`),
    simultaneous multi-target MPS (`multitarget=True`), and interior excited-state
    `DMRG-X` / `MTDMRG-X` (`targets=...`) with preconditioned Projected
    Jacobi–Davidson and Refined Ritz local solvers.
  - `TangentSpace` / `tangent_excitations`: matrix-free finite-MPS quasiparticle
    excitation ansatz (QEA) with direct, single-probe Krylov, and deflated Block
    Lanczos solvers plus exact Ritz residuals.
  - `exact_diag`: matrix-free exact diagonalization directly on the same `MPO`.
  - `tdvp` and `spectral_function`: 2-site warmup + 1-site norm-preserving
    real-time TDVP evolution and windowed dynamical spectral functions.
- **Analysis & lattice ordering:** `expectation`, `correlator`,
  `entanglement_entropy`, `transition_elements`, `bare_overlaps`,
  `match_bare_states` (Hungarian assignment), `effective_pauli_hamiltonian`
  (Fast Walsh–Hadamard Transform), and `order_sites` (`'snake'`, `'rcm'`,
  `'spectral'`).
- **Lazy circuit-simulator interop (`cirten.interop`):** `from_scqubits`,
  `to_qutip`, `from_qutip`, `to_dynamiqs`, and `as_model_backend`.
- **Documentation & benchmarks:** Sphinx user guides, full API reference, and
  standalone verification benchmarks reproducing superconducting-circuit
  literature, classic many-body spin/boson models, and 1D/2D QEC stabilizer codes.
