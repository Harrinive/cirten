# `cirten` Architecture & Contract (`DESIGN.md`)

`cirten` is a focused Python tensor-network package for many-body Hamiltonians in superconducting circuits, including Josephson junction arrays, qubit lattices, and quantum error correction (QEC).

## 1. Canonical Intermediate Representation (IR)

All public objects store backend-agnostic dense arrays (`float64` or `complex128`) behind encapsulated accessors:
- **`Site`:** Commuting local Hilbert space of dimension `dim`, named dense operators `dict[str, np.ndarray]`, optional bare energies `evals`, optional Abelian charge/parity metadata `charges: dict[str, np.ndarray] | None` (v2 symmetry seam), and optional composite physical-leg metadata `leg_dims: tuple[int, ...] | None` (v2 MPDO vectorization/purification seam).
- **`MPS`:** Open-boundary canonical tensor chain stored internally with tensors of shape `(vL, p, vR)`, center-site index `center`, bond singular values `singular_values(bond)` / `all_singular_values()`, and explicit `norm: float` (supporting `normalize=False` for MPDO-compatible trace-normalized workflows). Public access goes through `site_tensor(i)`, `to_dense_tensors()`, and `canonical_forms()` rather than mutating internal lists directly. HDF5 serialization writes `schema_version = 1`, `kind = "mps"`, and `representation = "dense"`.
- **`MPO`:** General (potentially non-Hermitian, `float64` or `complex128`) finite MPO with site tensors `W[i]` of shape `(wL, wR, p_bra, p_ket)` and scalar `energy_offset`. Supports `dagger()`, `is_hermitian()`, `expectation(psi, bra=None)`, `variance(psi)`, `apply(psi)`, `compress(rtol, abs_tol)`, and exact dense contraction `to_dense_matrix()`.
- **`MPOBuilder`:** Decouples Hamiltonian term IR (local terms, upper-triangular bilinear coupling matrices, multi-site operator strings with optional `+ h.c.`, and intra-cell block MPOs) from dense MPO tensor assembly. Bilinear channels use sequential-SVD factorization with **both** relative `rtol` and absolute `abs_tol` roundoff floor so machine-epsilon noise never inflates `D_MPO`.

## 2. Locked Top-Level Public API Budget (`cirten/__init__.py`)

Hard ceiling: **<= 24 symbols** (v1 target: **22 symbols**).

| Group | Symbols |
|---|---|
| Core IR (4) | `Site`, `MPS`, `MPO`, `MPOBuilder` |
| Results (4) | `StateResult`, `SpectrumResult`, `TDVPResult`, `SpectralResult` |
| Solvers (6) | `dmrg`, `TangentSpace`, `tangent_excitations`, `exact_diag`, `tdvp`, `spectral_function` |
| Analysis (7) | `expectation`, `correlator`, `entanglement_entropy`, `transition_elements`, `bare_overlaps`, `match_bare_states`, `effective_pauli_hamiltonian` |
| Ordering (1) | `order_sites` |

Lazy-imported interop subpackage (`cirten.interop`, 5 symbols):
`from_scqubits`, `to_qutip`, `from_qutip`, `to_dynamiqs`, `as_model_backend`.

## 3. Strict One-Way Import DAG

Imports may ONLY flow downward (verified by AST in `tests/test_architecture.py`):

```text
Layer 0:  _ops.py -> _krylov.py
Layer 1:  site.py, ordering.py, _io.py, _mpo_build.py
Layer 2:  mps.py -> mpo.py, results.py
Layer 3:  backends/base.py -> backends/tenpy.py -> backends/__init__.py
Layer 4:  _dmrg_x.py -> dmrg.py, ed.py, excitations.py -> tdvp.py
Layer 5:  _analysis_core.py -> analysis.py
Layer 6:  interop/ (scqubits.py, qutip.py, dynamiqs.py, model_backend.py)
Layer 7:  __init__.py
```

Hard boundaries:
- `tenpy` may ONLY be imported inside `cirten/backends/tenpy.py`.
- `scqubits`, `qutip`, `dynamiqs`, `jax` may ONLY be imported inside `cirten/interop/`.

## 4. Solver Architecture & Extensibility Seams

### Hybrid CPU Engine + v2 GPU / Symmetry / MPDO Seams
1. **`_ops.py` (Array-Ops & Krylov Seam):** Centralizes dense contractions (`einsum`/`tensordot`), SVD/QR/Householder (`dormqr`/`zunmqr`), canonical sweeps, and a general linear-operator Krylov hook (supporting Hermitian Lanczos today and non-Hermitian Arnoldi in v2). All custom solvers (`MPOBuilder`, `dmrg` multi-target & DMRG-X / MTDMRG-X, `TangentSpace` QEA, `analysis`) call `_ops.py`, enabling a v2 CuPy/PyTorch GPU drop-in without rewriting algorithms.
2. **`SolverBackend` Protocol (`backends/base.py`):** Minimal typed protocol for ground-state DMRG (1-site 3S subspace-expansion and 2-site), orthogonalized lowest-$K$ DMRG, and 2-site/1-site TDVP.
   - v1 default: `TenPyBackend` (`backends/tenpy.py`), wrapping `physics-tenpy` internally and converting results cleanly back into canonical `MPS` objects (handling `L == 1` via exact `eigh` and never exposing `tenpy` types).
   - Exercised in unit tests via a minimal mock backend verifying protocol compliance and dispatch.
3. **Unified `dmrg` + Orthogonal `TangentSpace` QEA:**
   - `dmrg(H, ...)`: dispatches (a) ground state & orthogonalized lowest-$K$ to `SolverBackend`, (b) `multitarget=True` to simultaneous MTMPS DMRG, and (c) `targets=[...]` to **DMRG-X** (1 target) / **MTDMRG-X** (multi-target subspace, González-García et al. 2025) with dense `eigh` at small local dimension and matrix-free shift-invert / Lanczos-X at larger dimension plus collision orthogonalization.
   - `TangentSpace` / `tangent_excitations`: matrix-free finite-MPS QEA (`float64` & `complex128`) with direct `eigh`/`eigsh`, single-probe Krylov, and deflated multi-round Block Lanczos returning exact Ritz residuals $\beta \lvert s_{\text{last}}\rvert$ and zero-retruncation MPS variance certification.
   - `exact_diag(H, ...)`: matrix-free exact diagonalization directly on the same `MPO` for small-$N$ verification.
   - `tdvp` & `spectral_function`: 2-site bond-growth warmup + 1-site norm-preserving TDVP via `SolverBackend`, with explicit frequency scaling (`2 * pi` for GHz/ns) and windowed FFT spectra.

## 5. Numerical Verification Guardrails
- Never re-truncate an MPS before computing `H.variance(psi)`.
- Report exact energy variance $\sigma^2 = \langle H^2\rangle - \langle H\rangle^2$ and $\sigma = \sqrt{\max(\sigma^2, 0)}$ on every `StateResult`, plus Ritz residuals on Krylov/Block-Lanczos excitations.
- Enforce both `rtol` and `abs_tol` roundoff floors during bilinear SVD MPO construction.
- Validate Hermiticity inside Hermitian solvers (`dmrg`, `tangent_excitations`, `exact_diag`) while keeping `MPO` itself general (non-Hermitian safe for future MPDO/Lindblad superoperators).
