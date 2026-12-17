# Developing `cirten`

This guide defines the engineering rules for anyone modifying `cirten` (human or AI). Every rule is checkable from a diff, static analysis, or automated tests. Read `DESIGN.md` alongside this document before editing.

## 1. Mission & Scope

`cirten` is a focused, trustworthy Python tensor-network package for **commuting superconducting-circuit, bosonic, qubit, and QEC lattice models** (no fermionic grading / Jordan-Wigner machinery in core).

A function is trusted when a reader can tell:
1. Which physical or mathematical object it computes,
2. In what units and index/gauge conventions,
3. Where the formula or algorithm comes from, and
4. Which independent oracle test (and, for new physical capabilities, literature or analytical benchmark) verifies its accuracy.

**Strict Quarantine:**
- `cirten/` contains **zero** project-specific circuit geometries (e.g., device-specific chip layouts belong in downstream project repos) and **zero** hardcoded literature parameter tables (those belong in `benchmarks/`).
- `benchmarks/` and external project repos import **only** `cirten`'s public API (never `cirten._*` or `cirten.backends.*`).

## 2. Public API & Naming Rules

### 2.1 Every public symbol is meaningful
A public function or class must:
- Represent a core tensor/physical object (`Site`, `MPS`, `MPO`, `MPOBuilder`, result dataclasses),
- Solve a well-defined physics/linear-algebra problem (`dmrg`, `tangent_excitations`, `exact_diag`, `tdvp`, `spectral_function`), or
- Compute a physical diagnostic or general graph/tensor utility (`expectation`, `correlator`, `entanglement_entropy`, `transition_elements`, `bare_overlaps`, `match_bare_states`, `effective_pauli_hamiltonian`, `order_sites`).

If a function's first docstring sentence can only be written in code-forwarding terms ("calls", "forwards to", "wraps"), it does not belong in the public API.

### 2.2 Helpers carry a leading underscore
- Every internal helper at module level starts with `_` and is absent from `__all__`.
- Every public `def` or `class` without a leading `_` MUST appear in `__all__`.
- Top-level `cirten.__all__` stays strictly bounded by the locked API budget in `DESIGN.md`.

### 2.3 One implementation and one name per concept
- No duplicate contraction kernels, SVD helpers, or Lanczos loops across modules; route shared tensor operations through `cirten/_ops.py`.
- No aliases, no public/private pairs of the same operation, and no dead fallback branches or unused kwargs.

### 2.4 Backend & Interop Isolation
- **Only** `cirten/backends/tenpy.py` may import `tenpy`.
- **Only** `cirten/interop/*` may import `scqubits`, `qutip`, `dynamiqs`, or `jax`.
- Public objects (`MPS`, `MPO`, `StateResult`, `SpectrumResult`, `TDVPResult`, `SpectralResult`) must **never** expose `tenpy` or `npc.Array` instances on public attributes.

## 3. Units, Conventions & Docstrings

- Core tensor, solver, and analysis routines are **unit-agnostic** (arbitrary energy units $E$, with $H$ in those units). Time-domain `tdvp` and `spectral_function` document explicit frequency/angular conventions (`hbar=1` or explicit `energy_scale = 2 * pi` for GHz/ns).
- `interop` adapters state exact units explicitly (`scqubits`: GHz, flux in $\Phi_0$; `dynamiqs`: rad/ns via $2\pi \times \text{GHz}$).
- **Index conventions (universal across `cirten`):**
  - MPS site tensor: `(vL, p, vR)` — left bond, physical index, right bond.
  - MPO site tensor: `(wL, wR, p_bra, p_ket)` — left MPO bond, right MPO bond, outgoing (row/bra) physical index, incoming (col/ket) physical index.
- **Docstring style (Sphinx + `numpydoc`):**
  - Raw docstrings (`r"""..."""`) on all public functions and classes.
  - Order: one clear physical/mathematical job sentence; formula or citation; units and conventions; `Parameters` and `Returns` in NumPy format (omit `Returns` for `None`).
  - Math strictly uses Sphinx `` :math:`...` `` and `.. math::` (never `$...$` or `\(...\)`).
  - Docstrings stay concise (normally shorter than the implementation). Comments explain *why*, never *what*.
  - Full type annotations on all parameters and return values; string choices use `Literal[...]`.

## 4. Testing & Quality Gates

Every change must pass all mechanical gates before committing:
1. `uv run ruff check cirten tests` (zero lint/complexity errors, `C901 <= 15`)
2. `uv run ruff format --check cirten tests`
3. `uv run pyright` (zero errors across `cirten/`)
4. `uv run pytest` (all unit & architecture tests pass; update `tests/COVERAGE.md` for every public and private symbol)
5. `uv run sphinx-build -W -b html docs docs/_build/html` (zero warnings)

**Oracle rule:** Every mathematical and physics test must verify against an independent oracle (round-trip **A**, closed-form **B**, algebraic identity **C**, property/bound **D**, independent ED/dense matrix **E**, cross-backend **F**). Forwarding tests and unverified snapshot-as-oracle tests are forbidden.

**Benchmark rule:** Adding a new physical capability or dynamical regime (e.g., real-time evolution, dynamical spectral functions, open-system dynamics) also requires a public-API benchmark in `benchmarks/` reproducing a published literature result or exact analytical many-body prediction (with archived `benchmarks/results/*.json` and an updated entry in `benchmarks/REPORT.md`). Alternative solvers, backends, or site orderings for an already-backed problem, small diagnostic helpers (such as `correlator`), and `cirten.interop` adapters are verified by unit/cross-solver oracles (extending an existing benchmark when convenient, not required).
