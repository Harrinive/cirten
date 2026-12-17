# CirTeN — Tensor Networks for Superconducting Circuits

[![PyPI](https://img.shields.io/pypi/v/cirten.svg)](https://pypi.org/project/cirten/)
[![Python](https://img.shields.io/pypi/pyversions/cirten.svg)](https://pypi.org/project/cirten/)
[![CI](https://github.com/Harrinive/cirten/actions/workflows/ci.yml/badge.svg)](https://github.com/Harrinive/cirten/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-cirten.dychen.net-blue)](https://cirten.dychen.net)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](https://github.com/Harrinive/cirten/blob/main/LICENSE)

**CirTeN** (`cirten`) is a focused Python tensor-network package for many-body Hamiltonians in superconducting circuits, including Josephson junction arrays, multi-qubit lattices, and quantum error correction (QEC).

- **Documentation & Benchmarks:** <https://cirten.dychen.net>
- **Source Code:** <https://github.com/Harrinive/cirten>

## Core Capabilities

- **Model building:** Construct Hamiltonians from spins, bosonic modes, or superconducting circuit subsystems with local terms, SVD-compressed dense bilinear couplings, multi-site operator strings (`+ h.c.`), and intra-cell block MPOs (`Site`, `MPOBuilder`).
- **Many-body solvers:** Compute ground, low-lying, and targeted interior eigenstates via 1-site 3S / 2-site DMRG, simultaneous MTDMRG, and DMRG-X / MTDMRG-X (`dmrg`), collective excitations via finite-MPS tangent-space QEA (`tangent_excitations`, `TangentSpace`), real-time dynamics and spectral functions (`tdvp`, `spectral_function`), and small-system exact checks directly on the same MPO (`exact_diag`).
- **Analysis & lattice ordering:** Expectation values, connected correlators, von Neumann entanglement entropies, transition matrix elements, Hungarian bare-state assignment (`match_bare_states`), Walsh–Hadamard effective Pauli crosstalk Hamiltonians (`effective_pauli_hamiltonian`), and bandwidth-minimizing 1D orderings (`order_sites`).
- **Circuit simulator interop (`cirten.interop`):** Optional lazy adapters for `scqubits`, `qutip`, and `dynamiqs`, plus a stateful bias-sweep solver wrapper (`as_model_backend`).

## Installation

CirTeN requires Python 3.11 or newer.

```bash
pip install cirten
```

Optional extras:

```bash
# Superconducting-circuit and QuTiP adapters (scqubits, qutip)
pip install "cirten[cqed]"

# Pulse-level control manifold export (dynamiqs)
pip install "cirten[control]"

# All optional simulator adapters
pip install "cirten[all]"
```

With [`uv`](https://docs.astral.sh/uv/):

```bash
uv add cirten
```

## Quickstart

```python
import numpy as np
import cirten

n_sites = 8
sites = [cirten.Site.spin(0.5) for _ in range(n_sites)]

# 1D transverse-field Ising model: H = -sum Z_i Z_{i+1} - sum X_i
builder = cirten.MPOBuilder(sites).add_bilinear(np.diag(-np.ones(n_sites - 1), k=1), "Z")
for i in range(n_sites):
    builder.add_local(i, "X", coeff=-1.0)
hamiltonian = builder.build()

# Ground state via 1-site 3S DMRG and excitations via tangent-space QEA
ground_state = cirten.dmrg(hamiltonian, max_bond_dim=32)
excitations = cirten.tangent_excitations(hamiltonian, ground_state, n_excitations=4)
exact = cirten.exact_diag(hamiltonian, n_states=5)

print(f"E0 = {ground_state.energy:.10f}, std = {ground_state.std:.2e}")
print("QEA gaps:", excitations.excitation_energies)
print("ED  gaps:", exact.excitation_energies[1:])
```

See the [User Guides](https://cirten.dychen.net) for coupled fluxonium lattices, QEC stabilizer codes, and solver selection details.

## Benchmarks & Executable Examples

All 11 literature and many-body benchmark suites live in [`benchmarks/`](https://github.com/Harrinive/cirten/tree/main/benchmarks) alongside the library source and use only `cirten`'s public top-level API. Beyond verification, these self-contained scripts double as working end-to-end examples—covering JJ-array superinductors, coupled fluxonium and transmon lattices, resonant crosstalk manifolds, real-space waveguide QED & Dicke superradiance, classic spin/boson chains, and 1D/2D QEC stabilizer codes—that both researchers and AI coding agents can follow directly to avoid API, convention, or modeling mistakes. See the [Benchmark Overview](https://cirten.dychen.net/benchmarks/) for the full verification scorecard and solver guide.

## Development & Verification

```bash
git clone https://github.com/Harrinive/cirten.git
cd cirten
uv sync
uv run ruff check cirten tests
uv run ruff format --check cirten tests
uv run pyright
uv run pytest
uv run sphinx-build -W -b html docs docs/_build/html
```

## Citation

If you use `cirten` in academic work, please cite it using the metadata in [`CITATION.cff`](https://github.com/Harrinive/cirten/blob/main/CITATION.cff) (or via GitHub's *Cite this repository* button).

## License

Released under the [BSD 3-Clause License](https://github.com/Harrinive/cirten/blob/main/LICENSE).
