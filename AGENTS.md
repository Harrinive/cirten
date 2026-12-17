# Agent Instructions for `cirten`

Read `CONTRIBUTING.md` and `DESIGN.md` before modifying any file in this repository.

## Mandatory Pre-Commit Checks
Run from the repository root:
```bash
uv run ruff check cirten tests
uv run ruff format --check cirten tests
uv run pyright
uv run pytest
uv run sphinx-build -W -b html docs docs/_build/html
```

## Non-Negotiable Rules
1. Respect the one-way import DAG in `DESIGN.md` (`tests/test_architecture.py` enforces it via AST).
2. Only `cirten/backends/tenpy.py` may import `tenpy`. Only `cirten/interop/` may import `scqubits`, `qutip`, or `dynamiqs`.
3. Never leak `tenpy` / `npc.Array` objects on public attributes of `MPS`, `MPO`, or result dataclasses.
4. Keep every module concise (~450 LOC soft limit) and every function below McCabe complexity 15.
5. Never put project-specific circuit models or literature parameter tables inside `cirten/`.
6. Test both public APIs and private mathematical kernels with independent oracles (no forwarding tests), keep `tests/COVERAGE.md` synchronized, and back any new physical capability or dynamical regime with a public-API literature or analytical benchmark in `benchmarks/`.
7. Never `git push` unless explicitly requested by the user.
