"""Automated architecture, import-DAG, boundary, and API-hygiene gates for ``cirten``."""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parent.parent / "cirten"

# Strict one-way import layer map matching DESIGN.md §3.
MODULE_LAYERS: dict[str, int] = {
    "_ops": 0,
    "_krylov": 0,
    "site": 1,
    "ordering": 1,
    "_io": 1,
    "_mpo_build": 1,
    "mps": 2,
    "mpo": 2,
    "results": 2,
    "backends": 3,
    "backends.base": 3,
    "backends._tdvp_native": 3,
    "backends.tenpy": 3,
    "_dmrg_x": 4,
    "ed": 4,
    "dmrg": 4,
    "excitations": 4,
    "tdvp": 4,
    "_analysis_core": 5,
    "analysis": 5,
    "interop": 6,
    "interop.scqubits": 6,
    "interop.qutip": 6,
    "interop.dynamiqs": 6,
    "interop.model_backend": 6,
    "__init__": 7,
}

# Allowed intra-layer dependencies (one-way within the same layer).
SAME_LAYER_ALLOWED: set[tuple[str, str]] = {
    ("_krylov", "_ops"),
    ("_io", "site"),
    ("_mpo_build", "site"),
    ("mpo", "mps"),
    ("results", "mps"),
    ("backends.tenpy", "backends.base"),
    ("backends.tenpy", "backends._tdvp_native"),
    ("backends", "backends.base"),
    ("backends", "backends.tenpy"),
    ("tdvp", "excitations"),
    ("dmrg", "_dmrg_x"),
    ("analysis", "_analysis_core"),
    ("interop", "interop.scqubits"),
    ("interop", "interop.qutip"),
    ("interop", "interop.dynamiqs"),
    ("interop", "interop.model_backend"),
}

INTEROP_ONLY_IMPORTS = {"scqubits", "qutip", "dynamiqs", "jax"}
FORBIDDEN_IN_CORE = {"benchmarks", "tests"}
TOP_LEVEL_API_CAP = 24
SOFT_MODULE_LOC_LIMIT = 550


def _iter_package_files() -> list[tuple[str, Path]]:
    """Return ``(module_key, path)`` for all Python files under ``cirten/``."""
    out: list[tuple[str, Path]] = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        rel = path.relative_to(PACKAGE_ROOT)
        parts = list(rel.with_suffix("").parts)
        if parts == ["__init__"]:
            key = "__init__"
        elif parts[-1] == "__init__":
            key = ".".join(parts[:-1])
        else:
            key = ".".join(parts)
        out.append((key, path))
    return out


def _extract_imports(tree: ast.AST, mod_key: str) -> list[tuple[str, str | None]]:
    """Extract ``(top_package, internal_target_or_None)`` for every import statement."""
    results: list[tuple[str, str | None]] = []
    pkg_parts = [] if mod_key == "__init__" else mod_key.split(".")
    is_pkg_init = mod_key in {"__init__", "backends", "interop"}
    base_parts = pkg_parts if is_pkg_init else pkg_parts[:-1]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                internal = (
                    alias.name[len("cirten.") :] if alias.name.startswith("cirten.") else None
                )
                results.append((top, internal))
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                prefix = base_parts[: len(base_parts) - up] if up > 0 else list(base_parts)
                mod_part = node.module.split(".") if node.module else []
                target_parts = prefix + mod_part
                if target_parts:
                    results.append(("cirten", ".".join(target_parts)))
                else:
                    for alias in node.names:
                        results.append(("cirten", alias.name))
            elif node.module is not None:
                top = node.module.split(".")[0]
                internal = (
                    node.module[len("cirten.") :] if node.module.startswith("cirten.") else None
                )
                results.append((top, internal))
    return results


@pytest.mark.unit
def test_import_dag_and_boundaries() -> None:
    """Enforce one-way import DAG and backend/interop isolation across ``cirten/``."""
    for mod_key, path in _iter_package_files():
        assert mod_key in MODULE_LAYERS, f"Unregistered module {mod_key!r} in DESIGN.md DAG"
        src_layer = MODULE_LAYERS[mod_key]
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for top_pkg, internal in _extract_imports(tree, mod_key):
            assert top_pkg not in FORBIDDEN_IN_CORE, (
                f"{mod_key} must not import quarantined package {top_pkg!r}"
            )
            if top_pkg == "tenpy":
                assert mod_key == "backends.tenpy", (
                    f"Only backends.tenpy may import tenpy (found in {mod_key})"
                )
            if top_pkg in INTEROP_ONLY_IMPORTS:
                assert mod_key.startswith("interop"), (
                    f"Only interop/* may import {top_pkg!r} (found in {mod_key})"
                )
            if internal is not None:
                # Resolve symbol imports like `from cirten.mps import MPS` to module key
                cand = internal
                while cand and cand not in MODULE_LAYERS:
                    cand = cand.rsplit(".", 1)[0] if "." in cand else ""
                if not cand:
                    continue
                tgt_layer = MODULE_LAYERS[cand]
                if tgt_layer > src_layer:
                    pytest.fail(
                        f"DAG violation: {mod_key} (L{src_layer}) imports {cand} (L{tgt_layer})"
                    )
                if tgt_layer == src_layer and cand != mod_key:
                    assert (mod_key, cand) in SAME_LAYER_ALLOWED, (
                        f"Disallowed same-layer import: {mod_key} -> {cand}"
                    )


@pytest.mark.unit
def test_all_hygiene_and_api_budget() -> None:
    """Enforce strict ``__all__`` hygiene per module and top-level API ceiling."""
    for mod_key, path in _iter_package_files():
        if mod_key.startswith("_") and mod_key != "__init__":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        top_defs = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        mod_name = "cirten" if mod_key == "__init__" else f"cirten.{mod_key}"
        mod = importlib.import_module(mod_name)
        assert hasattr(mod, "__all__"), f"{mod_name} must define __all__"
        exported = list(mod.__all__)
        assert len(exported) == len(set(exported)), f"Duplicate entries in {mod_name}.__all__"
        for name in exported:
            if name != "__version__":
                assert not name.startswith("_"), (
                    f"Private symbol {name!r} must not be in {mod_name}.__all__"
                )
        for name in top_defs:
            if name.startswith("_"):
                assert name not in exported, (
                    f"Private definition {name!r} leaked into {mod_name}.__all__"
                )
            else:
                assert name in exported, (
                    f"Public definition {name!r} missing from {mod_name}.__all__"
                )
        if mod_key == "__init__":
            public_symbols = [n for n in exported if n != "__version__"]
            assert len(public_symbols) <= TOP_LEVEL_API_CAP, (
                f"Top-level API has {len(public_symbols)} symbols (cap {TOP_LEVEL_API_CAP})"
            )


@pytest.mark.unit
def test_docstring_math_uses_sphinx_not_dollar() -> None:
    """Reject raw ``$...$`` or ``\\(...\\)`` LaTeX in public docstrings."""
    dollar_math = re.compile(r"\$[^$\n]+\$")
    paren_math = re.compile(r"\\\(.+?\\\)")
    for mod_key, path in _iter_package_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                name = getattr(node, "name", mod_key)
                if isinstance(
                    node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
                ) and name.startswith("_"):
                    continue
                doc = ast.get_docstring(node)
                if doc:
                    assert not dollar_math.search(doc), (
                        f"Found $...$ math in docstring of {mod_key}.{name}; use :math:`...`"
                    )
                    assert not paren_math.search(doc), (
                        f"Found \\(...\\) math in docstring of {mod_key}.{name}; use :math:`...`"
                    )


@pytest.mark.unit
def test_module_size_guardrail() -> None:
    """Keep every module cleanly factored below the soft LOC ceiling."""
    for mod_key, path in _iter_package_files():
        n_lines = len(path.read_text(encoding="utf-8").splitlines())
        assert n_lines <= SOFT_MODULE_LOC_LIMIT, (
            f"Module {mod_key} has {n_lines} lines (limit {SOFT_MODULE_LOC_LIMIT}); factor cleanly."
        )


@pytest.mark.unit
def test_no_tenpy_import_at_package_root() -> None:
    """Ensure ``cirten`` public classes never reference tenpy types in their annotations or MRO."""
    import cirten

    for name in cirten.__all__:
        obj = getattr(cirten, name)
        assert not type(obj).__module__.startswith("tenpy")
        if isinstance(obj, type):
            for base in obj.__mro__:
                assert not base.__module__.startswith("tenpy")
