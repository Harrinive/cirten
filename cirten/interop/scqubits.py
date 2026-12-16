r"""Lazy interoperability adapter converting ``scqubits`` subsystems, ``HilbertSpace``, and ``Circuit`` to ``cirten``."""

from __future__ import annotations

import ast
import importlib
import inspect
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.linalg import cosm, expm, sinm
from scipy.sparse import issparse

from .._mpo_build import dense_operator_to_mpo_tensors
from ..mpo import MPO, MPOBuilder
from ..site import Site

__all__ = ["from_scqubits"]

_SCQ_OP_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("phi", "phi_operator"),
    ("n", "n_operator"),
    ("cos_phi", "cos_phi_operator"),
    ("sin_phi", "sin_phi_operator"),
    ("exp_i_phi", "exp_i_phi_operator"),
    ("a", "annihilation_operator"),
    ("adag", "creation_operator"),
    ("num", "number_operator"),
)


def _to_dense_array(obj: Any) -> np.ndarray:
    """Convert a dense array, scipy sparse matrix, or QuTiP Qobj into a NumPy ndarray."""
    if hasattr(obj, "full"):
        return np.asarray(obj.full())
    if issparse(obj):
        return np.asarray(obj.toarray())
    return np.asarray(obj)


def _eval_scq_operator(
    op_spec: Any,
    subsys: Any,
    esys: tuple[np.ndarray, np.ndarray],
    dim: int,
) -> np.ndarray:
    """Evaluate an ``scqubits`` operator callable/matrix in the truncated bare eigenbasis."""
    evals, evecs = esys
    already_eigenbasis = False
    if callable(op_spec):
        sig = inspect.signature(op_spec)
        if "energy_esys" in sig.parameters:
            mat = _to_dense_array(op_spec(energy_esys=(evals, evecs)))
            already_eigenbasis = True
        else:
            mat = _to_dense_array(op_spec())
    else:
        mat = _to_dense_array(op_spec)

    if already_eigenbasis and mat.shape == (dim, dim):
        return mat
    # Raw ndarrays and callables without energy_esys are in the subsystem's native basis.
    if mat.shape == (evecs.shape[0], evecs.shape[0]):
        return evecs.conj().T @ mat @ evecs
    if mat.shape == (dim, dim):
        return mat
    raise ValueError(
        f"Operator on subsystem {type(subsys).__name__} has shape {mat.shape}, "
        f"expected ({dim}, {dim}) or ({evecs.shape[0]}, {evecs.shape[0]})"
    )


def _has_zero_required_args(fn: Any) -> bool:
    """Return ``True`` when callable ``fn`` can be invoked with no positional arguments."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if (
            param.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
            and param.default is inspect.Parameter.empty
        ):
            return False
    return True


def _site_from_subsystem(
    subsys: Any,
    *,
    truncated_dim: int | None = None,
    operators: Sequence[str] | None = None,
) -> tuple[Site, tuple[np.ndarray, np.ndarray]]:
    """Build a ``cirten`` :class:`Site` and return ``(site, (evals, evecs))`` for one ``scqubits`` system."""
    dim = int(truncated_dim) if truncated_dim is not None else int(subsys.truncated_dim)
    evals_raw, evecs_raw = subsys.eigensys(evals_count=dim)
    evals = np.real(np.asarray(evals_raw, dtype=np.float64))
    evecs = np.asarray(evecs_raw)
    esys = (evals, evecs)

    want = set(operators) if operators is not None else None
    candidates: list[tuple[str, str]] = list(_SCQ_OP_CANDIDATES)
    if type(subsys).__name__ in ("Circuit", "Subsystem"):
        known = {m for _, m in candidates}
        for attr in sorted(dir(subsys)):
            if (
                attr.endswith("_operator")
                and not attr.startswith("_")
                and attr != "I_operator"
                and attr not in known
            ):
                candidates.append((attr.removesuffix("_operator"), attr))

    ops: dict[str, np.ndarray] = {}
    for short_name, method_name in candidates:
        if want is not None and short_name not in want:
            continue
        if not hasattr(subsys, method_name):
            continue
        fn = getattr(subsys, method_name)
        if not callable(fn) or not _has_zero_required_args(fn):
            continue
        try:
            ops[short_name] = _eval_scq_operator(fn, subsys, esys, dim)
        except (ValueError, AttributeError, TypeError, RuntimeError):
            if want is not None:
                raise
            continue

    name = str(getattr(subsys, "id_str", type(subsys).__name__))
    return Site(dim=dim, operators=ops, evals=evals, name=name), esys


def _merge_term_factors(
    factors: list[tuple[int, np.ndarray]],
) -> list[tuple[int, np.ndarray]]:
    """Multiply local factors acting on the same subsystem while preserving site order."""
    by_site: dict[int, np.ndarray] = {}
    for s_idx, mat in factors:
        by_site[s_idx] = mat if s_idx not in by_site else (by_site[s_idx] @ mat)
    return sorted(by_site.items(), key=lambda kv: kv[0])


def _combine_binop_monomials(
    op: ast.operator,
    left: list[tuple[complex, list[tuple[int, np.ndarray]]]],
    right: list[tuple[complex, list[tuple[int, np.ndarray]]]],
) -> list[tuple[complex, list[tuple[int, np.ndarray]]]]:
    """Combine left and right monomial expansions for an AST binary operator."""
    if isinstance(op, ast.Add):
        return left + right
    if isinstance(op, ast.Sub):
        return left + [(-c, f) for c, f in right]
    if isinstance(op, ast.Mult):
        return [(c1 * c2, f1 + f2) for c1, f1 in left for c2, f2 in right]
    if isinstance(op, ast.Div) and len(right) == 1 and not right[0][1]:
        return [(c1 / right[0][0], f1) for c1, f1 in left]
    if isinstance(op, ast.Pow) and len(right) == 1 and not right[0][1]:
        exp_val = right[0][0]
        if abs(exp_val.imag) > 1e-12 or abs(exp_val.real - round(exp_val.real)) > 1e-12:
            raise NotImplementedError("Only nonnegative integer powers are supported in MPO terms")
        p = round(exp_val.real)
        if p < 0:
            raise NotImplementedError("Negative operator powers are unsupported in MPO terms")
        acc: list[tuple[complex, list[tuple[int, np.ndarray]]]] = [(1.0 + 0.0j, [])]
        for _ in range(p):
            acc = [(c1 * c2, f1 + f2) for c1, f1 in acc for c2, f2 in left]
        return acc
    raise NotImplementedError(f"Unsupported binary operator {type(op).__name__}")


def _parse_expr_to_monomials(
    node: ast.AST,
    op_env: dict[str, tuple[int, np.ndarray]],
    const_env: dict[str, complex],
) -> list[tuple[complex, list[tuple[int, np.ndarray]]]]:
    """Expand a polynomial / single-site-function ``InteractionTermStr`` AST into MPO monomials."""
    if isinstance(node, ast.Expression):
        return _parse_expr_to_monomials(node.body, op_env, const_env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, complex)):
        return [(complex(node.value), [])]
    if isinstance(node, ast.Name):
        # Match scqubits `{**ops, **const}` precedence: const takes priority over op_env.
        if node.id in const_env:
            return [(complex(const_env[node.id]), [])]
        if node.id in op_env:
            return [(1.0 + 0.0j, [op_env[node.id]])]
        raise ValueError(f"Unknown symbol {node.id!r} in scqubits InteractionTermStr")
    if isinstance(node, ast.UnaryOp):
        inner = _parse_expr_to_monomials(node.operand, op_env, const_env)
        if isinstance(node.op, ast.UAdd):
            return inner
        if isinstance(node.op, ast.USub):
            return [(-c, f) for c, f in inner]
        raise NotImplementedError(f"Unsupported unary operator {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        left = _parse_expr_to_monomials(node.left, op_env, const_env)
        right = _parse_expr_to_monomials(node.right, op_env, const_env)
        return _combine_binop_monomials(node.op, left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
        arg_terms = _parse_expr_to_monomials(node.args[0], op_env, const_env)
        return _eval_single_site_or_euler_call(node.func.id, arg_terms)
    raise NotImplementedError(
        f"Unsupported expression node {type(node).__name__} in scqubits InteractionTermStr"
    )


def _eval_single_site_or_euler_call(
    fn_name: str, arg_terms: list[tuple[complex, list[tuple[int, np.ndarray]]]]
) -> list[tuple[complex, list[tuple[int, np.ndarray]]]]:
    """Evaluate ``cos``/``sin``/``exp`` on a single-site operator or linear sum of commuting site ops."""
    fn_map = {"cos": cosm, "cosm": cosm, "sin": sinm, "sinm": sinm, "exp": expm, "expm": expm}
    if fn_name not in fn_map:
        raise NotImplementedError(f"Unsupported function {fn_name!r} in InteractionTermStr")

    site_ops: dict[int, np.ndarray] = {}
    const_shift = 0.0 + 0.0j
    for coeff, factors in arg_terms:
        merged = _merge_term_factors(factors)
        if not merged:
            const_shift += coeff
        elif len(merged) == 1:
            s_idx, mat = merged[0]
            site_ops[s_idx] = (
                coeff * mat if s_idx not in site_ops else (site_ops[s_idx] + coeff * mat)
            )
        else:
            raise NotImplementedError(
                f"{fn_name}(...) of multi-site product terms cannot be factored directly into MPO strings"
            )

    if len(site_ops) == 0:
        if fn_name in ("cos", "cosm"):
            return [(complex(np.cos(const_shift)), [])]
        if fn_name in ("sin", "sinm"):
            return [(complex(np.sin(const_shift)), [])]
        return [(complex(np.exp(const_shift)), [])]
    if len(site_ops) == 1:
        s_idx, mat = next(iter(site_ops.items()))
        arg = mat + const_shift * np.eye(mat.shape[0], dtype=np.complex128)
        return [(1.0 + 0.0j, [(s_idx, np.asarray(fn_map[fn_name](arg)))])]

    if fn_name in ("exp", "expm"):
        factors = [(s_idx, np.asarray(expm(mat))) for s_idx, mat in sorted(site_ops.items())]
        return [(complex(np.exp(const_shift)), factors)]
    pos = [(s_idx, np.asarray(expm(1j * mat))) for s_idx, mat in sorted(site_ops.items())]
    neg = [(s_idx, np.asarray(expm(-1j * mat))) for s_idx, mat in sorted(site_ops.items())]
    if fn_name in ("cos", "cosm"):
        return [
            (0.5 * complex(np.exp(1j * const_shift)), pos),
            (0.5 * complex(np.exp(-1j * const_shift)), neg),
        ]
    return [
        (-0.5j * complex(np.exp(1j * const_shift)), pos),
        (0.5j * complex(np.exp(-1j * const_shift)), neg),
    ]


def _add_dense_fallback_term(
    builder: MPOBuilder,
    term: Any,
    subsystems: Sequence[Any],
    esys_list: Sequence[tuple[np.ndarray, np.ndarray]],
    dims: tuple[int, ...],
    max_dense_term_dim: int,
) -> None:
    """Factor a small hierarchical/Qobj interaction term via SVD into a cell MPO."""
    total = math.prod(dims)
    if total > max_dense_term_dim:
        raise NotImplementedError(
            f"Interaction term {type(term).__name__} requires dense evaluation (Hilbert dim "
            f"{total} > max_dense_term_dim={max_dense_term_dim}); rewrite as symbolic InteractionTerm"
        )
    bare_esys = dict(enumerate(esys_list))
    mat = (
        _to_dense_array(term.hamiltonian(list(subsystems), bare_esys=bare_esys))
        if hasattr(term, "hamiltonian")
        else _to_dense_array(term)
    )
    if np.iscomplexobj(mat) and float(np.max(np.abs(np.imag(mat)))) < 1e-14:
        mat = np.real(mat).astype(np.float64)
    w_tensors = dense_operator_to_mpo_tensors(mat, dims, svd_min=1e-13)
    builder.add_cell_mpo(0, w_tensors)


def _add_scqubits_interaction(
    builder: MPOBuilder,
    term: Any,
    subsystems: Sequence[Any],
    esys_list: Sequence[tuple[np.ndarray, np.ndarray]],
    dims: tuple[int, ...],
    inter_term_cls: type,
    inter_str_cls: type,
    max_dense_term_dim: int,
) -> None:
    """Convert one ``scqubits`` ``InteractionTerm`` or ``InteractionTermStr`` into ``builder`` terms."""
    if isinstance(term, inter_term_cls):
        raw_factors = [
            (
                int(s_idx),
                _eval_scq_operator(
                    op_spec, subsystems[int(s_idx)], esys_list[int(s_idx)], dims[int(s_idx)]
                ),
            )
            for s_idx, op_spec in term.operator_list
        ]
        merged = _merge_term_factors(raw_factors)
        if not merged:
            raise ValueError("InteractionTerm has empty operator_list")
        if len(merged) == 1:
            s_idx, mat = merged[0]
            op_add = complex(term.g_strength) * mat
            if term.add_hc:
                op_add = op_add + op_add.conj().T
            builder.add_local(s_idx, op_add)
        else:
            builder.add_string(merged, coeff=term.g_strength, add_hc=bool(term.add_hc))
        return

    if isinstance(term, inter_str_cls):
        raw_const = getattr(term, "const", None) or {}
        has_id_wrapped = bool(getattr(term, "id_wrapped_operator_list", None))
        has_non_numeric_const = any(
            not isinstance(v, (int, float, complex, np.number)) for v in raw_const.values()
        )
        if has_id_wrapped or has_non_numeric_const:
            _add_dense_fallback_term(builder, term, subsystems, esys_list, dims, max_dense_term_dim)
            return

        op_env: dict[str, tuple[int, np.ndarray]] = {}
        for s_idx, op_name, op_spec in term.operator_list:
            idx = int(s_idx)
            op_env[str(op_name)] = (
                idx,
                _eval_scq_operator(op_spec, subsystems[idx], esys_list[idx], dims[idx]),
            )
        const_env = {str(k): complex(v) for k, v in raw_const.items()}
        tree = ast.parse(str(term.expr), mode="eval")
        monomials = _parse_expr_to_monomials(tree, op_env, const_env)
        for coeff, factors in monomials:
            if abs(coeff) == 0.0:
                continue
            merged = _merge_term_factors(factors)
            if not merged:
                val = coeff + np.conj(coeff) if term.add_hc else coeff
                builder.add_local(0, val * np.eye(dims[0], dtype=np.complex128))
            elif len(merged) == 1:
                s_idx, mat = merged[0]
                op_add = coeff * mat
                if term.add_hc:
                    op_add = op_add + op_add.conj().T
                builder.add_local(s_idx, op_add)
            else:
                builder.add_string(merged, coeff=coeff, add_hc=bool(term.add_hc))
        return

    _add_dense_fallback_term(builder, term, subsystems, esys_list, dims, max_dense_term_dim)


def from_scqubits(
    obj: Any,
    *,
    truncated_dim: int | None = None,
    operators: Sequence[str] | None = None,
    compress: bool = False,
    tol: float = 1e-13,
    shift_ground_energy: bool = False,
    max_dense_term_dim: int = 4096,
) -> Site | MPO:
    r"""Convert an ``scqubits`` subsystem, ``HilbertSpace``, or ``Circuit`` into ``cirten`` objects.

    Energies remain in ``scqubits`` native GHz units.

    Parameters
    ----------
    obj : scqubits.QuantumSystem, scqubits.HilbertSpace, or scqubits.Circuit
        Source ``scqubits`` object.
    truncated_dim : int or None, optional
        Override ``truncated_dim`` when converting a single subsystem into a :class:`Site`
        (rejected when converting a composite ``HilbertSpace``).
    operators : Sequence[str] or None, optional
        Subset of named local operators to extract.
    compress : bool, optional
        Apply SVD compression when returning an :class:`MPO` (default ``False``).
    tol : float, optional
        SVD compression tolerance when ``compress=True``.
    shift_ground_energy : bool, optional
        Shift each subsystem's bare ground energy into ``MPO.energy_offset`` (default ``False``).
    max_dense_term_dim : int, optional
        Maximum composite Hilbert dimension allowed for dense SVD fallback of hierarchical
        ``Circuit`` / raw ``Qobj`` interaction terms (default ``4096``).

    Returns
    -------
    Site or MPO
        :class:`Site` for a single subsystem, or :class:`MPO` for a ``HilbertSpace`` /
        hierarchically diagonalized ``Circuit``.
    """
    try:
        scq: Any = importlib.import_module("scqubits")
        hs_mod: Any = importlib.import_module("scqubits.core.hilbert_space")
        InteractionTerm = hs_mod.InteractionTerm
        InteractionTermStr = hs_mod.InteractionTermStr
    except ImportError as exc:
        raise ImportError(
            "scqubits is required for cirten.interop.from_scqubits; install with `pip install cirten[cqed]`"
        ) from exc

    if hasattr(obj, "hilbert_space") and getattr(obj, "hilbert_space", None) is not None:
        obj = obj.hilbert_space

    if isinstance(obj, scq.HilbertSpace):
        if truncated_dim is not None:
            raise ValueError(
                "truncated_dim cannot be passed when converting a composite scqubits.HilbertSpace"
            )
        subsystems = list(obj.subsystem_list)
        if not subsystems:
            raise ValueError("scqubits.HilbertSpace contains no subsystems")
        sites: list[Site] = []
        esys_list: list[tuple[np.ndarray, np.ndarray]] = []
        dims_list: list[int] = []
        for subsys in subsystems:
            site, esys = _site_from_subsystem(subsys, operators=operators)
            sites.append(site)
            esys_list.append(esys)
            dims_list.append(site.dim)
        dims = tuple(dims_list)

        builder = MPOBuilder(sites)
        builder.add_local_energies(shift_ground=shift_ground_energy)
        for term in obj.interaction_list:
            _add_scqubits_interaction(
                builder,
                term,
                subsystems,
                esys_list,
                dims,
                InteractionTerm,
                InteractionTermStr,
                max_dense_term_dim,
            )
        return builder.build(compress=compress, rtol=tol)

    site, _ = _site_from_subsystem(obj, truncated_dim=truncated_dim, operators=operators)
    return site
