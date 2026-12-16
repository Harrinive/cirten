r"""Internal bare-overlap, Ferris-Vidal MPS sampling, and Walsh-Hadamard helper kernels."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._ops import promote_dtype
from .mps import MPS


def check_int_index(idx: Any, upper: int, label: str) -> int:
    """Validate an integer index ``0 <= idx < upper`` (rejecting booleans and floats)."""
    if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
        raise TypeError(f"{label} must be an integer, got {type(idx).__name__}")
    val = int(idx)
    if not (0 <= val < upper):
        raise IndexError(f"{label} must satisfy 0 <= {label} < {upper}, got {val}")
    return val


def product_overlap_sq(
    tensors: list[np.ndarray],
    dims: tuple[int, ...],
    config: Sequence[int | np.ndarray],
    rotations: Sequence[np.ndarray | None] | None,
    *,
    norm_sq: float,
) -> float:
    """Compute ``|<config | psi>|^2 / norm_sq`` in ``O(L chi^2)`` time with strict bounds checks."""
    if len(config) != len(tensors):
        raise ValueError(f"Configuration length {len(config)} does not match L={len(tensors)}")
    env = np.ones((1,), dtype=promote_dtype(tensors[0].dtype))
    for i, (t_i, d_i, entry) in enumerate(zip(tensors, dims, config, strict=True)):
        rot = None if rotations is None else rotations[i]
        if isinstance(entry, np.ndarray):
            if entry.ndim != 1:
                raise ValueError(f"Site vector at site {i} must be 1D, got shape {entry.shape}")
            vec = rot @ entry if rot is not None else entry
            if vec.shape != (d_i,):
                raise ValueError(
                    f"Site vector at site {i} has length {vec.shape[0]}, expected {d_i}"
                )
            mat = np.tensordot(np.conj(vec), t_i, axes=([0], [1]))
        else:
            lvl = check_int_index(entry, d_i, f"config[{i}]")
            mat = (
                np.tensordot(np.conj(rot[:, lvl]), t_i, axes=([0], [1]))
                if rot is not None
                else t_i[:, lvl, :]
            )
        env = env @ mat
    return float((abs(complex(env[0])) ** 2) / norm_sq)


def normalize_config_batch(
    configs: Any, dims: tuple[int, ...], *, allow_single: bool
) -> tuple[list[Sequence[int | np.ndarray]], bool]:
    """Unambiguously parse either one configuration or a batch of configurations."""
    n_sites = len(dims)
    if isinstance(configs, np.ndarray):
        if configs.ndim == 2:
            if configs.shape[1] != n_sites:
                raise ValueError(f"2D configs must have {n_sites} columns, got {configs.shape}")
            return [[int(v) for v in row] for row in configs], False
        if configs.ndim == 1 and allow_single:
            if configs.shape[0] != n_sites:
                raise ValueError(f"1D config must have length {n_sites}, got {configs.shape[0]}")
            return [[int(v) for v in configs]], True
        raise ValueError(
            f"Expected 2D array of shape (K, {n_sites}) for configs, got {configs.shape}"
        )

    seq = list(configs)
    if not seq:
        return [], False
    all_ints = all(not isinstance(x, bool) and isinstance(x, (int, np.integer)) for x in seq)
    all_float_vecs = all(
        isinstance(x, np.ndarray) and x.ndim == 1 and x.dtype.kind in ("f", "c") for x in seq
    )
    if all_ints or all_float_vecs:
        if not allow_single:
            raise ValueError(
                f"Expected a sequence of length-{n_sites} configurations (e.g. [[0, ...], ...])"
            )
        if len(seq) != n_sites:
            raise ValueError(
                f"Single configuration must have length {n_sites}, got {len(seq)} "
                f"(pass nested [[...], ...] for multiple configs)"
            )
        return [seq], True

    out: list[Sequence[int | np.ndarray]] = []
    for idx, item in enumerate(seq):
        if isinstance(item, (str, bytes)) or not isinstance(item, (Sequence, np.ndarray)):
            raise ValueError(f"configs[{idx}] must be a length-{n_sites} configuration")
        row = list(item)
        if len(row) != n_sites:
            raise ValueError(f"configs[{idx}] has length {len(row)}, expected {n_sites}")
        out.append(row)
    return out, False


def sample_mps_ipr(psi: MPS, *, n_samples: int, top_k: int, seed: int) -> dict[str, Any]:
    """Unbiased Ferris-Vidal exact conditional MPS sampling for IPR and top bare configs."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    _, ar_list, ac_list, _ = psi.canonical_forms()
    rng = np.random.default_rng(seed)
    probs_sampled = np.empty(n_samples, dtype=np.float64)
    seen: dict[tuple[int, ...], float] = {}
    for s_idx in range(n_samples):
        cfg: list[int] = []
        prob = 1.0
        left_vec = np.ones((1,), dtype=ar_list[0].dtype)
        for i in range(psi.L):
            tens = ac_list[0] if i == 0 else ar_list[i]
            proj = np.tensordot(left_vec, tens, axes=([0], [0]))
            site_probs = np.maximum(np.real(np.sum(np.conj(proj) * proj, axis=1)), 0.0)
            site_probs = site_probs / max(float(np.sum(site_probs)), 1e-30)
            choice = int(rng.choice(len(site_probs), p=site_probs))
            cfg.append(choice)
            p_c = float(site_probs[choice])
            prob *= p_c
            left_vec = proj[choice] / np.sqrt(max(p_c, 1e-30))
        probs_sampled[s_idx] = prob
        seen[tuple(cfg)] = prob

    ipr_est = float(np.mean(probs_sampled))
    ipr_err = (
        float(np.std(probs_sampled, ddof=1) / np.sqrt(n_samples)) if n_samples > 1 else float("nan")
    )
    ranked = sorted(seen.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return {
        "ipr": ipr_est,
        "ipr_stderr": ipr_err,
        "top_configs": [k for k, _ in ranked],
        "top_overlaps": np.array([v for _, v in ranked], dtype=np.float64),
        "exact": False,
        "n_samples": n_samples,
    }


def fwht_pauli_weights(
    energies: Mapping[str | Sequence[int], float] | Sequence[float] | np.ndarray,
    *,
    max_weight: int | None = None,
) -> dict[str, float]:
    """Compute exact vectorized Walsh-Hadamard Pauli-Z expansion weights."""
    if isinstance(energies, Mapping):
        if not energies:
            raise ValueError("energies mapping must be non-empty")
        n_qubits = len(next(iter(energies)))
        n_states = 1 << n_qubits
        if len(energies) != n_states:
            raise ValueError(
                f"Expected all 2^{n_qubits}={n_states} computational states, got {len(energies)}"
            )
        e_vec = np.empty(n_states, dtype=np.float64)
        seen = np.zeros(n_states, dtype=bool)
        for key, val in energies.items():
            bits = [int(c) for c in key]
            if len(bits) != n_qubits or any(b not in (0, 1) for b in bits):
                raise ValueError(f"Invalid computational-basis key {key!r} for n={n_qubits} qubits")
            idx = 0
            for b in bits:
                idx = (idx << 1) | b
            e_vec[idx] = float(val)
            seen[idx] = True
        if not np.all(seen):
            raise ValueError("Duplicate or missing computational-basis keys in energies mapping")
    else:
        e_vec = np.asarray(energies, dtype=np.float64).reshape(-1)
        n_states = len(e_vec)
        if n_states < 1 or (n_states & (n_states - 1)) != 0:
            raise ValueError(f"energies length must be a power of 2, got {n_states}")
        n_qubits = round(math.log2(n_states))

    w_vec = e_vec.copy()
    step = 1
    while step < n_states:
        reshaped = w_vec.reshape(-1, 2, step)
        u = reshaped[:, 0, :].copy()
        v = reshaped[:, 1, :].copy()
        reshaped[:, 0, :] = u + v
        reshaped[:, 1, :] = u - v
        step *= 2
    w_vec /= float(n_states)

    out: dict[str, float] = {}
    for mask in range(n_states):
        label = "".join("Z" if (mask >> (n_qubits - 1 - q)) & 1 else "I" for q in range(n_qubits))
        if max_weight is None or label.count("Z") <= max_weight:
            out[label] = float(w_vec[mask])
    return out
