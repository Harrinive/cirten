r"""Graph- and 2D-to-1D site ordering utilities for minimizing MPS entanglement cuts."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, reverse_cuthill_mckee

__all__ = ["order_sites"]


def _ordering_cost(adjacency: np.ndarray, perm: np.ndarray) -> tuple[int, float]:
    """Compute ``(max_bandwidth, weighted_cut_sum)`` of a 1D site permutation ``perm``."""
    adj = np.abs(np.asarray(adjacency, dtype=np.float64))
    adj = 0.5 * (adj + adj.T)
    n = adj.shape[0]
    inv = np.empty(n, dtype=np.int64)
    inv[perm] = np.arange(n, dtype=np.int64)
    rows, cols = np.nonzero(np.triu(adj, k=1))
    if len(rows) == 0:
        return 0, 0.0
    spans = np.abs(inv[rows] - inv[cols])
    weights = adj[rows, cols]
    return int(np.max(spans)), float(np.sum(weights * spans))


def _spectral_order_component(sub_adj: np.ndarray) -> np.ndarray:
    """Order one connected component by its graph-Laplacian Fiedler eigenvector."""
    m = sub_adj.shape[0]
    if m <= 2:
        return np.arange(m, dtype=np.int64)
    deg = np.sum(sub_adj, axis=1)
    lap = np.diag(deg) - sub_adj
    _, evecs = np.linalg.eigh(lap)
    fiedler = evecs[:, 1]
    # Break sign ambiguity deterministically so the smallest vertex index leans negative.
    first_nz = int(np.argmax(np.abs(fiedler) > 1e-12))
    if fiedler[first_nz] > 0.0:
        fiedler = -fiedler
    return np.argsort(fiedler, kind="mergesort").astype(np.int64)


def _snake_order(coords: np.ndarray) -> np.ndarray:
    """Order 2D coordinates ``(N, 2)`` in a boustrophedon (snake) sweep along rows."""
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"coords must have shape (N, 2), got {pts.shape}")
    # Group by rounded y-coordinate so tiny numerical jitter stays on the same row.
    y_keys = np.round(pts[:, 1], decimals=9)
    unique_y = np.unique(y_keys)
    perm_parts: list[np.ndarray] = []
    for row_idx, y_val in enumerate(unique_y):
        mask = np.where(y_keys == y_val)[0]
        x_order = np.argsort(pts[mask, 0], kind="mergesort")
        if row_idx % 2 == 1:
            x_order = x_order[::-1]
        perm_parts.append(mask[x_order])
    return np.concatenate(perm_parts).astype(np.int64)


def order_sites(
    adjacency: np.ndarray,
    *,
    method: Literal["rcm", "spectral", "snake", "identity"] = "rcm",
    coords: np.ndarray | None = None,
) -> np.ndarray:
    r"""Compute a 1D MPS site ordering minimizing coupling bandwidth on an interaction graph.

    Returns a permutation ``perm`` mapping ``new_pos -> old_site_index`` so that
    ``reordered_sites = [sites[i] for i in perm]`` and
    ``reordered_adj = adjacency[np.ix_(perm, perm)]``.

    Parameters
    ----------
    adjacency : np.ndarray
        Symmetric (or general) ``(N, N)`` coupling or adjacency matrix. Nonzero entries
        define graph edges; weights are symmetrized via
        :math:`\tfrac{1}{2}(\lvert A\rvert + \lvert A^T\rvert)`.
    method : {'rcm', 'spectral', 'snake', 'identity'}, optional
        Ordering strategy:

        - ``'rcm'``: Reverse Cuthill--McKee bandwidth minimization (default).
        - ``'spectral'``: Fiedler-vector ordering of each connected component's graph Laplacian.
        - ``'snake'``: 2D boustrophedon row sweep requiring ``coords`` of shape ``(N, 2)``.
        - ``'identity'``: trivial ordering ``0, 1, ..., N-1``.
    coords : np.ndarray or None, optional
        Site 2D coordinates of shape ``(N, 2)``, required when ``method='snake'``.

    Returns
    -------
    np.ndarray
        Integer permutation array of shape ``(N,)`` such that ``perm[new] = old``.
    """
    adj = np.asarray(adjacency, dtype=np.float64)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError(f"adjacency must be a square 2D array, got shape {adj.shape}")
    n = adj.shape[0]
    if n <= 1 or method == "identity":
        return np.arange(n, dtype=np.int64)
    if method == "snake":
        if coords is None:
            raise ValueError("method='snake' requires coords of shape (N, 2)")
        if np.asarray(coords).shape[0] != n:
            raise ValueError("coords length must match adjacency dimension")
        return _snake_order(coords)

    sym = 0.5 * (np.abs(adj) + np.abs(adj.T))
    np.fill_diagonal(sym, 0.0)
    graph = csr_matrix(sym)

    if method == "rcm":
        return np.asarray(reverse_cuthill_mckee(graph, symmetric_mode=True), dtype=np.int64)
    if method == "spectral":
        n_comp, labels = connected_components(graph, directed=False)
        pieces: list[np.ndarray] = []
        for comp in range(n_comp):
            idx = np.where(labels == comp)[0]
            local_order = _spectral_order_component(sym[np.ix_(idx, idx)])
            pieces.append(idx[local_order])
        return np.concatenate(pieces).astype(np.int64)
    raise ValueError(f"Unknown ordering method {method!r}")
