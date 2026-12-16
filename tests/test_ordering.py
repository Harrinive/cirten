"""Unit tests for ``cirten.ordering.order_sites`` and private bandwidth helpers."""

from __future__ import annotations

import numpy as np
import pytest

from cirten.ordering import _ordering_cost, order_sites


def _grid_graph(nx: int, ny: int) -> tuple[np.ndarray, np.ndarray]:
    """Return adjacency matrix and (N, 2) coordinates for an ``nx x ny`` 2D grid."""
    n = nx * ny
    adj = np.zeros((n, n), dtype=np.float64)
    coords = np.zeros((n, 2), dtype=np.float64)
    for y in range(ny):
        for x in range(nx):
            idx = y * nx + x
            coords[idx] = [x, y]
            if x + 1 < nx:
                j = y * nx + (x + 1)
                adj[idx, j] = adj[j, idx] = 1.0
            if y + 1 < ny:
                j = (y + 1) * nx + x
                adj[idx, j] = adj[j, idx] = 1.0
    return adj, coords


@pytest.mark.unit
@pytest.mark.parametrize("method", ["rcm", "spectral", "identity"])
def test_order_sites_valid_permutation_and_bandwidth_reduction(
    rng: np.random.Generator, method: str
) -> None:
    """Pattern D: scrambled 1D path recovers bandwidth 1 under RCM and spectral ordering."""
    n = 12
    path_adj = np.diag(np.ones(n - 1), k=1) + np.diag(np.ones(n - 1), k=-1)
    scramble = rng.permutation(n)
    scrambled_adj = path_adj[np.ix_(scramble, scramble)]

    perm = order_sites(scrambled_adj, method=method)  # type: ignore[arg-type]
    assert sorted(perm.tolist()) == list(range(n))
    bw, _ = _ordering_cost(scrambled_adj, perm)
    if method in ("rcm", "spectral"):
        assert bw == 1


@pytest.mark.unit
def test_snake_order_2d_grid_and_disconnected_spectral() -> None:
    """Pattern B+D: snake ordering follows exact boustrophedon row sweep; spectral handles components."""
    adj, coords = _grid_graph(3, 3)
    perm_snake = order_sites(adj, method="snake", coords=coords)
    assert perm_snake.tolist() == [0, 1, 2, 5, 4, 3, 6, 7, 8]
    bw_snake, _ = _ordering_cost(adj, perm_snake)
    assert bw_snake <= 5

    # Two disconnected 3-site paths
    disc = np.zeros((6, 6), dtype=np.float64)
    for i, j in [(0, 2), (2, 4), (1, 3), (3, 5)]:
        disc[i, j] = disc[j, i] = 1.0
    perm_spec = order_sites(disc, method="spectral")
    bw_spec, _ = _ordering_cost(disc, perm_spec)
    assert bw_spec == 1

    with pytest.raises(ValueError):
        order_sites(adj, method="snake")
