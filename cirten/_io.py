r"""Internal versioned HDF5 serialization helpers for ``MPS`` and ``MPO``."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .site import Site

SCHEMA_VERSION = 1


def _atomic_h5_path(target: Path) -> Path:
    """Create a sibling temp path on the same filesystem for atomic ``os.replace``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".cirten_", suffix=".h5.tmp", dir=str(target.parent))
    os.close(fd)
    return Path(tmp_name)


def write_sites_metadata(group: Any, sites: Sequence[Site]) -> None:
    """Write per-site dimension, name, bare energies, charges, leg metadata, and operators."""
    for i, site in enumerate(sites):
        sg = group.create_group(f"site_{i}")
        sg.attrs["dim"] = site.dim
        sg.attrs["name"] = site.name
        if site.evals is not None:
            sg.create_dataset("evals", data=site.evals)
        if site.leg_dims is not None:
            sg.create_dataset("leg_dims", data=np.array(site.leg_dims, dtype=np.int64))
        c_grp = sg.create_group("charges")
        for ck, cv in site.charges.items():
            c_grp.create_dataset(ck, data=cv)
        o_grp = sg.create_group("operators")
        for op_name in site.operator_names:
            if op_name in ("I", "num"):
                continue
            o_grp.create_dataset(op_name, data=site.op(op_name))


def read_sites_metadata(group: Any, n_sites: int) -> tuple[Site, ...]:
    """Reconstruct ``Site`` descriptors saved by :func:`write_sites_metadata`."""
    out: list[Site] = []
    for i in range(n_sites):
        sg = group[f"site_{i}"]
        attrs: Any = sg.attrs
        ev = np.asarray(sg["evals"]) if "evals" in sg else None
        ld = tuple(int(x) for x in np.asarray(sg["leg_dims"])) if "leg_dims" in sg else None
        chg = {k: np.asarray(sg["charges"][k]) for k in sg["charges"]}
        ops = (
            {k: np.asarray(sg["operators"][k]) for k in sg["operators"]}
            if "operators" in sg
            else None
        )
        out.append(
            Site(
                int(attrs["dim"]),
                operators=ops,
                evals=ev,
                name=str(attrs["name"]),
                charges=chg or None,
                leg_dims=ld,
            )
        )
    return tuple(out)


def _validate_h5_header(attrs: Any, expected_kind: str) -> int:
    """Validate HDF5 ``schema_version``, ``kind``, and ``representation`` attributes."""
    schema = int(attrs["schema_version"])
    if schema != SCHEMA_VERSION:
        raise ValueError(f"Unsupported HDF5 schema_version={schema}")
    kind = str(attrs.get("kind", ""))
    if kind != expected_kind:
        raise ValueError(f"Expected HDF5 kind={expected_kind!r}, got {kind!r}")
    rep = str(attrs.get("representation", ""))
    if rep != "dense":
        raise ValueError(f"Unsupported representation={rep!r} (expected 'dense')")
    return int(attrs["n_sites"])


def save_mps_h5(
    path: str | Path,
    sites: tuple[Site, ...],
    tensors: list[np.ndarray],
    singular_values: list[np.ndarray],
    center: int,
    norm: float,
) -> None:
    """Atomically write a dense canonical MPS checkpoint with ``schema_version=1``."""
    target = Path(path)
    tmp_path = _atomic_h5_path(target)
    try:
        with h5py.File(tmp_path, "w") as f:
            f.attrs["schema_version"] = SCHEMA_VERSION
            f.attrs["kind"] = "mps"
            f.attrs["representation"] = "dense"
            f.attrs["center"] = center
            f.attrs["norm"] = norm
            f.attrs["n_sites"] = len(sites)
            f.create_dataset("dims", data=np.array([s.dim for s in sites], dtype=np.int64))
            t_grp = f.create_group("tensors")
            for i, arr in enumerate(tensors):
                t_grp.create_dataset(f"site_{i}", data=arr)
            s_grp = f.create_group("singular_values")
            for b, sv in enumerate(singular_values):
                s_grp.create_dataset(f"bond_{b}", data=sv)
            write_sites_metadata(f.create_group("sites"), sites)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def load_mps_h5(
    path: str | Path, sites: Sequence[Site] | None = None
) -> tuple[tuple[Site, ...], list[np.ndarray], list[np.ndarray], int, float]:
    """Read and validate a dense MPS checkpoint saved by :func:`save_mps_h5`."""
    with h5py.File(Path(path), "r") as f:
        attrs: Any = f.attrs
        n_sites = _validate_h5_header(attrs, "mps")
        center = int(attrs["center"])
        norm = float(attrs["norm"])
        saved_dims = tuple(int(d) for d in np.asarray(f["dims"]))
        t_grp: Any = f["tensors"]
        tensors = [np.asarray(t_grp[f"site_{i}"]) for i in range(n_sites)]
        s_grp: Any = f["singular_values"]
        s_vals = [np.asarray(s_grp[f"bond_{b}"], dtype=np.float64) for b in range(n_sites + 1)]
        loaded_sites = (
            tuple(s.copy() for s in sites)
            if sites is not None
            else read_sites_metadata(f["sites"], n_sites)
        )
        if tuple(s.dim for s in loaded_sites) != saved_dims:
            raise ValueError(
                f"Provided site dims {tuple(s.dim for s in loaded_sites)} != saved dims {saved_dims}"
            )
    return loaded_sites, tensors, s_vals, center, norm


def save_mpo_h5(
    path: str | Path,
    sites: tuple[Site, ...],
    tensors: list[np.ndarray],
    energy_offset: float,
    channel_ranks: dict[str, int] | None = None,
) -> None:
    """Atomically write a dense MPO checkpoint with ``schema_version=1``."""
    target = Path(path)
    tmp_path = _atomic_h5_path(target)
    try:
        with h5py.File(tmp_path, "w") as f:
            f.attrs["schema_version"] = SCHEMA_VERSION
            f.attrs["kind"] = "mpo"
            f.attrs["representation"] = "dense"
            f.attrs["energy_offset"] = energy_offset
            f.attrs["n_sites"] = len(sites)
            f.create_dataset("dims", data=np.array([s.dim for s in sites], dtype=np.int64))
            t_grp = f.create_group("tensors")
            for i, w in enumerate(tensors):
                t_grp.create_dataset(f"site_{i}", data=w)
            r_grp = f.create_group("channel_ranks")
            for rk, rv in (channel_ranks or {}).items():
                r_grp.attrs[str(rk)] = int(rv)
            write_sites_metadata(f.create_group("sites"), sites)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def load_mpo_h5(
    path: str | Path, sites: Sequence[Site] | None = None
) -> tuple[tuple[Site, ...], list[np.ndarray], float, dict[str, int]]:
    """Read and validate a dense MPO checkpoint saved by :func:`save_mpo_h5`."""
    with h5py.File(Path(path), "r") as f:
        attrs: Any = f.attrs
        n_sites = _validate_h5_header(attrs, "mpo")
        offset = float(attrs["energy_offset"])
        saved_dims = tuple(int(d) for d in np.asarray(f["dims"]))
        t_grp: Any = f["tensors"]
        tensors = [np.asarray(t_grp[f"site_{i}"]) for i in range(n_sites)]
        ranks: dict[str, int] = {}
        if "channel_ranks" in f:
            r_attrs: Any = f["channel_ranks"].attrs
            ranks = {str(k): int(r_attrs[k]) for k in r_attrs}
        loaded_sites = (
            tuple(s.copy() for s in sites)
            if sites is not None
            else read_sites_metadata(f["sites"], n_sites)
        )
        if tuple(s.dim for s in loaded_sites) != saved_dims:
            raise ValueError(
                f"Provided site dims {tuple(s.dim for s in loaded_sites)} != saved dims {saved_dims}"
            )
    return loaded_sites, tensors, offset, ranks
