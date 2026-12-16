r"""Solver backend registry and protocol exports for ``cirten``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .base import SolverBackend

if TYPE_CHECKING:
    from .tenpy import TenPyBackend

__all__ = ["SolverBackend", "TenPyBackend", "get_backend"]


def __getattr__(name: str) -> Any:
    """Lazily expose :class:`TenPyBackend` so importing ``cirten`` does not eagerly load ``tenpy``."""
    if name == "TenPyBackend":
        from .tenpy import TenPyBackend

        return TenPyBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_backend(backend: str | SolverBackend = "tenpy") -> SolverBackend:
    r"""Resolve a backend name or custom :class:`SolverBackend` instance.

    Parameters
    ----------
    backend : str or SolverBackend, optional
        Backend identifier (``'tenpy'``) or custom :class:`SolverBackend` instance.

    Returns
    -------
    SolverBackend
        Resolved solver backend.
    """
    if isinstance(backend, SolverBackend):
        return backend
    if isinstance(backend, str):
        key = backend.strip().lower()
        if key == "tenpy":
            from .tenpy import TenPyBackend

            return TenPyBackend()
        raise ValueError(f"Unknown backend {backend!r}; supported: 'tenpy' or a SolverBackend")
    raise TypeError(
        f"Expected backend name or SolverBackend instance, got {type(backend).__name__}"
    )
