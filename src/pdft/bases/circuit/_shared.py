"""Shared helpers for circuit basis classes with seeded or layered phase initialisation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import ClassVar

import jax
import numpy as np

from ...circuit.builder import Gate, check_qubits
from ..core import CircuitBasis

Array = jax.Array


def _seeded_phases(
    phases: Sequence[float] | None, seed: int | None, count: int
) -> Sequence[float] | None:
    """The given phases, or ``count`` draws from ``N(0, 0.1^2)`` when only a seed is given.

    Julia's ``randn(n_gates) * 0.1`` convention from
    ``ParametricDFT.jl/src/training.jl::_init_circuit``. With neither, the
    emitter's default of zero phases applies.
    """
    if phases is None and seed is not None:
        return list(np.random.default_rng(seed).normal(0.0, 0.1, count))
    return phases


@dataclass(init=False)
class _LayeredBasis(CircuitBasis):
    """Hadamards, then a layer of phase gates on each register: what TEBD and MERA share.

    A subclass names its emitter (``layered``) and how many gates the layer
    of one register has (``gates_per_register``).
    """

    n_row_gates: int
    n_col_gates: int

    layered: ClassVar[Callable[..., tuple[list[Gate], int, int]]]
    gates_per_register: ClassVar[Callable[[int], int]]

    def __init__(
        self,
        m: int,
        n: int,
        tensors: Sequence[Array] | None = None,
        phases: Sequence[float] | None = None,
        code: object | None = None,
        inv_code: object | None = None,
        seed: int | None = None,
        parametrization: str = "cp",
    ):
        """A `seed` without `phases` draws one phase per gate of the two layers.

        `parametrization` is "cp" (diagonal gates on U(1)^4) or "u4" (dense
        two-qubit gates on U(4), the canonical form of both circuits).
        """
        check_qubits(m, n)
        count = self.gates_per_register(m) + self.gates_per_register(n)
        gates, self.n_row_gates, self.n_col_gates = self.layered(
            m, n, phases=_seeded_phases(phases, seed, count), parametrization=parametrization
        )
        self._init(gates, m, n, tensors, code, inv_code)
