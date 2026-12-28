"""Entangled QFT circuit construction.

Mirror of upstream src/entangled_qft.jl. Extends the standard 2D QFT by
adding `n_entangle = min(m, n)` controlled-phase gates that couple
corresponding row and column qubits, at the end of the circuit (`"back"`,
the default) or at its start (`"front"`). Upstream's `:middle` position is not
ported.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import jax

from ...circuit.builder import (
    Gate,
    check_qubits,
    compile_circuit,
    controlled_phase_diag,
    cp_gate,
    extract_phases,
    phase_list,
    select_last_n_cp_indices,
)
from ..core import CircuitBasis
from ._shared import _seeded_phases
from .qft import qft_gates

Array = jax.Array


__all__ = [
    "EntangledQFTBasis",
    "entangled_qft_code",
    "entangled_qft_gates",
    "entanglement_gate",
    "extract_entangle_phases",
    "get_entangle_tensor_indices",
]


# Mirrors of upstream src/entangled_qft.jl:281-323, which take the entangle gates
# to be the last `n_entangle` compact-CP tensors after the Hadamard-first sort.
# That holds for the default "back" position only. Whatever the position,
# `basis.program.tensor_indices(kind="CP", register="both")` is the entangle gates.
def get_entangle_tensor_indices(tensors: list[Array], n_entangle: int) -> list[int]:
    """Indices of the last `n_entangle` compact-CP tensors (upstream's rule)."""
    return select_last_n_cp_indices(tensors, n_entangle)


def extract_entangle_phases(tensors: list[Array], entangle_indices: list[int]) -> list[float]:
    """The phase of each compact CP tensor at `entangle_indices`."""
    return extract_phases(tensors, entangle_indices)


# The tensor an entanglement gate is stored as: an ordinary controlled phase, in
# the compact 2x2 form Yao emits. Upstream exports a function of this name
# (src/entangled_qft.jl:36-42) that returns `[1 0; 0 e^{i phi}]` instead, which is
# not what its own circuit contracts.
entanglement_gate = controlled_phase_diag


def _entangle_layer(m: int, n: int, n_entangle: int, phases: list[float]) -> list[Gate]:
    """The entanglement layer: gate `k` couples row qubit `m - k + 1` with column qubit `m + n - k + 1`.

    These are the only gates between the two registers. The 2D QFT they are
    added to is a QFT on the rows and a QFT on the columns with nothing
    connecting them.
    """
    return [cp_gate(m - k + 1, m + n - k + 1, phases[k - 1]) for k in range(1, n_entangle + 1)]


def entangled_qft_gates(
    m: int,
    n: int,
    *,
    entangle_phases: Sequence[float] | None = None,
    entangle_position: str = "back",
) -> tuple[list[Gate], int]:
    """Return `(gates, n_entangle)` for entangled 2D QFT.

    The 2D QFT (`qft_gates`: a QFT on the row register and one on the column
    register) with `min(m, n)` controlled phases added, each between a row
    qubit and the corresponding column qubit.

    Mirror of upstream src/entangled_qft.jl:135-258. Supported positions:

      - "back" (default): QFT_row ⊗ QFT_col → Entangle
      - "front": Entangle → QFT_row ⊗ QFT_col

    The "middle" position from upstream is not yet ported (see issue #2).

    `n_entangle = min(m, n)`. Each entanglement gate k couples row qubit
    (m - k + 1) with col qubit (m + n - k + 1).
    """
    plain = qft_gates(m, n)
    if entangle_position not in ("back", "front"):
        raise ValueError(
            f"entangle_position must be 'back' or 'front', got {entangle_position!r}. "
            "'middle' is not yet ported (see GitHub issue #2)."
        )

    n_entangle = min(m, n)
    phases = phase_list(
        entangle_phases, n_entangle, f"entangle_phases must have length min(m, n) = {n_entangle}"
    )

    entangle = _entangle_layer(m, n, n_entangle, phases)
    return (entangle + plain if entangle_position == "front" else plain + entangle), n_entangle


def entangled_qft_code(
    m: int,
    n: int,
    *,
    entangle_phases: Sequence[float] | None = None,
    inverse: bool = False,
    entangle_position: str = "back",
) -> tuple[Callable[..., Array], list[Array], int]:
    """Return `(code, initial_tensors, n_entangle)`; see `entangled_qft_gates`."""
    gates, n_entangle = entangled_qft_gates(
        m, n, entangle_phases=entangle_phases, entangle_position=entangle_position
    )
    code, tensors = compile_circuit(gates, m, n, inverse=inverse)
    return code, tensors, n_entangle


@dataclass(init=False)
class EntangledQFTBasis(CircuitBasis):
    """QFT with an entanglement layer on `min(m, n)` row/col qubit pairs, after it or before it.

    Mirror of upstream src/basis.jl:280-500.
    """

    n_entangle: int

    def __init__(
        self,
        m: int,
        n: int,
        tensors: Sequence[Array] | None = None,
        entangle_phases: Sequence[float] | None = None,
        entangle_position: str = "back",
        code: object | None = None,
        inv_code: object | None = None,
        seed: int | None = None,
    ):
        """Mirror of `_init_circuit(::Type{EntangledQFTBasis}, ...)` from
        ParametricDFT.jl/src/training.jl. A `seed` without `entangle_phases`
        draws the phases, which breaks the symmetry-collapse where
        `EntangledQFTBasis` initialises identically to `QFTBasis` when all
        entanglement phases are zero.
        """
        check_qubits(m, n)
        gates, self.n_entangle = entangled_qft_gates(
            m,
            n,
            entangle_phases=_seeded_phases(entangle_phases, seed, min(m, n)),
            entangle_position=entangle_position,
        )
        self._init(gates, m, n, tensors, code, inv_code)
