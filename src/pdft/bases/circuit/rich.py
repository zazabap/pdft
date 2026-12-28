"""RichBasis: single-layer parametric circuit with full 2-qubit unitary gates.

Motivation: at small block sizes (m=n=3 = 8x8) the existing H+CP gate
family hits an expressivity ceiling — all topologies converge ~1.75 dB
below 8x8 DCT. The cause is that diagonal CP gates have only 1 free
parameter each. A general 2-qubit unitary (U(4)) has 15 free parameters.

RichBasis emits the same QFT topology gate sequence (H per qubit + 2-qubit
gates between qubit pairs) but each 2-qubit gate is a learnable U(4)
instead of a 1-parameter CP. Initialised so the circuit is the QFT operator
at training step 0, to rounding (each U(4) gate equals the 4×4 controlled-phase
diag(1, 1, 1, exp(iφ)) at its standard QFT phase). This gives Adam a
gentle starting point: the optimiser begins exactly where plain QFT does
and can only improve.

One layer of this topology is richer than H + CP but not universal: the
family is a strict submanifold of SU(2^n) and does not contain the DCT. The
parameter count and the measured distance to the DCT are in the `RichBasis`
docstring.
"""

from __future__ import annotations

import jax

from ...circuit.builder import Gate, contract_circuit, two_registers, u4_gate
from ..core import CircuitBasis
from .qft import qft_gates_1d

Array = jax.Array


def _rich_qft_gates_1d(n_qubits: int, offset: int) -> list[Gate]:
    """Same QFT topology as qft.qft_gates_1d, but with U(4) gates instead of CP.

    Each U(4) gate is initialised to the 4x4 unitary equivalent of the
    standard QFT phase (so the basis is the QFTBasis operator at init, to rounding).
    """
    return qft_gates_1d(n_qubits, offset, u4_gate)


def rich_gates(m: int, n: int) -> list[Gate]:
    """The gate sequence of the rich (H + U(4)) circuit on (2^m, 2^n) images."""
    return two_registers(_rich_qft_gates_1d, m, n)


class RichBasis(CircuitBasis):
    """QFT topology with H + learnable U(4) gates instead of H + CP.

    Parameter count at m=n=3 (within an 8x8 block):
      - 3 H gates per dim × 3 free real params (SU(2)) = 9
      - 3 U(4) gates per dim × 15 free real params (SU(4)) = 45
      - total per dim: 54 (BELOW the 63-dim of SU(8) — meaningful structure)

    Initialised so the circuit is the QFTBasis operator at training step 0, to rounding
    (each U(4) starts at the 4×4 controlled-phase diag(1, 1, 1, exp(iφ)) of
    its corresponding QFT slot). Adam can then deform the U(4) gates into any
    4×4 unitary, but the family is a strict 54-dim submanifold of SU(8) and
    does NOT contain 8×8 DCT exactly (empirically: fit_to_dct plateaus at
    Frobenius² ≈ 63.7).
    """

    emit = staticmethod(rich_gates)
    freezes_to_blocked = True
    _apply = staticmethod(contract_circuit)


__all__ = ["RichBasis", "rich_gates"]
