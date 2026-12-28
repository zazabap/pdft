"""Gate kinds, tensor constructors, and circuit-layout helpers.

Conventions match Julia's Yao + ``yao2einsum`` output:

- The Hadamard tensor is shared (``HADAMARD``).
- A controlled phase is the compact 2x2 tensor ``[[1, 1], [1, exp(i*phi)]]``
  Yao emits for a diagonal gate, not a 4x4 matrix.
- Dense two-qubit gates use axis order ``(out_ctrl, out_tgt, in_ctrl, in_tgt)``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypedDict

import jax
import jax.numpy as jnp

Array = jax.Array

HADAMARD: Array = jnp.array([[1.0, 1.0], [1.0, -1.0]], dtype=jnp.complex128) / jnp.sqrt(2.0)


def controlled_phase_diag(phi: float) -> Array:
    """2x2 compact representation of a 4x4 controlled-phase gate.

    `T[c, t] = 1` except `T[1, 1] = exp(i*phi)`. Yao emits this form for
    diagonal controlled-phase gates; we match it so tensor values align
    with Julia goldens element-wise.
    """
    return jnp.array(
        [[1.0 + 0j, 1.0 + 0j], [1.0 + 0j, jnp.exp(1j * phi)]],
        dtype=jnp.complex128,
    )


# The gate kinds, each with the shape of the tensor it stores (``None`` for
# parameter-free fixed gates). "H" is any one-qubit gate (it starts as a
# Hadamard or a rotation), "CP" a diagonal two-qubit gate in compact 2x2 form,
# "U4" a dense two-qubit gate, "CRY" a one-qubit block applied where the
# control is 1, and "CX" a fixed parameter-free CNOT (control -> target).
GATE_SHAPES: dict[str, tuple[int, ...] | None] = {
    "H": (2, 2),
    "CP": (2, 2),
    "U4": (2, 2, 2, 2),
    "CRY": (2, 2),
    "CX": None,
}
GATE_KINDS = tuple(GATE_SHAPES)


class Gate(TypedDict):
    """One gate of a circuit program.

    ``kind`` is one of ``GATE_KINDS``; ``qubits`` are the wires it acts on;
    ``tensor`` is its tensor, which every emitter gives the shape
    ``GATE_SHAPES[kind]`` (``None`` for parameter-free gates such as ``"CX"``).
    ``phase`` is the angle the gate was built from, 0.0 when it has none. It is
    a record for the reader: what is applied is the tensor.
    """

    kind: str
    qubits: tuple[int, ...]
    tensor: Array | None
    phase: float


def u4_from_phase(phi: float) -> Array:
    """Return the 2-qubit (2, 2, 2, 2)-shaped tensor matching the 4×4 controlled-
    phase gate diag(1, 1, 1, exp(iφ)).

    This is the strict warm-start for a learnable U(4) gate that should
    behave initially like a fixed CP. Axis order: (out_ctrl, out_tgt,
    in_ctrl, in_tgt).
    """
    return controlled(jnp.diag(jnp.array([1.0 + 0j, jnp.exp(1j * phi)], dtype=jnp.complex128)))


# For `controlled`: where the control is 1 on both legs, and what the gate is elsewhere.
_CONTROL_ON = jnp.zeros((2, 2, 2, 2), dtype=bool).at[1, :, 1, :].set(True)
_CONTROL_OFF = jnp.zeros((2, 2, 2, 2), dtype=jnp.complex128).at[0, :, 0, :].set(jnp.eye(2))


def controlled(block: Array) -> Array:
    """The dense two-qubit tensor that applies the one-qubit ``block`` where the control is 1.

    ``block[out, in]`` acts on the target; where the control is 0 nothing
    happens. Axis order: (out_ctrl, out_tgt, in_ctrl, in_tgt), the storage of
    a ``"U4"`` gate. A controlled phase, a CNOT and a controlled rotation are
    this with a diagonal, a bit flip and a rotation for ``block``.
    """
    block = jnp.asarray(block, dtype=jnp.complex128)
    if block.shape != (2, 2):
        raise ValueError(f"the block of a controlled gate is (2, 2), got {block.shape}")
    return jnp.where(_CONTROL_ON, block[None, :, None, :], _CONTROL_OFF)


def identity_tensor(kind: str) -> Array:
    """The tensor with which a gate of ``kind`` does nothing, as complex128."""
    if kind == "CP":
        return controlled_phase_diag(0.0)  # all ones: the compact form of diag(1, 1, 1, 1)
    if kind == "U4":
        return controlled(jnp.eye(2, dtype=jnp.complex128))
    if kind in ("H", "CRY"):
        return jnp.eye(2, dtype=jnp.complex128)
    if kind == "CX":
        raise ValueError("CX is a fixed parameter-free gate and has no tensor")
    raise AssertionError(f"unknown gate kind: {kind}")


def hadamard_gate(q: int) -> Gate:
    """A Hadamard on qubit ``q``."""
    return Gate(kind="H", qubits=(q,), tensor=HADAMARD, phase=0.0)


def cx_gate(q_ctrl: int, q_tgt: int) -> Gate:
    """A fixed parameter-free CNOT (control ``q_ctrl``, target ``q_tgt``)."""
    if q_ctrl == q_tgt:
        raise ValueError(f"CX control and target qubits must differ, got {q_ctrl}")
    return Gate(kind="CX", qubits=(q_ctrl, q_tgt), tensor=None, phase=0.0)


_PHASE_FORMS = {"cp": ("CP", controlled_phase_diag), "u4": ("U4", u4_from_phase)}


def phase_gate(parametrization: str) -> Callable[[int, int, float], Gate]:
    """The constructor ``gate(q_ctrl, q_tgt, phi)`` of a controlled phase in one of its two forms.

    ``"cp"`` stores the gate as the compact diagonal tensor, trained on
    ``U(1)^4``. ``"u4"`` stores the same operator as a dense two-qubit tensor,
    trained on ``U(4)``: both start equal for a given ``phi`` and differ only
    in the manifold they relax over.
    """
    if parametrization not in _PHASE_FORMS:
        raise ValueError(f"parametrization must be 'cp' or 'u4', got {parametrization!r}")
    kind, tensor = _PHASE_FORMS[parametrization]

    def gate(q_ctrl: int, q_tgt: int, phi: float) -> Gate:
        return Gate(kind=kind, qubits=(q_ctrl, q_tgt), tensor=tensor(phi), phase=phi)

    return gate


cp_gate = phase_gate("cp")
cp_gate.__name__ = "cp_gate"
cp_gate.__doc__ = """Construct a compact controlled-phase ``Gate`` (kind ``"CP"``) on ``(q_ctrl, q_tgt)`` with angle ``phi``."""

u4_gate = phase_gate("u4")
u4_gate.__name__ = "u4_gate"
u4_gate.__doc__ = """Construct a dense controlled-phase ``Gate`` (kind ``"U4"``) on ``(q_ctrl, q_tgt)`` with angle ``phi``."""


def check_qubits(m: int, n: int) -> None:
    """Every 2-D circuit needs at least one qubit per register."""
    if m < 1 or n < 1:
        raise ValueError(f"m and n must be >= 1, got m={m}, n={n}")


def two_registers(emit_1d: Callable[[int, int], list[Gate]], m: int, n: int) -> list[Gate]:
    """A separable 2-D circuit: ``emit_1d(n_qubits, offset)`` on the row qubits, then on the column qubits.

    Rows are qubits ``1..m`` and columns ``m+1..m+n``; nothing couples the two registers.
    """
    check_qubits(m, n)
    return emit_1d(m, 0) + emit_1d(n, m)


def phase_list(phases: Sequence[float] | None, count: int, requirement: str) -> list[float]:
    """``count`` angles as floats: zeros when ``phases`` is ``None``, else ``phases`` checked for length.

    ``requirement`` is the sentence a wrong length is reported with.
    """
    angles = [0.0] * count if phases is None else [float(p) for p in phases]
    if len(angles) != count:
        raise ValueError(f"{requirement}, got {len(angles)}")
    return angles


def hadamards_then_layers(
    layer: Callable[[int, int, list[float], Callable[[int, int, float], Gate]], list[Gate]],
    count: Callable[[int], int],
    m: int,
    n: int,
    phases: Sequence[float] | None,
    parametrization: str,
) -> tuple[list[Gate], int, int]:
    """A Hadamard on every qubit, then one layer of phase gates on each register.

    The shape TEBD and MERA share; they differ in the layer.
    ``count(n_qubits)`` is the number of gates in a register's layer and
    ``layer(n_qubits, offset, phases, gate)`` emits them, building each with
    ``gate(q_ctrl, q_tgt, phi)``. ``phases`` holds the row layer's angles and
    then the column layer's; ``None`` means all zero. Returns
    ``(gates, n_row_gates, n_col_gates)``.
    """
    check_qubits(m, n)
    gate = phase_gate(parametrization)
    n_row, n_col = count(m), count(n)
    angles = phase_list(
        phases,
        n_row + n_col,
        f"phases must have length {n_row + n_col} ({n_row} row + {n_col} column gates)",
    )
    gates = [hadamard_gate(q) for q in range(1, m + n + 1)]
    gates += layer(m, 0, angles[:n_row], gate) + layer(n, m, angles[n_row:], gate)
    return gates, n_row, n_col
