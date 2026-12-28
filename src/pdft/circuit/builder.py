"""Gates, programs and the one applier every circuit basis runs on.

A circuit family emits a list of ``Gate``; ``compile_program`` turns the list
into a ``Program`` (the structure, as hashable data) and the tensors in stored
order; ``CircuitCode`` applies a program to an image one gate at a time. The
conventions match Julia's Yao + ``yao2einsum`` output:

- The Hadamard tensor is shared (``HADAMARD``).
- A controlled phase is the compact 2x2 tensor ``[[1, 1], [1, exp(i*phi)]]``
  Yao emits for a diagonal gate, not a 4x4 matrix.
- Tensors are stored Hadamards-first (Julia's ``perm_vec``); a program's
  ``slot`` maps each gate to its stored tensor.
- Qubits are little-endian within each register: qubit 1 is the last reshape
  axis of its block (``_axis_of_qubit``).

Gates are applied one at a time instead of as one einsum, so a circuit is not
bounded by the 52 einsum labels and needs no contraction path.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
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
REGISTERS = ("row", "column", "both")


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
u4_gate = phase_gate("u4")


def two_registers(emit_1d: Callable[[int, int], list[Gate]], m: int, n: int) -> list[Gate]:
    """A separable 2-D circuit: ``emit_1d(n_qubits, offset)`` on the row qubits, then on the column qubits.

    Rows are qubits ``1..m`` and columns ``m+1..m+n``; nothing couples the two registers.
    """
    check_qubits(m, n)
    return emit_1d(m, 0) + emit_1d(n, m)


def check_qubits(m: int, n: int) -> None:
    """Every 2-D circuit needs at least one qubit per register."""
    if m < 1 or n < 1:
        raise ValueError(f"m and n must be >= 1, got m={m}, n={n}")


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


def _hadamard_first_perm(tensor_list: list[Array]) -> list[int]:
    """Indices that sort `tensor_list` Hadamards-first (stable), matching
    Julia's `perm_vec`. Non-Hadamard tensors keep their relative order."""
    import numpy as _np

    H_np = _np.asarray(HADAMARD)

    def _is_hadamard(t):
        a = _np.asarray(t)
        return a.shape == (2, 2) and _np.allclose(a, H_np, atol=1e-12)

    is_not_hadamard = [not _is_hadamard(t) for t in tensor_list]
    return sorted(range(len(tensor_list)), key=lambda i: is_not_hadamard[i])


@dataclass(frozen=True)
class Program:
    """The structure of a circuit: which gate acts on which qubits, in what order.

    It holds no tensor values, so it is hashable and can be a static argument
    of a jitted function: every basis with the same program shares one
    compiled applier. ``steps`` is the gate sequence in temporal order.
    ``slot[i]`` is the position of step ``i``'s tensor in the tensor list a
    basis stores, which is sorted Hadamards-first to match Julia's
    ``perm_vec``; the sort is decided once, from the initial tensor values,
    by ``compile_program``.
    """

    m: int
    n: int
    steps: tuple[tuple[str, tuple[int, ...]], ...]
    slot: tuple[int | None, ...]

    @property
    def sorted_steps(self) -> tuple[tuple[str, tuple[int, ...]], ...]:
        """``(kind, qubits)`` of each stored tensor, in the order the tensor list stores them."""
        by_slot = {s: step for s, step in zip(self.slot, self.steps) if s is not None}
        return tuple(by_slot[i] for i in range(len(by_slot)))

    def tensor_indices(self, kind: str | None = None, register: str | None = None) -> list[int]:
        """Positions in the stored tensor list of the gates of one kind, on one register, or both.

        ``kind`` is one of ``GATE_KINDS``. ``register`` is ``"row"`` (every
        qubit of the gate is one of ``1..m``), ``"column"`` (``m+1..m+n``) or
        ``"both"`` (a gate that couples the two). The result is sorted, ready
        to be passed as ``frozen_indices`` or to index a parameter view:
        ``program.tensor_indices(kind="H")`` freezes every one-qubit gate.
        """
        if kind is not None and kind not in GATE_KINDS:
            raise ValueError(f"kind must be one of {GATE_KINDS}, got {kind!r}")
        if register is not None and register not in REGISTERS:
            raise ValueError(f"register must be one of {REGISTERS}, got {register!r}")

        def register_of(qubits: tuple[int, ...]) -> str:
            rows = [q <= self.m for q in qubits]
            return "row" if all(rows) else "both" if any(rows) else "column"

        return [
            i
            for i, (step_kind, qubits) in enumerate(self.sorted_steps)
            if kind in (None, step_kind) and register in (None, register_of(qubits))
        ]


def compile_program(gates: list[Gate], m: int, n: int) -> tuple[Program, list[Array]]:
    """The program of a gate sequence on ``m + n`` qubits, and its tensors in stored order."""
    param_steps = [i for i, g in enumerate(gates) if g["tensor"] is not None]
    perm = _hadamard_first_perm([gates[i]["tensor"] for i in param_steps])
    slot: list[int | None] = [None] * len(gates)
    for position, local_idx in enumerate(perm):
        slot[param_steps[local_idx]] = position
    steps = tuple((g["kind"], tuple(g["qubits"])) for g in gates)
    tensors = [gates[param_steps[local_idx]]["tensor"] for local_idx in perm]
    return Program(m, n, steps, tuple(slot)), tensors


def _axis_of_qubit(q: int, m: int, n: int) -> int:
    """Map a 1-indexed qubit number to its position in the (2,)*N reshape of pic.

    Yao's little-endian convention within each register: qubit `m` maps to axis 0, qubit `m-1` to axis 1,
    …, qubit 1 to axis m-1, qubit `m+n` to axis m, …, qubit `m+1` to axis
    m+n-1.
    """
    if 1 <= q <= m:
        return m - q
    if m + 1 <= q <= m + n:
        return m + (m + n - q)
    raise ValueError(f"qubit index {q} out of range (1..{m + n})")


def _one_qubit(pic: Array, ax: int, T: Array, inverse: bool, slices: bool) -> Array:
    """Apply the one-qubit gate ``T[out, in]`` to axis ``ax`` of ``pic``.

    ``inverse`` applies the transpose of ``T``. Combined with the caller's
    ``conj(T)`` this is the true adjoint ``conj(T.T)``; for a symmetric
    Hadamard the leg swap changes nothing, but for a trained, non-symmetric
    gate the round trip fails without it.

    Two arithmetics compute the same thing, to rounding. ``slices`` combines
    the two slices of the axis explicitly, with no contraction at all.
    Without it ``T`` is contracted with the axis, asking for exact matmul
    precision: in single precision XLA otherwise lowers the contraction to
    TF32 on recent GPUs, which costs three digits.
    """
    if slices:
        U = T.T if inverse else T
        a, b = jnp.take(pic, 0, axis=ax), jnp.take(pic, 1, axis=ax)
        return jnp.stack([U[0, 0] * a + U[0, 1] * b, U[1, 0] * a + U[1, 1] * b], axis=ax)
    out = jnp.tensordot(T, pic, axes=[[0 if inverse else 1], [ax]], precision="highest")
    return jnp.moveaxis(out, 0, ax)


def _two_qubit(pic: Array, axes: list[int], T: Array, inverse: bool, slices_u4: bool) -> Array:
    """Apply the dense two-qubit gate ``T[oc, ot, ic, it]`` to ``axes`` of ``pic``.

    With ``slices_u4=True``, computes the four output slices of the two axes as
    explicit scalar combinations of the four input slices (no ``dot_general``
    contraction or ``moveaxis``). Otherwise contracts the input (or output, for
    ``inverse``) legs with ``precision="highest"`` and moves the resulting axes
    into place.
    """
    if slices_u4:
        U = jnp.transpose(T, (2, 3, 0, 1)) if inverse else T
        if axes[0] > axes[1]:
            U = jnp.transpose(U, (1, 0, 3, 2))
        lo, hi = sorted(axes)
        p00 = jnp.take(jnp.take(pic, 0, axis=hi), 0, axis=lo)
        p01 = jnp.take(jnp.take(pic, 1, axis=hi), 0, axis=lo)
        p10 = jnp.take(jnp.take(pic, 0, axis=hi), 1, axis=lo)
        p11 = jnp.take(jnp.take(pic, 1, axis=hi), 1, axis=lo)

        def out_ij(o: int, p: int) -> Array:
            return (
                U[o, p, 0, 0] * p00
                + U[o, p, 0, 1] * p01
                + U[o, p, 1, 0] * p10
                + U[o, p, 1, 1] * p11
            )

        return jnp.stack(
            [
                jnp.stack([out_ij(0, 0), out_ij(1, 0)], axis=lo),
                jnp.stack([out_ij(0, 1), out_ij(1, 1)], axis=lo),
            ],
            axis=hi,
        )
    legs = [0, 1] if inverse else [2, 3]
    out = jnp.tensordot(T, pic, axes=[legs, axes], precision="highest")
    return jnp.moveaxis(out, [0, 1], axes)


def _matmul_2x2_fields(A: Array, B: Array) -> Array:
    """Multiply two ``(2, 2, *broadcast)`` 2x2 matrix fields along their leading axes."""
    a00, a01, a10, a11 = A[0, 0], A[0, 1], A[1, 0], A[1, 1]
    b00, b01, b10, b11 = B[0, 0], B[0, 1], B[1, 0], B[1, 1]
    return jnp.stack(
        [
            jnp.stack([a00 * b00 + a01 * b10, a00 * b01 + a01 * b11], axis=0),
            jnp.stack([a10 * b00 + a11 * b10, a10 * b01 + a11 * b11], axis=0),
        ],
        axis=0,
    )


def _apply_cry(pic: Array, ax_c: int, ax_t: int, T: Array, inverse: bool, slices: bool) -> Array:
    """Apply the controlled-rotation block ``T`` to ``ax_t`` where ``ax_c`` is 1."""
    passed = jnp.take(pic, 0, axis=ax_c)
    rotated = jnp.take(pic, 1, axis=ax_c)
    rotated = _one_qubit(rotated, ax_t if ax_t < ax_c else ax_t - 1, T, inverse, slices)
    return jnp.stack([passed, rotated], axis=ax_c)


def _flush_ladder(
    pic: Array,
    ax_t: int,
    ladder: list[tuple[int | None, Array]],
    inverse: bool,
    slices: bool,
) -> Array:
    """Apply a consecutive run of ``H(ax_t)`` / ``CRY(ax_c -> ax_t)`` gates to ``pic``.

    A single gate uses ``_one_qubit`` / ``_apply_cry`` directly. A run of two
    or more collapses into one batched ``(2, 2, *control_axes)`` matrix field
    (exact even for non-commuting 2x2 gates) and touches ``pic`` once.
    """
    if len(ladder) == 1:
        ax_c, T = ladder[0]
        if ax_c is None:
            return _one_qubit(pic, ax_t, T, inverse, slices)
        return _apply_cry(pic, ax_c, ax_t, T, inverse, slices)

    out_ndim = pic.ndim - 1
    dtype = jnp.result_type(pic, *(T for _, T in ladder))
    eye2 = jnp.eye(2, dtype=dtype)
    M = None
    for ax_c, T in ladder:
        U = (T.T if inverse else T).astype(dtype)
        if ax_c is None:
            factor = U.reshape((2, 2) + (1,) * out_ndim)
        else:
            c_pos = ax_c if ax_c < ax_t else ax_c - 1
            shape = [2, 2] + [1] * out_ndim
            shape[2 + c_pos] = 2
            factor = jnp.stack([eye2, U], axis=-1).reshape(shape)
        M = factor if M is None else _matmul_2x2_fields(factor, M)
    a, b = jnp.take(pic, 0, axis=ax_t), jnp.take(pic, 1, axis=ax_t)
    return jnp.stack([M[0, 0] * a + M[0, 1] * b, M[1, 0] * a + M[1, 1] * b], axis=ax_t)


def _flush_cx_fan(pic: Array, ax_c: int, targets: set[int]) -> Array:
    """Apply a consecutive run of ``CX`` gates sharing control axis ``ax_c`` in one flip pass."""
    if not targets:
        return pic
    passed = jnp.take(pic, 0, axis=ax_c)
    shifted = tuple(ax_t if ax_t < ax_c else ax_t - 1 for ax_t in sorted(targets))
    flipped = jnp.flip(jnp.take(pic, 1, axis=ax_c), axis=shifted)
    return jnp.stack([passed, flipped], axis=ax_c)


def _walk(code: CircuitCode, tensors: tuple, pic: Array, lead: int = 0) -> Array:
    """Apply ``code`` to ``pic`` one gate at a time.

    ``pic`` has ``lead`` batch axes, then one axis per qubit; any axes after
    those ride along untouched. ``tensors`` is in stored (Hadamard-first)
    order. An inverse code walks the steps backwards with each gate's legs
    swapped, which is the transpose of the circuit; the caller conjugates the
    tensors to make it the adjoint, as Julia's
    ``inverse_code(conj.(tensors)...)`` does. ``slices`` is the arithmetic of
    the one-qubit gates and of the rotated half of a ``CRY`` gate, see
    ``_one_qubit``; ``slices_u4`` is the sliced two-qubit arithmetic for dense
    ``U4`` gates, see ``_two_qubit``.

    ``merge_diagonals`` multiplies each run of consecutive ``CP`` gates into
    one diagonal before it reaches the image: the image is multiplied once
    per run instead of once per gate, and the gradient reduces over it once
    per run instead of once per gate. The diagonal holds one value per
    setting of the wires the run acts on. In a QFT register of ``w`` qubits
    the run after the Hadamard on qubit ``j`` acts on qubits ``j..w``, so at
    most ``2**w`` values, and the image goes through ``2 w - 1`` steps
    instead of ``w (w + 1) / 2``. The gates commute, so the operator is the
    same; the products are taken in another order, so the low bits are not.
    The diagonal is formed in the precision the image and the gates promote
    to, as the gate-by-gate products are.

    ``merge_ladders`` does the same for runs of ``H`` and ``CRY`` gates
    sharing the same target wire (such as the rotation ladders of a
    controlled ``DCT4Basis``): the run is folded into a single batched
    ``(2, 2)`` matrix field over its control wires before touching the image
    once. Unlike ``merge_diagonals``, the factors are multiplied in execution
    order, so the collapse is exact even for non-commuting 2x2 gates.

    Consecutive parameter-free ``CX`` gates sharing a control wire commute and
    are fused into a single conditional ``jnp.flip`` pass over their XOR-net
    target axes (``_flush_cx_fan``).
    """
    program, inverse, slices = code.program, code.inverse, code.slices
    slices_u4, merge_ladders = code.slices_u4, code.merge_ladders
    m, n = program.m, program.n
    diagonal = None  # the gates of the current CP run, multiplied together
    ladder_ax: int | None = None
    ladder: list[tuple[int | None, Array]] = []
    cx_ctrl: int | None = None
    cx_targets: set[int] = set()
    order = range(len(program.steps))
    for i in reversed(order) if inverse else order:
        kind, qubits = program.steps[i]
        axes = [lead + _axis_of_qubit(q, m, n) for q in qubits]
        if kind == "CX":
            ax_c, ax_t = axes
            if ax_c == ax_t:
                raise ValueError(f"CX control and target qubits must differ, got {qubits[0]}")
            if ladder:
                pic = _flush_ladder(pic, ladder_ax, ladder, inverse, slices)
                ladder, ladder_ax = [], None
            if diagonal is not None:
                pic, diagonal = pic * diagonal, None
            if cx_ctrl is not None and cx_ctrl != ax_c:
                pic = _flush_cx_fan(pic, cx_ctrl, cx_targets)
                cx_targets.clear()
            cx_ctrl = ax_c
            cx_targets.symmetric_difference_update((ax_t,))
            continue
        if cx_ctrl is not None:
            pic = _flush_cx_fan(pic, cx_ctrl, cx_targets)
            cx_ctrl = None
            cx_targets.clear()
        T = tensors[program.slot[i]]
        if merge_ladders and kind in ("H", "CRY"):
            ax_t = axes[0] if kind == "H" else axes[1]
            ax_c = None if kind == "H" else axes[0]
            if diagonal is not None:
                pic, diagonal = pic * diagonal, None
            if ladder and ladder_ax != ax_t:
                pic = _flush_ladder(pic, ladder_ax, ladder, inverse, slices)
                ladder = []
            ladder_ax = ax_t
            ladder.append((ax_c, T))
            continue
        if ladder:
            pic = _flush_ladder(pic, ladder_ax, ladder, inverse, slices)
            ladder, ladder_ax = [], None
        if kind == "CP":
            # T[c, t] is the diagonal of the gate, broadcast onto its two wires.
            # A reshape puts T's first axis on the lower-numbered axis, so T is
            # transposed when the control sits on the higher one.
            ax_c, ax_t = axes
            shape = [1] * pic.ndim
            shape[ax_c] = shape[ax_t] = 2
            factor = (T if ax_c < ax_t else T.T).reshape(shape)
            if code.merge_diagonals:
                factor = factor.astype(jnp.result_type(pic, factor))
                diagonal = factor if diagonal is None else diagonal * factor
            else:
                pic = pic * factor
            continue
        if diagonal is not None:
            pic, diagonal = pic * diagonal, None
        if kind == "H":
            pic = _one_qubit(pic, axes[0], T, inverse, slices)
        elif kind == "U4":
            pic = _two_qubit(pic, axes, T, inverse, slices_u4)
        elif kind == "CRY":
            pic = _apply_cry(pic, axes[0], axes[1], T, inverse, slices)
        else:
            raise AssertionError(f"unknown gate kind: {kind}")
    if cx_ctrl is not None:
        pic = _flush_cx_fan(pic, cx_ctrl, cx_targets)
    if ladder:
        pic = _flush_ladder(pic, ladder_ax, ladder, inverse, slices)
    return pic if diagonal is None else pic * diagonal


# The code is static: one compilation per circuit, direction and arithmetic.
_run = jax.jit(_walk, static_argnames=("code", "lead"))


@dataclass(frozen=True)
class CircuitCode:
    """``code(*tensors, pic)``: a program applied to ``pic`` of shape ``(2,) * (m + n)``.

    The callable a basis keeps as ``code`` and ``inv_code``. The qubit axes
    are the first ``m + n``; for a stack of images use ``apply_program``. It
    compares and hashes by its fields (program, direction, arithmetic), so two
    bases with the same circuit and arithmetic share one compiled applier and
    have equal pytree structures.

    Four options change the arithmetic and not the operator. Two are on by
    default: ``slices`` computes the one-qubit gates without a contraction
    (see ``_one_qubit``), and ``merge_diagonals`` applies each run of ``CP``
    gates as one diagonal (see ``_walk``). Two are opt-in (off by default):
    ``slices_u4`` applies dense ``U4`` gates from the four slices of their two
    axes (faster on GPUs at the cost of longer cold compilation, see
    ``_two_qubit``), and ``merge_ladders`` folds runs of ``H`` / ``CRY`` gates
    sharing one target wire into a single batched 2x2 pass (see ``_walk``).

    With all options off a code runs the arithmetic of pdft 0.3.0, and on a CPU
    gives its numbers bit for bit. To get that on a basis, construct it with
    ``code=dataclasses.replace(basis.code, slices=False, merge_diagonals=False)``
    (for a ``BlockedBasis``, construct its inner basis so); the inverse code
    follows.
    """

    program: Program
    inverse: bool = False
    slices: bool = True
    merge_diagonals: bool = True
    slices_u4: bool = False
    merge_ladders: bool = False

    def __call__(self, *operands: Array) -> Array:
        *tensors, pic = operands
        return _run(self, tuple(tensors), pic, lead=0)


def apply_program(
    program: Program, tensors, x: Array, *, inverse: bool = False, **arithmetic
) -> Array:
    """Apply a program to an image, or to a stack of images.

    ``x`` has shape ``(..., 2**m, 2**n)``; leading axes are batch axes. The
    working precision follows the image: complex64 for a float32 or complex64
    image, complex128 otherwise, and the tensors are cast to it. For the
    adjoint pass conjugated tensors with ``inverse=True``. ``arithmetic``
    takes the options of ``CircuitCode`` (``slices``, ``merge_diagonals``,
    ``slices_u4``, ``merge_ladders``).

    ``apply_circuit`` and ``contract_circuit`` are the single-image entry
    points the bases use; this is the same walk with batch axes and with the
    precision taken from the image.
    """
    m, n = program.m, program.n
    if x.shape[-2:] != (2**m, 2**n):
        raise ValueError(f"image shape must end in ({2**m}, {2**n}), got {x.shape}")
    dtype = jnp.complex64 if x.dtype in (jnp.float32, jnp.complex64) else jnp.complex128
    pic = x.astype(dtype).reshape(x.shape[:-2] + (2,) * (m + n))
    cast = tuple(t.astype(dtype) for t in tensors)
    code = CircuitCode(program, inverse, **arithmetic)
    return _run(code, cast, pic, lead=x.ndim - 2).reshape(x.shape)


def register_width(size: int) -> int:
    """The number of qubits of a register that holds ``size`` values; ``size`` must be a power of two."""
    width = size.bit_length() - 1
    if size < 1 or 2**width != size:
        raise ValueError(f"a register holds a power-of-two number of values, got {size}")
    return width


def bit_reverse(x: Array) -> Array:
    """``Pi x Pi``: ``x`` with the bits of its row index and of its column index reversed.

    Yao numbers qubits from the least significant bit and the QFT circuit has
    no final swap layer, so ``QFTBasis`` at its initial tensors is the DFT of
    the bit-reversed image: ``forward_transform(bit_reverse(x))`` equals
    ``ifft2(x, norm="ortho")``. A fixed permutation of the pixels changes
    nothing about how sparse the coefficients are, which is why the bases do
    not undo it. What is defined on the pixels themselves (a sampling mask
    drawn from a seed, a figure) lives in the image's own frame: reverse the
    image going in and the reconstruction coming out to work there.

    An involution. ``x`` has shape ``(..., 2**m, 2**n)``; leading axes are
    batch axes and the register widths are read off the last two.
    """
    m, n = register_width(x.shape[-2]), register_width(x.shape[-1])
    lead = x.ndim - 2
    wires = x.reshape(x.shape[:-2] + (2,) * (m + n))
    # reversing the order of a register's axes reverses the bits of its index
    order = (
        list(range(lead))
        + [lead + axis for axis in reversed(range(m))]
        + [lead + m + axis for axis in reversed(range(n))]
    )
    return jnp.transpose(wires, order).reshape(x.shape)


def compile_circuit(
    gates: list[Gate],
    m: int,
    n: int,
    *,
    inverse: bool,
) -> tuple[CircuitCode, list[Array]]:
    """The applier of a gate sequence and its initial tensors.

    Returns ``(code, tensors)`` where ``code(*tensors, pic_reshaped)`` applies
    the gates one at a time, and ``tensors`` is in the Hadamard-first order
    saved checkpoints serialise.
    """
    program, tensors = compile_program(gates, m, n)
    return CircuitCode(program, inverse), tensors


def check_image_shape(pic: Array, m: int, n: int) -> None:
    """Refuse an image that is not ``(2**m, 2**n)``."""
    if pic.shape != (2**m, 2**n):
        raise ValueError(f"pic shape must be (2**m, 2**n) = ({2**m}, {2**n}), got {pic.shape}")


def contract_circuit(tensors: list[Array], code: CircuitCode, m: int, n: int, pic: Array) -> Array:
    """Run ``code`` on ``pic`` laid out one axis per qubit, and give back a ``(2**m, 2**n)`` array.

    Nothing is cast and nothing is checked: the precision of the result is
    what the tensors and the image promote to, and any ``pic`` with
    ``2**(m + n)`` elements is accepted. ``loss_function`` and the Rich,
    RealRich and Blocked transforms have always applied a circuit this way,
    which is why single-precision tensors stay single precision through them.
    """
    out = code(*tensors, pic.reshape((2,) * (m + n)))
    return out.reshape(2**m, 2**n)


def apply_circuit(
    tensors: list[Array],
    code: CircuitCode,
    m: int,
    n: int,
    pic: Array,
) -> Array:
    """Apply ``code`` to one ``(2**m, 2**n)`` image, in double precision.

    ``contract_circuit`` behind a shape check and a cast of the image to
    complex128. Julia's ``ft_mat`` and ``ift_mat``: the inverse is the same
    call with the inverse code and conjugated tensors.
    """
    check_image_shape(pic, m, n)
    return contract_circuit(tensors, code, m, n, pic.astype(jnp.complex128))


# ---------------------------------------------------------------------------
# Phase extraction helpers (shared across entangled_qft / tebd / mera)
# ---------------------------------------------------------------------------


def is_compact_cp(tensor: Array, atol: float = 0.15) -> bool:
    """True if `tensor` looks like a compact 2x2 CP gate `[[1, 1], [1, e^iφ]]`.

    All four entries should have unit magnitude (within `atol`). Mirror of
    upstream src/tebd.jl:124-132 / src/mera.jl:190-198.
    """
    import numpy as np

    arr = np.asarray(tensor)
    if arr.shape != (2, 2):
        return False
    return all(abs(abs(arr[i, j]) - 1.0) <= atol for i in range(2) for j in range(2))


def extract_phase_from_cp(tensor: Array) -> float:
    """Extract `φ` from a compact 2x2 CP tensor `[[1, 1], [1, e^iφ]]`.

    Mirror of upstream `extract_*_phases` (uses `angle(tensors[idx][2, 2])`
    in Julia 1-based indexing = `tensor[1, 1]` in Python).
    """
    import numpy as np

    arr = np.asarray(tensor)
    return float(np.angle(arr[1, 1]))


def extract_phases(tensors: list[Array], gate_indices: list[int]) -> list[float]:
    """The phase of each compact CP tensor at ``gate_indices``, in that order."""
    return [extract_phase_from_cp(tensors[idx]) for idx in gate_indices]


def select_last_n_cp_indices(tensors: list[Array], n_gates: int) -> list[int]:
    """Return indices of the LAST `n_gates` compact-CP tensors in `tensors`.

    Mirror of upstream `get_*_gate_indices`. Sorts by position in the list,
    then takes the last `n_gates` such indices. After training tensors may
    drift slightly from the exact pattern; the unit-modulus check uses a
    moderate tolerance to absorb that.
    """
    cp_indices = [i for i, t in enumerate(tensors) if is_compact_cp(t)]
    if len(cp_indices) >= n_gates:
        return cp_indices[-n_gates:]
    return cp_indices
