"""Circuit ``Program`` compilation, tensor ordering, and phase-extraction helpers.

A circuit family emits a list of :class:`~pdft.circuit.gates.Gate`;
:func:`compile_program` turns that list into a hashable :class:`Program` and
the stored tensor list sorted Hadamards-first (Julia's ``perm_vec``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gates import GATE_KINDS, HADAMARD, Array, Gate

REGISTERS = ("row", "column", "both")


def _hadamard_first_perm(tensor_list: list[Array]) -> list[int]:
    """Indices that sort `tensor_list` Hadamards-first (stable), matching
    Julia's `perm_vec`. Non-Hadamard tensors keep their relative order."""
    H_np = np.asarray(HADAMARD)

    def _is_hadamard(t):
        a = np.asarray(t)
        return a.shape == (2, 2) and np.allclose(a, H_np, atol=1e-12)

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


# ---------------------------------------------------------------------------
# Phase extraction helpers (shared across entangled_qft / tebd / mera)
# ---------------------------------------------------------------------------


def is_compact_cp(tensor: Array, atol: float = 0.15) -> bool:
    """True if `tensor` looks like a compact 2x2 CP gate `[[1, 1], [1, e^iφ]]`.

    All four entries should have unit magnitude (within `atol`). Mirror of
    upstream src/tebd.jl:124-132 / src/mera.jl:190-198.
    """
    arr = np.asarray(tensor)
    if arr.shape != (2, 2):
        return False
    return all(abs(abs(arr[i, j]) - 1.0) <= atol for i in range(2) for j in range(2))


def extract_phase_from_cp(tensor: Array) -> float:
    """Extract `φ` from a compact 2x2 CP tensor `[[1, 1], [1, e^iφ]]`.

    Mirror of upstream `extract_*_phases` (uses `angle(tensors[idx][2, 2])`
    in Julia 1-based indexing = `tensor[1, 1]` in Python).
    """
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
