"""Circuit machinery shared by every basis: gates, programs and the applier.

A family emits a Yao-style gate list (``gates``); ``compile_program`` turns it
into a ``Program`` and the tensors in stored order (Hadamard-first, Yao
little-endian qubits, in ``program``); ``CircuitCode`` applies the program one
gate at a time (``apply``).
"""

from .apply import (
    CircuitCode,
    apply_circuit,
    apply_program,
    bit_reverse,
    check_image_shape,
    compile_circuit,
    contract_circuit,
    register_width,
)
from .gates import (
    GATE_KINDS,
    HADAMARD,
    Gate,
    check_qubits,
    controlled,
    controlled_phase_diag,
    cp_gate,
    cx_gate,
    hadamard_gate,
    hadamards_then_layers,
    identity_tensor,
    phase_gate,
    phase_list,
    two_registers,
    u4_from_phase,
    u4_gate,
)
from .program import (
    REGISTERS,
    Program,
    compile_program,
    extract_phase_from_cp,
    extract_phases,
    is_compact_cp,
    select_last_n_cp_indices,
)

__all__ = [
    "GATE_KINDS",
    "HADAMARD",
    "REGISTERS",
    "CircuitCode",
    "Gate",
    "Program",
    "apply_circuit",
    "apply_program",
    "bit_reverse",
    "check_image_shape",
    "check_qubits",
    "compile_circuit",
    "compile_program",
    "contract_circuit",
    "controlled",
    "controlled_phase_diag",
    "cp_gate",
    "cx_gate",
    "extract_phase_from_cp",
    "extract_phases",
    "hadamard_gate",
    "hadamards_then_layers",
    "identity_tensor",
    "is_compact_cp",
    "phase_gate",
    "phase_list",
    "register_width",
    "select_last_n_cp_indices",
    "two_registers",
    "u4_from_phase",
    "u4_gate",
]
