Circuit machinery
=================

.. currentmodule:: pdft.circuit

Turns a Yao-style gate list into a program and applies it to an image one gate at a time; bases with the same program and arithmetic share one compiled applier. Every basis uses it. A gate is one of five kinds (``GATE_KINDS``): a one-qubit gate (``"H"``), a controlled phase in compact form (``"CP"``), a dense two-qubit gate (``"U4"``), a 2x2 block applied where a control is 1 (``"CRY"``), and a fixed CNOT that stores no tensor (``"CX"``). :class:`CircuitCode` holds the arithmetic as four options, which change how a circuit is computed and not what it computes: ``slices`` and ``merge_diagonals``, on by default, and ``slices_u4`` and ``merge_ladders``, off by default.

.. automodule:: pdft.circuit
   :no-members:

.. rubric:: Contents

.. autosummary::
   :toctree: generated
   :nosignatures:

   Program
   compile_program
   CircuitCode
   compile_circuit
   apply_program
   apply_circuit
   contract_circuit
   check_image_shape
   bit_reverse
   register_width
   Gate
   GATE_KINDS
   REGISTERS
   HADAMARD
   hadamard_gate
   phase_gate
   cp_gate
   cx_gate
   u4_gate
   two_registers
   hadamards_then_layers
   check_qubits
   phase_list
   controlled_phase_diag
   u4_from_phase
   controlled
   identity_tensor
   extract_phase_from_cp
   extract_phases
   is_compact_cp
   select_last_n_cp_indices
