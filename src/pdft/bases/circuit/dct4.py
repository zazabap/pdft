"""DCT-IV circuit as a hand-rolled tensor network.

Real-orthogonal analogue of the QFT (cf. :mod:`pdft.bases.circuit.qft`). The
DCT-IV is the self-dual "bulk" cosine transform: real, orthogonal, and its
own inverse. Unlike the DCT-II it is **ancilla-free** and uses only 1- and
2-qubit gates, so it drops straight into the H + 2-qubit-gate tensor-network
builder with no multi-controlled scaffolding.

The 1D recursion is *uniform* — both halves run the same child, so DCT-IV
unrolls into n qubit-local stages with no multi-controls (the real-orthogonal
analogue of the QFT butterfly). For N = 2M, with top qubit b splitting the
register (cf. ``all_real_dct_one_ancilla.tex`` §3.2):

    C^IV_{2M} = P_{2M} (H (x) I_M) (I_M (+) D_M) (I_2 (x) C^IV_M)
                (I_M (+) R_M) T_{2M} Q_{2M}

Per level k on the within-block qubits (b = top qubit), in emission order
(= the operator product above read right-to-left):

    * Q  pair layout : CX(control=b, target=q) for each q below b
    * T  rotation    : R_y(pi / 2N) on b, then CR_y(pi 2^p / N) on b controlled
                       by each lower bit — the affine phase gradient (one base
                       rotation + one controlled rotation per bit, never a 2^m
                       multiplexer)
    * R  reverse     : the mirror-Q permutation repeated (odd-branch reversal)
    * recurse        : C^IV_M on the lower register, uncontrolled (I_2 (x) C^IV_M)
    * D  sign Delta  : CZ(control=b, target=next qubit)
    * H  merge       : H on b

The interleave P_{2M} is deferred: per-level interleaves compose into a single
bit reversal, realised as the bit-reversed output convention (matching
:func:`qft_code`), so no explicit P gate is emitted.

At init the forward operator equals the bit-reversed orthonormal DCT-IV per
dimension. Every gate is a learnable leaf on the manifold the optimiser picks
from its values: R_y and branch-H on U(2), CR_y and mirror-Q on U(4), the
Delta sign on the phase manifold. Every gate tensor is exactly real (stored
complex128 with a zero imaginary part; the Delta sign is ``[[1, 1], [1, -1]]``,
not ``exp(i*pi)``). On real images the gradients are then exactly real, and
training keeps every tensor exactly real: the circuit relaxes from the exact
transform within the real-orthogonal matrices, and its Delta signs, real
points of the phase manifold, do not move (cf.
``all_real_dct_zero_ancilla.tex`` for the real construction). On complex
images it relaxes within the unitaries, as QFT does.

2D DCT-IV = (m-qubit DCT-IV on row qubits) tensor (n-qubit DCT-IV on col
qubits); no entanglement between blocks.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ...circuit.builder import (
    Gate,
    apply_circuit,
    check_qubits,
    compile_circuit,
    controlled,
    cx_gate,
    hadamard_gate,
    two_registers,
)
from ..core import CircuitBasis

Array = jax.Array


__all__ = [
    "DCT4Basis",
    "_dct4_gates_1d",
    "dct4_code",
    "dct4_ft_mat",
    "dct4_gates",
    "dct4_ift_mat",
]


def _ry(theta: float) -> Array:
    """Single-qubit real R_y(theta) as a (2, 2) complex tensor `T[out, in]`."""
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return jnp.asarray(np.array([[c, -s], [s, c]]), dtype=jnp.complex128)


_BIT_FLIP = jnp.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.complex128)

# The Delta sign, a controlled phase of pi in compact form with its -1 written
# out. ``cp_gate(..., pi)`` would store ``exp(1j * pi)``, whose imaginary part
# is 1.2e-16, and one complex entry is enough for the optimisers to carry the
# whole circuit off the reals.
_SIGN = jnp.array([[1.0, 1.0], [1.0, -1.0]], dtype=jnp.complex128)


def _cnot_u4() -> Array:
    """CNOT as a (2, 2, 2, 2) tensor `T[out_ctrl, out_tgt, in_ctrl, in_tgt]`."""
    return controlled(_BIT_FLIP)


def _cry_u4(theta: float) -> Array:
    """Controlled-R_y(theta) as a (2, 2, 2, 2) tensor (control fires on 1)."""
    return controlled(_ry(theta))


# The forms of the affine twiddle, as ``(kind, tensor(theta))``. "o4" is the
# dense controlled rotation, trained as a whole two-qubit gate. "controlled"
# keeps only the (2, 2) rotation block as the trainable leaf (with dense U4
# CNOT fans). "fixed_fan" additionally keeps the mirror-Q CNOT fans as fixed
# parameter-free ``CX`` gates (fused into one conditional axis flip per fan).
_TWIDDLES = {
    "o4": ("U4", _cry_u4),
    "controlled": ("CRY", _ry),
    "fixed_fan": ("CRY", _ry),
}


def _dct4_gates_1d(
    n_qubits: int,
    offset: int,
    parametrization: str = "o4",
    *,
    fan_merged: bool = False,
) -> list[Gate]:
    """Emit the 1D DCT-IV gate sequence on qubits (offset+1, ..., offset+n_qubits).

    Within-block qubit ``q`` (0 = top/most significant) maps to builder qubit
    ``offset + n_qubits - q`` (Yao little-endian), which reproduces the
    bit-reversed orthonormal DCT-IV exactly.

    With ``fan_merged=True``, each inter-level CNOT fan pair ``P_{k+1} P_k``
    (exit fan ``R_k`` followed by child entry fan ``Q_{k+1}``) is merged via
    the identity ``P_{k+1} P_k = CNOT(Q(k) -> Q(k+1)) P_{k+1}``, removing
    ``(n_qubits - 1)(n_qubits - 2) / 2`` interior CNOTs and reducing the
    per-register gate count to ``n_qubits**2 + 3 * n_qubits - 2``.
    """

    def Q(q: int) -> int:
        return offset + n_qubits - q

    def cnot(ctrl: int, tgt: int) -> Gate:
        if parametrization == "fixed_fan":
            return cx_gate(ctrl, tgt)
        return Gate(kind="U4", qubits=(ctrl, tgt), tensor=_cnot_u4(), phase=0.0)

    kind, twiddle = _TWIDDLES[parametrization]
    gates: list[Gate] = []

    def level(k: int) -> None:
        if k == n_qubits:
            return
        size = 2 ** (n_qubits - k)
        b = k
        lower = list(range(k + 1, n_qubits))
        # Q: pair-layout permutation — controlled bit-complement of the lower
        # register (fixed CX fan for "fixed_fan"; learnable U4 leaf otherwise).
        # When fan_merged is True, Q_k for k > 0 was already emitted at the
        # junction after level k - 1.
        if not (fan_merged and k > 0):
            for q in lower:
                gates.append(cnot(Q(b), Q(q)))
        # T: affine R_y phase-gradient (one base R_y on b, one CR_y per lower bit)
        base = np.pi / (2 * size)
        gates.append(Gate(kind="H", qubits=(Q(b),), tensor=_ry(base), phase=float(base)))
        for p in range(n_qubits - 1 - k):
            theta = np.pi * (2**p) / size
            gates.append(
                Gate(
                    kind=kind,
                    qubits=(Q(n_qubits - 1 - p), Q(b)),
                    tensor=twiddle(theta),
                    phase=float(theta),
                )
            )
        # R: odd-branch reversal — the mirror-Q permutation repeated, or merged
        # with the child's entry fan Q_{k+1}: P_{k+1} P_k = CX(k -> k+1) P_{k+1}
        # (emitted chronologically as P_{k+1} followed by CX(k -> k+1)).
        if fan_merged and k <= n_qubits - 3:
            for q in range(k + 2, n_qubits):
                gates.append(cnot(Q(k + 1), Q(q)))
            gates.append(cnot(Q(b), Q(k + 1)))
        else:
            for q in lower:
                gates.append(cnot(Q(b), Q(q)))
        # recurse on the lower register (uncontrolled)
        level(k + 1)
        # D: Delta sign  +  H: branch Hadamard merge
        if lower:
            gates.append(Gate(kind="CP", qubits=(Q(b), Q(k + 1)), tensor=_SIGN, phase=float(np.pi)))
        gates.append(hadamard_gate(Q(b)))

    level(0)
    return gates


def dct4_gates(
    m: int,
    n: int,
    *,
    parametrization: str = "o4",
    fan_merged: bool = False,
) -> list[Gate]:
    """The gate sequence of the 2D DCT-IV on (2^m, 2^n) images.

    ``parametrization`` selects how the affine twiddle and mirror-Q CNOT fans
    are stored:

    - ``"o4"`` (default): dense ``(2, 2, 2, 2)`` controlled-R_y and CNOT gates
      trained on O(4).
    - ``"controlled"``: single-angle ``CRY`` twiddles whose trainable leaf is a
      ``(2, 2)`` block on O(2), while the mirror-Q CNOTs stay dense ``U4``.
    - ``"fixed_fan"``: ``CRY`` twiddles plus parameter-free fixed ``CX`` fans
      that fuse into a single conditional ``jnp.flip`` per fan (dramatically
      faster and lower memory on GPUs while training only rotations, signs, and
      branch Hadamards).

    ``fan_merged=True`` merges consecutive inter-level CNOT fans via
    ``P_{k+1} P_k = CNOT(Q(k) -> Q(k+1)) P_{k+1}``, cutting
    ``(w - 1)(w - 2) / 2`` interior CNOT gates per ``w``-qubit register while
    reproducing the exact same DCT-IV operator at initialisation. Composes with
    all three parametrizations (including ``"fixed_fan"``).
    """
    check_qubits(m, n)
    if parametrization not in _TWIDDLES:
        raise ValueError(
            f"parametrization must be one of {tuple(_TWIDDLES)}, got {parametrization!r}"
        )
    return two_registers(
        lambda n_qubits, offset: _dct4_gates_1d(
            n_qubits, offset, parametrization, fan_merged=fan_merged
        ),
        m,
        n,
    )


def dct4_code(
    m: int,
    n: int,
    *,
    inverse: bool = False,
    parametrization: str = "o4",
    fan_merged: bool = False,
) -> tuple[Callable[..., Array], list[Array]]:
    """Return `(code, initial_tensors)` for 2D DCT-IV; see `dct4_gates`."""
    gates = dct4_gates(m, n, parametrization=parametrization, fan_merged=fan_merged)
    return compile_circuit(gates, m, n, inverse=inverse)


# The DCT-IV spellings of ``ft_mat`` / ``ift_mat``; see ``pdft.bases.circuit.qft``.
dct4_ft_mat = dct4_ift_mat = apply_circuit


class DCT4Basis(CircuitBasis):
    """DCT-IV tensor-network basis: the real-orthogonal, ancilla-free analogue
    of :class:`QFTBasis`.

    The gates are emitted by :func:`pdft.bases.circuit.dct4.dct4_gates`; at
    initialization the forward operator is the bit-reversed orthonormal DCT-IV
    per dimension, and since DCT-IV is self-inverse the basis reconstructs
    exactly. ``tensors`` holds every gate (the affine ``R_y`` rotation layer,
    the branch Hadamards, the mirror-``Q`` CNOT permutations and the ``Delta``
    sign), each a learnable leaf on the manifold the optimiser picks from its
    values (U(2) / U(4) / phase). The gate tensors are exactly real: stored
    complex128, each with a zero imaginary part. So the operator is the DCT-IV
    at init, then relaxed, as QFT relaxes within U.

    Training on real images stays real-orthogonal, as it does for
    ``RealRichBasis``: the gradients are exactly real, so every tensor keeps
    a zero imaginary part and the transform of a real image is real. The
    ``Delta`` signs do not move there (a real gradient has no component along
    the phase manifold at ``+-1``). Complex images make the tensors complex,
    and a trained ``DCT4Basis`` is then unitary, not real.
    ``parametrization`` selects ``"o4"`` (default, dense ``U4`` twiddles and
    CNOTs), ``"controlled"`` (``CRY`` twiddles + dense ``U4`` CNOTs), or
    ``"fixed_fan"`` (``CRY`` twiddles + fixed parameter-free ``CX`` mirror fans
    fused into conditional axis flips).

    ``fan_merged=True`` merges consecutive inter-level CNOT fans via
    ``P_{k+1} P_k = CNOT(Q(k) -> Q(k+1)) P_{k+1}``, cutting
    ``(w - 1)(w - 2) / 2`` interior CNOT gates per ``w``-qubit register while
    producing the exact same DCT-IV operator at initialization.
    """

    def __init__(
        self,
        m: int,
        n: int,
        tensors: Sequence[Array] | None = None,
        code: object | None = None,
        inv_code: object | None = None,
        parametrization: str = "o4",
        fan_merged: bool = False,
    ):
        gates = dct4_gates(m, n, parametrization=parametrization, fan_merged=fan_merged)
        self._init(gates, m, n, tensors, code, inv_code)
