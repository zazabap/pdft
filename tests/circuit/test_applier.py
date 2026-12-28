"""The applier: one gate at a time through `CircuitCode` and `apply_program`, checked against an einsum."""

from __future__ import annotations

import string
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import pdft
from pdft.bases.circuit.qft import qft_gates_1d
from pdft.circuit.builder import (
    GATE_SHAPES,
    HADAMARD,
    CircuitCode,
    Gate,
    Program,
    apply_circuit,
    apply_program,
    compile_program,
    controlled,
    cp_gate,
    cx_gate,
)

from ..helpers import (
    ARITHMETICS,
    BASES,
    arithmetic_id,
    case_rng,
    complex_image,
    complex_normal,
    generic,
    random_unitary,
    small_circuit,
)


def test_apply_program_is_apply_circuit_on_one_double_precision_image():
    program, tensors = compile_program(small_circuit(), 1, 1)
    x = complex_image((2, 2), seed=2)
    code = CircuitCode(program)
    assert jnp.array_equal(
        apply_program(program, tensors, x), apply_circuit(tensors, code, 1, 1, x)
    )


def test_apply_program_carries_leading_axes():
    gates = qft_gates_1d(2, 0) + qft_gates_1d(3, 2)
    program, tensors = compile_program(gates, 2, 3)
    stack = complex_image((2, 5, 4, 8), seed=3)
    out = apply_program(program, tensors, stack)
    assert out.shape == stack.shape
    for i in range(2):
        for j in range(5):
            assert jnp.array_equal(out[i, j], apply_program(program, tensors, stack[i, j]))


def test_apply_program_follows_the_precision_of_the_image():
    program, tensors = compile_program(small_circuit(), 1, 1)
    x = jnp.asarray(np.random.default_rng(4).random((2, 2)))
    double = apply_program(program, tensors, x)
    single = apply_program(program, tensors, x.astype(jnp.float32))
    assert double.dtype == jnp.complex128 and single.dtype == jnp.complex64
    assert apply_program(program, tensors, x.astype(jnp.complex64)).dtype == jnp.complex64
    np.testing.assert_allclose(single, double, atol=1e-6)


def test_apply_program_refuses_another_image_size():
    program, tensors = compile_program(small_circuit(), 1, 1)
    with pytest.raises(ValueError, match="image shape"):
        apply_program(program, tensors, jnp.zeros((4, 2)))


def test_apply_program_inverse_with_conjugated_tensors_is_the_adjoint():
    program, tensors = compile_program(small_circuit(), 1, 1)
    x = complex_image((3, 2, 2), seed=5)
    out = apply_program(program, tensors, x)
    back = apply_program(program, [jnp.conj(t) for t in tensors], out, inverse=True)
    np.testing.assert_allclose(back, x, atol=1e-12)


@pytest.mark.parametrize("options", ARITHMETICS, ids=arithmetic_id)
def test_each_arithmetic_computes_what_the_default_does(options):
    """To rounding, in both directions and both precisions, at tensors with no
    symmetry, on a circuit that starts and ends with a run of controlled phases
    oriented both ways."""
    rng = np.random.default_rng(6)
    runs = [cp_gate(2, 1, 0.4), cp_gate(1, 2, 1.1)]
    cry = Gate(kind="CRY", qubits=(2, 1), tensor=HADAMARD, phase=0.0)
    program, tensors = compile_program(runs + small_circuit() + [cry] + runs, 1, 1)
    # Additive noise: a multiplicative one keeps the zeros of the U4, which then
    # commutes with the run before it and hides where the run is applied.
    tensors = [t + 0.2 * jnp.asarray(complex_normal(rng, t.shape)) for t in tensors]
    x = jnp.asarray(complex_normal(rng, (4, 2, 2)))
    for inverse in (False, True):
        default = apply_program(program, tensors, x, inverse=inverse)
        for image, rtol in ((x, 1e-13), (x.astype(jnp.complex64), 1e-5)):
            other = apply_program(program, tensors, image, inverse=inverse, **options)
            assert other.dtype == image.dtype
            np.testing.assert_allclose(other, default, rtol=rtol, atol=rtol)
        # A code called directly computes in the precision the gates and the
        # image promote to, a real image included, under every arithmetic.
        code = CircuitCode(program, inverse=inverse)
        for gates, pic in (
            (jnp.complex64, x[0]),
            (jnp.complex128, x[0].astype(jnp.complex64)),
            (jnp.complex128, x[0].real),
            (jnp.complex128, x[0].real.astype(jnp.float32)),
        ):
            mixed = [t.astype(gates) for t in tensors]
            got = replace(code, **options)(*mixed, pic)
            assert got.dtype == jnp.complex128
            np.testing.assert_allclose(got, code(*mixed, pic), rtol=1e-13, atol=1e-13)


def test_a_gate_outside_the_registers_or_of_an_unknown_kind_is_refused():
    pic = jnp.zeros((2, 2), dtype=jnp.complex128)
    stray = Program(1, 1, (("H", (3,)),), (0,))
    with pytest.raises(ValueError, match=r"qubit index 3 out of range \(1..2\)"):
        CircuitCode(stray)(HADAMARD, pic)
    unknown = Program(1, 1, (("SWAP", (1, 2)),), (0,))
    with pytest.raises(AssertionError, match="unknown gate kind: SWAP"):
        CircuitCode(unknown)(HADAMARD, pic)


def _as_one_einsum(steps, tensors, m, n, pic, inverse):
    """The circuit read as a single einsum: a second, independent statement of what a gate list means.

    Every wire carries a label. A one-qubit or dense gate reads its wires'
    labels and writes new ones; a diagonal gate only reads them. The image
    enters on the first labels and leaves on the last, least significant qubit
    last within each register; the other way round for the inverse, which is
    the transpose. ``tensors`` are in the order the gates act.
    """
    labels = iter(string.ascii_letters)
    wire = {q: next(labels) for q in range(1, m + n + 1)}
    entering = dict(wire)
    subscripts = []
    for kind, qubits in steps:
        read = [wire[q] for q in qubits]
        if kind == "CP":
            subscripts.append("".join(read))
        else:
            written = [next(labels) for _ in qubits]
            subscripts.append("".join(written + read))
            wire.update(zip(qubits, written))
    order = [*range(m, 0, -1), *range(m + n, m, -1)]
    source, target = (wire, entering) if inverse else (entering, wire)
    image_in = "".join(source[q] for q in order)
    image_out = "".join(target[q] for q in order)
    # "greedy": the optimal path search is exponential in the number of tensors
    return jnp.einsum(
        ",".join([*subscripts, image_in]) + "->" + image_out, *tensors, pic, optimize="greedy"
    )


# every registered circuit the einsum can express: it has no controlled-rotation kind
EINSUM_CASES = [
    case
    for case, make in BASES.items()
    if hasattr(make(), "program") and "CRY" not in {kind for kind, _ in make().program.steps}
]


@pytest.mark.parametrize("case", EINSUM_CASES)
@pytest.mark.parametrize("inverse", [False, True])
def test_the_walk_agrees_with_one_einsum(case, inverse):
    """At random tensors, so a gate applied transposed or on the wrong wire shows: both
    readings are multilinear in the tensors, and neither needs them unitary."""
    program = BASES[case]().program
    rng = case_rng(case)
    stored = [
        jnp.asarray(complex_normal(rng, GATE_SHAPES[kind])) for kind, _ in program.sorted_steps
    ]
    pic = jnp.asarray(complex_normal(rng, (2,) * (program.m + program.n)))
    walked = CircuitCode(program, inverse=inverse)(*stored, pic)
    in_order = [stored[slot] for slot in program.slot]
    reference = _as_one_einsum(program.steps, in_order, program.m, program.n, pic, inverse)
    np.testing.assert_allclose(walked, reference, rtol=1e-12, atol=1e-12)


def test_inverse_walks_the_steps_backwards_with_swapped_legs():
    """With conjugated tensors the inverse code is the adjoint, so for unitary gates it
    undoes the forward code. The gates here have no symmetry, so both halves are needed:
    with the steps in forward order, or with the legs not swapped, the round trip fails."""
    rng = np.random.default_rng(1)
    program, _ = compile_program(small_circuit(), 1, 1)
    tensors = [
        jnp.asarray(np.exp(1j * rng.uniform(-3, 3, (2, 2))))
        if kind == "CP"
        else jnp.asarray(random_unitary(rng, 4 if kind == "U4" else 2)).reshape(GATE_SHAPES[kind])
        for kind, _ in program.sorted_steps
    ]
    assert not any(
        jnp.allclose(t, jnp.swapaxes(t.reshape(t.shape[0], -1), 0, 1).reshape(t.shape))
        for t in tensors
        if t.ndim == 2
    )
    pic = complex_image((2, 2), seed=1)
    out = CircuitCode(program)(*tensors, pic)
    adjoint = [jnp.conj(t) for t in tensors]
    np.testing.assert_allclose(CircuitCode(program, inverse=True)(*adjoint, out), pic, atol=1e-12)
    # neither the forward walk of the adjoint tensors nor the inverse walk of the plain ones
    assert not jnp.allclose(CircuitCode(program)(*adjoint, out), pic, atol=1e-6)
    assert not jnp.allclose(CircuitCode(program, inverse=True)(*tensors, out), pic, atol=1e-6)


def test_a_code_called_directly_reads_the_qubits_from_the_first_axes():
    """``basis.code(*tensors, pic)`` takes the first ``m + n`` axes as the qubits. An axis
    after them rides along, and an array with too few is refused, not misread."""
    basis = generic(pdft.RichBasis(m=1, n=2), np.random.default_rng(4))
    stack = complex_image((2, 2, 2, 3), seed=4)
    out = basis.code(*basis.tensors, stack)
    assert out.shape == stack.shape
    for k in range(3):
        np.testing.assert_allclose(
            out[..., k], basis.code(*basis.tensors, stack[..., k]), rtol=0, atol=1e-14
        )
    with pytest.raises((ValueError, IndexError)):
        basis.code(*basis.tensors, complex_image((2, 4)))


def _equations(jaxpr):
    """The equations of a traced graph, those inside jitted calls included."""
    for equation in jaxpr.eqns:
        yield equation
        for value in equation.params.values():
            inner = getattr(value, "jaxpr", value)
            if hasattr(inner, "eqns"):
                yield from _equations(inner)


def _primitives(jaxpr) -> set[str]:
    """The names of the primitives in a traced graph, those inside jitted calls included."""
    return {equation.primitive.name for equation in _equations(jaxpr)}


def _graphs(program, tensors, x, **options) -> dict:
    """The traced graph of ``program`` applied to the image ``x`` with these options,
    for each way of asking: a code, on ``x`` laid out one axis per qubit, and
    ``apply_program``."""
    pic = x.reshape((2,) * (program.m + program.n))
    ways = {
        "code": lambda *ts: CircuitCode(program, **options)(*ts, pic),
        "apply_program": lambda *ts: apply_program(program, ts, x, **options),
    }
    return {name: jax.make_jaxpr(way)(*tensors).jaxpr for name, way in ways.items()}


@pytest.mark.parametrize("options", [{}, *ARITHMETICS], ids=arithmetic_id)
@pytest.mark.parametrize("kind", ["H", "CRY"])
def test_the_slice_arithmetic_is_what_runs_when_asked_for(kind, options):
    """The arithmetics agree to rounding, so agreement cannot show which one ran. With
    slices, the default, a one-qubit gate and the block of a controlled rotation
    involve no contraction at all; without, they do."""
    steps = (("H", (1,)), ("H", (2,))) if kind == "H" else (("CRY", (1, 2)),)
    program = Program(1, 1, steps, tuple(range(len(steps))))
    graphs = _graphs(program, [HADAMARD] * len(steps), complex_image((2, 2), seed=2), **options)
    for name, graph in graphs.items():
        assert ("dot_general" in _primitives(graph)) != options.get("slices", True), name


@pytest.mark.parametrize("options", [{}, *ARITHMETICS], ids=arithmetic_id)
def test_merged_diagonals_reach_the_image_once_per_run(options):
    """Merging changes no number beyond rounding, so agreement cannot show that it
    ran. A QFT register of four qubits has six controlled phases in three runs:
    the image is multiplied by a diagonal three times with merging, the default,
    and six times without, in both directions."""
    program, tensors = compile_program(qft_gates_1d(4, 0) + qft_gates_1d(1, 4), 4, 1)
    x = complex_image((16, 2), seed=2)
    expected = 3 if options.get("merge_diagonals", True) else 6
    for inverse in (False, True):
        for name, graph in _graphs(program, tensors, x, inverse=inverse, **options).items():
            products = sum(
                equation.primitive.name == "mul" and equation.outvars[0].aval.shape == (2,) * 5
                for equation in _equations(graph)
            )
            assert products == expected, (name, inverse)


OPT_IN_ARITHMETICS = (
    {"slices_u4": True},
    {"merge_ladders": True},
    {"slices_u4": True, "merge_ladders": True},
)


@pytest.mark.parametrize("options", OPT_IN_ARITHMETICS, ids=arithmetic_id)
@pytest.mark.parametrize(
    "make",
    [
        lambda: pdft.DCT4Basis(3, 2, parametrization="controlled"),
        lambda: pdft.DCT4Basis(3, 2, parametrization="fixed_fan", fan_merged=True),
        lambda: pdft.DCT4Basis(2, 2, parametrization="o4"),
        lambda: pdft.RichBasis(3, 2),
        lambda: pdft.TEBDBasis(2, 2, seed=1, parametrization="u4"),
        lambda: pdft.QFTBasis(2, 2),
    ],
    ids=["dct4_ctl", "dct4_fixed_fan_merged", "dct4_o4", "rich", "tebd_u4", "qft"],
)
def test_opt_in_arithmetics_match_default_forward_inverse_and_grad(make, options):
    """``slices_u4`` and ``merge_ladders`` agree with the default arithmetic on
    forward, inverse, single/double precision, and gradients — even at generic
    non-commuting, non-unitary tensors."""
    basis = make()
    program = basis.program
    rng = np.random.default_rng(17)
    tensors = [
        jnp.asarray(complex_normal(rng, GATE_SHAPES[kind])) for kind, _ in program.sorted_steps
    ]
    x = jnp.asarray(complex_normal(rng, (3, 2**program.m, 2**program.n)))

    for inverse in (False, True):
        ref = apply_program(program, tensors, x, inverse=inverse)
        got = apply_program(program, tensors, x, inverse=inverse, **options)
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)

        got_sp = apply_program(
            program, tensors, x.astype(jnp.complex64), inverse=inverse, **options
        )
        assert got_sp.dtype == jnp.complex64
        np.testing.assert_allclose(got_sp, ref.astype(jnp.complex64), rtol=1e-5, atol=1e-5)

        def loss_fn(ts, opts):
            out = apply_program(program, ts, x, inverse=inverse, **opts)
            return jnp.mean(jnp.sum(jnp.abs(out), axis=(-2, -1)))

        g_ref = jax.grad(loss_fn)(tensors, {})
        g_got = jax.grad(loss_fn)(tensors, options)
        for a, b in zip(g_got, g_ref):
            np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-11)


def test_merge_ladders_handles_single_gates_trailing_ladders_and_repeated_controls():
    """Covers edge paths in ``_walk``/``_flush_ladder``: a single ``H`` or ``CRY``
    (length-1 flush), back-to-back ladders on different targets, a ladder after a
    ``CP`` run, a trailing ladder at the end of the circuit, and repeated controls."""
    rng = np.random.default_rng(19)
    gates = [
        cp_gate(1, 2, 0.4),
        Gate(kind="H", qubits=(1,), tensor=HADAMARD, phase=0.0),
        Gate(kind="CRY", qubits=(2, 1), tensor=HADAMARD, phase=0.0),
        Gate(kind="CRY", qubits=(3, 1), tensor=HADAMARD, phase=0.0),
        Gate(kind="CRY", qubits=(2, 1), tensor=HADAMARD, phase=0.0),  # repeated control
        Gate(kind="CRY", qubits=(1, 2), tensor=HADAMARD, phase=0.0),  # single CRY on wire 2
        Gate(kind="H", qubits=(3,), tensor=HADAMARD, phase=0.0),  # single H on wire 3
        Gate(kind="U4", qubits=(3, 1), tensor=HADAMARD.reshape(2, 2) @ HADAMARD, phase=0.0),
    ]
    # Replace dummy U4 tensor with proper (2, 2, 2, 2) random tensor.
    gates[-1]["tensor"] = jnp.asarray(complex_normal(rng, (2, 2, 2, 2)))
    # Add a trailing ladder at the end of the circuit (exercises post-loop flush).
    gates.extend(
        [
            Gate(kind="H", qubits=(2,), tensor=HADAMARD, phase=0.0),
            Gate(kind="CRY", qubits=(1, 2), tensor=HADAMARD, phase=0.0),
        ]
    )
    program, _ = compile_program(gates, 2, 1)
    tensors = [
        jnp.asarray(complex_normal(rng, GATE_SHAPES[kind])) for kind, _ in program.sorted_steps
    ]
    x = jnp.asarray(complex_normal(rng, (2, 4, 2)))
    for inverse in (False, True):
        ref = apply_program(program, tensors, x, inverse=inverse)
        got = apply_program(
            program, tensors, x, inverse=inverse, merge_ladders=True, slices_u4=True
        )
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


def test_slices_u4_eliminates_dot_general_on_u4_gates():
    basis = pdft.RichBasis(m=2, n=2)
    x = complex_image((4, 4), seed=9)
    for name, graph in _graphs(basis.program, basis.tensors, x, slices_u4=False).items():
        assert "dot_general" in _primitives(graph), name
    for name, graph in _graphs(basis.program, basis.tensors, x, slices_u4=True).items():
        assert "dot_general" not in _primitives(graph), name


def test_merge_ladders_touches_the_image_once_per_ladder():
    """On a 5-qubit image with a 4-qubit ladder (1 H + 3 CRY targeting wire 1),
    ``merge_ladders=True`` produces a single full-image ``stack`` instead of
    four, in both directions."""
    gates = [
        Gate(kind="H", qubits=(1,), tensor=HADAMARD, phase=0.0),
        Gate(kind="CRY", qubits=(2, 1), tensor=HADAMARD, phase=0.0),
        Gate(kind="CRY", qubits=(3, 1), tensor=HADAMARD, phase=0.0),
        Gate(kind="CRY", qubits=(4, 1), tensor=HADAMARD, phase=0.0),
    ]
    program, tensors = compile_program(gates, 3, 2)
    x = complex_image((8, 4), seed=11)
    for inverse in (False, True):
        for merged, expected in ((False, 4), (True, 1)):
            for name, graph in _graphs(
                program, tensors, x, inverse=inverse, merge_ladders=merged
            ).items():
                full_stacks = sum(
                    eq.primitive.name == "stack" and eq.outvars[0].aval.shape == (2,) * 5
                    for eq in _equations(graph)
                )
                assert full_stacks == expected, (name, inverse, merged)


def test_cx_gates_match_dense_cnot_in_both_directions():
    """Parameter-free CX gates agree with dense U4 CNOT tensors everywhere, including
    when interleaved with CP runs, H, CRY, and U4 gates, and when cancelling repeats."""
    bit_flip = jnp.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.complex128)
    cnot_u4 = controlled(bit_flip)

    def u4_cnot(c, t):
        return Gate(kind="U4", qubits=(c, t), tensor=cnot_u4, phase=0.0)

    cry = Gate(kind="CRY", qubits=(2, 1), tensor=HADAMARD, phase=0.0)
    # Leading fan with a duplicate target (XOR cancels 3->1), middle CP run,
    # mixed gates, trailing fan on a different control.
    cx_gates = [
        cx_gate(3, 1),
        cx_gate(3, 2),
        cx_gate(3, 1),
        cp_gate(2, 1, 0.4),
        cp_gate(3, 2, 0.9),
        *small_circuit(),
        cry,
        cx_gate(1, 2),
        cx_gate(1, 3),
        cx_gate(2, 3),
    ]
    u4_gates = [
        u4_cnot(3, 1),
        u4_cnot(3, 2),
        u4_cnot(3, 1),
        cp_gate(2, 1, 0.4),
        cp_gate(3, 2, 0.9),
        *small_circuit(),
        cry,
        u4_cnot(1, 2),
        u4_cnot(1, 3),
        u4_cnot(2, 3),
    ]
    prog_cx, tensors_cx = compile_program(cx_gates, 2, 1)
    prog_u4, tensors_u4 = compile_program(u4_gates, 2, 1)

    assert prog_cx.tensor_indices(kind="CX") == []
    assert len(prog_cx.sorted_steps) == len(tensors_cx) == len(tensors_u4) - 6
    assert sum(s is None for s in prog_cx.slot) == 6

    x = complex_image((3, 4, 2), seed=19)
    for inverse in (False, True):
        got = apply_program(prog_cx, tensors_cx, x, inverse=inverse)
        ref = apply_program(prog_u4, tensors_u4, x, inverse=inverse)
        np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


def test_cx_fan_fuses_into_one_flip_and_cancels_self_inverse_pairs():
    """Consecutive CX gates sharing one control wire emit a single ``rev`` (jnp.flip),
    and a duplicated pair cancels to zero flips."""
    fan = [cx_gate(4, 1), cx_gate(4, 2), cx_gate(4, 3)]
    program, tensors = compile_program(fan, 2, 2)
    assert tensors == []
    x = complex_image((4, 4), seed=21)
    for inverse in (False, True):
        for name, graph in _graphs(program, tensors, x, inverse=inverse).items():
            revs = sum(eq.primitive.name == "rev" for eq in _equations(graph))
            assert revs == 1, (name, inverse)

    # Self-inverse pair cancels completely: zero flips, exact identity.
    cancel_prog, _ = compile_program([cx_gate(4, 2), cx_gate(4, 2)], 2, 2)
    graph = _graphs(cancel_prog, [], x)["code"]
    assert sum(eq.primitive.name == "rev" for eq in _equations(graph)) == 0
    np.testing.assert_array_equal(apply_program(cancel_prog, [], x), x)

    # Hand-built Program with invalid self-control CX is refused clearly.
    bad = Program(1, 1, (("CX", (1, 1)),), (None,))
    with pytest.raises(ValueError, match="control and target qubits must differ"):
        CircuitCode(bad)(x[:2, :2].reshape(2, 2))
