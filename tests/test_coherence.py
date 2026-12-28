import jax
import jax.numpy as jnp
import numpy as np
import pytest

import pdft
from pdft.bases import (
    BlockedBasis,
    CircuitBasis,
    EntangledQFTBasis,
    QFTBasis,
    RealRichBasis,
    RichBasis,
    TEBDBasis,
    cp_phases,
)
from pdft.circuit.builder import Gate, controlled_phase_diag, hadamard_gate, is_compact_cp
from pdft.coherence import (
    certify_flat_modulus,
    coherence,
    dense_operator,
    diagonal_tensor_indices,
    flat_modulus_deviation,
    is_flat_modulus,
    operator_coherence,
    sampled_flat_modulus,
)

from .helpers import CIRCUIT_CLASSES, single_precision

# (3, 3) keeps the dense 64x64 operator cheap while exercising both registers.
M = N = 3
ALL_BASES = [QFTBasis, EntangledQFTBasis, TEBDBasis, RichBasis, RealRichBasis]


def _rand_unitary(key, d):
    a = jax.random.normal(key, (d, d)) + 1j * jax.random.normal(key, (d, d))
    q, r = jnp.linalg.qr(a)
    return q * (jnp.diag(r) / jnp.abs(jnp.diag(r)))


def _perturb(basis, key, *, diagonal: bool):
    """Randomise either the diagonal (CP) tensors or the rest, in place."""
    leaves, treedef = jax.tree_util.tree_flatten(basis)
    out = []
    for i, t in enumerate(leaves):
        k = jax.random.fold_in(key, i)
        cp = t.shape == (2, 2) and is_compact_cp(t)
        if diagonal and cp:
            phi = float(jax.random.uniform(k, (), minval=-jnp.pi, maxval=jnp.pi))
            out.append(controlled_phase_diag(phi).astype(t.dtype))
        elif not diagonal and not cp:
            d = round(float(np.prod(t.shape)) ** 0.5)
            out.append(_rand_unitary(k, d).reshape(t.shape).astype(t.dtype))
        else:
            out.append(t)
    return jax.tree_util.tree_unflatten(treedef, out)


# --------------------------------------------------------------------------
# dense_operator


def test_dense_operator_is_unitary():
    u = dense_operator(QFTBasis(m=M, n=N))
    dim = 2**M * 2**N
    assert u.shape == (dim, dim)
    assert jnp.allclose(jnp.conj(u).T @ u, jnp.eye(dim), atol=1e-10)


def test_dense_operator_columns_match_forward_transform():
    b = QFTBasis(m=2, n=2)
    u = dense_operator(b)
    pic = jnp.zeros((4, 4), dtype=jnp.complex128).at[1, 2].set(1.0)
    assert jnp.allclose(u[:, 1 * 4 + 2], b.forward_transform(pic).reshape(-1), atol=1e-12)


# --------------------------------------------------------------------------
# the guarantee


@pytest.mark.parametrize("ctor", ALL_BASES)
def test_mu_is_one_at_initialisation(ctor):
    assert coherence(ctor(m=M, n=N)) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("ctor", ALL_BASES)
def test_mu_is_one_for_every_diagonal_parameter_value(ctor):
    """Proposition: freeing only the diagonal gates cannot move mu."""
    base = ctor(m=M, n=N)
    for seed in range(5):
        perturbed = _perturb(base, jax.random.PRNGKey(seed), diagonal=True)
        assert coherence(perturbed) == pytest.approx(1.0, abs=1e-9)
        assert is_flat_modulus(perturbed)


@pytest.mark.parametrize("ctor", ALL_BASES)
def test_freeing_the_non_diagonal_gates_breaks_it(ctor):
    """The converse: the guarantee is about which gates are free, not luck."""
    base = ctor(m=M, n=N)
    worst = max(
        coherence(_perturb(base, jax.random.PRNGKey(100 + s), diagonal=False)) for s in range(5)
    )
    assert worst > 1.5, f"expected mu to rise well above 1, got {worst}"


@pytest.mark.parametrize("ctor", ALL_BASES)
def test_mu_stays_within_its_bounds(ctor):
    dim = 2**M * 2**N
    for diagonal in (True, False):
        mu = coherence(_perturb(ctor(m=M, n=N), jax.random.PRNGKey(7), diagonal=diagonal))
        assert 1.0 - 1e-9 <= mu <= dim + 1e-9


# --------------------------------------------------------------------------
# certificate


def test_certificate_holds_when_only_diagonal_gates_train():
    b = QFTBasis(m=M, n=N)
    diagonal = set(diagonal_tensor_indices(b))
    frozen = [i for i in range(len(b.tensors)) if i not in diagonal]
    cert = certify_flat_modulus(b, frozen_indices=frozen)
    assert cert and cert.holds
    assert cert.offending_indices == []
    assert cert.mu == pytest.approx(1.0, abs=1e-9)


def test_certificate_fails_and_names_the_gates_to_freeze():
    b = QFTBasis(m=M, n=N)
    cert = certify_flat_modulus(b)  # nothing frozen: the Hadamards are trainable
    assert not cert
    assert cert.offending_indices == sorted(
        set(range(len(b.tensors))) - set(diagonal_tensor_indices(b))
    )
    assert "freeze indices" in cert.reason


def test_certificate_offending_indices_are_exactly_what_must_be_frozen():
    b = QFTBasis(m=M, n=N)
    cert = certify_flat_modulus(b)
    assert certify_flat_modulus(b, frozen_indices=cert.offending_indices).holds


def test_rich_basis_has_no_diagonal_gates_so_cannot_be_certified():
    """RichBasis frees every gate, so no subset of it is phase-only."""
    b = RichBasis(m=M, n=N)
    assert diagonal_tensor_indices(b) == []
    assert not certify_flat_modulus(b)


class _TwoHadamards(CircuitBasis):
    """A Hadamard on each of two wires, a diagonal gate, and a second Hadamard on wire 1.

    The diagonal gate is the phase gate ``S`` on wire 1 whatever wire 2 holds,
    and ``H S H`` is flat: the circuit has ``mu == 1`` where it stands, by the
    value of a gate between two Hadamards and not by its structure.
    """

    @staticmethod
    def emit(m, n):
        s_on_wire_1 = jnp.array([[1, 1], [1j, 1j]], dtype=jnp.complex128)
        return [
            hadamard_gate(1),
            hadamard_gate(2),
            Gate(kind="CP", qubits=(1, 2), tensor=s_on_wire_1, phase=0.0),
            hadamard_gate(1),
        ]


def test_two_hadamards_on_a_wire_are_not_certified():
    """The proposition wants one Hadamard per wire; flat now and diagonal is not enough."""
    basis = _TwoHadamards(1, 1)
    hadamards, diagonal = basis.program.tensor_indices(kind="H"), diagonal_tensor_indices(basis)
    assert (hadamards, diagonal) == ([0, 1, 2], [3])
    assert is_flat_modulus(basis)
    sampled = sampled_flat_modulus(basis, frozen_indices=hadamards)
    assert not sampled["holds"] and sampled["worst_mu"] > 1.5

    certificate = certify_flat_modulus(basis, frozen_indices=hadamards)
    assert not certificate and certificate.mu == pytest.approx(1.0, abs=1e-12)
    assert "qubit(s) [1] each receive more than one non-diagonal gate" in certificate.reason
    # what it names is what has to be frozen, and then nothing is left that could move mu
    assert certificate.offending_indices == diagonal
    assert certify_flat_modulus(basis, frozen_indices=hadamards + diagonal)


def test_a_gate_on_other_wires_is_free_beside_two_hadamards_on_a_wire():
    """Only the gates on the wire with two Hadamards are held to it: a diagonal
    gate on wires with one Hadamard each multiplies every entry by a phase."""

    class _AndAThirdWire(CircuitBasis):
        @staticmethod
        def emit(m, n):
            free = Gate(kind="CP", qubits=(2, 3), tensor=controlled_phase_diag(0.4), phase=0.4)
            return [*_TwoHadamards.emit(1, 1), hadamard_gate(3), free]

    basis = _AndAThirdWire(2, 1)
    assert basis.program.sorted_steps[4:] == (("CP", (1, 2)), ("CP", (2, 3)))
    assert not certify_flat_modulus(basis, frozen_indices=[0, 1, 2, 3])
    assert certify_flat_modulus(basis, frozen_indices=[0, 1, 2, 3, 4])
    assert sampled_flat_modulus(basis, frozen_indices=[0, 1, 2, 3, 4])["holds"]


def test_fixed_cx_counts_as_non_diagonal_on_its_wires():
    """Parameter-free CX gates sit in program.steps (not sorted_steps) and still crowd their wires."""
    from pdft.circuit.builder import cx_gate
    from pdft.coherence import _crowded_wires

    class _WithCX(CircuitBasis):
        @staticmethod
        def emit(m, n):
            return [
                hadamard_gate(1),
                cx_gate(1, 2),
                Gate(kind="CP", qubits=(1, 2), tensor=controlled_phase_diag(0.5), phase=0.5),
                hadamard_gate(2),
            ]

    basis = _WithCX(1, 1)
    wires, on_them = _crowded_wires(basis)
    assert wires == [1, 2]
    assert sorted(on_them) == list(range(len(basis.tensors)))


def test_certificate_is_falsy_when_the_basis_is_not_flat():
    b = _perturb(QFTBasis(m=M, n=N), jax.random.PRNGKey(3), diagonal=False)
    cert = certify_flat_modulus(b, frozen_indices=list(range(len(b.tensors))))
    assert not cert
    assert "not flat-modulus" in cert.reason


# --------------------------------------------------------------------------
# operator-level quantities


def test_operator_quantities_match_the_basis_level_ones():
    b = _perturb(QFTBasis(m=2, n=2), jax.random.PRNGKey(5), diagonal=False)
    u = dense_operator(b)
    assert float(operator_coherence(u)) == coherence(b) == coherence(b, u)
    assert float(flat_modulus_deviation(u)) == pytest.approx(
        float(jnp.max(jnp.abs(jnp.abs(u) - 0.25))), abs=0.0
    )
    flat = dense_operator(QFTBasis(m=2, n=2))
    assert float(flat_modulus_deviation(flat)) < 1e-15
    assert float(operator_coherence(flat)) == pytest.approx(1.0, abs=1e-14)


def test_operator_coherence_is_traceable():
    """A loss may carry mu: it jits and has a gradient with respect to the tensors."""
    b = _perturb(QFTBasis(m=2, n=2), jax.random.PRNGKey(6), diagonal=False)
    leaves, treedef = jax.tree_util.tree_flatten(b)

    @jax.jit
    def mu(tensors):
        return operator_coherence(dense_operator(jax.tree_util.tree_unflatten(treedef, tensors)))

    assert float(mu(leaves)) == pytest.approx(coherence(b), rel=1e-12)
    grads = jax.grad(mu)(leaves)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads)
    assert max(float(jnp.max(jnp.abs(g))) for g in grads) > 1e-3


@pytest.mark.parametrize("ctor", CIRCUIT_CLASSES)
def test_diagonal_tensors_by_gate_kind_match_the_value_test_at_initialisation(ctor):
    b = ctor(m=2, n=2)
    by_value = [i for i, t in enumerate(b.tensors) if is_compact_cp(t)]
    assert diagonal_tensor_indices(b) == by_value == b.program.tensor_indices(kind="CP")


def test_diagonal_tensors_of_a_blocked_basis_are_its_inner_ones():
    inner = QFTBasis(m=2, n=2)
    assert diagonal_tensor_indices(BlockedBasis(inner, 1, 1)) == diagonal_tensor_indices(inner)


# --------------------------------------------------------------------------
# the sampled check


@pytest.mark.parametrize("ctor", [QFTBasis, EntangledQFTBasis, TEBDBasis])
def test_sampled_check_agrees_with_the_certificate(ctor):
    b = ctor(m=2, n=2)
    diagonal = diagonal_tensor_indices(b)
    others = [i for i in range(len(b.tensors)) if i not in diagonal]

    held = sampled_flat_modulus(b, frozen_indices=others, trials=4)
    assert held["holds"] and certify_flat_modulus(b, frozen_indices=others)
    assert held["worst_deviation"] < 1e-12 and held["worst_mu"] == pytest.approx(1.0, abs=1e-10)
    assert held["trials"] == 4

    broke = sampled_flat_modulus(b, trials=4)
    assert not broke["holds"] and not certify_flat_modulus(b)
    assert broke["worst_mu"] > 1.5 and broke["worst_deviation"] > 1e-2


def test_sampled_check_draws_on_the_manifold_and_leaves_frozen_tensors_alone():
    from pdft.coherence import _random_point

    rng = np.random.default_rng(0)
    b = RichBasis(m=2, n=2)
    for t in [*b.tensors, QFTBasis(m=2, n=2).tensors[-1]]:
        drawn = _random_point(t, rng)
        assert drawn.shape == t.shape and drawn.dtype == t.dtype
        assert not bool(jnp.allclose(drawn, t))
        if is_compact_cp(t):
            assert bool(jnp.allclose(jnp.abs(drawn), 1.0, atol=1e-14))
        else:
            d = round(t.size**0.5)
            mat = drawn.reshape(d, d)
            assert bool(jnp.allclose(mat @ jnp.conj(mat).T, jnp.eye(d), atol=1e-12))
    # everything frozen: nothing is drawn, the basis is measured as it is
    everything = sampled_flat_modulus(b, frozen_indices=list(range(len(b.tensors))), trials=2)
    assert everything["holds"] and everything["worst_mu"] == pytest.approx(1.0, abs=1e-10)
    # the same seed draws the same points
    assert sampled_flat_modulus(b, trials=2, seed=3) == sampled_flat_modulus(b, trials=2, seed=3)


def test_a_basis_without_a_program_is_classified_by_its_tensors():
    """The coherence functions take any object with the basis interface, as before."""

    class Duck:
        def __init__(self, basis):
            self.m, self.n, self.tensors = basis.m, basis.n, list(basis.tensors)
            self.image_size, self.forward_transform = basis.image_size, basis.forward_transform

    qft = QFTBasis(m=2, n=2)
    duck = Duck(qft)
    assert diagonal_tensor_indices(duck) == diagonal_tensor_indices(qft) == [4, 5]
    assert coherence(duck) == pytest.approx(1.0, abs=1e-12)
    assert not certify_flat_modulus(duck)
    assert certify_flat_modulus(duck, frozen_indices=[0, 1, 2, 3])


def test_a_rebuilt_dense_basis_is_not_certified_as_diagonal():
    """A basis rebuilt with another instance's dense gates and codes, without repeating
    the option that made them dense, must not be read as having diagonal gates: that
    would certify `mu == 1` for a configuration that trains dense unitaries."""
    dense = pdft.TEBDBasis(m=2, n=2, parametrization="u4")
    rebuilt = pdft.TEBDBasis(
        m=2, n=2, tensors=dense.tensors, code=dense.code, inv_code=dense.inv_code
    )
    hadamards = rebuilt.program.tensor_indices(kind="H")
    assert rebuilt.program == dense.program and hadamards == [0, 1, 2, 3]
    assert diagonal_tensor_indices(rebuilt) == []
    assert cp_phases(rebuilt).shape == (0,)
    certificate = pdft.certify_flat_modulus(rebuilt, frozen_indices=hadamards)
    assert not certificate and certificate.offending_indices == [4, 5, 6, 7]

    front = pdft.EntangledQFTBasis(m=2, n=2, entangle_position="front", seed=1)
    rebuilt = pdft.EntangledQFTBasis(
        m=2, n=2, tensors=front.tensors, code=front.code, inv_code=front.inv_code
    )
    assert rebuilt.program.tensor_indices(register="both") == front.program.tensor_indices(
        register="both"
    )


def test_sampled_flat_modulus_needs_a_trial():
    with pytest.raises(ValueError, match="trials must be >= 1"):
        sampled_flat_modulus(QFTBasis(m=1, n=1), trials=0)


def test_a_basis_held_in_single_precision_is_flat_modulus():
    """Its rounding is within the comparison's relative slack. The certificate and the
    sampled check judge it the same way."""
    basis = QFTBasis(m=2, n=2)
    single = single_precision(basis)
    hadamards = basis.program.tensor_indices(kind="H")
    assert is_flat_modulus(single)
    assert certify_flat_modulus(single, frozen_indices=hadamards).holds
    assert sampled_flat_modulus(single, frozen_indices=hadamards)["holds"]


def test_flat_modulus_tolerance_is_atol_plus_allcloses_relative_slack():
    """`jnp.allclose(|U|, N^-1/2, atol=atol)`: on a 16-pixel basis the relative part is
    ``1e-5 / 4 = 2.5e-6``."""
    flat = dense_operator(QFTBasis(m=2, n=2))

    def off_by(deviation):
        return flat.at[0, 0].mul(1.0 + 4 * deviation)

    assert float(flat_modulus_deviation(off_by(1e-6))) == pytest.approx(1e-6, rel=1e-3)
    assert is_flat_modulus(None, off_by(1e-6))
    assert not is_flat_modulus(None, off_by(4e-6))
    assert is_flat_modulus(None, off_by(4e-6), atol=2e-6)
    # the sampled check passes its tolerance on: no unfrozen draw is flat, unless told so
    basis = QFTBasis(m=2, n=2)
    assert not sampled_flat_modulus(basis)["holds"]
    assert sampled_flat_modulus(basis, atol=1.0)["holds"]
