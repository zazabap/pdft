import jax.numpy as jnp
import numpy as np
import pytest
from scipy.fft import dct

import pdft
from pdft.bases.base import DCT4Basis
from pdft.bases.circuit.dct4 import (
    _cnot_u4,
    _cry_u4,
    _dct4_gates_1d,
    _ry,
    dct4_code,
    dct4_ft_mat,
    dct4_ift_mat,
)


def _bitrev_perm(n_qubits: int) -> np.ndarray:
    """Bit-reversal permutation matrix on 2**n_qubits indices."""
    size = 2**n_qubits
    P = np.zeros((size, size))
    for i in range(size):
        r = int(format(i, f"0{n_qubits}b")[::-1], 2)
        P[r, i] = 1.0
    return P


def _dct4_op(n_qubits: int) -> np.ndarray:
    """Expected 1D forward operator: bit-reversed orthonormal DCT-IV."""
    size = 2**n_qubits
    D4 = dct(np.eye(size), type=4, norm="ortho", axis=0)
    return _bitrev_perm(n_qubits) @ D4


# ---------- gate tensors ----------


def test_ry_is_real_orthogonal():
    R = np.asarray(_ry(0.7))
    assert np.allclose(R.imag, 0.0, atol=1e-15)
    assert np.allclose(R @ R.T, np.eye(2), atol=1e-12)


def test_cnot_u4_structure():
    M = np.asarray(_cnot_u4()).reshape(4, 4)  # [oc ot, ic it]
    expected = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    assert np.allclose(M, expected, atol=1e-12)


def test_cry_u4_control_blocks():
    theta = 0.9
    M = np.asarray(_cry_u4(theta)).reshape(4, 4)  # rows (oc,ot), cols (ic,it)
    # control preserved: block-diag(I on target | R_y(theta) on target)
    Ry = np.asarray(_ry(theta))
    expected = np.block([[np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), Ry]])
    assert np.allclose(M, expected, atol=1e-12)


# ---------- code-level ----------


def test_dct4_code_returns_callable_and_tensors():
    code, tensors = dct4_code(2, 2)
    assert callable(code)
    assert len(tensors) > 0


def test_dct4_code_rejects_bad_dimensions():
    with pytest.raises(ValueError):
        dct4_code(0, 1)
    with pytest.raises(ValueError):
        dct4_code(1, 0)


def test_dct4_forward_matches_bitreversed_dct_iv():
    # Defining property: per dimension the circuit equals the bit-reversed
    # orthonormal DCT-IV (matching qft_code's bit-reversed output order).
    for m, n in [(1, 2), (2, 2), (2, 3), (3, 3)]:
        code, tensors = dct4_code(m, n)
        Rm, Rn = _dct4_op(m), _dct4_op(n)
        rng = np.random.default_rng(m * 10 + n)
        pic = rng.standard_normal((2**m, 2**n))
        out = np.asarray(dct4_ft_mat(tensors, code, m, n, jnp.asarray(pic, jnp.complex128)))
        assert np.allclose(out.imag, 0.0, atol=1e-12)
        assert np.allclose(out.real, Rm @ pic @ Rn.T, atol=1e-12)


def test_dct4_ft_ift_roundtrip():
    m, n = 2, 3
    code_fwd, tensors = dct4_code(m, n)
    code_inv, _ = dct4_code(m, n, inverse=True)
    rng = np.random.default_rng(0)
    pic = jnp.asarray(rng.standard_normal((2**m, 2**n)), jnp.complex128)
    fwd = dct4_ft_mat(tensors, code_fwd, m, n, pic)
    rec = dct4_ift_mat([jnp.conj(t) for t in tensors], code_inv, m, n, fwd)
    assert jnp.allclose(rec, pic, atol=1e-10)


# ---------- basis class ----------


def test_dct4_basis_roundtrip_and_real():
    for m, n in [(2, 3), (3, 3), (4, 4)]:
        b = DCT4Basis(m, n)
        rng = np.random.default_rng(m + n)
        pic = jnp.asarray(rng.standard_normal((2**m, 2**n)), jnp.complex128)
        fwd = b.forward_transform(pic)
        assert np.allclose(np.asarray(fwd).imag, 0.0, atol=1e-12)
        rec = b.inverse_transform(fwd)
        assert jnp.allclose(rec, pic, atol=1e-10)


@pytest.mark.parametrize("parametrization", ["o4", "controlled"])
def test_dct4_basis_is_exactly_real_and_training_on_real_images_keeps_it_so(parametrization):
    """Zero imaginary parts, not small ones: an ``exp(i*pi)`` sign carries ``1.2e-16``,
    which twenty Adam steps turned into ``1e-2``."""

    def max_imag(basis):
        return max(float(jnp.max(jnp.abs(jnp.imag(t)))) for t in basis.tensors)

    basis = DCT4Basis(3, 2, parametrization=parametrization)
    assert max_imag(basis) == 0.0
    rng = np.random.default_rng(0)
    images = [jnp.asarray(rng.standard_normal(basis.image_size)) for _ in range(4)]
    trained = pdft.train_basis_batched(
        basis,
        dataset=images,
        loss=pdft.L1Norm(),
        epochs=10,
        batch_size=2,
        optimizer=pdft.RiemannianAdam(lr=0.01),
        validation_split=0.0,
    ).basis
    assert max_imag(trained) == 0.0
    moved = [float(jnp.max(jnp.abs(a - b))) for a, b in zip(trained.tensors, basis.tensors)]
    assert max(moved) > 1e-2
    # a real gradient has no component along the phase manifold at +-1: the signs stay put
    signs = basis.program.tensor_indices(kind="CP")
    assert len(signs) == 3 and all(moved[i] == 0.0 for i in signs)
    assert float(jnp.max(jnp.abs(jnp.imag(trained.forward_transform(images[0]))))) == 0.0


def test_dct4_gates_are_at_most_two_qubit():
    gates = _dct4_gates_1d(4, offset=0)
    assert all(len(g["qubits"]) <= 2 for g in gates)
    assert {g["kind"] for g in gates} <= {"H", "CP", "U4"}


def _rand_pic_c(m, n, seed=1):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((2**m, 2**n)) + 1j * rng.standard_normal((2**m, 2**n))
    return jnp.asarray(a, dtype=jnp.complex128)


def test_controlled_matches_o4_at_init():
    m, n = 3, 3
    pic = _rand_pic_c(m, n)
    b_o4 = DCT4Basis(m, n)
    b_ctl = DCT4Basis(m, n, parametrization="controlled")
    out_o4 = dct4_ft_mat(b_o4.tensors, b_o4.code, m, n, pic)
    out_ctl = dct4_ft_mat(b_ctl.tensors, b_ctl.code, m, n, pic)
    assert jnp.allclose(out_o4, out_ctl, atol=1e-10)


def test_controlled_roundtrips():
    m, n = 3, 2
    pic = _rand_pic_c(m, n)
    b = DCT4Basis(m, n, parametrization="controlled")
    fwd = b.forward_transform(pic)
    back = b.inverse_transform(fwd)
    assert jnp.allclose(back, pic, atol=1e-9)


def test_controlled_drops_twiddle_o4_gates():
    m, n = 3, 3
    b_o4 = DCT4Basis(m, n)
    b_ctl = DCT4Basis(m, n, parametrization="controlled")

    def n4(b):
        return sum(1 for t in b.tensors if t.shape == (2, 2, 2, 2))

    assert n4(b_o4) - n4(b_ctl) == 6


def test_controlled_twiddle_on_o2_manifold():
    from pdft.manifolds import Unitary2qManifold, group_by_manifold
    b_o4 = DCT4Basis(3, 3)
    b_ctl = DCT4Basis(3, 3, parametrization="controlled")

    def n_o4(b):
        g = group_by_manifold(list(b.tensors))
        return sum(len(v) for k, v in g.items() if isinstance(k, Unitary2qManifold))

    assert n_o4(b_o4) - n_o4(b_ctl) == 6


def test_controlled_gradient_flows_to_2x2_leaves():
    import jax
    m, n = 2, 2
    pic = _rand_pic_c(m, n)
    b = DCT4Basis(m, n, parametrization="controlled")
    w = jnp.arange(2 ** (m + n), dtype=jnp.float64).reshape((2**m, 2**n))

    def loss(tensors):
        out = dct4_ft_mat(tensors, b.code, m, n, pic)
        return jnp.sum((jnp.abs(out) ** 2) * w)

    grads = jax.grad(loss)(b.tensors)
    cry_idx = [i for i, (kind, _q) in enumerate(b.program.sorted_steps) if kind == "CRY"]
    assert cry_idx, "expected CRY twiddle leaves in the controlled parametrization"
    assert all(float(jnp.max(jnp.abs(grads[i]))) > 1e-8 for i in cry_idx)


# ---------- fan_merged (Proposition 1) ----------


@pytest.mark.parametrize("parametrization", ["o4", "controlled", "fixed_fan"])
@pytest.mark.parametrize("m,n", [(1, 1), (1, 3), (2, 2), (3, 2), (4, 4)])
def test_fan_merged_matches_unmerged_at_init(parametrization, m, n):
    pic = _rand_pic_c(m, n, seed=10 * m + n)
    b_std = DCT4Basis(m, n, parametrization=parametrization)
    b_mrg = DCT4Basis(m, n, parametrization=parametrization, fan_merged=True)
    out_std = b_std.forward_transform(pic)
    out_mrg = b_mrg.forward_transform(pic)
    assert jnp.allclose(out_mrg, out_std, atol=1e-13)
    assert jnp.allclose(b_mrg.inverse_transform(out_mrg), pic, atol=1e-12)


@pytest.mark.parametrize("parametrization", ["o4", "controlled"])
def test_fan_merged_gate_counts(parametrization):
    for w in range(1, 7):
        gates = _dct4_gates_1d(w, offset=0, parametrization=parametrization, fan_merged=True)
        unmerged = _dct4_gates_1d(w, offset=0, parametrization=parametrization, fan_merged=False)
        assert len(gates) == w * w + 3 * w - 2
        assert len(unmerged) - len(gates) == (w - 1) * (w - 2) // 2
    # 2D dct4_code passes fan_merged through cleanly
    code, tensors = dct4_code(4, 3, parametrization=parametrization, fan_merged=True)
    expected = (4 * 4 + 3 * 4 - 2) + (3 * 3 + 3 * 3 - 2)
    assert len(tensors) == expected
    pic = _rand_pic_c(4, 3, seed=7)
    ref_code, ref_tensors = dct4_code(4, 3, parametrization=parametrization)
    assert jnp.allclose(
        dct4_ft_mat(tensors, code, 4, 3, pic),
        dct4_ft_mat(ref_tensors, ref_code, 4, 3, pic),
        atol=1e-13,
    )


@pytest.mark.parametrize("parametrization", ["o4", "controlled", "fixed_fan"])
def test_fan_merged_stays_exactly_real_under_adam(parametrization):
    def max_imag(basis):
        return max(float(jnp.max(jnp.abs(jnp.imag(t)))) for t in basis.tensors)

    basis = DCT4Basis(3, 3, parametrization=parametrization, fan_merged=True)
    assert max_imag(basis) == 0.0
    rng = np.random.default_rng(1)
    images = [jnp.asarray(rng.standard_normal(basis.image_size)) for _ in range(4)]
    trained = pdft.train_basis_batched(
        basis,
        dataset=images,
        loss=pdft.L1Norm(),
        epochs=6,
        batch_size=2,
        optimizer=pdft.RiemannianAdam(lr=0.01),
        validation_split=0.0,
    ).basis
    assert max_imag(trained) == 0.0
    assert float(jnp.max(jnp.abs(jnp.imag(trained.forward_transform(images[0]))))) == 0.0
    moved = [float(jnp.max(jnp.abs(a - b))) for a, b in zip(trained.tensors, basis.tensors)]
    assert max(moved) > 1e-2


# ---------- fixed_fan parametrization ----------


@pytest.mark.parametrize("fan_merged", [False, True])
@pytest.mark.parametrize("m,n", [(1, 1), (1, 3), (2, 2), (3, 2), (4, 4)])
def test_fixed_fan_matches_o4_and_roundtrips(m, n, fan_merged):
    pic = _rand_pic_c(m, n, seed=20 * m + n)
    b_o4 = DCT4Basis(m, n, fan_merged=fan_merged)
    b_ff = DCT4Basis(m, n, parametrization="fixed_fan", fan_merged=fan_merged)
    out_o4 = b_o4.forward_transform(pic)
    out_ff = b_ff.forward_transform(pic)
    assert jnp.allclose(out_ff, out_o4, atol=1e-13)
    assert jnp.allclose(b_ff.inverse_transform(out_ff), pic, atol=1e-12)
    # Zero dense U4 gates remain; all fans are parameter-free CX steps.
    assert b_ff.program.tensor_indices(kind="U4") == []
    assert b_ff.program.tensor_indices(kind="CX") == []
    saved = ((m - 1) * (m - 2) // 2 + (n - 1) * (n - 2) // 2) if fan_merged else 0
    expected_cx = m * (m - 1) + n * (n - 1) - saved
    assert sum(kind == "CX" for kind, _ in b_ff.program.steps) == expected_cx
    assert len(b_o4.tensors) - len(b_ff.tensors) == expected_cx


def test_fixed_fan_stays_real_under_adam_and_exact_training():
    def max_imag(basis):
        return max(float(jnp.max(jnp.abs(jnp.imag(t)))) for t in basis.tensors)

    basis = DCT4Basis(3, 2, parametrization="fixed_fan", fan_merged=True)
    assert max_imag(basis) == 0.0
    rng = np.random.default_rng(11)
    images = [jnp.asarray(rng.standard_normal(basis.image_size)) for _ in range(4)]

    adam = pdft.train_basis_batched(
        basis,
        dataset=images,
        loss=pdft.L1Norm(),
        epochs=6,
        batch_size=2,
        optimizer=pdft.RiemannianAdam(lr=0.01),
        validation_split=0.0,
    ).basis
    assert max_imag(adam) == 0.0
    assert float(jnp.max(jnp.abs(jnp.imag(adam.forward_transform(images[0]))))) == 0.0
    assert max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(adam.tensors, basis.tensors)) > 1e-2

    exact_res = pdft.train_basis_exact(basis, dataset=images, k=6, sweeps=3, passes=2)
    assert max_imag(exact_res.basis) == 0.0
    assert exact_res.loss_history[-1] <= exact_res.loss_history[0] + 1e-10


def test_dct4_rejects_unknown_parametrization():
    with pytest.raises(ValueError, match="parametrization must be one of"):
        DCT4Basis(2, 2, parametrization="unknown")
