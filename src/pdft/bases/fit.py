"""Warm-start fitting utility: approximate the 2D DCT-II with any parametric basis."""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from ..optimizers import RiemannianAdam, optimize

Array = jax.Array

__all__ = ["fit_to_dct"]


def _dct_matrix(n: int) -> Array:
    """Orthonormal 1D DCT-II matrix of size n × n."""
    k = np.arange(n).reshape(-1, 1)
    j = np.arange(n)
    M = np.cos(np.pi * (2 * j + 1) * k / (2 * n))
    M[0, :] *= 1.0 / np.sqrt(n)
    M[1:, :] *= np.sqrt(2.0 / n)
    return jnp.asarray(M, dtype=jnp.complex128)


def fit_to_dct(
    basis_factory,
    *,
    n_steps: int = 2000,
    lr: float = 0.02,
    verbose: bool = True,
) -> list[Array]:
    """Fit a parametric basis so its forward circuit ≈ DCT_2D.

    Parameters
    ----------
    basis_factory : callable
        Zero-argument callable returning a basis instance. Must expose
        ``.m, .n, .tensors, .code`` (any pdft basis class). The returned
        tensor list has the same shapes as ``basis_factory().tensors``
        and can be passed back as ``tensors=...`` for a DCT warm-start.
    n_steps : int
        Riemannian Adam steps (the package's own `optimize` loop). 2000 is a
        generous default; convergence is typically much faster when DCT lies
        in the parametric family.
    lr : float
        Adam learning rate.
    verbose : bool
        Print the loss at the first step and at every 200th, the default.
        ``False`` prints nothing; the fit is the same either way.

    The loss is the Frobenius² distance between the circuit's action on
    a complete basis and ``DCT_{2^m} ⊗ DCT_{2^n}``. If the family does
    not contain DCT, the loss plateaus at the closest reachable distance.
    """
    basis = basis_factory()
    if n_steps <= 0:
        return list(basis.tensors)
    m, n = basis.m, basis.n
    code = basis.code
    D_row = _dct_matrix(2**m)
    D_col = _dct_matrix(2**n)
    target = jnp.kron(D_row, D_col).reshape(2**m, 2**n, 2**m, 2**n)

    eye = jnp.eye(2 ** (m + n), dtype=jnp.complex128).reshape((2 ** (m + n),) + (2,) * (m + n))
    target_flat = target.reshape(2**m, 2**n, 2 ** (m + n))

    def loss_fn(tensors):
        outs = jax.vmap(lambda x: code(*tensors, x))(eye)
        outs_mat = outs.reshape(2 ** (m + n), 2**m, 2**n).transpose(1, 2, 0)
        return jnp.real(jnp.sum(jnp.abs(outs_mat - target_flat) ** 2))

    value_and_grad = jax.value_and_grad(loss_fn)
    step = 0
    t0 = time.perf_counter()

    def grad_fn(tensors):
        # `optimize` asks for one gradient per step, so the loss that comes
        # with it is the progress report.
        nonlocal step
        step += 1
        loss_val, grads = value_and_grad(tensors)
        if verbose and (step % 200 == 0 or step == 1):
            print(
                f"  fit_to_dct step {step:>4d}: loss={float(loss_val):.4e} "
                f"(elapsed {time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
        return grads

    tensors, _ = optimize(
        RiemannianAdam(lr=lr), list(basis.tensors), loss_fn, grad_fn, max_iter=n_steps, tol=0.0
    )
    return tensors
