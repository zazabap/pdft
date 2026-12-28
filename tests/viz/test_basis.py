"""Tests for basis-atom grids and transform-operator heatmaps (`pdft.viz.basis`)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest

import pdft
from pdft.bases import with_tensors
from pdft.circuit import bit_reverse
from pdft.coherence import dense_operator
from pdft.viz import plot_basis_atoms, plot_operator
from pdft.viz.basis import _register_operators

from ..helpers import BASES


@pytest.mark.parametrize("case", list(BASES))
def test_plot_basis_atoms_works_on_every_registered_basis(case):
    basis = BASES[case]()
    fig = plot_basis_atoms(basis, max_rows=4, max_cols=4)
    assert type(basis).__name__ in fig._suptitle.get_text()
    plt.close(fig)


@pytest.mark.parametrize("mode", ["real", "imag", "abs", "phase", "complex"])
def test_plot_basis_atoms_all_modes_and_frame_save(mode, tmp_path):
    basis = pdft.QFTBasis(m=2, n=2)
    path = tmp_path / f"atoms_{mode}.png"
    fig = plot_basis_atoms(
        basis,
        mode=mode,
        frame=bit_reverse,
        cmap="gray" if mode == "real" else None,
        output_path=path,
        title=f"custom {mode}",
    )
    assert path.exists() and path.stat().st_size > 0
    assert fig._suptitle.get_text() == f"custom {mode}"
    plt.close(fig)


def test_plot_basis_atoms_explicit_indices_and_validation():
    basis = pdft.DCT4Basis(m=3, n=3)
    fig = plot_basis_atoms(basis, row_indices=[0, 2, 5], col_indices=[1, 3])
    # 3*2 atom tiles + 1 colorbar axis
    assert len(fig.axes) == 3 * 2 + 1
    assert "[3×2 of 8×8]" in fig._suptitle.get_text()
    plt.close(fig)

    blocked = pdft.BlockedBasis(pdft.QFTBasis(m=2, n=2), 1, 1)
    fig_inner = plot_basis_atoms(blocked, inner=True)
    assert "inner 4×4 block [2×2 grid]" in fig_inner._suptitle.get_text()
    plt.close(fig_inner)

    fig_outer = plot_basis_atoms(blocked, inner=False, max_rows=2, max_cols=2)
    assert "inner" not in fig_outer._suptitle.get_text()
    plt.close(fig_outer)

    with pytest.raises(ValueError, match="mode must be one of"):
        plot_basis_atoms(basis, mode="unknown")
    with pytest.raises(ValueError, match="max_row must be >= 1"):
        plot_basis_atoms(basis, max_rows=0)
    with pytest.raises(ValueError, match="row_indices must be non-empty"):
        plot_basis_atoms(basis, row_indices=[])
    with pytest.raises(ValueError, match="out of range"):
        plot_basis_atoms(basis, col_indices=[99])


@pytest.mark.parametrize(
    "make",
    [
        lambda: pdft.QFTBasis(m=2, n=3),
        lambda: pdft.DCT4Basis(m=2, n=2),
        lambda: pdft.RichBasis(m=2, n=2),
        lambda: pdft.TEBDBasis(m=2, n=2, seed=1),
        lambda: pdft.MERABasis(m=2, n=2, seed=1),
    ],
)
def test_register_operators_match_dense_operator_via_kronecker(make):
    """Per-register 1-D unitaries satisfy kron(U_row, U_col) == dense_operator(basis)."""
    basis = make()
    u_row, u_col = _register_operators(basis)
    full = np.asarray(dense_operator(basis))
    np.testing.assert_allclose(np.kron(u_row, u_col), full, atol=1e-12)


def test_register_operators_with_bit_reverse_matches_ifft():
    basis = pdft.QFTBasis(m=3, n=2)
    u_row, u_col = _register_operators(basis, frame=bit_reverse)
    np.testing.assert_allclose(u_row, np.fft.ifft(np.eye(8), axis=0, norm="ortho"), atol=1e-12)
    np.testing.assert_allclose(u_col, np.fft.ifft(np.eye(4), axis=0, norm="ortho"), atol=1e-12)


@pytest.mark.parametrize("case", list(BASES))
def test_plot_operator_works_on_every_registered_basis(case):
    basis = BASES[case]()
    fig = plot_operator(basis)
    assert type(basis).__name__ in fig._suptitle.get_text()
    plt.close(fig)


@pytest.mark.parametrize("mode", ["abs_phase", "abs", "real", "imag", "phase", "complex"])
def test_plot_operator_modes_and_non_separable(mode, tmp_path):
    qft = pdft.QFTBasis(m=2, n=2)
    path = tmp_path / f"op_{mode}.png"
    fig = plot_operator(qft, mode=mode, frame=bit_reverse, output_path=path)
    assert path.exists() and path.stat().st_size > 0
    plt.close(fig)

    ent = pdft.EntangledQFTBasis(m=2, n=2, entangle_phases=[0.2, 0.4])
    fig_ent = plot_operator(ent, mode=mode, frame=bit_reverse)
    plt.close(fig_ent)


def test_plot_operator_diff_and_guards():
    base = pdft.QFTBasis(m=2, n=2)
    perturbed = with_tensors(base, [t * jnp.exp(0.1j) for t in base.tensors])
    fig_diff = plot_operator(perturbed, reference=base, mode="abs", cmap="Greys")
    assert "operator diff" in fig_diff._suptitle.get_text()
    plt.close(fig_diff)

    # Comparing a separable basis against an entangled one falls back to full operators.
    ent = pdft.EntangledQFTBasis(m=2, n=2, entangle_phases=[0.3, 0.5])
    fig_mixed = plot_operator(ent, reference=base, mode="abs")
    assert "operator diff" in fig_mixed._suptitle.get_text()
    plt.close(fig_mixed)

    with pytest.raises(ValueError, match="mode must be one of"):
        plot_operator(base, mode="bad")
    with pytest.raises(ValueError, match="image_size"):
        plot_operator(base, reference=pdft.QFTBasis(m=2, n=3))
    with pytest.raises(ValueError, match="exceeds max_dim"):
        plot_operator(pdft.QFTBasis(m=4, n=4), max_dim=8)
    with pytest.raises(ValueError, match="exceeds max_dim"):
        plot_operator(pdft.QFTBasis(m=4, n=4), separable=False, max_dim=16)
