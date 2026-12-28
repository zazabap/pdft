"""Tests for upgraded quantum-circuit schematic rendering (`pdft.viz.circuit`)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless

import jax.numpy as jnp
import matplotlib.pyplot as plt
import pytest

import pdft
from pdft.bases import program_of, with_tensors
from pdft.viz import plot_circuit
from pdft.viz.circuit import _schedule_columns

from ..helpers import BASES


@pytest.mark.parametrize("case", list(BASES))
def test_plot_circuit_renders_every_registered_basis(case):
    """Every basis family (including BlockedBasis) renders cleanly with compact packing."""
    basis = BASES[case]()
    fig = plot_circuit(basis)
    ax = fig.axes[0]
    program = program_of(basis)
    assert type(basis).__name__ in ax.get_title()
    assert len(ax.get_yticks()) == program.m + program.n
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels == [f"r{i + 1}" for i in range(program.m)] + [
        f"c{i + 1}" for i in range(program.n)
    ]
    assert ax.get_xlabel() == "circuit depth (layer)"
    plt.close(fig)


def test_compact_packs_disjoint_registers_and_never_collides():
    """Row and column registers run in parallel columns; spans never overlap in a column."""
    basis = pdft.QFTBasis(m=3, n=3)
    steps = basis.program.steps
    compact_cols = _schedule_columns(steps, compact=True)
    linear_cols = _schedule_columns(steps, compact=False)
    assert linear_cols == list(range(len(steps)))
    # Two identical disjoint registers halve the depth compared to one-per-column.
    assert max(compact_cols) + 1 < len(steps)
    # Within each column, wire spans [min(q), max(q)] are pairwise disjoint.
    by_col: dict[int, list[set[int]]] = {}
    for (_, qubits), col in zip(steps, compact_cols):
        span = set(range(min(qubits), max(qubits) + 1))
        for prev in by_col.setdefault(col, []):
            assert span.isdisjoint(prev)
        by_col[col].append(span)


def test_unpacked_mode_uses_gate_order_axis():
    basis = pdft.QFTBasis(m=2, n=2)
    fig = plot_circuit(basis, compact=False, show_labels=False, show_legend=False)
    ax = fig.axes[0]
    assert ax.get_xlabel() == "gate order"
    assert ax.get_legend() is None
    plt.close(fig)


def test_custom_title_and_file_save(tmp_path):
    path = tmp_path / "circuit.png"
    fig = plot_circuit(pdft.TEBDBasis(m=2, n=2), output_path=path, title="rings")
    assert path.exists() and path.stat().st_size > 0
    assert fig.axes[0].get_title() == "rings"
    plt.close(fig)


def test_blocked_basis_title_reports_block_and_grid():
    basis = pdft.BlockedBasis(pdft.QFTBasis(m=2, n=1), 1, 2)
    fig = plot_circuit(basis)
    title = fig.axes[0].get_title()
    assert "BlockedBasis(m=3, n=3)" in title
    assert "(4×2) block" in title
    assert "[2×4 grid]" in title
    assert "block" not in plot_circuit(pdft.QFTBasis(m=2, n=1)).axes[0].get_title()
    plt.close("all")


def test_frozen_indices_and_reference_drift_overlays():
    base = pdft.QFTBasis(m=2, n=2)
    frozen = base.program.tensor_indices(kind="H")
    # Perturb CP gates to test drift colouring with a non-zero colorbar range.
    perturbed = with_tensors(
        base,
        [t if i in frozen else t * jnp.exp(0.25j) for i, t in enumerate(base.tensors)],
    )
    fig_frozen = plot_circuit(base, frozen_indices=frozen)
    legend_texts = [t.get_text() for t in fig_frozen.axes[0].get_legend().get_texts()]
    assert "Frozen gate" in legend_texts
    plt.close(fig_frozen)

    fig_drift = plot_circuit(perturbed, reference=base, frozen_indices=frozen)
    assert len(fig_drift.axes) == 2  # circuit axes + drift colorbar
    plt.close(fig_drift)

    # Identical reference (zero drift everywhere) also renders cleanly.
    fig_zero = plot_circuit(base, reference=base)
    assert len(fig_zero.axes) == 2
    plt.close(fig_zero)

    # Mismatched reference program is refused.
    with pytest.raises(ValueError, match="same gate program"):
        plot_circuit(base, reference=pdft.QFTBasis(m=2, n=3))


def test_special_gate_kinds_and_custom_axes():
    """Covers CX/Ry/Z/CRY/U4/identity/entangle styles and drawing onto a caller's Axes."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    bases = [
        pdft.DCT4Basis(m=3, n=2, parametrization="controlled"),
        pdft.DCT4Basis(m=2, n=2, parametrization="o4"),
        pdft.EntangledQFTBasis(m=2, n=2, entangle_phases=[0.2, 0.3]),
        pdft.RealRichBasis(m=3, n=2),
    ]
    for b, ax in zip(bases, axes.flat):
        returned = plot_circuit(b, ax=ax, show_legend=False)
        assert returned is fig
    plt.close(fig)

    # Frozen identity outer gates (freeze_as_blocked) exercise the "I" style on H/CP.
    frozen_qft, frozen_idx = pdft.freeze_as_blocked(pdft.QFTBasis(3, 3), 1, 1)
    fig2 = plot_circuit(frozen_qft, frozen_indices=frozen_idx)
    assert fig2 is not None
    plt.close(fig2)

    # Trained complex H and CRY tensors exercise the U2 labels.
    ctl = pdft.DCT4Basis(2, 2, parametrization="controlled")
    complex_tensors = [t * jnp.exp(0.3j) for t in ctl.tensors]
    fig3 = plot_circuit(with_tensors(ctl, complex_tensors))
    assert fig3 is not None
    plt.close(fig3)

    # Fixed-fan DCT4 exercises parameter-free CX steps in both default and drift modes.
    ff = pdft.DCT4Basis(3, 2, parametrization="fixed_fan")
    ff_moved = with_tensors(ff, [t * jnp.exp(0.15j) for t in ff.tensors])
    fig4 = plot_circuit(ff_moved, reference=ff)
    assert len(fig4.axes) == 2
    plt.close(fig4)
