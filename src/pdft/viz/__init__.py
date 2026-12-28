"""Matplotlib helpers: training-loss plots, circuit schematics, and basis views.

Optional ``plot`` extra. Imported by examples and benchmarks; not depended
on by core. ``viz.loss`` plots loss histories; ``viz.circuit`` draws the gate
sequence of a basis; ``viz.basis`` plots 2-D basis atoms and transform
operator matrices.
"""

from .basis import plot_basis_atoms, plot_operator
from .circuit import plot_circuit
from .loss import (
    TrainingHistory,
    ema_smooth,
    plot_training_comparison,
    plot_training_loss,
    save_training_plots,
)

__all__ = [
    "TrainingHistory",
    "ema_smooth",
    "plot_basis_atoms",
    "plot_circuit",
    "plot_operator",
    "plot_training_comparison",
    "plot_training_loss",
    "save_training_plots",
]
