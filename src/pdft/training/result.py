"""TrainingResult value object returned by every trainer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TrainingResult:
    """Outcome of a training run, returned by every trainer.

    What ``loss_history`` records depends on the trainer: ``train_basis``
    records ``steps + 1`` entries (initial loss followed by each post-step
    loss); ``train_basis_batched`` (Adam) and ``train_basis_steps`` record one
    pre-step batch loss per step (post-step for ``train_basis_batched`` with
    ``optimizer="gd"``); ``train_basis_exact`` records one pre-sweep objective
    per sweep. ``val_history`` and ``epochs_completed`` are populated by
    ``train_basis_batched`` only.
    """

    basis: Any
    """The trained basis (best validation checkpoint for ``train_basis_batched`` when ``validation_split > 0``, final state otherwise)."""
    loss_history: list[float]
    """Recorded objective values over the run."""
    seed: int
    """RNG seed used by the run (``0`` for ``train_basis_exact``)."""
    steps: int
    """Total steps taken (or sweeps for ``train_basis_exact``)."""
    wall_time_s: float
    """Elapsed wall-clock time in seconds."""
    val_history: list[float] = field(default_factory=list)
    """Per-epoch validation losses (``train_basis_batched`` only; ``nan`` when ``validation_split == 0``)."""
    epochs_completed: int = 0
    """Number of epochs completed (``train_basis_batched`` only; ``0`` for other trainers)."""
