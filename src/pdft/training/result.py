"""TrainingResult value object returned by every trainer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TrainingResult:
    """Outcome of a training run, returned by every trainer.

    Attributes
    ----------
    basis
        The trained basis (best validation checkpoint for ``train_basis_batched``
        when ``validation_split > 0``, final state otherwise).
    loss_history
        Recorded objective values. Meaning depends on the trainer:
        ``train_basis`` records ``steps + 1`` entries (initial loss followed by
        each post-step loss); ``train_basis_batched`` (Adam) and
        ``train_basis_steps`` record one pre-step batch loss per step
        (post-step for ``train_basis_batched`` with ``optimizer="gd"``);
        ``train_basis_exact`` records one pre-sweep objective per sweep.
    seed
        RNG seed used by the run (``0`` for ``train_basis_exact``).
    steps
        Total steps taken (or sweeps for ``train_basis_exact``).
    wall_time_s
        Elapsed wall-clock time in seconds.
    val_history
        Per-epoch validation losses (populated by ``train_basis_batched``;
        ``nan`` entries when ``validation_split == 0``; empty for other trainers).
    epochs_completed
        Number of epochs completed (populated by ``train_basis_batched``;
        ``0`` for other trainers).
    """

    basis: Any
    loss_history: list[float]
    seed: int
    steps: int
    wall_time_s: float
    val_history: list[float] = field(default_factory=list)
    epochs_completed: int = 0
