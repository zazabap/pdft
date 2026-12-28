"""Shared argument- and dataset-validation helpers for the training pipelines."""

from __future__ import annotations

import operator
from collections.abc import Sequence


def _at_least_one(name: str, value: int) -> None:
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")


def _check_dataset(dataset: Sequence) -> None:
    if len(dataset) == 0:
        raise ValueError("dataset must be non-empty")


def _check_image_shape(index: int, image, expected_size: tuple[int, int]) -> None:
    if image.shape != expected_size:
        raise ValueError(f"dataset[{index}] has shape {image.shape}, expected {expected_size}")


def _validate_frozen_indices(
    frozen_indices: Sequence[int] | None,
    n_tensors: int,
    holder: str = "basis",
    held: str = "tensors",
) -> frozenset[int]:
    """Validate and normalise ``frozen_indices``.

    Returns a ``frozenset[int]`` of validated frozen indices (empty set means
    no freezing). Raises ``ValueError`` on any violation. ``holder`` and
    ``held`` word the message for what the indices count.
    """
    if frozen_indices is None or len(frozen_indices) == 0:
        return frozenset()
    seen: set[int] = set()
    for raw_i in frozen_indices:
        if isinstance(raw_i, bool):
            raise ValueError(
                f"frozen_indices contains non-integer index {raw_i!r}; "
                "all indices must be integers."
            )
        try:
            i = operator.index(raw_i)
        except TypeError as exc:
            raise ValueError(
                f"frozen_indices contains non-integer index {raw_i!r}; "
                "all indices must be integers."
            ) from exc
        if i < 0:
            raise ValueError(
                f"frozen_indices contains negative index {i}; "
                f"all indices must be in [0, {n_tensors - 1}]."
            )
        if i >= n_tensors:
            raise ValueError(
                f"frozen_indices contains out-of-range index {i}; "
                f"{holder} has {n_tensors} {held} (valid range 0..{n_tensors - 1})."
            )
        if i in seen:
            raise ValueError(
                f"frozen_indices contains duplicate index {i}; each index must appear at most once."
            )
        seen.add(i)
    return frozenset(seen)
