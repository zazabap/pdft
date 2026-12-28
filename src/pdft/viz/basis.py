"""Basis-atom and transform-operator visualizations for any pdft basis.

Two complementary views of what a learned transform actually *computes* (as
opposed to its gate graph in :mod:`pdft.viz.circuit`):

- :func:`plot_basis_atoms`: classic 2-D tile grid of basis atoms
  ``phi_{u, v} = basis.inverse_transform(e_{u, v})`` (real, imaginary,
  magnitude, phase, or complex HSV domain colouring).
- :func:`plot_operator`: heatmaps of the transform matrix ``U`` (or its
  difference ``U - U_ref`` against an initial basis). Separable circuits plot
  their compact per-register ``2^m × 2^m`` and ``2^n × 2^n`` matrices directly
  without forming the ``2^{m+n} × 2^{m+n}`` Kronecker product.

Requires the ``plot`` extra (``pip install "pdft[plot]"``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ..circuit.builder import Program, apply_program
from ..coherence import dense_operator
from ._figure import require_matplotlib, save

_ATOM_MODES = ("real", "imag", "abs", "phase", "complex")
_OPERATOR_MODES = ("abs_phase", "abs", "real", "imag", "phase", "complex")


def _unwrap_blocked(basis, inner: bool):
    """Unwrap nested ``BlockedBasis`` layers when ``inner=True``; return ``(target, note)``."""
    target = basis
    if inner:
        while hasattr(target, "inner"):
            target = target.inner
    if target is basis:
        return target, ""
    b_rows = basis.image_size[0] // target.image_size[0]
    b_cols = basis.image_size[1] // target.image_size[1]
    h, w = target.image_size
    return target, f"inner {h}×{w} block [{b_rows}×{b_cols} grid]"


def _complex_to_rgb(z: np.ndarray, vmax: float) -> np.ndarray:
    """Map a complex array to RGB using the muted cyclic ``twilight`` palette.

    Phase ``arg(z) in [-pi, pi]`` selects a colour from ``twilight`` and
    normalised magnitude ``|z| / vmax`` blends it from crisp white (at 0) to
    full colour (at ``vmax``), avoiding loud rainbow saturation.
    """
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("twilight")
    phase_t = ((np.angle(z) + np.pi) / (2.0 * np.pi)) % 1.0
    base_rgb = cmap(phase_t)[..., :3]
    weight = np.clip(np.abs(z) / max(vmax, 1e-12), 0.0, 1.0)[..., None]
    return (1.0 - weight) + weight * base_rgb


def _panel_data(z: np.ndarray, mode: str, vmax: float | None = None, cmap: str | None = None):
    """Convert complex array ``z`` into ``(image, kwargs, colorbar_label)`` for ``imshow``."""
    if mode == "real":
        arr = np.real(z)
        lim = float(np.max(np.abs(arr))) if vmax is None else vmax
        lim = max(lim, 1e-12)
        return arr, {"cmap": cmap or "coolwarm", "vmin": -lim, "vmax": lim}, "Re"
    if mode == "imag":
        arr = np.imag(z)
        lim = float(np.max(np.abs(arr))) if vmax is None else vmax
        lim = max(lim, 1e-12)
        return arr, {"cmap": cmap or "coolwarm", "vmin": -lim, "vmax": lim}, "Im"
    if mode == "abs":
        arr = np.abs(z)
        lim = float(np.max(arr)) if vmax is None else vmax
        lim = max(lim, 1e-12)
        return arr, {"cmap": cmap or "PuBu", "vmin": 0.0, "vmax": lim}, "|·|"
    if mode == "phase":
        return np.angle(z), {"cmap": cmap or "twilight", "vmin": -np.pi, "vmax": np.pi}, "arg (rad)"
    if mode == "complex":
        lim = float(np.max(np.abs(z))) if vmax is None else vmax
        return _complex_to_rgb(z, lim), {}, "phase (tint = |·|)"
    raise ValueError(f"unsupported mode {mode!r}")


def _validate_indices(indices: Sequence[int] | None, limit: int, max_default: int, name: str):
    if indices is None:
        if max_default < 1:
            raise ValueError(f"max_{name} must be >= 1, got {max_default}")
        return list(range(min(limit, max_default)))
    out = [int(i) for i in indices]
    if not out:
        raise ValueError(f"{name}_indices must be non-empty")
    for i in out:
        if not (0 <= i < limit):
            raise ValueError(f"{name}_indices entry {i} out of range [0, {limit - 1}]")
    return out


def plot_basis_atoms(
    basis,
    *,
    mode: str = "real",
    max_rows: int = 8,
    max_cols: int = 8,
    row_indices: Sequence[int] | None = None,
    col_indices: Sequence[int] | None = None,
    frame: Callable | None = None,
    inner: bool = True,
    cmap: str | None = None,
    output_path: str | Path | None = None,
    title: str | None = None,
):
    """Plot a 2-D tile grid of the basis's atoms ``basis.inverse_transform(e_{u, v})``.

    Parameters
    ----------
    basis
        Any ``pdft`` basis.
    mode : {"real", "imag", "abs", "phase", "complex"}, optional
        Quantity rendered per atom tile (default ``"real"``). ``"complex"``
        uses muted cyclic ``twilight`` domain colouring blended toward white at
        zero amplitude.
    max_rows, max_cols : int, optional
        Maximum grid rows/columns shown when ``row_indices`` / ``col_indices``
        are not given (default 8×8).
    row_indices, col_indices : Sequence[int] | None, optional
        Explicit frequency row/column indices to display.
    frame : callable | None, optional
        Optional pixel-frame map applied to the reconstructed atoms, e.g.
        ``pdft.circuit.bit_reverse`` for QFT-topology bases so the atoms are
        shown in natural spatial pixel order.
    inner : bool, optional
        For a ``BlockedBasis``, plot the inner block's atoms when ``True``
        (default) instead of forming full-image tiles.
    cmap : str | None, optional
        Optional matplotlib colormap override for scalar modes (defaults:
        ``"coolwarm"`` for ``real``/``imag``, ``"PuBu"`` for ``abs``,
        ``"twilight"`` for ``phase``).
    output_path : str | Path | None, optional
        If given, save the figure to this path.
    title : str | None, optional
        Custom figure title.

    Returns
    -------
    matplotlib.figure.Figure
        The rendered figure.
    """
    require_matplotlib()
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    if mode not in _ATOM_MODES:
        raise ValueError(f"mode must be one of {_ATOM_MODES}, got {mode!r}")

    target, block_note = _unwrap_blocked(basis, inner)
    h, w = target.image_size
    r_idx = _validate_indices(row_indices, h, max_rows, "row")
    c_idx = _validate_indices(col_indices, w, max_cols, "col")
    nr, nc = len(r_idx), len(c_idx)

    # Evaluate only the requested atoms in one batched vmap.
    pairs = [(u, v) for u in r_idx for v in c_idx]
    impulses = np.zeros((len(pairs), h, w), dtype=np.complex128)
    for k, (u, v) in enumerate(pairs):
        impulses[k, u, v] = 1.0
    atoms = jax.vmap(target.inverse_transform)(jnp.asarray(impulses))
    if frame is not None:
        atoms = frame(atoms)
    atoms_np = np.asarray(atoms).reshape(nr, nc, h, w)

    # Shared scale across all tiles so amplitudes are directly comparable.
    if mode == "real":
        shared_vmax = float(np.max(np.abs(np.real(atoms_np))))
    elif mode == "imag":
        shared_vmax = float(np.max(np.abs(np.imag(atoms_np))))
    else:
        shared_vmax = float(np.max(np.abs(atoms_np)))

    tile_size = min(1.05, max(0.55, 7.2 / max(nr, nc)))
    fig_w = max(4.2, nc * tile_size + 1.35)
    fig_h = max(4.0, nr * tile_size + 1.1)
    fig, axes = plt.subplots(
        nr,
        nc,
        figsize=(fig_w, fig_h),
        squeeze=False,
        gridspec_kw={"wspace": 0.08, "hspace": 0.08},
    )

    last_im = None
    for i in range(nr):
        for j in range(nc):
            ax = axes[i, j]
            img, kwargs, cbar_label = _panel_data(atoms_np[i, j], mode, vmax=shared_vmax, cmap=cmap)
            last_im = ax.imshow(img, interpolation="nearest", **kwargs)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#CBD5E1")
                spine.set_linewidth(0.7)
            if i == 0:
                ax.set_title(f"{c_idx[j]}", fontsize=7.5, color="#475569", pad=2)
            if j == 0:
                ax.set_ylabel(
                    f"{r_idx[i]}",
                    fontsize=7.5,
                    color="#475569",
                    rotation=0,
                    labelpad=8,
                    va="center",
                )

    fig.subplots_adjust(left=0.08, right=0.86, top=0.88, bottom=0.05)
    cax = fig.add_axes([0.89, 0.12, 0.024, 0.72])
    if mode == "complex":
        sm = plt.cm.ScalarMappable(
            norm=mcolors.Normalize(vmin=-np.pi, vmax=np.pi), cmap=plt.get_cmap("twilight")
        )
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_ticks([-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi])
        cbar.set_ticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
        cbar.set_label(cbar_label, fontsize=8.5)
    else:
        cbar = fig.colorbar(last_im, cax=cax)
        if mode == "phase":
            cbar.set_ticks([-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi])
            cbar.set_ticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
        cbar.set_label(cbar_label, fontsize=8.5)
    cbar.ax.tick_params(labelsize=8)

    if title is None:
        title = f"{type(basis).__name__}({basis.m}, {basis.n}) atoms ({mode})"
        if block_note:
            title += f" — {block_note}"
        if (nr, nc) != (h, w):
            title += f" [{nr}×{nc} of {h}×{w}]"
    fig.suptitle(title, fontsize=10.5, fontweight="bold", color="#0F172A", y=0.965)

    save(fig, output_path)
    return fig


def _is_separable_circuit(basis) -> bool:
    program = getattr(basis, "program", None)
    if program is None:
        return False
    return not any(
        any(q <= program.m for q in qubits) and not all(q <= program.m for q in qubits)
        for _, qubits in program.steps
    )


def _register_operators(basis, frame: Callable | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Compute the 1-D row and column unitary matrices ``(U_row, U_col)`` of a separable circuit.

    Uses the package's single applier (``apply_program``) on each register as
    a ``(2**w, 1)`` circuit so ``kron(U_row, U_col) == dense_operator(basis)``.
    """
    program = basis.program

    def one_register(is_row: bool) -> np.ndarray:
        w = program.m if is_row else program.n
        offset = 0 if is_row else program.m
        steps = []
        slots: list[int | None] = []
        tensors = []
        for idx, (kind, qubits) in enumerate(program.steps):
            in_reg = (
                all(q <= program.m for q in qubits)
                if is_row
                else all(q > program.m for q in qubits)
            )
            if in_reg:
                steps.append((kind, tuple(q - offset for q in qubits)))
                slot = program.slot[idx]
                if slot is None:
                    slots.append(None)
                else:
                    slots.append(len(tensors))
                    tensors.append(basis.tensors[slot])
        sub = Program(w, 0, tuple(steps), tuple(slots))
        eye = jnp.eye(2**w, dtype=jnp.complex128).reshape(2**w, 2**w, 1)
        if frame is not None:
            eye = frame(eye)
        out = apply_program(sub, tensors, eye).reshape(2**w, 2**w).T
        return np.asarray(out)

    return one_register(True), one_register(False)


def _full_operator(basis, frame: Callable | None = None) -> np.ndarray:
    """Explicit ``(2^{m+n}, 2^{m+n})`` forward operator, optionally in ``frame``."""
    if frame is None:
        return np.asarray(dense_operator(basis))
    rows, cols = basis.image_size
    dim = rows * cols
    eye = jnp.eye(dim, dtype=jnp.complex128).reshape(dim, rows, cols)
    inputs = frame(eye)
    cols_out = jax.vmap(lambda x: basis.forward_transform(x).reshape(-1))(inputs)
    return np.asarray(cols_out.T)


def _extract_operators(
    basis, *, separable: bool, frame: Callable | None, max_dim: int
) -> list[tuple[str, np.ndarray]]:
    """Return ``[(label, matrix), ...]``: two register matrices when separable, else one full matrix."""
    if separable and _is_separable_circuit(basis):
        h, w = basis.image_size
        if max(h, w) > max_dim:
            raise ValueError(
                f"register matrix size {max(h, w)} exceeds max_dim={max_dim}; "
                "increase max_dim to plot it"
            )
        u_row, u_col = _register_operators(basis, frame=frame)
        return [(f"Row operator ({h}×{h})", u_row), (f"Col operator ({w}×{w})", u_col)]

    dim = basis.image_size[0] * basis.image_size[1]
    if dim > max_dim:
        raise ValueError(
            f"full dense operator size {dim}×{dim} exceeds max_dim={max_dim}; "
            "use separable=True on a separable basis or increase max_dim"
        )
    return [(f"Operator ({dim}×{dim})", _full_operator(basis, frame=frame))]


def plot_operator(
    basis,
    *,
    mode: str = "abs_phase",
    separable: bool = True,
    frame: Callable | None = None,
    reference=None,
    inner: bool = True,
    max_dim: int = 512,
    cmap: str | None = None,
    output_path: str | Path | None = None,
    title: str | None = None,
):
    """Plot the transform matrix ``U`` (or ``U - U_ref`` against a reference basis).

    For separable circuits (``QFT``, ``TEBD``, ``MERA``, ``DCT4``, ``Rich``,
    ``RealRich``), plots the compact per-register ``2^m × 2^m`` and
    ``2^n × 2^n`` matrices directly instead of forming the full Kronecker
    product. For entangled circuits (``EntangledQFTBasis``) or when
    ``separable=False``, plots the full ``2^{m+n} × 2^{m+n}`` operator.

    Parameters
    ----------
    basis
        Any ``pdft`` basis.
    mode : {"abs_phase", "abs", "real", "imag", "phase", "complex"}, optional
        Panel representation (default ``"abs_phase"``: magnitude and phase side
        by side).
    separable : bool, optional
        Plot per-register matrices when the circuit is separable (default
        ``True``).
    frame : callable | None, optional
        Optional input-frame map (e.g. ``pdft.circuit.bit_reverse``) applied to
        the input basis vectors so columns are ordered in natural pixel order.
    reference : basis | None, optional
        Another basis of the same size; plots the difference ``U - U_ref`` and
        reports its Frobenius norm.
    inner : bool, optional
        For a ``BlockedBasis``, unwrap to the inner block basis when ``True``
        (default).
    max_dim : int, optional
        Maximum matrix dimension allowed before raising ``ValueError`` (default
        512) to guard against accidentally forming huge dense operators.
    cmap : str | None, optional
        Optional colormap override for single-panel scalar modes (ignored when
        ``mode="abs_phase"``).
    output_path : str | Path | None, optional
        If given, save the figure to this path.
    title : str | None, optional
        Custom figure title.

    Returns
    -------
    matplotlib.figure.Figure
        The rendered figure.
    """
    require_matplotlib()
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    if mode not in _OPERATOR_MODES:
        raise ValueError(f"mode must be one of {_OPERATOR_MODES}, got {mode!r}")

    target, block_note = _unwrap_blocked(basis, inner)
    ops = _extract_operators(target, separable=separable, frame=frame, max_dim=max_dim)

    is_diff = reference is not None
    if is_diff:
        ref_target, _ = _unwrap_blocked(reference, inner)
        if ref_target.image_size != target.image_size:
            raise ValueError(
                f"reference image_size {ref_target.image_size} does not match "
                f"basis image_size {target.image_size}"
            )
        ref_ops = _extract_operators(ref_target, separable=separable, frame=frame, max_dim=max_dim)
        if len(ref_ops) != len(ops):
            # One is separable and the other is entangled: compare as full operators.
            ops = _extract_operators(target, separable=False, frame=frame, max_dim=max_dim)
            ref_ops = _extract_operators(ref_target, separable=False, frame=frame, max_dim=max_dim)
        ops = [(f"Δ {label}", mat - ref_mat) for (label, mat), (_, ref_mat) in zip(ops, ref_ops)]

    sub_modes = ("abs", "phase") if mode == "abs_phase" else (mode,)
    n_rows = len(ops)
    n_cols = len(sub_modes)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.4 * n_cols + 0.6, 3.8 * n_rows + 0.7),
        squeeze=False,
    )

    for r, (label, mat) in enumerate(ops):
        for c, smode in enumerate(sub_modes):
            ax = axes[r, c]
            panel_cmap = None if mode == "abs_phase" else cmap
            img, kwargs, cbar_label = _panel_data(mat, smode, cmap=panel_cmap)
            im = ax.imshow(img, interpolation="nearest", **kwargs)
            panel_title = f"{label} — {cbar_label}"
            if is_diff and c == 0:
                panel_title += rf" ($\|\Delta\|_F = {np.linalg.norm(mat):.2e}$)"
            ax.set_title(panel_title, fontsize=9.5, color="#1E293B")
            ax.set_xlabel("input index", fontsize=8.5, color="#475569")
            ax.set_ylabel("coeff index", fontsize=8.5, color="#475569")
            ax.tick_params(labelsize=8, colors="#475569")

            if smode == "complex":
                sm = plt.cm.ScalarMappable(
                    norm=mcolors.Normalize(vmin=-np.pi, vmax=np.pi),
                    cmap=plt.get_cmap("twilight"),
                )
                sm.set_array([])
                cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
                cbar.set_ticks([-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi])
                cbar.set_ticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
            else:
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                if smode == "phase":
                    cbar.set_ticks([-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi])
                    cbar.set_ticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
            cbar.set_label(cbar_label, fontsize=8)
            cbar.ax.tick_params(labelsize=7.5)

    if title is None:
        kind_tag = "operator diff" if is_diff else "operator"
        title = f"{type(basis).__name__}({basis.m}, {basis.n}) {kind_tag}"
        if block_note:
            title += f" — {block_note}"
    fig.suptitle(title, fontsize=11, fontweight="bold", color="#0F172A")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

    save(fig, output_path)
    return fig
