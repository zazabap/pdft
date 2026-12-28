"""Quantum-circuit schematic visualization for any pdft basis.

Renders the gate sequence a basis keeps in its ``Program`` with ASAP parallel
layer packing, gate-kind styling and labels, control/target markers, row and
column register separation, optional frozen-gate styling, and optional
per-gate parameter-drift colouring against a reference basis.

Requires the ``plot`` extra (``pip install "pdft[plot]"``).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from ._figure import require_matplotlib, save

# Restrained academic palette: dark slate ink for standard gates, one muted
# steel-blue accent for parametric 2-qubit gates, and one warm accent reserved
# for cross-register entanglement. Gate kinds are distinguished primarily by
# shape and label rather than many bright colours.
_INK = "#1E293B"
_MUTED = "#64748B"
_WIRE = "#CBD5E1"
_BLUE_FILL = "#EBF2F8"
_BLUE_EDGE = "#2B5B84"
_WARM_FILL = "#FEF3C7"
_WARM_EDGE = "#B45309"

# style_key -> (facecolor, edgecolor, textcolor, line_color, legend_label)
_STYLE = {
    "H": ("#FFFFFF", _INK, _INK, _INK, "1-qubit (H / Ry / U2)"),
    "Ry": ("#F1F5F9", _INK, _INK, _INK, "1-qubit (H / Ry / U2)"),
    "CP": (_BLUE_FILL, _BLUE_EDGE, _BLUE_EDGE, _BLUE_EDGE, "Controlled phase (CP)"),
    "CP_entangle": (_WARM_FILL, _WARM_EDGE, _WARM_EDGE, _WARM_EDGE, "Entangling CP (row–col)"),
    "CRY": (_BLUE_FILL, _BLUE_EDGE, _BLUE_EDGE, _BLUE_EDGE, "Controlled rotation (CRY)"),
    "CX": ("#FFFFFF", _INK, _INK, _INK, "CNOT (CX)"),
    "U4": (_BLUE_FILL, _BLUE_EDGE, _BLUE_EDGE, _BLUE_EDGE, "Dense 2-qubit (U4 / O4)"),
    "I": ("#F8FAFC", "#94A3B8", _MUTED, "#94A3B8", "Identity gate"),
}

_HADAMARD_NP = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
_EYE2_NP = np.eye(2, dtype=np.complex128)
_ONES2_NP = np.ones((2, 2), dtype=np.complex128)
_SIGN2_NP = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128)
_EYE4_NP = np.eye(4, dtype=np.complex128).reshape(2, 2, 2, 2)
_CNOT_NP = np.array(
    [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0],
    ],
    dtype=np.complex128,
).reshape(2, 2, 2, 2)


def _schedule_columns(steps: tuple[tuple[str, tuple[int, ...]], ...], compact: bool) -> list[int]:
    """Assign each gate a column index.

    With ``compact=True``, uses ASAP packing over each gate's visual wire span
    ``[min(qubits), max(qubits)]`` so disjoint gates share columns while
    two-qubit connectors never cut across another gate's box. With
    ``compact=False``, places gate ``i`` in column ``i``.
    """
    if not compact:
        return list(range(len(steps)))
    next_col: dict[int, int] = {}
    columns: list[int] = []
    for _, qubits in steps:
        lo, hi = min(qubits), max(qubits)
        col = max((next_col.get(w, 0) for w in range(lo, hi + 1)), default=0)
        columns.append(col)
        for w in range(lo, hi + 1):
            next_col[w] = col + 1
    return columns


def _classify_gate(kind: str, qubits: tuple[int, ...], tensor, m: int) -> tuple[str, str]:
    """Return ``(style_key, short_label)`` for a gate from its program kind and tensor."""
    if kind == "CX":
        return "CX", "⊕"
    arr = np.asarray(tensor)
    if kind == "H":
        if arr.shape == (2, 2) and np.allclose(arr, _HADAMARD_NP, atol=1e-6):
            return "H", "H"
        if arr.shape == (2, 2) and np.allclose(arr, _EYE2_NP, atol=1e-6):
            return "I", "I"
        if (
            arr.shape == (2, 2)
            and np.allclose(arr.imag, 0.0, atol=1e-6)
            and np.allclose(arr[0, 0], arr[1, 1], atol=1e-6)
            and np.allclose(arr[0, 1], -arr[1, 0], atol=1e-6)
        ):
            return "Ry", "Ry"
        return "H", "U2"

    if kind == "CP":
        rows = [q <= m for q in qubits]
        cross = any(rows) and not all(rows)
        style = "CP_entangle" if cross else "CP"
        if arr.shape == (2, 2) and np.allclose(arr, _ONES2_NP, atol=1e-6):
            return "I", "I"
        if arr.shape == (2, 2) and np.allclose(arr, _SIGN2_NP, atol=1e-6):
            return style, "Z"
        return style, "φ"

    if kind == "CRY":
        if arr.shape == (2, 2) and np.allclose(arr, _EYE2_NP, atol=1e-6):
            return "I", "I"
        if arr.shape == (2, 2) and np.allclose(arr.imag, 0.0, atol=1e-6):
            return "CRY", "Ry"
        return "CRY", "U2"

    if kind == "U4":
        if arr.shape == (2, 2, 2, 2) and np.allclose(arr, _CNOT_NP, atol=1e-6):
            return "CX", "⊕"
        if arr.shape == (2, 2, 2, 2) and np.allclose(arr, _EYE4_NP, atol=1e-6):
            return "I", "I"
        if arr.shape == (2, 2, 2, 2) and np.allclose(arr.imag, 0.0, atol=1e-6):
            return "U4", "O4"
        return "U4", "U4"

    return "U4", kind


def _text_color_for(rgba) -> str:
    """High-contrast white or dark slate text for a given RGBA face colour."""
    r, g, b = rgba[:3]
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#0F172A" if luminance > 0.58 else "#FFFFFF"


def _draw_box(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    facecolor,
    edgecolor,
    textcolor: str,
    label: str,
    show_label: bool,
    frozen: bool,
    fontsize: float,
) -> None:
    from matplotlib.patches import FancyBboxPatch

    patch = FancyBboxPatch(
        (x - width / 2, y - height / 2),
        width,
        height,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.3 if not frozen else 1.4,
        linestyle="--" if frozen else "-",
        alpha=0.52 if frozen else 1.0,
        zorder=3,
    )
    ax.add_patch(patch)
    if show_label and label:
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            color=textcolor,
            fontsize=fontsize,
            fontweight="bold",
            alpha=0.85 if frozen else 1.0,
            zorder=4,
        )


def _draw_circle_node(
    ax,
    x: float,
    y: float,
    radius: float,
    *,
    facecolor,
    edgecolor,
    textcolor: str,
    label: str,
    show_label: bool,
    frozen: bool,
    fontsize: float,
) -> None:
    from matplotlib.patches import Circle

    circ = Circle(
        (x, y),
        radius,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.3 if not frozen else 1.4,
        linestyle="--" if frozen else "-",
        alpha=0.52 if frozen else 1.0,
        zorder=3,
    )
    ax.add_patch(circ)
    if show_label and label:
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            color=textcolor,
            fontsize=fontsize,
            fontweight="bold",
            alpha=0.85 if frozen else 1.0,
            zorder=4,
        )


def _draw_cnot_target(ax, x: float, y: float, *, color, frozen: bool) -> None:
    from matplotlib.patches import Circle

    r = 0.24
    alpha = 0.55 if frozen else 1.0
    circ = Circle(
        (x, y),
        r,
        facecolor="#FFFFFF",
        edgecolor=color,
        linewidth=1.7,
        linestyle="--" if frozen else "-",
        alpha=alpha,
        zorder=3,
    )
    ax.add_patch(circ)
    ax.plot([x - r * 0.72, x + r * 0.72], [y, y], color=color, linewidth=1.6, alpha=alpha, zorder=4)
    ax.plot([x, x], [y - r * 0.72, y + r * 0.72], color=color, linewidth=1.6, alpha=alpha, zorder=4)


def _compute_drifts(basis, reference, program):
    """Per-tensor Frobenius drift ``||G - G_0||_F`` and its colour mapping, or ``(None, None, None)``."""
    if reference is None:
        return None, None, None
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    from ..bases.core import program_of

    ref_prog = program_of(reference)
    if ref_prog != program or len(reference.tensors) != len(basis.tensors):
        raise ValueError(
            "reference basis must have the same gate program and tensor count as basis"
        )
    drifts = [
        float(np.linalg.norm(np.asarray(t) - np.asarray(t0)))
        for t, t0 in zip(basis.tensors, reference.tensors)
    ]
    vmax = max(drifts, default=0.0)
    drift_norm = mcolors.Normalize(vmin=0.0, vmax=vmax if vmax > 0.0 else 1.0)
    return drifts, drift_norm, plt.get_cmap("Blues")


def _draw_wires(ax, program, n_cols: int) -> None:
    """Draw qubit wires up to the last gate column and the row/col register divider."""
    wire_lo, wire_hi = -0.65, n_cols - 0.35
    for q in range(program.m + program.n):
        ax.plot([wire_lo, wire_hi], [q, q], color=_WIRE, linewidth=1.2, zorder=0)
    if program.m > 0 and program.n > 0:
        ax.plot(
            [wire_lo, wire_hi],
            [program.m - 0.5, program.m - 0.5],
            color="#94A3B8",
            linewidth=1.1,
            linestyle=":",
            zorder=0,
        )


def _draw_step(
    ax,
    col: int,
    kind: str,
    qubits: tuple[int, ...],
    style_key: str,
    label: str,
    colors: tuple,
    *,
    show_labels: bool,
    frozen: bool,
    fontsize: float,
) -> None:
    """Draw a single 1- or 2-qubit gate step at column ``col``."""
    from matplotlib.patches import Circle

    facecolor, edgecolor, textcolor, line_color = colors
    ys = [q - 1 for q in qubits]
    if len(ys) == 1:
        _draw_box(
            ax,
            col,
            ys[0],
            0.56,
            0.54,
            facecolor=facecolor,
            edgecolor=edgecolor,
            textcolor=textcolor,
            label=label,
            show_label=show_labels,
            frozen=frozen,
            fontsize=fontsize,
        )
        return

    y_ctrl, y_tgt = ys
    ax.plot(
        [col, col],
        [y_ctrl, y_tgt],
        color=line_color,
        linewidth=1.8,
        linestyle="--" if frozen else "-",
        alpha=0.45 if frozen else 0.92,
        zorder=2,
    )

    if kind == "CP":
        ax.add_patch(
            Circle(
                (col, y_ctrl),
                0.10,
                facecolor=edgecolor,
                edgecolor=edgecolor,
                linewidth=1.0,
                alpha=0.52 if frozen else 1.0,
                zorder=3,
            )
        )
        _draw_circle_node(
            ax,
            col,
            y_tgt,
            0.23,
            facecolor=facecolor,
            edgecolor=edgecolor,
            textcolor=textcolor,
            label=label,
            show_label=show_labels,
            frozen=frozen,
            fontsize=fontsize,
        )
    elif kind == "CRY":
        ax.add_patch(
            Circle(
                (col, y_ctrl),
                0.10,
                facecolor=edgecolor,
                edgecolor=edgecolor,
                linewidth=1.0,
                alpha=0.52 if frozen else 1.0,
                zorder=3,
            )
        )
        _draw_box(
            ax,
            col,
            y_tgt,
            0.58,
            0.52,
            facecolor=facecolor,
            edgecolor=edgecolor,
            textcolor=textcolor,
            label=label,
            show_label=show_labels,
            frozen=frozen,
            fontsize=fontsize,
        )
    elif style_key == "CX":
        ax.add_patch(
            Circle(
                (col, y_ctrl),
                0.11,
                facecolor=line_color,
                edgecolor=line_color,
                linewidth=1.0,
                alpha=0.52 if frozen else 1.0,
                zorder=3,
            )
        )
        _draw_cnot_target(ax, col, y_tgt, color=line_color, frozen=frozen)
    elif abs(y_ctrl - y_tgt) == 1:
        # Dense 2-qubit unitary on adjacent wires: one tall gate box.
        _draw_box(
            ax,
            col,
            0.5 * (y_ctrl + y_tgt),
            0.58,
            1.48,
            facecolor=facecolor,
            edgecolor=edgecolor,
            textcolor=textcolor,
            label=label,
            show_label=show_labels,
            frozen=frozen,
            fontsize=fontsize,
        )
    else:
        for y_end in (y_ctrl, y_tgt):
            _draw_box(
                ax,
                col,
                y_end,
                0.54,
                0.46,
                facecolor=facecolor,
                edgecolor=edgecolor,
                textcolor=textcolor,
                label=label,
                show_label=show_labels,
                frozen=frozen,
                fontsize=fontsize * 0.9,
            )


def _decorate_circuit_axes(
    fig,
    ax,
    basis,
    program,
    *,
    n_cols: int,
    compact: bool,
    counts: dict[str, int],
    title: str | None,
    drifts: list[float] | None,
    drift_norm,
    drift_cmap,
    legend_seen: dict[str, tuple[str, str]],
    any_frozen: bool,
    show_legend: bool,
) -> None:
    """Configure ticks, register annotations, title, and colorbar or legend."""
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    n_qubits = program.m + program.n
    ytick_labels = [f"r{q + 1}" for q in range(program.m)] + [f"c{q + 1}" for q in range(program.n)]
    ax.set_yticks(range(n_qubits))
    ax.set_yticklabels(ytick_labels, fontsize=9, color=_INK)
    ax.set_xlim(-0.75, max(0.8, n_cols - 0.25))
    ax.set_ylim(-0.75, n_qubits - 0.25)
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    if program.m > 0 and program.n > 0:
        x_tag = n_cols - 0.20
        ax.text(
            x_tag,
            0.5 * (program.m - 1),
            "row",
            va="center",
            ha="left",
            fontsize=8,
            color=_MUTED,
            style="italic",
        )
        ax.text(
            x_tag,
            program.m + 0.5 * (program.n - 1),
            "col",
            va="center",
            ha="left",
            fontsize=8,
            color=_MUTED,
            style="italic",
        )
        ax.set_xlim(-0.75, n_cols + 0.35)

    ax.set_xlabel("circuit depth (layer)" if compact else "gate order", fontsize=9, color="#334155")
    ax.set_ylabel("qubit", fontsize=9, color="#334155")
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(_WIRE)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors="#475569", labelsize=8)

    if title is None:
        gates_str = " + ".join(f"{count} {kind}" for kind, count in counts.items())
        title = f"{type(basis).__name__}(m={basis.m}, n={basis.n}): {gates_str}"
        if (program.m, program.n) != (basis.m, basis.n):
            b_rows = 2 ** (basis.m - program.m)
            b_cols = 2 ** (basis.n - program.n)
            title += f" on each ({2**program.m}×{2**program.n}) block [{b_rows}×{b_cols} grid]"
    ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0F172A", pad=10)

    if drifts is not None:
        sm = plt.cm.ScalarMappable(norm=drift_norm, cmap=drift_cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.04)
        cbar.set_label(r"$\|G - G_0\|_F$", fontsize=9)
        cbar.ax.tick_params(labelsize=8)
    elif show_legend and (legend_seen or any_frozen):
        handles = [
            Patch(facecolor=face, edgecolor=edge, linewidth=1.1, label=lbl)
            for lbl, (face, edge) in legend_seen.items()
        ]
        if any_frozen:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color="#475569",
                    linestyle="--",
                    linewidth=1.5,
                    label="Frozen gate",
                )
            )
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=min(4, len(handles)),
            frameon=False,
            fontsize=8,
        )


def plot_circuit(
    basis,
    *,
    output_path: str | Path | None = None,
    title: str | None = None,
    compact: bool = True,
    frozen_indices: Iterable[int] | None = None,
    reference=None,
    show_labels: bool = True,
    show_legend: bool = True,
    ax=None,
):
    """Render ``basis``'s circuit from its gate ``Program``.

    Parameters
    ----------
    basis
        Any ``pdft`` basis (``BlockedBasis`` included: draws its tiled inner
        circuit and notes the block grid in the title).
    output_path : str | Path | None, optional
        If given, save the figure to this path.
    title : str | None, optional
        Custom title; defaults to the basis name, size, gate counts, and block
        grid (for a ``BlockedBasis``).
    compact : bool, optional
        When ``True`` (default), pack gates acting on disjoint wire spans into
        parallel columns (ASAP depth layers). When ``False``, place one gate
        per column in exact execution order.
    frozen_indices : Iterable[int] | None, optional
        Tensor indices (in ``basis.tensors`` order) held fixed during training;
        drawn with dashed outlines and muted fill.
    reference : basis | None, optional
        Another basis with the same program (e.g. untrained initial basis).
        When provided, gates are coloured by Frobenius parameter drift
        ``||G - G_0||_F`` with a colorbar.
    show_labels : bool, optional
        Whether to draw short gate labels (``H``, ``Ry``, ``φ``, ``Z``,
        ``U4``, ``O4``) inside gate shapes.
    show_legend : bool, optional
        Whether to draw a compact legend of gate types present in the figure.
    ax : matplotlib.axes.Axes | None, optional
        Existing axes to draw into; creates a new figure when ``None``.

    Returns
    -------
    matplotlib.figure.Figure
        The rendered figure.
    """
    require_matplotlib()
    import matplotlib.pyplot as plt

    from ..bases.core import program_of

    program = program_of(basis)
    n_qubits = program.m + program.n
    columns = _schedule_columns(program.steps, compact=compact)
    n_cols = (max(columns) + 1) if columns else 1
    frozen_set = set(frozen_indices or ())
    drifts, drift_norm, drift_cmap = _compute_drifts(basis, reference, program)

    created_fig = ax is None
    if created_fig:
        cell = min(0.72, max(0.36, 18.0 / max(n_cols + 2, 1)))
        fig_w = max(6.2, min(20.0, cell * (n_cols + 2.4) + (1.2 if reference is not None else 0.0)))
        fig_h = max(2.8, min(12.0, 0.62 * n_qubits + 1.5))
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    else:
        fig = ax.figure

    fontsize = 8.5 if n_cols <= 24 else 7.2 if n_cols <= 48 else 6.0
    _draw_wires(ax, program, n_cols)

    counts: dict[str, int] = {}
    legend_seen: dict[str, tuple[str, str]] = {}
    any_frozen = False

    for step_idx, ((kind, qubits), col) in enumerate(zip(program.steps, columns)):
        counts[kind] = counts.get(kind, 0) + 1
        slot = program.slot[step_idx]
        tensor = None if slot is None else basis.tensors[slot]
        is_frozen = slot is not None and slot in frozen_set
        any_frozen = any_frozen or is_frozen

        style_key, label = _classify_gate(kind, qubits, tensor, program.m)
        base_face, base_edge, base_text, base_line, legend_label = _STYLE[style_key]
        if legend_label not in legend_seen:
            legend_seen[legend_label] = (base_face, base_edge)

        if drifts is not None:
            drift = 0.0 if slot is None else drifts[slot]
            rgba = drift_cmap(drift_norm(drift))
            colors = (rgba, "#334155", _text_color_for(rgba), "#475569" if drift == 0.0 else rgba)
        else:
            colors = (base_face, base_edge, base_text, base_line)

        _draw_step(
            ax,
            col,
            kind,
            qubits,
            style_key,
            label,
            colors,
            show_labels=show_labels,
            frozen=is_frozen,
            fontsize=fontsize,
        )

    _decorate_circuit_axes(
        fig,
        ax,
        basis,
        program,
        n_cols=n_cols,
        compact=compact,
        counts=counts,
        title=title,
        drifts=drifts,
        drift_norm=drift_norm,
        drift_cmap=drift_cmap,
        legend_seen=legend_seen,
        any_frozen=any_frozen,
        show_legend=show_legend,
    )

    if created_fig:
        fig.tight_layout()
    save(fig, output_path)
    return fig
