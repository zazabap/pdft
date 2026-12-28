# pdft

```{rst-class} hero-tagline
```
Trainable quantum-circuit transforms for image compression and inpainting, in JAX.

`pdft` starts from the quantum Fourier transform as a circuit of Hadamard and
controlled-phase gates and trains the gates: on their unitary manifolds so an
image becomes sparse in the basis, or the phases alone, as free numbers,
through a solver that fills an image in from a fraction of its pixels. It is a
faithful Python port of
[ParametricDFT.jl](https://github.com/nzy1997/ParametricDFT.jl), with results
checked against committed Julia goldens, and the code behind
[three papers](paper.md).

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} API reference
:link: api/index
:link-type: doc

Bases, optimizers, losses, training loops, the compression and completion
tasks, colour, I/O, coherence and plotting tools, generated from the source
docstrings.
:::

:::{grid-item-card} Example gallery
:link: auto_examples/index
:link-type: doc

Short runnable scripts that train bases, compare optimizers and fill in an
image from a tenth of its pixels, with their figures rendered at build time.
:::

:::{grid-item-card} Papers
:link: paper
:link-type: doc

The three arXiv papers this package accompanies, and the parts of the
package behind each.
:::
::::

## Installation

```{include} ../README.md
:start-after: "## Installation"
:end-before: "## Quick start"
```

```{note}
Importing `pdft` turns on JAX's 64-bit mode for the whole process. Julia
parity depends on `complex128` arithmetic, so import `pdft` before you create
any JAX arrays.
```

## Quick start

```{include} ../README.md
:start-after: "## Quick start"
:end-before: "Runnable demos"
```

The [user guide](guide.md) covers the other training methods, colour images,
the DCT-IV circuits, performance, coherence and plots.

## What's in the package

| Area | Contents |
| --- | --- |
| Circuit bases | {class}`~pdft.bases.QFTBasis`, {class}`~pdft.bases.EntangledQFTBasis`, {class}`~pdft.bases.TEBDBasis`, {class}`~pdft.bases.MERABasis`, {class}`~pdft.bases.RichBasis`, {class}`~pdft.bases.RealRichBasis`, {class}`~pdft.bases.DCT4Basis` |
| Block bases | {class}`~pdft.bases.BlockedBasis`, {func}`~pdft.bases.freeze_as_blocked` |
| Optimizers | {class}`~pdft.optimizers.RiemannianGD` (Armijo line search), {class}`~pdft.optimizers.RiemannianAdam` |
| Losses | {class}`~pdft.loss.L1Norm`, {class}`~pdft.loss.MSELoss` with top-k truncation |
| Training | {func}`~pdft.training.train_basis` (single target), {func}`~pdft.training.train_basis_batched` (multi-image, cosine schedule, early stopping), {func}`~pdft.training.train_basis_steps` (a fresh batch and mask per step, for training through a solver), {func}`~pdft.training.train_basis_exact` (closed-form gate updates of a separable circuit, no gradient steps) |
| Parameter views | {data}`~pdft.bases.tensors_view`, {data}`~pdft.bases.cp_phases_view`, {data}`~pdft.bases.cp_diagonals_view`: what a trainer moves |
| Tasks | {mod}`pdft.tasks`: top-k compression ({func}`~pdft.tasks.compress`, {func}`~pdft.tasks.recover`) and completion from observed pixels ({func}`~pdft.tasks.complete`, {func}`~pdft.tasks.completion_loss`) |
| Colour | {mod}`pdft.color`: a colour image as a stack of channel planes for the tasks, through a {class}`~pdft.color.ColorSpace` ({data}`~pdft.color.YCBCR`, {func}`~pdft.color.klt`) |
| Coherence | {func}`~pdft.coherence.coherence`, {func}`~pdft.coherence.certify_flat_modulus` |
| I/O | {mod}`pdft.io`: JSON serialization of a `QFTBasis`, compatible with Julia |
| Visualization | {mod}`pdft.viz`: {func}`~pdft.viz.plot_circuit`, {func}`~pdft.viz.plot_basis_atoms`, {func}`~pdft.viz.plot_operator`, {func}`~pdft.viz.plot_training_loss` |

```{toctree}
:hidden:

guide
api/index
auto_examples/index
paper
```

```{toctree}
:hidden:
:caption: Project

GitHub <https://github.com/zazabap/pdft>
PyPI <https://pypi.org/project/pdft/>
ParametricDFT.jl <https://github.com/nzy1997/ParametricDFT.jl>
```
