# User guide

This page covers what the [quick start](index.md) leaves out: the other ways to
train a basis, colour images, the cost of a transform, coherence, and how the
package is checked against its Julia original.

```{note}
`train_basis_exact`, `pdft.color`, the upgraded `pdft.viz` plots, and the
`slices_u4` / `merge_ladders` / `DCT4Basis(fan_merged=True, parametrization="fixed_fan")`
options are on `main` and not yet in the 0.4.0 release on PyPI.
```

## Pixel order

A `QFTBasis` at its initial tensors is the Fourier transform of the
*bit-reversed* image: `basis.forward_transform(bit_reverse(x))` equals
`np.fft.ifft2(x, norm="ortho")`. Pass images through `pdft.circuit.bit_reverse`
on the way in, and results through it again on the way out. Without it the code
still runs, but the basis no longer starts at the Fourier transform of the
image and usually needs more coefficients.

## Training through the completion solver

{func}`~pdft.training.train_basis_steps` trains a circuit through the solver
that fills in missing pixels. With `cp_diagonals_view` it moves the four phases
of every controlled-phase gate and leaves the Hadamards fixed, which is Model B
of the [inpainting paper](paper.md):

```python
import pdft
from pdft.bases import cp_diagonals_view
from pdft.circuit import bit_reverse
from pdft.tasks import completion_loss

result = pdft.train_basis_steps(
    pdft.QFTBasis(m=6, n=6),
    dataset=images,                          # (N, 64, 64), values in [0, 1], in their own pixel order
    objective=completion_loss(k=61, steps=10),
    view=cp_diagonals_view,
    optimizer=pdft.RiemannianAdam(lr=0.02),
    steps=60, rate=0.10, batch_size=2, seed=0,
    frame=bit_reverse,
)
```

## Training without gradient steps

{func}`~pdft.training.train_basis_exact` trains a separable circuit, one with no
gate between the two registers: QFT, Rich, RealRich, DCT4, TEBD and MERA. It
alternates the codes `H_k(U x)` with an exact update of every gate given the
others: the polar factor of its environment, or its phases for a phase tensor.
The sparsity objective therefore never rises, except by rounding. A `RichBasis`
started at the QFT moves away from it, which phase training cannot do.

```python
import numpy as np
import pdft
from pdft.circuit import bit_reverse

result = pdft.train_basis_exact(
    pdft.RichBasis(m=6, n=6),
    dataset=[bit_reverse(x) / np.linalg.norm(x) for x in images],  # each image weighs the same
    k=[205, 410],                                                  # budgets, averaged
    sweeps=20, passes=2,
)
```

`precision="single"` computes everything the size of an image in single
precision, for every basis. The sums over the images and the gate updates stay
in double. One sweep over three complex images on an RTX 5070, whose double
precision is slow:

| Basis | Double | Single |
|---|---|---|
| `RichBasis(10, 10)` | 1.4 s, 336 MB | 0.18 s, 256 MB |
| `RichBasis(11, 12)` | 17.3 s, 2448 MB | 1.8 s, 1440 MB |

On complex images the two precisions agree to a few `1e-6`. On real images at
the Fourier start, rounding settles ties in the top `k`, and the two (like a CPU
and a GPU) can end up about `1e-3` apart after twenty sweeps.

## Colour images

A basis acts on one plane. A colour image is handled as a stack of channel
planes, `(3, H, W)`, in a colour space that decorrelates the channels, and
the tasks keep one coefficient budget over all three planes together. That is
the part of JPEG's colour handling worth having here: JPEG converts to YCbCr
and then spends its bits unevenly across the channels. Its other colour step,
halving the chroma resolution, costs quality under a coefficient budget and
is not done.

```python
import numpy as np
from PIL import Image
import pdft
from pdft.circuit import bit_reverse
from pdft.color import YCBCR, klt
from pdft.tasks import compress, recover

rgb = np.asarray(Image.open("photo.png").convert("RGB"), dtype=np.float64) / 255  # (256, 256, 3)
basis = pdft.QFTBasis(m=8, n=8)

planes = bit_reverse(YCBCR.to_planes(rgb))                # (3, 256, 256): Y, Cb, Cr
kept = compress(basis, planes, ratio=0.9)                 # the 10% largest coefficients over all three planes
back = YCBCR.to_image(bit_reverse(recover(basis, kept)))  # (256, 256, 3)

space = klt(training_images)                              # or the principal colour axes of a dataset, (N, H, W, 3)
```

`complete` and `completion_loss` take the same stacks, with one mask over the
pixels shared by the channels, and `train_basis_steps` takes a dataset of
them and draws its masks that way. Training on channel planes as separate
images (`train_basis_batched`) works as it always did, and one basis trained
so serves all three channels: on DIV2K, separate luma and chroma bases were
never better.

Measured on 100 DIV2K validation images at 256x256 with the DCT-II as the
transform (RGB PSNR; coefficients kept as a share of the 3 N^2 colour
values): a colour space with one shared budget gains 1.3 dB at 1% and 5 dB at
20% over RGB, and the budget split evenly per channel gains nothing. `YCBCR`
is within 0.1 to 0.4 dB of `klt`, which is orthonormal, so the error in its
coefficients is the error in RGB. Colour costs 1.5 to 1.8 times the
coefficients of the luma plane alone at equal PSNR.

## Arithmetic and performance

A circuit is applied to an image one gate at a time. Two options of the
applier cut the work, and both are on by default (in 0.3.0 they were
off):

- `merge_diagonals` multiplies each run of consecutive controlled-phase
  gates into one diagonal over the wires the run touches, and applies it to
  the image once. A QFT register of `w` qubits then makes `2w - 1` passes
  over the image instead of `w(w+1)/2`, and the gradient reduces over the
  image once per run instead of once per gate.
- `slices` applies each one-qubit gate, and the rotation of a controlled
  `R_y` gate, as multiplications by scalars of the two slices of its axis,
  instead of a contraction.

They change how the gates are computed, not what: results agree with the
contraction arithmetic of 0.3.0 to rounding, and the Julia parity tests pass
with them on a CPU and a GPU. Two further options are **opt-in** (off by
default):

- `slices_u4` applies dense two-qubit `U4` gates (`Rich`, `RealRich`,
  `DCT4`, and `"u4"` `TEBD`/`MERA`) from the four slices of their two axes
  instead of a contraction. On an RTX 5070 at 256x256 (`MSELoss`, 8 images,
  double precision) it speeds up `RichBasis` and `DCT4("o4")` gradients by
  about 3 times, at the cost of longer cold compilation (amortised by the
  persistent compile cache).
- `merge_ladders` folds consecutive `H` and `CRY` gates targeting the same
  wire (the rotation ladders of a controlled `DCT4Basis`) into a single batched
  2x2 pass over the image, analogous to `merge_diagonals`.

To turn options on or off on a basis — for instance, to get 0.3.0's numbers
bit for bit on a CPU — replace fields on `basis.code`:

```python
from dataclasses import replace

import pdft
from pdft.io import load_basis

basis = load_basis("basis.json")
as_before = pdft.QFTBasis(
    basis.m, basis.n, tensors=basis.tensors,
    code=replace(basis.code, slices=False, merge_diagonals=False),
)
```

### Speed of training

Batched gradients at 256x256 in double precision, against the contraction
arithmetic (an RTX 5070 with 16 images, a 6-core Ryzen 5 9600X with 4 to
16; compilation excluded):

| Circuit | GPU | CPU |
|---|---|---|
| QFT, EntangledQFT, TEBD and MERA (`"cp"`) | 11 to 16 times faster | 1.7 to 2 times |
| QFT blocked into 32x32 | 10 times | 1.5 times |
| DCT4 (`parametrization="controlled"`) | 1.9 times | 1.1 times |
| DCT4 (`"o4"`), Rich, RealRich, TEBD and MERA (`"u4"`) | 1.3 to 2.5 times | 1.1 to 1.2 times |

The last two rows have no runs of controlled phases to merge, and their
dense two-qubit gates are contracted either way. Only their one-qubit gates
gain, and the controlled rotations of the controlled DCT4. The gain grows
with the image (for a blocked basis, with the block), and at 16x16 on a CPU
it is about even. In single precision the first row gains 8 to 9 times on
the GPU. The cost is compilation: a 512x512 controlled DCT4 training step
compiles in 29 s instead of 9.

Training gains what the gradient gains: a step of `train_basis_batched`
costs its gradient and about a millisecond more (an Adam step on 16 QFT
images of 256x256 takes 9 ms instead of 94 on the GPU, and 118 instead of
198 on the CPU). On the RTX 5070, 60 epochs
of Adam over 500 images of 512x512 (`MSELoss` keeping 10%, 75 images held
out for validation, the largest batch that fits in 12 GB), estimated from
one timed epoch, take about 2 minutes for a `QFTBasis` instead of 25 (the
options also halve the memory, so its batch is 16 instead of 8), 1.6 hours
for a `DCT4Basis(parametrization="controlled")` instead of 6.5 (at this
size it gains more than in the table), 2.5 hours for the `"o4"` one instead
of 3.5, and 46 minutes for a `RichBasis` instead of 66. `train_basis`, most of whose step runs outside
the circuit, gains less: on a GPU 1.0 to 1.6 times at 256x256 and about 5
at 1024x1024.

### Compared with the FFT

At its initial tensors a `QFTBasis` computes the
same transform as the FFT: `basis.forward_transform(bit_reverse(x))` is
`np.fft.ifft2(x, norm="ortho")`. The FFT is faster at every size. One
transform of a complex128 image on a CPU (Ryzen 5 9600X, 6 cores, JAX
0.10.2), in ms, median of repeated calls with compilation excluded:

| Image | FFT (`jnp.fft.fft2`) | `QFTBasis` | `QFTBasis`, both options off |
|---|---|---|---|
| 64x64 | 0.014 | 0.12 | 0.11 |
| 128x128 | 0.059 | 0.31 | 0.61 |
| 256x256 | 0.11 | 0.75 | 1.4 |
| 512x512 | 0.38 | 3.4 | 6.7 |
| 1024x1024 | 2.6 | 21 | 36 |
| 2048x2048 | 19 | 152 | 267 |

A transform takes 5 to 9 times as long as the FFT, and with both options
off 8 to 18 times. What a trained basis offers over the FFT is a
sparser representation of the images it was trained on, not speed.

## Coherence with the pixel basis

Compression cares only how few coefficients a basis needs. Recovering an
image from a *subset of its pixels* is governed by a second quantity, the
coherence `mu(U) = N max_ij |U_ij|^2` in `[1, N]`: `mu = 1` is maximal
incoherence with the pixel basis, `mu = N` an atom living on one pixel.

The QFT-family bases start at `mu = 1`, and there is a structural reason it
can stay there: if the only non-diagonal gates are one Hadamard per wire,
then `|U_ij| = N^{-1/2}` for every parameter value. Training the
controlled-phase gates, on any objective, cannot move `mu`; training the
Hadamard or `U(4)` gates can and does. `certify_flat_modulus` answers that
before a run, with the same `frozen_indices` the trainers take, and the
phase views (`cp_phases_view`, `cp_diagonals_view`) train nothing else:

```python
from pdft.coherence import certify_flat_modulus

basis = pdft.QFTBasis(m=3, n=3)
cert = certify_flat_modulus(basis)              # False: the Hadamards are trainable
frozen = cert.offending_indices                 # exactly what must be held fixed
assert certify_flat_modulus(basis, frozen_indices=frozen)
result = pdft.train_basis_batched(basis, frozen_indices=frozen, ...)
```

## Parity with the Julia package

Parity with [ParametricDFT.jl](https://github.com/nzy1997/ParametricDFT.jl) is
checked by reference outputs committed to the repository:

| Part | Checked against Julia |
|---|---|
| `QFTBasis` | transform, losses, top-k truncation, manifold operations, both optimizers' trajectories, JSON format, compression |
| Entangled QFT | forward transform at default options, phase extraction |
| TEBD, MERA | forward transform at default options |

Rich, RealRich, DCT-IV, the blocked bases and everything under
`pdft.tasks.completion` have no Julia counterpart. Property tests cover them,
and completion is also held to a run of the inpainting paper's own code.

These parts of the Julia package are not ported: JSON for bases other than
`QFTBasis`, the `:middle` entangle position, the loss-history files, device
transfer and some of the plots.

## Version notes

- **0.4.0** turns `slices` and `merge_diagonals` on by default, so results
  differ from 0.3.0 by rounding.
- **0.3.0** is the first release with the completion task, the step trainer and
  the parameter views. It moves `compress` and `recover` from `pdft.io` to
  `pdft.tasks`.
- **0.2.2** predates `DCT4Basis` and the `parametrization="u4"` option of
  `TEBDBasis` and `MERABasis`.
