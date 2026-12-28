# User guide

This page covers what the [quick start](index.md) leaves out: the other ways to
train a basis, colour images, the DCT-IV circuits, the cost of a transform and
of a training step, coherence, plots, and how the package is checked against
its Julia original.

```{note}
`train_basis_exact`, `pdft.color`, `plot_basis_atoms` and `plot_operator`, the
`"fixed_fan"` parametrization and `fan_merged` option of `DCT4Basis`, and the
`slices_u4` and `merge_ladders` arithmetic are on `main` and not yet in the
0.4.0 release on PyPI.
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

| Basis | Image | Double | Single |
|---|---|---|---|
| `RichBasis(10, 10)` | 1024x1024 | 1.4 s, 304 MB | 0.18 s, 192 MB |
| `RichBasis(11, 12)` | 2048x4096 | 17.3 s, 2512 MB | 1.7 s, 1440 MB |

On complex images the two precisions agree to a few `1e-6`. On real images at
the Fourier start, rounding settles ties in the top `k`, and the two (like a CPU
and a GPU) can end up about `1e-3` apart after twenty sweeps.

The first sweep also compiles, and what it compiles does not grow with the
circuit. A pass carries one matrix over a block's gates and keeps it permuted
so that the gate being visited sits on the leading qubits, so every gate of one
kind runs through the same compiled step, whichever qubits it acts on.
`RichBasis(10, 10)` has 110 gates and compiles four appliers: the transform,
the block's circuit, and one step each for its one-qubit and its two-qubit
gates (a basis whose registers differ in width compiles a set for each). Its
first sweep takes 3.5 s in double precision, against the 1.4 s of the sweeps
after it. The cost of a sweep for every basis at 256x256 is in the
{ref}`table of timings <timings-by-basis>` below.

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

## DCT-IV circuits

`DCT4Basis` is the real counterpart of the QFT circuit. At its initial tensors
it is the orthonormal DCT-IV along each axis:
`basis.forward_transform(x)` equals
`bit_reverse(scipy.fft.dctn(x, type=4, norm="ortho"))`. The image goes in as it
is, not bit-reversed as for a `QFTBasis`, and the coefficients come out in
bit-reversed order. Every tensor is exactly real, and training on real images
keeps it so.

Each register's circuit has one-qubit rotations and Hadamards, controlled
signs, controlled rotations, and fans of CNOTs that permute the pixels.
`parametrization` sets how the last two are stored, and so what training may
move. The three are the same transform at their initial tensors (counts at
256x256):

| `parametrization` | Controlled rotations | CNOTs | Gates | Tensors | Trained numbers |
|---|---|---|---:|---:|---:|
| `"o4"` (the default) | dense two-qubit gates | dense two-qubit gates | 214 | 214 | 2872 |
| `"controlled"` | the 2x2 rotation alone (`CRY`) | dense two-qubit gates | 214 | 214 | 2200 |
| `"fixed_fan"` | the 2x2 rotation alone (`CRY`) | fixed, not trained (`CX`) | 214 | 102 | 408 |

A dense two-qubit gate is trained on `U(4)`, so under `"o4"` a controlled
rotation may stop being one and a CNOT may stop being a permutation.
`"controlled"` keeps the rotations controlled and frees their 2x2 blocks.
`"fixed_fan"` also keeps the permutations: its CNOTs hold no tensor, and each
run of them that shares a control is applied as one flip of the image.

`fan_merged=True` merges the two fans of CNOTs that meet between levels of the
recursion, which removes `(w - 1)(w - 2) / 2` CNOTs from a register of `w`
qubits (42 of the 214 gates at 256x256) and leaves the initial transform as it
was. Under `"fixed_fan"` that is all it does: the tensors are the same list,
and the circuit the same function of them. Under the other two the removed
CNOTs were trained gates, so the merged circuit has fewer parameters (2200 and
1528 numbers) and its tensors do not load into the unmerged one. A basis does
not record either option: to rebuild one from saved tensors, pass the same
`parametrization` and `fan_merged` again.

Two of the applier's options (described in the next section) are for these
circuits, and neither is on by default. `merge_ladders` acts on the `CRY`
ladders of `"controlled"` and `"fixed_fan"`, `slices_u4` on the dense gates of
`"o4"` and `"controlled"`. An option is a field of the basis's code, and the
changed code goes to the constructor:

```python
from dataclasses import replace

import pdft

basis = pdft.DCT4Basis(m=8, n=8, parametrization="fixed_fan", fan_merged=True)
basis = pdft.DCT4Basis(
    m=8, n=8, parametrization="fixed_fan", fan_merged=True,
    tensors=basis.tensors,                          # or the tensors of a trained basis
    code=replace(basis.code, merge_ladders=True),   # slices_u4=True for the dense gates
)
```

At 256x256 on an RTX 5070 this basis takes 0.60 ms a transform and 13 ms an
Adam step on four images, where the default `DCT4Basis` takes 13.5 ms and
255 ms ({ref}`timings <timings-by-basis>`).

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
with them on a CPU and a GPU. Two further options are off by default:

- `slices_u4` applies a dense two-qubit gate (Rich, RealRich, the `"u4"` TEBD
  and MERA, and the `"o4"` and `"controlled"` DCT4) from the four slices of
  its two axes instead of a contraction. It is for a GPU, where a training
  step is 2.6 to 3 times faster once compiled and takes 4 to 9 times as long
  to compile. On a CPU the step is slower with it: 279 ms against 187 for a
  `RichBasis` at 256x256.
- `merge_ladders` folds each run of one-qubit and `CRY` gates on the same
  target wire (the rotation ladders of a `"controlled"` or `"fixed_fan"`
  `DCT4Basis`) into one 2x2 matrix per setting of the control wires, and
  applies it to the image once. A training step of the `"fixed_fan"` circuit
  is 1.3 times faster with it on the GPU and 1.9 times on the CPU; the
  `"controlled"` circuit, whose time goes to its dense CNOTs, gains 5%.

An option is a field of `basis.code`. To change one, build the basis again
with the changed code: the inverse code follows it, a `BlockedBasis` runs the
code of its inner basis, and the basis a trainer returns keeps the code of the
one it was given. `dataclasses.replace(basis, code=...)` is not the way: it
keeps the old inverse code, and it raises a `TypeError` for an
`EntangledQFTBasis`, a `TEBDBasis` or a `MERABasis`. The options are not part
of the JSON form, so a loaded basis has the defaults. To get 0.3.0's numbers
bit for bit on a CPU, for instance:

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
dense two-qubit gates are contracted either way (`slices_u4`, which changes
that, is not part of this comparison). Only their one-qubit gates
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

(timings-by-basis)=
### Timings by basis on a GPU

Every basis at 256x256 (`m = n = 8`; the blocked rows tile a 32x32 basis 8x8
times), on an RTX 5070 with JAX 0.10.2, in double precision. The columns are
one transform of one image, one Adam step of `train_basis_batched` on four
images under `MSELoss(k=6554)` (the top 10%), and one sweep of
`train_basis_exact` over four images with `passes=1`, in double and in single
precision. Each cell is the first call, which compiles, and then the median of
the calls after it; the single-precision column has the latter alone. Every
row ran in a process of its own with the compile cache off.

| Basis and options | Gates | Tensors (numbers) | Transform | Adam step | Exact sweep | Exact sweep, single |
|---|---:|---:|---:|---:|---:|---:|
| `QFTBasis` | 72 | 72 (288) | 0.27 s / 0.33 ms | 4.86 s / 6.8 ms | 1.74 s / 63.5 ms | 84.2 ms |
| `EntangledQFTBasis` | 80 | 80 (320) | 0.32 s / 0.33 ms | 4.17 s / 7.1 ms | not separable | |
| `TEBDBasis`, `"cp"` | 32 | 32 (128) | 0.23 s / 0.30 ms | 2.50 s / 5.1 ms | 1.61 s / 29.2 ms | 34.3 ms |
| `TEBDBasis`, `"u4"` | 32 | 32 (320) | 0.32 s / 1.50 ms | 2.54 s / 28.7 ms | 1.55 s / 45.4 ms | 39.1 ms |
| `TEBDBasis`, `"u4"`, `slices_u4` | 32 | 32 (320) | 0.75 s / 0.43 ms | 9.29 s / 11.2 ms | 2.60 s / 31.0 ms | 45.6 ms |
| `MERABasis`, `"cp"` | 44 | 44 (176) | 0.24 s / 0.27 ms | 3.16 s / 6.5 ms | 1.62 s / 39.4 ms | 52.3 ms |
| `MERABasis`, `"u4"` | 44 | 44 (512) | 0.35 s / 2.47 ms | 2.90 s / 46.0 ms | 1.64 s / 69.8 ms | 50.6 ms |
| `MERABasis`, `"u4"`, `slices_u4` | 44 | 44 (512) | 1.27 s / 0.68 ms | 17.03 s / 17.5 ms | 3.53 s / 42.6 ms | 47.9 ms |
| `RichBasis` | 72 | 72 (960) | 0.32 s / 4.56 ms | 3.10 s / 86.6 ms | 1.62 s / 123.9 ms | 92.9 ms |
| `RichBasis`, `slices_u4` | 72 | 72 (960) | 2.10 s / 0.93 ms | 28.90 s / 28.6 ms | 5.04 s / 73.1 ms | 87.5 ms |
| `RealRichBasis` | 72 | 72 (960) | 0.31 s / 4.55 ms | 3.13 s / 86.7 ms | 1.64 s / 119.0 ms | 80.1 ms |
| `RealRichBasis`, `slices_u4` | 72 | 72 (960) | 2.11 s / 0.94 ms | 28.87 s / 28.7 ms | 4.93 s / 66.4 ms | 74.9 ms |
| `DCT4Basis`, `"o4"` | 214 | 214 (2872) | 0.59 s / 13.52 ms | 8.05 s / 255.4 ms | 2.49 s / 367.6 ms | 264.4 ms |
| `DCT4Basis`, `"o4"`, `fan_merged`, `slices_u4` | 172 | 172 (2200) | 5.25 s / 1.96 ms | 76.16 s / 66.7 ms | 11.51 s / 164.2 ms | 184.0 ms |
| `DCT4Basis`, `"controlled"` | 214 | 214 (2200) | 2.41 s / 9.61 ms | 18.55 s / 182.7 ms | 5.67 s / 306.4 ms | 254.4 ms |
| `DCT4Basis`, `"controlled"`, `fan_merged`, `merge_ladders` | 172 | 172 (1528) | 1.38 s / 6.07 ms | 16.85 s / 115.4 ms | 4.13 s / 209.0 ms | 175.1 ms |
| `DCT4Basis`, `"fixed_fan"`, `fan_merged`, `merge_ladders` | 172 | 102 (408) | 1.34 s / 0.60 ms | 15.93 s / 13.0 ms | 5.08 s / 85.4 ms | 80.2 ms |
| Blocked `QFTBasis` | 30 | 30 (120) | 0.23 s / 0.52 ms | 2.04 s / 4.5 ms | train the inner basis | |
| Blocked `RichBasis` | 30 | 30 (360) | 0.29 s / 2.03 ms | 1.62 s / 33.0 ms | train the inner basis | |
| Blocked `DCT4Basis`, `"fixed_fan"`, `fan_merged`, `merge_ladders` | 76 | 48 (192) | 0.60 s / 0.76 ms | 6.92 s / 6.7 ms | train the inner basis | |

What the table says:

- **Controlled phases are cheap, dense gates are not.** The circuits whose
  two-qubit gates are controlled phases take 0.3 ms a transform and 5 to 7 ms
  a step. Each dense gate is a contraction over the whole image, and a
  `RichBasis`, the same circuit as the QFT with dense gates, takes 4.6 ms and
  87 ms. Cheap is not the same as trained: in the `"cp"` `TEBDBasis` and
  `MERABasis` every controlled phase comes after every Hadamard, and a
  diagonal of unit modulus at the end of a circuit changes no magnitude, so
  `L1Norm`, `MSELoss` and `complete` do not depend on those gates and only
  the Hadamards train. The entangle layer of an `EntangledQFTBasis` at its
  default position, `"back"`, is in the same place.
- **`slices_u4` trades compilation for throughput.** On the Rich, RealRich and
  `"u4"` circuits the transform is 3.5 to 5 times faster with it and the step
  2.6 to 3 times, and the step compiles in 9 to 29 s instead of 3. The
  compile cache that `import pdft` turns on keeps the compiled step on disk,
  so a later run of the same basis and batch does not pay again.
- **`DCT4Basis` has the widest range.** At its defaults it is the slowest
  circuit here, with 168 dense gates. With `"fixed_fan"`, `fan_merged` and
  `merge_ladders` the transform is 22 times faster and the step 20 times, and
  the step compiles in 16 s instead of 8. It is also a smaller model: 408
  trained numbers instead of 2872, its permutations fixed. With every
  remaining gate still trained, `"o4"` with `fan_merged` and `slices_u4` is
  6.9 and 3.8 times faster than the default, and its step takes 76 s to
  compile.
- **`"controlled"` compiles slowly and gains little.** Its step takes 19 s to
  compile at the defaults, against 8 s for `"o4"`, and runs 1.4 times faster.
  `fan_merged` with `merge_ladders` brings another 1.6 times, most of it from
  the 42 dense CNOTs that `fan_merged` removes.
- **A blocked basis trains no slower.** A step of a 32x32 basis tiled over the
  image takes 4.5 ms against 6.8 for the full-image QFT, and 33 ms against 87
  for Rich. Its transform can take longer: 0.52 ms against 0.33 for the QFT.
- **A sweep of `train_basis_exact`** over the four images takes 29 to 124 ms
  for the circuits other than DCT4 and 85 to 368 ms for DCT4. Its first
  sweep, compilation included, takes 1.5 to 6 s (11.5 s in the `"o4"` row
  with `slices_u4`), less than the first Adam step of every basis. At this
  size `precision="single"` gains at most 1.5 times, and for the
  controlled-phase circuits and every row with `slices_u4` the
  single-precision sweep is the slower one. It pays on larger images (the
  table under "Training without gradient steps").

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

## Visualization

`pdft.viz` draws a basis three ways, and the loss of a run. It needs
matplotlib (`pip install "pdft[plot]"`). Every function returns the figure,
and writes it to `output_path` when one is given.

```python
import pdft
from pdft.circuit import bit_reverse
from pdft.viz import plot_basis_atoms, plot_circuit, plot_operator

start = pdft.QFTBasis(m=4, n=4)
trained = pdft.train_basis_batched(start, ...).basis

plot_circuit(trained, reference=start, output_path="circuit.png")
plot_basis_atoms(trained, mode="complex", frame=bit_reverse, output_path="atoms.png")
plot_operator(trained, reference=start, output_path="operator.png")
```

- {func}`~pdft.viz.plot_circuit` draws the gates of the basis's program on
  their wires, packed into layers (`compact=False` puts one gate in each
  column, in the order they act). `reference=` colours each gate by how far
  its tensor is from the reference's, `||G - G_0||_F`, and `frozen_indices=`
  marks the gates a run holds fixed. For a `BlockedBasis` it draws the circuit
  that is tiled.
- {func}`~pdft.viz.plot_basis_atoms` shows the atoms, `inverse_transform` of
  one coefficient at a time, as a grid of tiles: the first 8x8 unless
  `row_indices` and `col_indices` (or `max_rows` and `max_cols`) say
  otherwise. `mode` is `"real"`, `"imag"`, `"abs"`, `"phase"` or `"complex"`,
  which shows the phase as colour and the modulus as its strength.
  `frame=bit_reverse` puts the atoms of a QFT-topology basis in the image's
  own pixel order.
- {func}`~pdft.viz.plot_operator` shows the matrix of the transform. For a
  separable circuit that is the two register matrices, `2^m x 2^m` and
  `2^n x 2^n`; for an `EntangledQFTBasis`, or with `separable=False`, the
  whole matrix. A matrix of more than `max_dim=512` rows is refused. `mode`
  defaults to `"abs_phase"`, modulus and phase side by side. `reference=`
  plots the difference from another basis and prints its Frobenius norm in
  the panel title.

For a `BlockedBasis` the last two show the inner basis (`inner=False` takes
the whole image instead). The loss of a run is
`plot_training_loss(TrainingHistory(result.loss_history))`, both from
`pdft.viz`.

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

- **Unreleased, on `main`.** New: `train_basis_exact`, colour images
  (`pdft.color` and the tasks on channel planes), `plot_basis_atoms` and
  `plot_operator`, the `"fixed_fan"` parametrization and `fan_merged` option
  of `DCT4Basis`, and the `slices_u4` and `merge_ladders` arithmetic.
  Changed: a `DCT4Basis` is stored exactly real and stays real on real
  images, so one trained on real images differs from 0.4.0's by about `1e-2`
  in its tensors after twenty steps; `==` between two bases raises a
  `TypeError` that names `bases_allclose`; `basis_to_dict` and `save_basis`
  refuse a basis that is not a `QFTBasis`; `TEBDBasis` refuses a one-qubit
  register; `train_basis` no longer takes `device`; a single-precision
  unitary gate is no longer trained as a phase tensor on a GPU. Moved:
  `pdft.bases.block` is a module, so `pdft.bases.block.block` is gone, and
  it no longer re-exports `RichBasis`, `RealRichBasis` or `fit_to_dct`, nor
  does `pdft.bases.circuit` export `fit_to_dct`. `from pdft.bases import ...`
  works for all of them, as it did in 0.4.0.
- **0.4.0** turns `slices` and `merge_diagonals` on by default, so results
  differ from 0.3.0 by rounding.
- **0.3.0** is the first release with the completion task, the step trainer and
  the parameter views. It moves `compress` and `recover` from `pdft.io` to
  `pdft.tasks`.
- **0.2.2** predates `DCT4Basis` and the `parametrization="u4"` option of
  `TEBDBasis` and `MERABasis`.
