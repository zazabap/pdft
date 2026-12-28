<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/zazabap/pdft/main/docs/_static/logo-dark.svg">
    <img alt="pdft" src="https://raw.githubusercontent.com/zazabap/pdft/main/docs/_static/logo-light.svg" width="340">
  </picture>
</p>

# pdft

**Trainable quantum-circuit transforms for image compression and completion, in JAX.**

[![PyPI](https://img.shields.io/pypi/v/pdft)](https://pypi.org/project/pdft/)
[![CI](https://github.com/zazabap/pdft/actions/workflows/ci.yml/badge.svg)](https://github.com/zazabap/pdft/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-zazabap.github.io%2Fpdft-blue.svg)](https://zazabap.github.io/pdft/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/zazabap/pdft/blob/main/LICENSE)

`pdft` writes a fast transform, such as the quantum Fourier transform, as a
circuit of small unitary gates and trains those gates on data. The trained
transform needs fewer coefficients to represent an image, or recovers the image
from a fraction of its pixels, and keeps the circuit's structure and small
number of parameters.

The package is a Python port of
[ParametricDFT.jl](https://github.com/nzy1997/ParametricDFT.jl), tested against
reference outputs of the Julia code, and accompanies [three papers](#papers).

## Features

| | |
|---|---|
| **Circuit bases** | QFT, entangled QFT, TEBD, MERA, Rich, RealRich and DCT-IV, each also usable block by block; DCT-IV variants that train fewer gates, up to 20 times faster on a GPU* |
| **Training** | Riemannian gradient descent and Adam on the gates' unitary manifolds, phase-only training, and closed-form updates without gradient steps* |
| **Tasks** | Top-k image compression and completion from observed pixels, for greyscale and colour* images |
| **Analysis** | Coherence with the pixel basis, with a check before training that it stays minimal |
| **Visualization** | Circuit diagrams and loss curves; basis atoms and operator matrices* |

\* On `main`, not yet in the 0.4.0 release.

## Installation

```bash
pip install pdft
```

Python 3.11 or later is required. The extras `pdft[gpu]` and `pdft[plot]` add a
CUDA 12 build of JAX and matplotlib. To install the development version:

```bash
pip install git+https://github.com/zazabap/pdft.git
```

## Quick start

Train a basis on a set of images, then compress one of them:

```python
import numpy as np
import pdft
from pdft.circuit import bit_reverse
from pdft.tasks import compress, recover

images = np.random.default_rng(0).random((16, 64, 64))  # replace with your own images
data = bit_reverse(images)                              # the pixel order QFTBasis expects

basis = pdft.QFTBasis(m=6, n=6)                         # for 2^6 x 2^6 images; starts as the DFT
result = pdft.train_basis_batched(
    basis, dataset=list(data), loss=pdft.MSELoss(k=410), epochs=20, batch_size=8
)

compressed = compress(result.basis, data[0], ratio=0.9)  # keep the largest 10% of the coefficients
restored = bit_reverse(recover(result.basis, compressed))
```

Fill in an image from 10% of its pixels:

```python
from pdft.tasks import complete

mask = np.random.default_rng(1).random((64, 64)) < 0.1   # True where a pixel is observed
filled = bit_reverse(complete(result.basis, data[0], bit_reverse(mask), k=61, steps=60))
```

Runnable demos are in [`examples/`](https://github.com/zazabap/pdft/tree/main/examples),
and the [example gallery](https://zazabap.github.io/pdft/auto_examples/index.html)
shows their figures.

Two things to know:

- Importing `pdft` turns on JAX's 64-bit mode for the whole process.
- Training buys sparsity, not speed: a `QFTBasis` transform takes 5 to 9 times
  as long as `jnp.fft.fft2` on a CPU.

## Documentation

- [User guide](https://zazabap.github.io/pdft/guide.html): training methods,
  colour images, the DCT-IV circuits, performance on a GPU and a CPU,
  coherence, plots, and parity with the Julia package
- [API reference](https://zazabap.github.io/pdft/api/index.html)

## Papers

- S. An, Z. Ni, H. Zhou, J.-G. Liu,
  [Fast Trainable Multilinear Bases for Image Compression](https://arxiv.org/abs/2608.00053), 2026.
- S. An, K. Slavakis,
  [Quantum-Inspired Trainable and Parameter-Efficient Tensor Networks for Image Inpainting](https://arxiv.org/abs/2609.17298), 2026.
- S. An, K. Slavakis,
  [Unfreezing Fast Transforms: Trainable Quantum Circuits for Tensor Completion](https://arxiv.org/abs/2612.23515), 2026.

If you use `pdft` in your research, please cite the relevant paper. To cite the
software itself, use
[`CITATION.cff`](https://github.com/zazabap/pdft/blob/main/CITATION.cff).

## Development

```bash
git clone https://github.com/zazabap/pdft.git
cd pdft
pip install -e ".[dev]"
pytest
ruff check src tests
```

Bug reports and questions are welcome on the
[issue tracker](https://github.com/zazabap/pdft/issues).

## License

MIT; see [LICENSE](https://github.com/zazabap/pdft/blob/main/LICENSE). `pdft` is
a derivative port of ParametricDFT.jl (Copyright © 2025 nzy1997, MIT).
