# CLAUDE.md

Project-specific guidance for Claude Code working in this repo. Read this before making non-trivial changes — several conventions are *not* discoverable from the code without painful debugging, and at least one is documented here only because the original Python port spent hours rediscovering it.

## What this is

`pdft` is an independent JAX scientific-computing library for trainable quantum-circuit transforms, originally ported from [ParametricDFT.jl](https://github.com/nzy1997/ParametricDFT.jl).

- **Correctness and parity policy:** Existing Julia goldens (`reference/goldens/`) and cross-language JSON interop for `QFTBasis` stay pinned so core transforms, losses, manifold ops, and single-target optimization remain numerically verified. Beyond those pinned contracts, when a design choice is unrelated to numerical correctness (e.g. JAX-native memory order, persistent Adam moments across batches, GPU-friendly arithmetic, new bases, tasks, or visualization), prefer clean, idiomatic JAX scientific computing rather than copying upstream Julia quirks — and document any divergence explicitly below.
- Upstream has four bases: QFT, EntangledQFT, TEBD and MERA. `RichBasis`, `RealRichBasis`, `DCT4Basis` (including `fan_merged` and `"fixed_fan"`), `BlockedBasis`, the `"u4"` parametrizations, `freeze_as_blocked`, `pdft.coherence`, `pdft.color`, `train_basis_exact`, and the upgraded `pdft.viz` exist only here; their property tests are the specification.
- Image completion (`pdft.tasks.completion`, `train_basis_steps`, the parameter views, the flat manifold) is not in upstream either. Its reference is the inpainting paper's own code (arXiv:2609.17298, the private `pdft-completion` repository): `reference/completion/golden.npz` is a run of it and `tests/parity/test_completion.py` holds the package to that run (§14).
- Upstream is pinned to `nzy1997/ParametricDFT.jl@a201a27e47df2f0f3ab460f83d49b6e5f5d1e9ef`. The pin lives in two places that must stay in sync: `reference/julia/generate_goldens.jl` (`UPSTREAM_SHA`) and `src/pdft/__init__.py` (`__upstream_ref__`).

## Critical conventions (do not break)

These are the non-obvious invariants that keep the numerical core, gradients, and pinned goldens sound.

### 1. Wirtinger gradient conjugation

**JAX and Julia's Zygote return conjugate gradients** for real-valued functions of complex inputs: `jax.grad` gives `∂f/∂x − i ∂f/∂y` (twice `∂f/∂z`; for `|z|²` at `1+2i` it returns `2−4i`), Zygote gives `∂f/∂x + i ∂f/∂y` (twice `∂f/∂z̄`, the direction of steepest ascent). `optimize()` in `src/pdft/optimizers/loop.py` conjugates `raw_grads` immediately after `grad_fn(...)`:

```python
raw_grads = grad_fn(state.current_tensors)
raw_grads = [jnp.conj(g) for g in raw_grads]   # MUST stay
```

Without this line, GD trajectories drift ~10% over 50 steps and Adam outright diverges. The fused batched step in `training/adam_step.py` applies the same conjugation right after its own `value_and_grad`. Those are the only two places a gradient is turned into an optimizer's update (the trainers and `fit_to_dct` hand their gradient function to `optimize`). The exact trainer's gradient oracle in tests (§15) also conjugates `jax.grad` of a block's objective to get each gate's environment. Any new optimizer or training step must do the same, or define a custom JAX `vjp` matching this convention.

### 2. Yao little-endian qubit ordering

`pic.reshape((2,)*(m+n))` gives axes in big-endian bit order, while Yao treats qubit 1 as the LSB. `circuit.apply._axis_of_qubit` (re-exported via `circuit.builder`) reverses the qubit-to-axis mapping within each register:

```python
if 1 <= q <= m:
    return m - q                # axis 0 ↔ qubit m, axis m-1 ↔ qubit 1
if m + 1 <= q <= m + n:
    return m + (m + n - q)      # axis m ↔ qubit m+n, axis m+n-1 ↔ qubit m+1
raise ValueError(...)
```

The applier (`_walk`) reads every gate's axes through it, forward and inverse. Four other places assume the same layout without calling it and must change with it: `BlockCode` (which axes index the blocks), `freeze_as_blocked` (which qubits index the blocks), `bit_reverse`, and the DCT-IV emitter's `Q()`. Don't undo this without first making the `ft_mat` parity tests fail in a controlled way.

### 3. Compact 2×2 CP tensor representation & gate kinds

`GATE_KINDS` (`circuit/gates.py`) holds five gate kinds:
- `"H"`: 1-qubit `(2, 2)` gate (`U(2)` / `O(2)`).
- `"CP"`: compact 2×2 diagonal controlled-phase form `controlled_phase_diag(φ) = [[1, 1], [1, exp(iφ)]]` (`U(1)^4`). The applier broadcasts it onto control and target axes and multiplies, transposing when control sits on the higher axis. Never substitute a 4×4 matrix for `"CP"` — Julia goldens and phase views assume the compact form.
- `"U4"`: dense 2-qubit `(2, 2, 2, 2)` gate (`U(4)` / `O(4)`): used by `RichBasis`, `RealRichBasis`, `DCT4Basis("o4" | "controlled")`, and `"u4"` `TEBD` / `MERA`.
- `"CRY"`: 2-qubit controlled rotation storing only its `(2, 2)` target block (`DCT4Basis("controlled" | "fixed_fan")`).
- `"CX"`: parameter-free CNOT (`slot = None`, no stored tensor) used by `DCT4Basis("fixed_fan")`; consecutive same-control `"CX"` gates commute and fuse into one conditional `jnp.flip` pass (`_flush_cx_fan`).

### 4. Hadamard-first tensor sort

`circuit.program.compile_program` puts Hadamards first and all other parameterized gates after in emission order (`_hadamard_first_perm`), matching Julia's `sortperm(tn.tensors, by=x -> !(x ≈ mat(H)))`. A basis stores its tensors in that order; `Program` keeps steps in execution order and `Program.slot` maps each step to its stored tensor (`None` for parameter-free `"CX"` steps), while `Program.sorted_steps` gives `(kind, qubits)` per stored tensor. **JSON serialization assumes this order**; cross-language interop breaks if you change it.

### 5. JAX x64 mode at import time

`src/pdft/__init__.py` calls `jax.config.update("jax_enable_x64", True)` before any other import. `tests/conftest.py` does the same. Without x64, JAX defaults to complex64 / float32 and parity tolerances become unreachable. Any new test file that uses `jax.numpy` directly without importing `pdft` first must include the same call (or import `pdft`).

### 6. Column-major iteration for cross-language hashes & compression

`io.serialize.basis_hash`, `io.serialize.basis_to_dict`, and `tasks.compression` use **Julia 1-based column-major** flat indices. NumPy is row-major by default: use `array.flatten(order="F")` or `np.unravel_index(..., order="F")`. Never use plain `array.flatten()` for serialization.

### 7. Julia-compatible float formatting

Python's `repr(5e-7)` gives `"5e-07"`; Julia's `string(5e-7)` gives `"5.0e-7"`. `io.serialize.format_float_julia_like` post-processes `repr()` to match Julia. Use it for any value participating in a cross-language hash (`basis_hash`).

### 8. L1-cusp horizon for trajectory parity

GD on L1 loss agrees with Julia to about `1e-14` for ~50 steps (`tests/parity` asserts `atol=1e-10`) and stays within `atol=1e-3` over 200 steps (under JAX 0.12+, `test_long_run.py` lands ~`1.1e-4` from Julia). Beyond ~50 steps, FP accumulation pushes Python and Julia across non-smooth L1 cusps at slightly different Armijo step sizes; both reach the same basin. Don't tighten `tests/parity/test_long_run.py` back to `atol=1e-10` over 200 steps.

### 9. Legacy value-based phase extractors vs `Program` queries

`get_*_gate_indices` (`select_last_n_cp_indices`) classifies 2×2 unit-modulus tensors (`atol=0.15`) and returns the last `n_gates` matches, kept for upstream compatibility. New code should never use them — query `basis.program` directly (§12): e.g. `tensor_indices(kind="CP", register="both")` or `program_of(basis)` for a `BlockedBasis`. The remaining value-based classifier is `manifolds.classify_manifold`, which tests assert agrees with the gate kind at every basis's initial tensors.

### 10. One applier, and every basis keeps its program

Every circuit reaches an image through one jitted applier (`circuit/apply.py`): a family emits a gate list (`<family>_gates`), `compile_program` builds a hashable `Program` plus stored tensors, and `CircuitCode(program, inverse, slices, merge_diagonals, slices_u4, merge_ladders)` applies it gate-by-gate via `_run = jax.jit(_walk, static_argnames=("code", "lead"))`. `CircuitCode` hashes by its fields, so bases with the same program and arithmetic share one compiled executable and equal pytree structures. The entry points are `apply_circuit` / `contract_circuit` (single image; §13), `apply_program` (batch axes, precision from image), and `BlockCode` (tiles an inner code for `BlockedBasis`).

`CircuitBasis` (`bases/core.py`) stores `program` next to `tensors` and derives `code`, `inv_code`, transforms, parameter count, and pytree registration for every family. A `code` passed to a constructor defines the circuit; passing `code=` (or `inv_code=`) alone derives the opposite-direction counterpart automatically. Do not add a second applier, a per-family `forward_transform`, a per-family pytree registration, or tensor-value gate recovery: read `basis.program`.

`CircuitCode` has **four arithmetic options** — all compute the same mathematical operator up to rounding, and all live on `CircuitCode` and `_walk` alone (do not duplicate option defaults elsewhere):
- **`slices=True` (default on)**: applies 1-qubit gates and the rotated half of `CRY` via explicit axis slicing instead of `tensordot`.
- **`merge_diagonals=True` (default on)**: folds each consecutive run of `CP` gates into one diagonal over its active wires (`2w - 1` passes instead of `w(w+1)/2` on a QFT register; 11–16× faster on GPU).
- **`slices_u4=False` (opt-in, GPU-oriented)**: applies dense `U4` gates from the four slices of their two axes instead of `tensordot` (2.6–5× faster warm forward/grad on GPU at higher cold compile cost; slower on CPU).
- **`merge_ladders=False` (opt-in)**: folds consecutive `H` / `CRY` runs sharing a target wire (e.g. `DCT4Basis("controlled" | "fixed_fan")`) into one batched `(2, 2)` matrix field per control setting before touching the image once.

Consecutive same-control `"CX"` gates always fuse automatically in `_flush_cx_fan` (`DCT4Basis(parametrization="fixed_fan", fan_merged=True)` + `merge_ladders=True` is ~20× faster than default `DCT4Basis("o4")` on GPU).

With all four options off, `_walk` uses `tensordot(..., precision="highest")` (matching 0.3.0 bit-for-bit on CPU; on GPU in single precision, `precision="highest"` intentionally avoids TF32's `1e-3` error). A basis meant to stay real (e.g. `RealRichBasis`, `DCT4Basis`) must have exact zero imaginary parts in its initial tensors so optimizers do not amplify `1e-16` rounding noise.

### 11. `QFTBasis` is the DFT of the bit-reversed image, with `e^{+2 pi i kx/N}`

At its initial tensors:

```python
QFTBasis(m, n).forward_transform(bit_reverse(x)) == np.fft.ifft2(x, norm="ortho")
```

where `circuit.bit_reverse` reverses row and column bit order (`Pi x Pi`, an involution). Neither the inverse-DFT sign nor the bit-reversed frame may be "fixed" in `QFTBasis`: the Julia goldens encode both. Apply `bit_reverse` at the boundary for pixel-space masks or figures; `tests/circuit/test_bit_reverse.py` pins the identity.

### 12. Model variants are views of a basis, not new representations

A model that trains part of a circuit or re-parametrizes gates is expressed over the existing basis:
- **Freeze by gate kind or register:** `basis.program.tensor_indices(kind="H")` (also `register="row" | "column" | "both"`), or `program_of(basis)` for `BlockedBasis`.
- **Phase views:** `cp_phases` / `with_cp_phases`, `cp_diagonals` / `with_cp_diagonals`, wrapped in `ParameterView` (`tensors_view`, `cp_phases_view`, `cp_diagonals_view`, lowercase to avoid case-insensitive filesystem collisions in docs). Flat views train on `EuclideanManifold` using the package's single Adam update (`optimizers/adam.py::_adam_update`).
- **Coherence:** `coherence.certify_flat_modulus` checks `mu == 1` structurally from `basis.program` (every trainable tensor is `"CP"`, at most one non-diagonal gate per wire). Note that in `"cp"` `TEBDBasis` / `MERABasis` and default `"back"` `EntangledQFTBasis`, every `CP` gate sits after every Hadamard and is therefore dead under magnitude-only losses (`L1Norm`, `MSELoss`, `complete`).

Do not add a second parameter representation or a separate "plain Adam" update function.

### 13. Two ways a transform reaches its circuit, on purpose

`apply_circuit` checks `(2**m, 2**n)` and casts to `complex128`. `contract_circuit` does neither and promotes according to inputs.
- `QFT`, `EntangledQFT`, `TEBD`, `MERA`, `DCT4` transforms use `apply_circuit`.
- `Rich`, `RealRich`, `Blocked` transforms, and `loss_function`, use `contract_circuit` (staying single precision when both tensors and images are single precision).
- `train_basis_batched` casts images to `complex128`; `RiemannianGD` preserves tensor dtype; `RiemannianAdam` returns `complex128` for updated tensors; `train_basis_exact` honours its `precision="double" | "single"` argument and returns tensors in their input dtype (§15). `tests/bases/test_contracts.py` pins these rules.

### 14. Tasks work in the basis's own frame, and the step trainer owns the mask

Tasks (`pdft/tasks/`) reach circuits only through `forward_transform` / `inverse_transform`:
- **Frame:** tasks operate in the basis's own frame; callers apply `bit_reverse` for QFT-topology bases (never put `bit_reverse` inside a task — `DCT4Basis` and `BlockedBasis` lose several dB if bit-reversed).
- **Masks belong to `train_basis_steps`:** draws batch (`choice` without replacement) then masks (`random(batch.shape[:1] + batch.shape[-2:]) < rate`) from one `np.random.default_rng(seed)` to match the completion paper's RNG order; delegates below the loop to `training/adam_step.py`.
- **Channel planes (`pdft.color`):** colour images are `(C, H, W)` stacks (`ColorSpace.to_planes`; `YCBCR`, `klt`). `_map_planes` vmaps transforms across channels; top-k acts jointly across all planes; masks are shared across channels; compression schema 1.1 adds `original_channels` while 1-plane greyscale stays schema 1.0 byte-for-byte.
- **Tie band:** `topk_truncate(x, k, rtol=...)` settles ties within relative band `rtol` by C (row-major) position (`complete` passes `sqrt(eps)`); `rtol=0` compares magnitudes exactly (see intentional divergences below).
- **Optimization barrier:** `complete` wraps `jnp.real(jax.lax.optimization_barrier(z))`. Without the barrier, JAX 0.11+ XLA back-propagates real/imag extraction through complex gates causing exponential compile times (104 s vs 0.1 s at 16×16). Any jitted `jnp.real`/`jnp.imag` on a transform output needs the same barrier.

### 15. The exact trainer is not an optimizer

`train_basis_exact` (`training/exact.py`) performs exact block-coordinate descent on the `MSELoss` sparsity objective for separable circuits (`QFT`, `Rich`, `RealRich`, `DCT4`, `TEBD`, `MERA`; refuses `EntangledQFT` with `ValueError` and `BlockedBasis` with `TypeError`). It alternates top-k codes `H_k(U x)` with closed-form gate updates (unit-modulus phases for `"CP"`, nearest polar factor for unitary gates) using the single applier on a swept matrix `W = G_j^H .. G_S^H M R^H`.

To avoid `O(#gates)` XLA compilations (PR #99), `_visit` maintains `W` in a running basis permutation `Pi W Pi^T` placing the active gate on canonical leading qubits `(width,)` or `(width, width - 1)` (row) and `(2*width,)` or `(2*width, 2*width - 1)` (column). Switching gates applies only the relative permutation `rel = cur_inv[target]` (no scatter-back), and every gate kind reuses one compiled canonical two-step `Program` (`O(1)` compiles per gate kind per block width). Partial traces extract the leading diagonal via `jnp.diagonal` before casting to `complex128` so `precision="single"` never allocates a full double-precision copy of `W`. Real bases on real images stay strictly real. Do not add a step size, schedule, or mask to `train_basis_exact`.

## Intentional divergences from ParametricDFT.jl

Recorded explicitly so future contributors do not "fix" them back into upstream quirks:

1. **Row-major tie-breaking in `topk_truncate` (`src/pdft/loss.py`):** `topk_truncate` flattens in C (row-major) order, whereas upstream `src/loss.jl:53` loops column-major. Both keep exact top-`k` magnitudes with identical loss; tie order differs only at exact ties, and row-major is native to NumPy/JAX. (Serialization and compression indices in `io/serialize.py` and `tasks/compression.py` remain column-major for JSON interop, §6.)
2. **Persistent Adam moments across batches (`src/pdft/training/adam_step.py`):** `train_basis_batched` (and `train_basis_steps`) persist Adam's `(m, v)` buffers across batches throughout the run. Upstream `src/training.jl:188-191` constructs a fresh `RiemannianAdam` per batch and re-zeros moments each step. Persistent moments are the mathematically standard and stronger optimizer.
3. **Default `CircuitCode` arithmetic (`slices=True`, `merge_diagonals=True`) and `precision="highest"` on GPU:** introduced in 0.4.0 for 11–16× GPU speedup and to eliminate TF32 single-precision drift; results differ from 0.3.0 / contraction arithmetic only by floating-point rounding.
4. **Exact real storage for `DCT4Basis`:** its sign gate is stored strictly real (`-1.0`, not `exp(i*pi)` with `1.2e-16j`) so real inputs keep real tensors without optimizer amplification of imaginary rounding noise.

## Repo layout

```
src/pdft/
├── __init__.py             x64 init, persistent compile cache, dynamic __version__, slim root exports
├── manifolds.py            UnitaryManifold, PhaseManifold, Orthogonal*, EuclideanManifold, batched ops
├── loss.py                 L1Norm, MSELoss, topk_truncate (optional tie band), loss_function, mean_loss
├── color.py                ColorSpace, YCBCR, klt (channel-plane stacks for colour tasks)
├── coherence.py            Mutual coherence and flat-modulus certificate
├── profiling.py            Cross-cutting profiling helpers
├── circuit/
│   ├── gates.py            Gate, GATE_KINDS, gate constructors (H, CP, U4, CRY, CX), phase helpers
│   ├── program.py          Program, compile_program, Hadamard-first sort, tensor_indices
│   ├── apply.py            _axis_of_qubit, _walk, _run, CircuitCode, apply_program, contract/apply_circuit, bit_reverse
│   └── builder.py          Back-compat facade re-exporting gates + program + apply
├── bases/
│   ├── core.py             CircuitBasis, BasisTransforms, AbstractSparseBasis, bases_allclose, with_tensors, ParameterViews
│   ├── block.py            BlockedBasis, BlockCode
│   ├── fit.py              fit_to_dct warm-start utility
│   ├── base.py             Thin back-compat facade re-exporting circuit basis classes
│   └── circuit/            One module per family: qft, entangled_qft, tebd, mera, dct4, rich, real_rich + _shared, freeze
├── optimizers/             core, gd (RiemannianGD + Armijo), adam (RiemannianAdam + _adam_update), loop
├── training/               _validation, schedules, single (train_basis), batched (train_basis_batched), steps (train_basis_steps), adam_step, exact (train_basis_exact), eval_loop, result
├── tasks/                  compression (schema 1.0/1.1 JSON), completion (complete, completion_loss)
├── io/                     serialize (QFTBasis JSON & basis_hash)
└── viz/                    loss (curves), circuit (schematics), basis (atoms & operator matrices), _figure (import guard + save)

reference/julia/            Julia harness — needed only to regenerate goldens
reference/goldens/          Committed .npz + .json files (<200 KB total)
reference/completion/       Completion golden and generator script from the inpainting paper
examples/                   4 runnable gallery demos (basis_demo, completion_demo, mera_demo, optimizer_benchmark)
tests/                      pytest; mirrors src/pdft/ layout
docs/                       Sphinx site (conf.py, index.md, guide.md, api/*.rst, paper.md); deployed to GitHub Pages
```

Benchmarks live in a separate repo: https://github.com/zazabap/pdft-benchmarks.

`AbstractRiemannianOptimizer` is `RiemannianGD | RiemannianAdam` — a structural union, not a Protocol. Adding a third optimizer means extending that union, adding an `isinstance` branch in `optimize()`, and teaching `training/batched.py` about it.

Basis pytrees have `tensors` as leaves and all structural metadata (`m`, `n`, `program`, `code`, `inv_code`, counts) as aux data (`inv_tensors` is never stored separately; inverse applies `conj(tensors)` through `inv_code`). Use `bases.with_tensors(basis, tensors)` to swap tensors — never re-derive via `tree_flatten`/`tree_unflatten`.

## Dev workflow

```bash
# Install (Python 3.12+)
pip install -e ".[dev]"

# Run tests
pytest                                    # full suite
pytest --cov=pdft --cov-fail-under=90     # CI gate
pytest tests/parity                       # Julia + completion parity tests

# Lint & format
ruff check src tests                      # CI gate
ruff format <the files you touched>       # CI does not run it; leave untouched legacy test files alone

# Run all 4 examples
python examples/basis_demo.py
python examples/optimizer_benchmark.py
python examples/mera_demo.py
python examples/completion_demo.py

# Build docs (Sphinx + sphinx-book-theme; same -W command CI runs)
pip install -e ".[docs]"
make docs                                 # -> docs/_build/html

# Regenerate Julia goldens (requires Julia 1.10+)
make goldens
```

After regenerating goldens, update `__upstream_ref__` in `src/pdft/__init__.py` to match `manifest.json`'s `upstream_sha`.

## Tests and parity

Three layers:
1. **Parity tests** (`tests/parity/test_*.py`, plus `tests/bases/test_phase_extraction.py`) — check core Julia goldens (`reference/goldens/`) and the completion paper golden (`reference/completion/golden.npz`).
2. **Property tests** (`tests/test_<module>.py`, `tests/<subpackage>/`) — math invariants (unitarity, round-trip, monotone descent, einsum oracle in `tests/circuit/test_applier.py`, basis contract registry `BASES` in `tests/helpers.py`, exact-trainer gradient oracle in `tests/training/test_exact.py`). Add any new basis family to `BASES` in `tests/helpers.py`.
3. **Smoke / integration** (`tests/test_smoke.py`, `tests/training/test_integration.py`, `tests/test_docs_api_pages.py`).

Coverage gate is `--cov-fail-under=90` (currently ~99%).

## Known defects

Left intentionally (tracked in #101 where actionable):
- JSON serialization (`basis_to_dict`, `save_basis`) supports `QFTBasis` only (raises `TypeError` for others) and persists only `m`, `n`, and complex128 tensors (dropping `CircuitCode` arithmetic options). `basis_hash` hashes any basis under the `QFTBasis` label for `compress`/`recover`.
- `classify_manifold` checks `jnp.allclose(T T†, I, atol=1e-6, rtol=0.0)` entry-wise (upstream checks Frobenius norm); flat views (`cp_phases_view`, `cp_diagonals_view`) specify `EuclideanManifold` directly.
- On GPU, `RiemannianGD` keeps single-precision tensors in `complex64` (TF32 projections/retractions drift ~`2e-3` from unitary over 5 steps unless `jax.default_matmul_precision("highest")` is set). `is_unitary_general` uses `precision="highest"`, so classification itself works on GPU.
- `topk_truncate(..., rtol > 0)` uses a float band that rounds integers above `2**53`; `rtol=0` compares exact values.
- Under `RiemannianGD` and eager `optimize(RiemannianAdam(...))`, a frozen phase tensor can drift by 1 ulp (`1e-16`); under the fused `adam_stepper` (`train_basis_batched`, `train_basis_steps`) it is bit-identical.
- `pdft.coherence` at the package root shadows the submodule (`from pdft.coherence import ...` works; `import pdft.coherence as c` binds the function).
- `dataclasses.replace(basis, code=...)` keeps the old `inv_code` and raises `TypeError` on `EntangledQFTBasis`, `TEBDBasis`, `MERABasis`; rebuild via the constructor's `code=` parameter.
- `train_basis_exact` uses `MSELoss`'s tie-less top-k (§14), so real images at the Fourier start can diverge ~`1e-3` between CPU/GPU or double/single across 20 sweeps; complex images agree to rounding.

## CI gotchas

- Ruff is strict (`E4`, `E7`, `E9`, `F`, `I`, `UP`, `C4`). `--fix` cleans unused/unsorted imports; `F841`, `E741`, `E731` need manual fixes.
- CI (`ci.yml`) tests Python 3.13 (`requires-python = ">=3.12"`) with `timeout-minutes: 20` and `--cov-fail-under=90`.
- `publish.yml` runs the full lint + pytest gate (`test` job) before building and publishing sdist + wheel on `v*.*.*` tags; sdist is restricted via `[tool.hatch.build.targets.sdist]` so `.claude/`, `.github/`, and `reference/` are excluded.
- `docs.yml` builds with `make docs` (`sphinx-build -W`, executing all `examples/*.py` via sphinx-gallery) and deploys `main` to GitHub Pages (`https://zazabap.github.io/pdft/`).
- Watch CI job durations as well as green checks — a jump from ~5 min to 20+ min usually signals an XLA compile-time regression (like the real-part barrier in §14).

## What NOT to do

- **Don't add `optax`**. The Riemannian optimizer logic is compact, hand-rolled, and directly verified.
- **Don't bring back a whole-circuit einsum in `src/`**. Circuits run gate-by-gate (einsum remains only as the oracle in `tests/circuit/test_applier.py`).
- **Don't add explicit JIT to `train_basis`**. Leave JIT boundaries on inner kernels where static-vs-leaf separation is explicit.
- **Don't introduce backwards-compat shims** for the JSON schema; bump schema version cleanly if needed.
- **Don't add ML scaffolding** (no DataLoader / Trainer classes / Lightning). All four trainers are plain functions.
- **Don't add a second "plain Adam" or a second per-task training loop**. Use `ParameterView` + `train_basis_steps`.
- **Don't jit `jnp.real` or `jnp.imag` of a transform's output without `jax.lax.optimization_barrier`** (§14).
- **Don't run examples in `ci.yml`**; `docs.yml` executes them via sphinx-gallery under `-W`.

## When making changes

1. Make the change.
2. Run `ruff check src tests` and `ruff format` on the files you touched.
3. Run `pytest --cov=pdft --cov-fail-under=90`.
4. If you touched a circuit, basis, optimizer, or io module: run `tests/parity` and verify both double and single precision (§13).
5. Push and watch GitHub Actions (`CI/test` + `Docs/build`) before merging.
