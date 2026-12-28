"""pdft: Python port of ParametricDFT.jl (faithful JAX reference).

Importing this package enables JAX's x64 mode globally. This is required
to match Julia's ComplexF64 numerical behavior; without it, parity
tolerances are unreachable.

Also enables a persistent JAX compilation cache by default, so the
~20-second JIT-compile cost of the Adam step is paid once per basis
shape across all runs. Override the cache dir with JAX_COMPILATION_CACHE_DIR
or disable entirely by setting PDFT_DISABLE_COMPILE_CACHE=1. A cache dir
configured before the import (``jax.config.update("jax_compilation_cache_dir",
...)``) is kept; the default applies only when there is none.

Public API: import from subpackages directly, e.g.

    from pdft.bases import QFTBasis
    from pdft.training import train_basis, train_basis_batched, train_basis_steps, train_basis_exact
    from pdft.optimizers import RiemannianGD, RiemannianAdam
    from pdft.loss import L1Norm, MSELoss
    from pdft.io import save_basis, load_basis
    from pdft.tasks import compress, recover, complete, completion_loss
    from pdft.coherence import coherence, certify_flat_modulus

The names re-exported at the package root below are kept only for the
small set most commonly used in interactive sessions and notebooks.
"""

import os as _os
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _pkg_version
from pathlib import Path as _Path

import jax as _jax

_jax.config.update("jax_enable_x64", True)

if not _os.environ.get("PDFT_DISABLE_COMPILE_CACHE"):
    # A directory that is already configured is not replaced: the caller's
    # ``jax.config.update`` comes first, then the environment variable (which
    # JAX reads into its config itself), and only then the default.
    _configured = _jax.config.jax_compilation_cache_dir
    _cache_dir = _configured or _os.environ.get("JAX_COMPILATION_CACHE_DIR")
    if not _cache_dir:
        _xdg = _os.environ.get("XDG_CACHE_HOME") or str(_Path.home() / ".cache")
        _cache_dir = str(_Path(_xdg) / "pdft" / "jax-compile-cache")
    try:
        _Path(_cache_dir).mkdir(parents=True, exist_ok=True)
        if _cache_dir != _configured:
            _jax.config.update("jax_compilation_cache_dir", _cache_dir)
        _jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    except OSError:
        pass

try:
    __version__ = _pkg_version("pdft")
except _PackageNotFoundError:  # pragma: no cover
    __version__ = "0.4.0"
__upstream_ref__ = "nzy1997/ParametricDFT.jl@a201a27e47df2f0f3ab460f83d49b6e5f5d1e9ef"

# Slim public re-export hub: most-used names only. Anything else: import
# from the relevant subpackage directly.
from .bases import (
    AbstractSparseBasis,
    BlockedBasis,
    DCT4Basis,
    EntangledQFTBasis,
    MERABasis,
    QFTBasis,
    RealRichBasis,
    RichBasis,
    TEBDBasis,
    bases_allclose,
    freeze_as_blocked,
)
from .coherence import certify_flat_modulus, coherence
from .loss import AbstractLoss, L1Norm, MSELoss, loss_function
from .optimizers import RiemannianAdam, RiemannianGD, optimize
from .training import (
    TrainingResult,
    train_basis,
    train_basis_batched,
    train_basis_exact,
    train_basis_steps,
)

__all__ = [
    "AbstractLoss",
    "AbstractSparseBasis",
    "BlockedBasis",
    "DCT4Basis",
    "EntangledQFTBasis",
    "L1Norm",
    "MERABasis",
    "MSELoss",
    "QFTBasis",
    "RealRichBasis",
    "RichBasis",
    "RiemannianAdam",
    "RiemannianGD",
    "TEBDBasis",
    "TrainingResult",
    "__upstream_ref__",
    "__version__",
    "bases_allclose",
    "certify_flat_modulus",
    "coherence",
    "freeze_as_blocked",
    "loss_function",
    "optimize",
    "train_basis",
    "train_basis_batched",
    "train_basis_exact",
    "train_basis_steps",
]
