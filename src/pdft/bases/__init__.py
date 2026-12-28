"""Sparse-basis subpackage.

Every name is importable from here. Where things live:

- ``bases.core`` — what every basis shares: CircuitBasis, the transforms,
  bases_allclose, with_tensors and the parameter views (ParameterView).
- ``bases.circuit`` — one module per circuit family with its gate emitter
  (``<family>_gates``) and concrete ``*Basis`` class; ``freeze_as_blocked``.
- ``bases.block`` — BlockedBasis, an inner basis tiled over image blocks.
- ``bases.fit`` — ``fit_to_dct`` warm-start fitting utility.
"""

from .block import BlockedBasis
from .circuit import (
    DCT4Basis,
    EntangledQFTBasis,
    MERABasis,
    QFTBasis,
    RealRichBasis,
    RichBasis,
    TEBDBasis,
    dct4_code,
    entangled_qft_code,
    freeze_as_blocked,
    ft_mat,
    ift_mat,
    mera_code,
    qft_code,
    tebd_code,
)
from .core import (
    AbstractSparseBasis,
    CircuitBasis,
    ParameterView,
    bases_allclose,
    cp_diagonals,
    cp_diagonals_view,
    cp_phases,
    cp_phases_view,
    program_of,
    tensors_view,
    with_cp_diagonals,
    with_cp_phases,
    with_tensors,
)
from .fit import fit_to_dct

__all__ = [
    "AbstractSparseBasis",
    "BlockedBasis",
    "CircuitBasis",
    "DCT4Basis",
    "EntangledQFTBasis",
    "MERABasis",
    "ParameterView",
    "QFTBasis",
    "RealRichBasis",
    "RichBasis",
    "TEBDBasis",
    "bases_allclose",
    "cp_diagonals",
    "cp_diagonals_view",
    "cp_phases",
    "cp_phases_view",
    "dct4_code",
    "entangled_qft_code",
    "fit_to_dct",
    "freeze_as_blocked",
    "ft_mat",
    "ift_mat",
    "mera_code",
    "program_of",
    "qft_code",
    "tebd_code",
    "tensors_view",
    "with_cp_diagonals",
    "with_cp_phases",
    "with_tensors",
]
