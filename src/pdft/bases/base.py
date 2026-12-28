"""Backward-compatibility re-export facade for concrete circuit bases.

Each concrete circuit basis class now lives alongside its gate emitter under
:mod:`pdft.bases.circuit` (e.g. ``QFTBasis`` in ``pdft.bases.circuit.qft``).
New code should import from :mod:`pdft.bases` directly.
"""

from .circuit.dct4 import DCT4Basis
from .circuit.entangled_qft import EntangledQFTBasis
from .circuit.mera import MERABasis
from .circuit.qft import QFTBasis
from .circuit.tebd import TEBDBasis
from .core import AbstractSparseBasis, bases_allclose

__all__ = [
    "AbstractSparseBasis",
    "DCT4Basis",
    "EntangledQFTBasis",
    "MERABasis",
    "QFTBasis",
    "TEBDBasis",
    "bases_allclose",
]
