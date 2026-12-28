"""The circuit families: one module each, with its gate emitter and basis class.

``<family>_gates(m, n, ...)`` emits the gate list the corresponding ``*Basis``
class compiles; ``<family>_code`` is upstream's older entry point returning the
applier and initial tensors of the same gates.
"""

from .dct4 import DCT4Basis, dct4_code, dct4_ft_mat, dct4_gates, dct4_ift_mat
from .entangled_qft import EntangledQFTBasis, entangled_qft_code, entangled_qft_gates
from .freeze import freeze_as_blocked
from .mera import MERABasis, mera_code, mera_gates
from .qft import QFTBasis, ft_mat, ift_mat, qft_code, qft_gates
from .real_rich import RealRichBasis, real_rich_gates
from .rich import RichBasis, rich_gates
from .tebd import TEBDBasis, tebd_code, tebd_gates

__all__ = [
    "DCT4Basis",
    "EntangledQFTBasis",
    "MERABasis",
    "QFTBasis",
    "RealRichBasis",
    "RichBasis",
    "TEBDBasis",
    "dct4_code",
    "dct4_ft_mat",
    "dct4_gates",
    "dct4_ift_mat",
    "entangled_qft_code",
    "entangled_qft_gates",
    "freeze_as_blocked",
    "ft_mat",
    "ift_mat",
    "mera_code",
    "mera_gates",
    "qft_code",
    "qft_gates",
    "real_rich_gates",
    "rich_gates",
    "tebd_code",
    "tebd_gates",
]
