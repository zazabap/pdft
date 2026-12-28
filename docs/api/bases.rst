Bases
=====

.. currentmodule:: pdft.bases

Trainable sparsifying bases. Circuit bases (QFT, entangled QFT, TEBD, MERA, Rich, RealRich, DCT-IV) act on a whole ``2^m x 2^n`` image; :class:`BlockedBasis` tiles an inner basis over image blocks. Every circuit basis is a :class:`CircuitBasis`: a gate program and the tensors of its gates. :class:`TEBDBasis` and :class:`MERABasis` take ``parametrization="cp"`` or ``"u4"``; :class:`DCT4Basis` takes ``"o4"``, ``"controlled"`` or ``"fixed_fan"``, and ``fan_merged``. :func:`with_tensors` gives a copy of a basis holding other tensors, and a :class:`ParameterView` is what a trainer moves in their place. The ``*_code`` helpers return a family's applier and initial tensors; ``ft_mat`` and ``ift_mat`` apply one to an image.

.. automodule:: pdft.bases
   :no-members:

.. rubric:: Contents

.. autosummary::
   :toctree: generated
   :nosignatures:

   QFTBasis
   EntangledQFTBasis
   TEBDBasis
   MERABasis
   DCT4Basis
   RichBasis
   RealRichBasis
   BlockedBasis
   CircuitBasis
   AbstractSparseBasis
   freeze_as_blocked
   fit_to_dct
   bases_allclose
   program_of
   with_tensors
   cp_phases
   with_cp_phases
   cp_diagonals
   with_cp_diagonals
   ParameterView
   tensors_view
   cp_phases_view
   cp_diagonals_view
   qft_code
   entangled_qft_code
   tebd_code
   mera_code
   dct4_code
   ft_mat
   ift_mat
