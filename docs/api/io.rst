Serialization
=============

.. currentmodule:: pdft.io

JSON serialization of a trained ``QFTBasis`` (the Julia package's schema, tensor order and hash, so a basis saved by Julia loads here). Any other basis is refused with a ``TypeError``; :func:`basis_hash` alone takes every basis. The file holds the tensors and not the arithmetic options of the basis's code, so a loaded basis has the default ones. Compression of an image in a basis, with its JSON form, is in :mod:`pdft.tasks`.

.. automodule:: pdft.io
   :no-members:

.. rubric:: Contents

.. autosummary::
   :toctree: generated
   :nosignatures:

   save_basis
   load_basis
   basis_to_dict
   dict_to_basis
   basis_hash
   format_float_julia_like
