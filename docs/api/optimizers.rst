Optimizers
==========

.. currentmodule:: pdft.optimizers

Riemannian optimizers that keep each gate tensor on its manifold (unitary or phase, picked from the tensor's values; a basis whose tensors are all exactly real stays real under a real objective). Their update rules follow ParametricDFT.jl exactly; the package does not use optax. :func:`optimize` is the loop on one objective, which :func:`~pdft.training.train_basis` runs; the dataset trainers apply the same Adam update in a compiled step of their own, where a :class:`~pdft.bases.ParameterView` may name the manifold instead (on the flat phase views the update is plain Adam). ``AbstractRiemannianOptimizer`` is the union of the two optimizer classes, not a base class.

.. automodule:: pdft.optimizers
   :no-members:

.. rubric:: Contents

.. autosummary::
   :toctree: generated
   :nosignatures:

   RiemannianGD
   RiemannianAdam
   AbstractRiemannianOptimizer
   optimize
