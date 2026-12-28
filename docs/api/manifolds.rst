Manifolds
=========

.. currentmodule:: pdft.manifolds

The manifold geometry used by the optimizers: projections, retractions and batched linear algebra over stacked gate tensors. :func:`classify_manifold` reads a tensor's manifold off its values: :class:`UnitaryManifold`, :class:`Unitary2qManifold` or :class:`PhaseManifold`. :class:`EuclideanManifold` is what the flat parameter views name. The two orthogonal manifolds are for callers that want an explicit ``O(d)`` constraint; nothing in the package selects them.

.. automodule:: pdft.manifolds
   :no-members:

.. rubric:: Contents

.. autosummary::
   :toctree: generated
   :nosignatures:

   AbstractRiemannianManifold
   UnitaryManifold
   PhaseManifold
   OrthogonalManifold
   Unitary2qManifold
   Orthogonal2qManifold
   EuclideanManifold
   classify_manifold
   group_by_manifold
   stack_tensors
   unstack_tensors
   batched_matmul
   batched_adjoint
   batched_inv
   is_unitary_2qubit
   is_unitary_general
