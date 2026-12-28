Losses
======

.. currentmodule:: pdft.loss

Sparsity objectives minimized during training: :class:`L1Norm`, the sum of the coefficients' magnitudes, and :class:`MSELoss`, the squared error of rebuilding an image from its ``k`` largest coefficients (:func:`topk_truncate`). :func:`loss_function` is the loss of one image under a circuit; :func:`basis_loss` and :func:`mean_loss` wrap it as the functions of the tensors that a trainer differentiates.

.. automodule:: pdft.loss
   :no-members:

.. rubric:: Contents

.. autosummary::
   :toctree: generated
   :nosignatures:

   L1Norm
   MSELoss
   AbstractLoss
   loss_function
   basis_loss
   mean_loss
   topk_truncate
