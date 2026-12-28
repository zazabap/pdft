Visualization
=============

.. currentmodule:: pdft.viz

Loss-curve plots, circuit schematics, 2-D basis-atom grids, and transform
operator heatmaps, for every basis, a blocked one included. The ``plot_*``
functions return the matplotlib figure and save it when ``output_path`` is given.
Requires the ``plot`` extra (``pip install "pdft[plot]"``).

.. automodule:: pdft.viz
   :no-members:

.. rubric:: Contents

.. autosummary::
   :toctree: generated
   :nosignatures:

   plot_training_loss
   plot_training_comparison
   save_training_plots
   plot_circuit
   plot_basis_atoms
   plot_operator
   TrainingHistory
   ema_smooth
