Welcome to ElasticaSCAM's documentation!
=========================================

ElasticaSCAM implements methods for detecting external contact applied to a Cosserat rod, built within `PyElastica <https://github.com/GazzolaLab/PyElastica>`_ syntax. The goal is to predict contact labels (contact/no-contact) at each element dynamically.

The project explores a range of approaches from simple physics-based baselines (threshold detection on strain/curvature, model-based residual detection) to classical supervised learning methods (per-segment classifiers) and more advanced sequence models (CNNs, LSTMs, Transformers) that capture spatial and temporal structure in contact patterns.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   guide/index
   api/index
   gallery/index
   examples/index

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

