Simple Threshold Detector
==========================

Overview
--------

The simple threshold detector is a physics-based baseline method for detecting external contact applied to a Cosserat rod. It uses a weighted sum of absolute feature values (such as curvature and strain) and compares this sum against an optimized threshold to classify each rod element as being in contact or not.

This detector serves as a baseline method that is simple, interpretable, and computationally efficient. It is particularly useful for:

- Establishing performance baselines for more complex methods
- Quick prototyping and initial experiments
- Understanding the relationship between physical features and contact events
- Applications where interpretability is important

Mathematical Framework
----------------------

Feature Preprocessing
~~~~~~~~~~~~~~~~~~~~~

The detector operates on preprocessed features. For input features :math:`X \in \mathbb{R}^{N \times F}` where :math:`N` is the number of samples and :math:`F` is the number of features:

1. **Absolute value transformation**: :math:`X_{\text{abs}} = |X|`
2. **MinMax scaling**: Features are normalized to :math:`[0, 1]` using MinMax scaling:

   .. math::
      X_{\text{scaled}} = \frac{X_{\text{abs}} - X_{\text{min}}}{X_{\text{max}} - X_{\text{min}}}

   where :math:`X_{\text{min}}` and :math:`X_{\text{max}}` are computed during the fit phase.

Weighted Sum Computation
~~~~~~~~~~~~~~~~~~~~~~~~

The detector computes a weighted sum of the preprocessed features:

.. math::
   s = \sum_{i=1}^{F} w_i \cdot X_{\text{scaled},i}

where :math:`w_i` are feature weights that sum to 1:

.. math::
   \sum_{i=1}^{F} w_i = 1, \quad w_i \geq 0

Contact Prediction
~~~~~~~~~~~~~~~~~~

Contact is predicted by comparing the weighted sum against a threshold:

.. math::
   \text{contact} = \begin{cases}
   \text{True} & \text{if } s > \theta \\
   \text{False} & \text{if } s \leq \theta
   \end{cases}

where :math:`\theta` is the threshold value.

Optimization
------------

During the ``fit`` phase, the detector optimizes both the feature weights :math:`w_i` and the threshold :math:`\theta` to maximize classification accuracy on the training data.

Objective Function
~~~~~~~~~~~~~~~~~~

The optimization minimizes the negative accuracy:

.. math::
   \min_{w, \theta} \quad 1 - \text{accuracy}(w, \theta)

where accuracy is computed as:

.. math::
   \text{accuracy} = \frac{1}{N} \sum_{n=1}^{N} \mathbb{1}[\hat{y}_n = y_n]

and :math:`\hat{y}_n` is the prediction for sample :math:`n` using weights :math:`w` and threshold :math:`\theta`.

Optimization Method
~~~~~~~~~~~~~~~~~~~

The optimization uses the SLSQP (Sequential Least Squares Programming) method from SciPy, which is well-suited for constrained optimization problems. The constraints ensure:

- Feature weights are bounded (typically in a reasonable range)
- The threshold is determined implicitly from the weighted sum distribution

After optimization, the threshold is set as:

.. math::
   \theta = \text{mean}(\text{weighted\_sum} - y)

where the mean is taken over all training samples.

Usage
-----

Basic Usage
~~~~~~~~~~~

The simplest way to use the threshold detector:

.. code-block:: python

   from rodscam.model.simple_threshold import Threshold
   import numpy as np

   # Initialize detector
   detector = Threshold(n_features=3)

   # Fit on training data
   X_train = np.array([[0.5, 0.3, 0.8], [0.2, 0.1, 0.3], ...])
   y_train = np.array([True, False, ...])
   detector.fit(X_train, y_train)

   # Predict on new data
   X_test = np.array([[0.6, 0.4, 0.9], [0.1, 0.2, 0.2], ...])
   predictions = detector.predict(X_test)

Custom Initialization
~~~~~~~~~~~~~~~~~~~~~

You can provide initial feature weights and threshold:

.. code-block:: python

   # Initialize with custom weights (will be normalized to sum to 1)
   initial_weights = np.array([0.5, 0.3, 0.2])
   detector = Threshold(
       n_features=3,
       feature_weights=initial_weights,
       threshold=0.5
   )

   # Fit and predict as before
   detector.fit(X_train, y_train)
   predictions = detector.predict(X_test)

Feature Extraction
~~~~~~~~~~~~~~~~~~

The threshold detector works with any feature representation. Common features for Cosserat rod contact detection include:

- **Curvature** (:math:`\kappa`): Local bending of the rod
- **Strain** (:math:`\sigma`): Local stretching/compression
- **Spatial derivatives**: Second derivatives (Hessian) of curvature and strain
- **Temporal derivatives**: Rate of change of features over time

Example feature extraction:

.. code-block:: python

   def extract_features(simulation_data):
       """Extract features from simulation data."""
       kappa = simulation_data.kappa  # Shape: (T, 3, n_voronoi)
       sigma = simulation_data.sigma  # Shape: (T, 3, n_voronoi)
       
       # Reshape to (T * n_elements, 3)
       kappa_features = kappa.transpose(0, 2, 1).reshape(-1, 3)
       sigma_features = sigma.transpose(0, 2, 1).reshape(-1, 3)
       
       # Combine features
       features = np.concatenate([kappa_features, sigma_features], axis=1)
       return features

Key Parameters
--------------

- **n_features** (int): Number of input features. Must match the number of columns in your feature matrix.

- **feature_weights** (NDArray, optional): Initial feature weights. If not provided, uniform weights are used (all features weighted equally). The weights are automatically normalized to sum to 1.

- **threshold** (float, optional): Initial threshold value. Default is 0.0. This value will be optimized during fitting.

Workflow
--------

The typical workflow for using the threshold detector:

1. **Prepare data**: Extract features from simulation data and create labels (contact/no-contact)

2. **Initialize detector**: Create a ``Threshold`` instance with the correct number of features

3. **Fit the model**: Call ``fit(X_train, y_train)`` to optimize weights and threshold

4. **Evaluate**: Use ``predict(X_test)`` to make predictions on new data

5. **Analyze results**: Compare predictions with ground truth labels to assess performance

Example: Complete Workflow
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rodscam.model.simple_threshold import Threshold
   from rodscam.io.dataset import Dataset
   import numpy as np

   # Load dataset
   dataset = Dataset(['data1.npz', 'data2.npz'])
   
   # Extract features (example function)
   def feature_extractor(data):
       kappa = data.kappa
       sigma = data.sigma
       # ... feature extraction logic ...
       return features
   
   # Prepare training data
   X_train, y_train = dataset.draw(n_samples=1000, feature_extractor=feature_extractor)
   
   # Initialize and fit detector
   n_features = X_train.shape[1]
   detector = Threshold(n_features=n_features)
   detector.fit(X_train, y_train)
   
   # Prepare test data
   X_test, y_test = dataset.draw(n_samples=200, feature_extractor=feature_extractor)
   
   # Make predictions
   y_pred = detector.predict(X_test)
   
   # Evaluate accuracy
   accuracy = np.mean(y_pred == y_test)
   print(f"Accuracy: {accuracy:.4f}")

Advantages and Limitations
--------------------------

Advantages
~~~~~~~~~~

- **Simplicity**: Easy to understand and implement
- **Interpretability**: Feature weights provide insight into which features are most important
- **Speed**: Very fast training and prediction
- **Baseline**: Useful as a baseline for comparing more complex methods
- **No hyperparameter tuning**: Minimal configuration required

Limitations
~~~~~~~~~~~

- **Linear decision boundary**: Assumes a linear relationship between features and contact
- **No temporal modeling**: Does not capture temporal dependencies in sequences
- **No spatial modeling**: Does not explicitly model spatial relationships between rod elements
- **Limited expressiveness**: May not capture complex contact patterns
- **Feature engineering**: Performance heavily depends on quality of input features

When to Use
-----------

Use the simple threshold detector when:

- You need a quick baseline for comparison
- Interpretability is important
- Computational resources are limited
- Features are well-engineered and linearly separable
- You want to understand which features are most important for contact detection

Consider more advanced methods (ML classifiers, sequence models, etc.) when:

- You need higher accuracy
- Contact patterns are complex and non-linear
- Temporal or spatial structure is important
- You have large amounts of training data

Implementation Details
----------------------

Internal Methods
~~~~~~~~~~~~~~~~

- ``_preprocess(X, rescale=False)``: Preprocesses features by taking absolute values and applying MinMax scaling. If ``rescale=True``, fits the scaler on the data.

- ``_predict(preprocessed_X, weights, threshold)``: Internal prediction method that computes weighted sum and compares against threshold.

The public API consists of:

- ``fit(X, y)``: Optimizes feature weights and threshold
- ``predict(X)``: Makes predictions on new data
- ``get_params()`` / ``set_params()``: Standard scikit-learn interface for parameter management

Optimization Notes
~~~~~~~~~~~~~~~~~~

- The optimization may not always converge. Check the optimization result if needed.
- Feature weights are constrained to reasonable bounds during optimization.
- The threshold is computed after optimization based on the distribution of weighted sums.
- MinMax scaling ensures all features are on the same scale, which is important for the weighted sum approach.

