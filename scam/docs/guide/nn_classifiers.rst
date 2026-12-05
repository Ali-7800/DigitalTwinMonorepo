Neural Network Classifiers
===========================

Overview
--------

The neural network classifiers provide advanced deep learning approaches for contact detection in Cosserat rods. These models can capture complex spatial patterns and temporal dependencies that simpler baseline methods may miss.

Two main architectures are available:

- **DConvDetector**: Uses dilated convolutions to capture multi-scale spatial patterns
- **ConvTransformerDetector**: Combines convolutional layers with transformer encoders for both local and global context

Both detectors inherit from ``NNDetectorBase`` and follow the same interface as other detectors in ElasticaSCAM.

Architecture Overview
---------------------

Input Format
~~~~~~~~~~~~

All neural network detectors expect input data in a specific 3D format:

- **X**: Shape ``(N, L, C)`` where:
  - ``N`` is the batch size (number of samples)
  - ``L`` is the number of rod elements
  - ``C`` is the number of input channels/features per element

- **y**: Shape ``(N, L)`` where:
  - ``N`` is the batch size (must match X)
  - ``L`` is the number of rod elements (must match X)
  - Values are boolean (True/False) indicating contact/no-contact

The models internally transform the input from ``(N, L, C)`` to ``(N, C, L)`` to work with PyTorch's Conv1d layers.

DConvDetector: Dilated Convolution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``DConvDetector`` uses dilated convolutions to capture spatial patterns at multiple scales without increasing the number of parameters.

**Architecture**:

1. Two dilated convolutional blocks with residual connections
2. Each block consists of:
   - Dilated Conv1d layer (kernel_size=3)
   - ReLU activation
   - Batch normalization
3. Final classifier layer (Conv1d) that outputs logits for each element

**Key Features**:

- **Dilation parameter**: Controls the receptive field size. Larger dilation values capture longer-range dependencies
- **Residual connections**: Helps with gradient flow during training
- **Efficient**: Fewer parameters than transformer-based models

**When to use**:

- When you need a lightweight model with good spatial pattern recognition
- For datasets with clear spatial structure in contact patterns
- When computational resources are limited

ConvTransformerDetector: Convolution + Transformer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``ConvTransformerDetector`` combines the best of both worlds: local feature extraction via convolutions and global context via transformers.

**Architecture**:

1. **Convolutional frontend**: Extracts local features from input channels
   - Conv1d layer (kernel_size=5) with padding
   - ReLU activation
   - Batch normalization

2. **Transformer encoder**: Captures global dependencies
   - Multi-head self-attention mechanism
   - Feed-forward networks
   - Multiple encoder layers (default: 3)

3. **Classifier**: Final Conv1d layer outputs logits per element

**Key Features**:

- **Global context**: Transformer attention allows each element to attend to all other elements
- **Local features**: Convolutional frontend captures fine-grained local patterns
- **Flexible**: Can model complex, non-local contact patterns

**When to use**:

- When contact patterns have long-range dependencies
- For complex scenarios where local and global context both matter
- When you have sufficient computational resources and training data

Loss Functions
--------------

All neural network detectors use a combination of three loss functions during training:

1. **BCEWithLogitsLoss**: Standard binary cross-entropy loss for classification
2. **SpatialSmoothness**: Encourages smooth predictions along the rod (penalizes large differences between neighboring elements)
3. **L1PenaltyOnProbability**: Encourages sparsity in predictions (reduces false positives)

The total loss is the sum of all three components, allowing the model to balance accuracy, smoothness, and sparsity.

Device Support
--------------

Both detectors support GPU acceleration via CUDA (NVIDIA GPUs) or MPS (Apple Silicon). You can specify the device during initialization:

.. code-block:: python

   # Use CPU (default)
   detector = DConvDetector(device="cpu")
   
   # Use CUDA if available
   detector = DConvDetector(device="cuda")
   
   # Use MPS (Apple Silicon) if available
   detector = DConvDetector(device="mps")

The device parameter is passed to all PyTorch operations, automatically moving tensors and models to the specified device.

Usage
-----

Basic Usage
~~~~~~~~~~~

The simplest way to use a neural network detector:

.. code-block:: python

   from rodscam.model.nn_classifiers import DConvDetector
   import numpy as np

   # Prepare data: X shape (N, L, C), y shape (N, L)
   X_train = np.random.rand(100, 50, 3).astype(np.float64)  # 100 samples, 50 elements, 3 features
   y_train = np.random.rand(100, 50).astype(np.bool_)       # 100 samples, 50 elements

   # Initialize detector
   detector = DConvDetector(dilation=1, epochs=50, lr=0.001)

   # Fit the model
   detector.fit(X_train, y_train)

   # Predict on new data
   X_test = np.random.rand(20, 50, 3).astype(np.float64)
   predictions = detector.predict(X_test)  # Returns probabilities, shape (20, 50)

   # Convert probabilities to binary predictions
   binary_predictions = predictions > 0.5

Custom Configuration
~~~~~~~~~~~~~~~~~~~~

You can customize training parameters:

.. code-block:: python

   from rodscam.model.nn_classifiers import ConvTransformerDetector

   # Custom training configuration
   detector = ConvTransformerDetector(
       epochs=200,           # More training epochs
       lr=0.0001,            # Lower learning rate
       device="cuda"         # Use GPU if available
   )

   detector.fit(X_train, y_train)
   predictions = detector.predict(X_test)

DConvDetector with Custom Dilation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The dilation parameter controls the receptive field:

.. code-block:: python

   # Small receptive field (local patterns)
   detector_local = DConvDetector(dilation=1, epochs=100)

   # Large receptive field (long-range patterns)
   detector_global = DConvDetector(dilation=4, epochs=100)

   detector_local.fit(X_train, y_train)
   detector_global.fit(X_train, y_train)

Accessing the Network
~~~~~~~~~~~~~~~~~~~~~

You can access the underlying PyTorch network after fitting:

.. code-block:: python

   detector.fit(X_train, y_train)
   network = detector.network  # Returns torch.nn.Module

   # The network is None before fitting
   detector_new = DConvDetector()
   assert detector_new.network is None

Complete Example
----------------

Here's a complete example showing the full workflow:

.. code-block:: python

   from rodscam.model.nn_classifiers import DConvDetector, ConvTransformerDetector
   from rodscam.io.dataset import Dataset
   import numpy as np

   # Load dataset
   dataset = Dataset(['data1.npz', 'data2.npz'])

   # Feature extraction function
   def extract_features(data):
       """Extract features from simulation data."""
       # Example: extract curvature and strain
       kappa = data.kappa  # Shape: (T, 3, n_voronoi)
       sigma = data.sigma  # Shape: (T, 3, n_voronoi)
       
       # Reshape to (T * n_elements, 3) and stack
       n_timesteps, _, n_elements = kappa.shape
       kappa_reshaped = kappa.transpose(0, 2, 1).reshape(n_timesteps * n_elements, 3)
       sigma_reshaped = sigma.transpose(0, 2, 1).reshape(n_timesteps * n_elements, 3)
       
       # Combine features: (T * n_elements, 6)
       features = np.concatenate([kappa_reshaped, sigma_reshaped], axis=1)
       
       # Reshape to (T, n_elements, 6) for neural network input
       features_3d = features.reshape(n_timesteps, n_elements, 6)
       
       return features_3d

   # Prepare training data
   X_train, y_train = dataset.draw(n_samples=1000, feature_extractor=extract_features)
   # X_train shape: (1000, n_elements, 6)
   # y_train shape: (1000, n_elements)

   # Initialize detector
   detector = DConvDetector(
       dilation=2,
       epochs=100,
       lr=0.001,
       device="cuda"  # or "mps" for Apple Silicon, "cpu" for CPU
   )

   # Fit the model
   detector.fit(X_train, y_train)

   # Prepare test data
   X_test, y_test = dataset.draw(n_samples=200, feature_extractor=extract_features)

   # Make predictions (returns probabilities)
   y_pred_proba = detector.predict(X_test)

   # Convert to binary predictions
   y_pred = y_pred_proba > 0.5

   # Evaluate accuracy
   accuracy = np.mean(y_pred == y_test)
   print(f"Accuracy: {accuracy:.4f}")

Key Parameters
--------------

NNDetectorBase Parameters
~~~~~~~~~~~~~~~~~~~~~~~~~

All neural network detectors share these parameters:

- **epochs** (int, default=100): Number of training epochs
- **lr** (float, default=0.001): Learning rate for the Adam optimizer
- **device** (str, default="cpu"): Device to use ("cpu", "cuda", or "mps")

DConvDetector Parameters
~~~~~~~~~~~~~~~~~~~~~~~~~

- **dilation** (int, default=1): Dilation rate for convolutional layers. Larger values increase receptive field

ConvTransformerDetector Parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **detector_type** (str, default="model-based"): Type identifier for the detector

The transformer architecture uses fixed hyperparameters:
- **hidden_dim**: 128
- **num_heads**: 4
- **num_layers**: 3

These can be modified by editing the ``_create_network`` method if needed.

Workflow
--------

The typical workflow for using neural network detectors:

1. **Prepare data**: Extract features and create labels in the correct format ``(N, L, C)`` and ``(N, L)``

2. **Choose architecture**: Select ``DConvDetector`` for efficiency or ``ConvTransformerDetector`` for complex patterns

3. **Initialize detector**: Create an instance with appropriate hyperparameters

4. **Fit the model**: Call ``fit(X_train, y_train)`` to train the network

5. **Evaluate**: Use ``predict(X_test)`` to get probability predictions

6. **Post-process**: Convert probabilities to binary predictions if needed (e.g., threshold at 0.5)

Advantages and Limitations
--------------------------

Advantages
~~~~~~~~~~

- **High accuracy**: Can capture complex, non-linear patterns
- **Spatial modeling**: Explicitly models relationships between rod elements
- **Flexible**: Can be adapted to different problem domains
- **GPU acceleration**: Supports CUDA and MPS for faster training
- **Probabilistic outputs**: Returns probabilities, not just binary predictions

Limitations
~~~~~~~~~~~

- **Computational cost**: More expensive than simple baseline methods
- **Training time**: Requires multiple epochs and gradient descent
- **Hyperparameter tuning**: May need to tune learning rate, epochs, etc.
- **Data requirements**: Typically needs more training data than simple methods
- **Black box**: Less interpretable than physics-based methods

When to Use
-----------

Use neural network detectors when:

- You need high accuracy for complex contact patterns
- Spatial relationships between rod elements are important
- You have sufficient training data (hundreds to thousands of samples)
- Computational resources are available (especially GPU)
- Interpretability is less important than accuracy

Consider simpler methods (e.g., ``Threshold``) when:

- You need a quick baseline
- Interpretability is important
- Computational resources are limited
- Training data is scarce
- Contact patterns are simple and linear

Comparison with Other Methods
-----------------------------

Neural network detectors differ from other methods in ElasticaSCAM:

- **vs. Threshold**: Much more expressive but requires training and more computation
- **vs. ML Classifiers**: Can capture spatial structure explicitly, whereas ML classifiers treat each element independently
- **vs. Oscillator**: Neural networks are data-driven rather than physics-based

Implementation Details
----------------------

Training Process
~~~~~~~~~~~~~~~~

During ``fit()``:

1. Network architecture is created based on input shape
2. Network is moved to the specified device
3. Adam optimizer is initialized
4. For each epoch:
   - Forward pass computes logits
   - Loss is computed (BCE + SpatialSmoothness + L1Penalty)
   - Backward pass updates weights
5. Network is kept in memory for prediction

Prediction Process
~~~~~~~~~~~~~~~~~~

During ``predict()``:

1. Input is validated for correct shape
2. Network is set to evaluation mode
3. Input is converted to PyTorch tensor and moved to device
4. Forward pass computes logits
5. Sigmoid activation converts logits to probabilities
6. Probabilities are moved back to CPU and returned as numpy array

Shape Validation
~~~~~~~~~~~~~~~~

Both ``fit()`` and ``predict()`` validate input shapes:

- ``fit()``: Ensures X is 3D ``(N, L, C)`` and y is 2D ``(N, L)`` with matching batch and element dimensions
- ``predict()``: Ensures X is 3D ``(N, L, C)``

Errors are raised with descriptive messages if shapes don't match.
