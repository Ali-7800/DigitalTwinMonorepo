# Development Plan - Contact Detection for Cosserat Rods

This plan follows TDD principles: each item represents a test to write first, then implement the minimum code to make it pass.

## General guildelines:

- Each test should be written first (Red), then implement minimum code to pass (Green), then refactor if needed
- Separate structural changes (renaming, extracting methods) from behavioral changes (adding functionality)
- Commit frequently: structural changes separately from behavioral changes
- Run all tests (except long-running ones) after each change
- Focus on one test at a time
- Follow the implementation roadmap order when working through baselines

## Setup & Infrastructure (for this project)

- Assume the offline data is loaded in the format of SimulationData class in data_structure.py.
- Numba is available. If needed, use it.
- Input datastructure is provided in data_structure.py.

## SimulationData class rotation feature

- [x] Test: SimulationData class has a method `.rotate(angle, axis)` that exists and is callable. The method should accept two parameters: `angle` (float, in radians) and `axis` (array-like of shape (3,), the rotation axis vector).
- [x] Test: `.rotate(angle, axis)` rotates `position_collection` correctly. All positions across all time frames should be rotated by the given angle around the given axis.
- [x] Test: `.rotate(angle, axis)` rotates vector quantities correctly. The method should rotate `kappa`, `sigma`, `rest_kappa`, `rest_sigma`, `velocity_collection`, and `omega_collection` (if present) by the same rotation.
- [x] Test: `.rotate(angle, axis)` does not modify `contact_labels`. Boolean contact labels should remain unchanged after rotation.
- [x] Test: `.rotate(angle, axis)` modifies data in-place. The method should modify the SimulationData instance itself rather than returning a new instance.
- [x] Test: `.rotate(angle, axis)` handles 90-degree rotation around z-axis correctly. A point at [1, 0, 0] rotated 90 degrees around [0, 0, 1] should become approximately [0, 1, 0].
- [x] Test: `.rotate(angle, axis)` handles 180-degree rotation correctly. A point rotated 180 degrees around any axis should end up on the opposite side.
- [x] Test: `.rotate(angle, axis)` handles zero angle rotation. Rotating by 0 radians should leave all data unchanged.
- [x] Test: `.rotate(angle, axis)` normalizes the axis vector. If a non-unit axis vector is provided, it should be normalized before applying rotation.
- [x] Test: `.rotate(angle, axis)` validates axis parameter. Should raise `ValueError` if axis is not a 3D vector (shape should be (3,)).
- [x] Test: `.rotate(angle, axis)` handles multiple rotations correctly. Applying two rotations sequentially should produce the same result as applying the combined rotation.
- [x] Test: `.rotate(angle, axis)` preserves vector magnitudes. The magnitude of rotated vectors (velocity, omega, etc.) should remain unchanged.
- [x] Test: `.rotate(angle, axis)` handles edge case of zero-length axis. Should raise `ValueError` if axis is a zero vector.

## Refactor: Deleting test associated with non-existing modules.

Some of the modules are removed. Run test and refactor test cases.

- [x] test_ml_classifiers.py: Remove `shap` related.
- [x] importance_scores method in `ml_classifiers.py` is disabled for now.
- [x] BaseLocalContactDetector is removed. GlobalThreshold is replaced to Threshold, and local method is removed. We will do global detection from now. If you run the test, you'll see associatecd test cases failing. See if you can refactor, or if we need to remove those tests.
- [x] ml_classifier.py removed RegressorDetector and ClassifierDetector. GlobalRegressorDetector --> RegressorDetector
- [x] ml_classifier.py RegressorDetector does not take n_features and n_elements as a parameter: they are technically not needed. During the fit, just check the dimension of the parameters.

## Feature : NN-model

Implementation goes in nn_classifiers directory.
Input to the classification/fitting is (batch size, number of elements, number of channels), and output is (batch size, number of elements).

Folder structure:

- base.py: base classifier model that conform BaseContactDetector.
    - NNDetectorBase
- dconv.py: dilated convolution model.
    - DConvDetector
- conv_transformer.py: convolution transformer model.
    - ConvTransformerDetector

### TDD instructions

- [x] Test Loading model.nn_classifiers withpyt pytorch raise error. Use support_import.assert_with_package.
- [x] Test: NNDetectorBase is abstract. It should not be instantiated directly: it throws error.
- [x] Test: Class that inherit NNDetectorBase should take (X, y) parameters for .fit, and (X,) for predict. X should have size 3D (N, L, C) where N is batch size, L is number of elements, and C is number of channel. y should have size 2D (N, L). If wrong dimension of X or y is passed, it a new `rodscam.features` module.
should throw error. Use pytest.mark.parametrize to test both DConvDetector and ConvTransformerDetector. Actual shape check should occur in the base class as part of 'integrity check"
    - [x] Test: test corner case of the shape integrity check for fit and predict.
    - [x] Test: NNDetectorBase has .network property that returns nn.Module object. Make this .network property to be abstractmethod.
    - [x] Refactor: DConvDetector and ConvTransformerDetector override .network property. This method should return None before any fit occur. Once the fit is called, it returns nn.Module object.
    - [x] Refactor: DConvDetector network is scripted in the file
    - [x] Refactor: ConvTransformerDetector network is scripted in the file
    - [x] Integration Test: For DConvDetector or ConvTransformerDetector, check if fit and predict runs without issue on cuda or mds device, just by putting 'device' parameter to detector class. Of course, skip test if cuda or mds is not available.
    - [x] Integration Test: For DConvDetector or ConvTransformerDetector, check if fit with cpu or fit with cuda/mps results the same. Obviously, skip the test if cuda or mps is not avail.
    - [x] Integration Test: For DConvDetector or ConvTransformerDetector, training should be resumable. Check if resuming the training: fit, and fit.
    - [x] Integration Test: For DConvDetector or ConvTransformerDetector, training should be resumable. Check if resuming the training: fit, _save_model, _load_model on new, and fit.
    - [x] Integration Test: Check if training is continued with same optimizer state.
    - [x] Integration Test: when the logging occured twice, there should be only single model saved. This test should fail according to current implementation: multiple files are saved with different timestamp.
- Loss functions (they are free functions) in model.nn_classifiers.loss.py : Only test the input and output size. All loss will be added to run backpropabation.
    - [x] Test: BCEWithLogitsLoss
    - [x] Test: SpatialSmoothness
    - [x] Test: L1-penalty on probability
    - [x] Test: Consistency loss for global context: Define local max of the output, and loss is defined as mse loss. Basically, let it also predict global contact.
    <!-- - [ ] Test: TemporalSmoothness -->
    <!-- - [ ] Test: MSE error -->
    - [x] Make sure all loss function in the file are "addable", or essentially all return constant for each data.
- [ ] Expand plan:: GradCAM implementation for NN classifier importance_weights.

## Feature : Oscillator

- [x] Oscillator method should now become a global method, where it predicts "multi-label" for each element, like Threshold method.

## Feature: Buffered Dataset with Background Preprocessing

The `Dataset.draw()` method can become a bottleneck due to I/O operations. This feature adds optional buffering with background preprocessing workers to improve training performance.

**API Design**: The buffered API uses a context manager pattern: `with dataset.buffered_draw() as ctx: ctx.draw(N)`. The context manager has a `.draw(N)` method that returns the same tuple `(X, y)` as the original `draw()` method. The original `Dataset.draw()` method remains unchanged for backward compatibility.

### TDD instructions

**Phase 1: Basic Functionality (Backward Compatibility & Core API)**
- [x] Test: `Dataset.draw()` works without buffering (backward compatibility). When called outside of any buffered context, it should work exactly as before, loading data synchronously.
- [x] Test: `Dataset.buffered_draw()` returns a context manager. The context manager should have a `__enter__` and `__exit__` method. Add "how to use" script in the docstring.
- [x] Test: `Dataset.buffered_draw()` context manager has a `.draw(N)` method that returns the same tuple `(X, y)` as the original `draw()` method.
- [x] Test: Basic buffered drawing works. Using `with dataset.buffered_draw() as ctx: X, y = ctx.draw(N)`, verify that results are equivalent to `dataset.draw(N)` (same shapes, dtypes, and values when using same random seed).

**Phase 2: Parameters & Configuration**
- [x] Test: `buffered_draw()` accepts `buffer_size` parameter (default value should be reasonable, e.g., 1000). The buffer should hold at most `buffer_size` samples.
- [x] Test: `buffered_draw()` accepts `num_workers` parameter (default should be 1 or 2). Background workers should preprocess data in parallel.
- [x] Test: `buffered_draw()` accepts `prefetch_factor` parameter (optional, default 2). This controls how many batches to prefetch ahead.

**Phase 3: Buffer behavior**

Implementation notes::
- buffer within the `buffered_draw` context should be safe against multiprocessing. Drawing action will be executed by child processes while main process calls draw.
- no need to test multiprocessing aspect using multiprocessing. Use patch or mock to avoid actual multiprocessing call, but the actual implementation should be correct.

- [ ] Test: Multiple calls to `ctx.draw(N)` within the same buffered context should work correctly, drawing from the buffer each time. Check if drawn buffers are correctly removed.
- [ ] Test: `ctx.draw()` called with different `N` values within the buffered context should work correctly (e.g., first call with N=128, second with N=256).
- [ ] Test: If buffer is empty when `ctx.draw()` is called, it should wait for data to be available (blocking behavior). Use timeout to avoid hanging tests.
- [ ] Test: If buffer is full, worker processes should pause until space is available. Verify that workers don't crash when buffer is full.

**Phase 4: Error Handling & Edge Cases**
- [ ] Test: If `ctx.draw(N)` requests more samples than available in the dataset, it should raise `ValueError` (same as original behavior).
- [ ] Test: Background workers handle errors gracefully. If a worker encounters an error (e.g., file not found), it should be logged and not crash the entire buffering system.

**Phase 6: Resource Management & Advanced Usage**
- [ ] Test: Background workers start when entering the context and stop when exiting. Verify no worker processes remain after context exit (check process/thread cleanup).
- [ ] Test: Context manager can be reused. After exiting a `buffered_draw()` context, entering it again should work correctly with fresh buffer and workers.
- [ ] Test: Context manager can be nested or used multiple times. Each context should have its own buffer and workers.

**Phase 7: Integration Tests**
- [ ] Integration Test: Compare results from buffered `ctx.draw()` vs non-buffered `draw()` with the same random seed to ensure they produce equivalent results. Note: This requires making the random seed configurable in `draw()` or ensuring both use the same seed internally.
- [ ] Integration Test: Performance test - verify that buffered `ctx.draw()` is faster than non-buffered `draw()` when processing multiple batches (this can be a long-running test, mark appropriately with `@pytest.mark.slow`).

