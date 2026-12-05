Oscillator Filter: Particle Filter for Oscillatory Signal Tracking
==================================================================

Overview
--------

The oscillator filter is a particle filter designed to track oscillatory signals in the context of Cosserat rod contact detection and force sensing. It uses an ensemble of particles to estimate the phase and frequency of oscillatory components in sensor measurements, with the ability to adapt the observation model through online learning.

Mathematical Framework
----------------------

Particle Filter Structure
~~~~~~~~~~~~~~~~~~~~~~~~~

The filter maintains an ensemble of :math:`N` particles, each representing a hypothesis about the state of the oscillatory system. For each sensor :math:`i \in \{1, \ldots, M\}`, each particle :math:`j \in \{1, \ldots, N\}` tracks:

- **Phase**: :math:`\theta_{i,j}(t) \in [0, 2\pi)` - the current phase of the oscillation
- **Frequency**: :math:`\omega_{i,j}(t)` - the angular frequency of the oscillation

The state evolution follows:

.. math::
   \theta_{i,j}(t + dt) = \theta_{i,j}(t) + \omega_{i,j}(t) \cdot dt \pmod{2\pi}

Observation Model
~~~~~~~~~~~~~~~~~

The observation model :math:`h(\theta)` maps the phase state to predicted sensor measurements using Fourier basis functions. For sensor :math:`i`, the observation is:

.. math::
   h_i(\theta_i) = \sum_{k=0}^{m_s-1} s_{i,k} \sin((k+1)\theta_i) + \sum_{k=0}^{m_c-1} c_{i,k} \cos((k+2)\theta_i)

where:
- :math:`s_{i,k}` are sine coefficients
- :math:`c_{i,k}` are cosine coefficients
- :math:`m_s` and :math:`m_c` are the number of sine and cosine harmonics, respectively

The mean observation across all particles is:

.. math::
   \bar{h}_i(t) = \frac{1}{N} \sum_{j=1}^{N} h_i(\theta_{i,j}(t))

Time Update (Prediction Step)
------------------------------

The time update propagates the phase forward according to the oscillator dynamics:

.. math::
   \theta_{i,j}(t + dt) = \theta_{i,j}(t) + \omega_{i,j} \cdot dt \pmod{2\pi}

This is a deterministic update assuming constant frequency. The phase is wrapped to :math:`[0, 2\pi)` to maintain periodicity.

Information Update (Correction Step)
-------------------------------------

The information update incorporates observations :math:`y(t)` to correct the phase estimates. This is a Bayesian update that adjusts particle phases based on the prediction error.

Kalman-like Gain Computation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For each sensor :math:`i`, the filter computes a gain matrix that determines how much to correct each particle's phase. The gain is computed using ensemble statistics:

1. **Ensemble means**:
   .. math::
      \overline{\sin^2}_i = \frac{1}{N} \sum_{j=1}^{N} \sin^2(\theta_{i,j})
   
   .. math::
      \overline{\sin\cos}_i = \frac{1}{N} \sum_{j=1}^{N} \sin(\theta_{i,j})\cos(\theta_{i,j})
   
   .. math::
      \overline{\cos^2}_i = \frac{1}{N} \sum_{j=1}^{N} \cos^2(\theta_{i,j})

2. **Covariance matrix**:
   .. math::
      A_i = \begin{bmatrix}
         \overline{\sin^2}_i & -\overline{\sin\cos}_i \\
         -\overline{\sin\cos}_i & \overline{\cos^2}_i
      \end{bmatrix}

3. **Right-hand side vector**:
   .. math::
      B_{i,1} = \frac{1}{N} \sum_{j=1}^{N} \cos(\theta_{i,j}) (h_i(\theta_{i,j}) - \bar{h}_i)
   
   .. math::
      B_{i,2} = \frac{1}{N} \sum_{j=1}^{N} \sin(\theta_{i,j}) (h_i(\theta_{i,j}) - \bar{h}_i)

4. **Gain coefficients**:
   .. math::
      C_i = A_i^{-1} B_i

5. **Particle gains**:
   .. math::
      K_{i,j} = C_i \cdot \begin{bmatrix} -\sin(\theta_{i,j}) \\ \cos(\theta_{i,j}) \end{bmatrix}
   
   .. math::
      K'_{i,j} = C_i \cdot \begin{bmatrix} -\cos(\theta_{i,j}) \\ -\sin(\theta_{i,j}) \end{bmatrix}

Phase Correction
~~~~~~~~~~~~~~~~

The phase correction is computed as:

.. math::
   dI_{i,j} = K_{i,j} \left( y_i - \frac{h_i(\theta_{i,j}) + \bar{h}_i}{2} \right) dt

.. math::
   \text{correction}_{i,j} = \frac{1}{2} K_{i,j} K'_{i,j} dt

.. math::
   d\theta_{i,j} = \frac{dI_{i,j} + \text{correction}_{i,j}}{\sigma_W^2}

where :math:`\sigma_W^2` is the process noise variance. The correction term accounts for the nonlinearity of the observation model.

The phase is then updated:

.. math::
   \theta_{i,j}(t + dt) = \theta_{i,j}(t) + d\theta_{i,j} \pmod{2\pi}

Online Learning of Observation Model
-------------------------------------

When learning is enabled, the filter adapts the observation model coefficients :math:`s_{i,k}` and :math:`c_{i,k}` based on prediction errors.

Gradient Computation
~~~~~~~~~~~~~~~~~~~~

The gradient with respect to the coefficients is computed using ensemble means:

.. math::
   \nabla_{s_{i,0}} = \overline{\sin}_i = \frac{1}{N} \sum_{j=1}^{N} \sin(\theta_{i,j})

.. math::
   \nabla_{s_{i,1}} = \overline{\sin(2\theta)}_i = \frac{1}{N} \sum_{j=1}^{N} \sin(2\theta_{i,j})

.. math::
   \nabla_{c_{i,0}} = \overline{\cos(2\theta)}_i = \frac{1}{N} \sum_{j=1}^{N} \cos(2\theta_{i,j})

Coefficient Update
~~~~~~~~~~~~~~~~~~

The coefficients are updated using gradient descent:

.. math::
   dI = -(y_i - \bar{h}_i) \cdot dt \cdot \alpha

where :math:`\alpha` is the learning rate. The updates are:

.. math::
   s_{i,0} \leftarrow s_{i,0} - dI \cdot \nabla_{s_{i,0}}

.. math::
   s_{i,1} \leftarrow s_{i,1} - dI \cdot \nabla_{s_{i,1}}

.. math::
   c_{i,0} \leftarrow c_{i,0} - dI \cdot \nabla_{c_{i,0}}

This allows the filter to adapt to changes in the underlying signal characteristics.

Force Sensing via Integration
------------------------------

The filter accumulates the absolute value of the mean observation over time:

.. math::
   \bar{h}_i^{\text{integral}}(t) = \int_0^t |\bar{h}_i(\tau)| d\tau

This integral can be used for force sensing, as the accumulated observation magnitude correlates with applied forces. The integral is updated at each time step:

.. math::
   \bar{h}_i^{\text{integral}}(t + dt) = \bar{h}_i^{\text{integral}}(t) + dt \cdot |\bar{h}_i(t)|

The register :math:`\bar{h}_i^{\text{register}}` can be used to store snapshots of the integral for force measurement.

Initialization
--------------

The filter is initialized with:

- **Phases**: Uniformly distributed in :math:`[0, 2\pi)` for each sensor and particle
- **Frequencies**: Distributed around :math:`\omega_0` with relative spread :math:`\delta`:
  
  .. math::
     \omega_{i,j} = \omega_0 \cdot (1 + \delta \cdot (2U - 1))
  
  where :math:`U \sim \text{Uniform}(0,1)`

- **Observation model**: Initial coefficients :math:`s_{i,k}` and :math:`c_{i,k}`

Key Parameters
--------------

- :math:`N`: Number of particles (larger = more accurate but slower)
- :math:`\omega_0`: Nominal angular frequency
- :math:`\sigma_W`: Process noise standard deviation (controls how much phases can change)
- :math:`\delta`: Frequency spread parameter (controls diversity of particle frequencies)
- :math:`\alpha`: Learning rate (when learning is enabled)
- :math:`M`: Number of sensors/channels

Applications
------------

The oscillator filter is designed for:

1. **Contact Detection**: Tracking oscillatory signals that indicate contact events
2. **Force Sensing**: Using the integrated observation magnitude to estimate applied forces
3. **Signal Tracking**: Following time-varying oscillatory signals in noisy environments
4. **Adaptive Filtering**: Learning observation models online when signal characteristics change

The filter is particularly useful when:
- Signals have known or approximately known frequencies
- Multiple oscillatory components need to be tracked simultaneously
- The observation model may need to adapt over time
- Force measurements are derived from oscillatory sensor readings

Implementation Notes
--------------------

- The filter uses modulo arithmetic to keep phases in :math:`[0, 2\pi)`
- Matrix inversions are computed explicitly for the 2x2 case (efficient)
- The ensemble approach provides robustness to noise and model uncertainty
- Learning mode allows adaptation to changing signal characteristics
- The recorder dictionary can store filter state for analysis and debugging

