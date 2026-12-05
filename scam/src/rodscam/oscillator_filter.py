import numpy as np
import numpy.random as npr


class OscillatorFilter:
    """Particle filter for tracking oscillatory signals.

    This filter uses an ensemble of particles to estimate the phase and frequency
    of oscillatory components in sensor measurements. It supports online learning
    of the observation model and can be used for contact detection and force sensing.

    Args:
        n_particle: Number of particles in the ensemble.
        omega_0: Nominal angular frequency of the oscillation.
        sigma_W: Process noise standard deviation.
        delta: Frequency spread parameter (relative variation around omega_0).
        h_fun: Observation model instance.
        learning: Whether to enable online learning of observation model.
        learning_rate: Learning rate for gradient descent updates.
        recorder: Dictionary to record filter state (can be None).

    Example:
        >>> c = np.array([[1.0, 2.0], [3.0, 4.0]])
        >>> s = np.array([[0.5, 1.5], [2.5, 3.5]])
        >>> h_fun = OscillatorParticleFilterObservationModel(c, s)
        >>> filter = OscillatorFilter(
        ...     n_particle=100,
        ...     omega_0=1.0,
        ...     sigma_W=0.1,
        ...     delta=0.05,
        ...     h_fun=h_fun,
        ...     learning=False,
        ...     learning_rate=0.15,
        ...     recorder={}
        ... )
    """

    def __init__(
        self,
        n_particle: int,
        omega_0: float,
        sigma_W: float,
        delta: float,
        h_fun: "OscillatorParticleFilterObservationModel",
        learning: bool,
        learning_rate: float,
        recorder: dict,
    ) -> None:
        self.N = n_particle
        self.h_fun = h_fun
        self.M = len(self.h_fun.c)
        self.theta = 2.0 * np.pi * np.stack([npr.rand(self.N) for i in range(self.M)])
        # self.omega = omega_0 + delta*(2*npr.rand(self.N) - 1)
        self.omega = omega_0 * np.stack(
            [(1.0 + delta * (2.0 * npr.rand(self.N) - 1.0)) for i in range(self.M)]
        )
        self.sigma_W = sigma_W
        self.learning = learning
        self.learning_rate = learning_rate
        self.recorder = recorder
        self.h = self.h_fun.eval_h(self.theta)
        self.set_h_bar(self.h)
        self.h_bar_integral = np.zeros(self.M)
        self.h_bar_register = np.zeros(self.M)

    def h_bar_register_update(self) -> None:
        """Update the register with current integral value.

        Copies the current h_bar_integral to h_bar_register for force sensing.
        """
        self.h_bar_register = self.h_bar_integral.copy()

    def set_h_bar(self, h: np.ndarray) -> None:
        """Set h_bar as the mean of h across particles.

        Args:
            h: Observation array of shape (N, M) where N is number of particles
               and M is number of sensors.
        """
        self.h_bar = h.mean(axis=0)

    def time_update(self, dt: float) -> None:
        """Advance phases by omega*dt and wrap to [0, 2π).

        Args:
            dt: Time step.
        """
        self.theta += self.omega * dt
        self.theta %= 2.0 * np.pi
        # self.theta = (self.theta) % (2*np.pi)

    def info_update(self, y: np.ndarray, dt: float) -> None:
        """Update filter state using observations (Bayesian update).

        Incorporates observations to correct phase estimates and optionally
        updates observation model coefficients if learning is enabled.

        Args:
            y: Observation array of shape (M,) where M is number of sensors.
            dt: Time step.
        """
        cos = np.cos(self.theta)
        sin = np.sin(self.theta)
        cos2 = cos * cos - sin * sin
        sin2 = 2.0 * sin * cos
        # cos3 = 4*cos*cos*cos - 3*cos
        # sin3 = 3*sin - 4*sin*sin*sin
        if self.learning:
            # cos_bar = cos.mean(axis=1)
            sin_bar = sin.mean(axis=1)
            cos2_bar = cos2.mean(axis=1)
            sin2_bar = sin2.mean(axis=1)
            # cos3_bar = cos3.mean(axis=1)
            # sin3_bar = sin3.mean(axis=1)
            gradient = np.stack([sin_bar, sin2_bar, cos2_bar]).T
            # gradient = np.vstack([np.ones(len(sin_bar)),sin_bar,sin2_bar,cos2_bar]).T
            dI = -(y - self.h_bar) * dt * self.learning_rate  # 0.15 is learning rate
            self.h_fun.g_descent(dI, gradient)

        self.h = self.h_fun.eval_h(self.theta)
        self.set_h_bar(self.h)
        ss_bar = (sin * sin).mean(axis=1)
        sc_bar = (sin * cos).mean(axis=1)
        cc_bar = (cos * cos).mean(axis=1)
        K = np.zeros([self.M, self.N])
        K_prime = np.zeros([self.M, self.N])
        for i in range(self.M):
            A11 = ss_bar[i]
            A12 = -sc_bar[i]
            A22 = cc_bar[i]
            # A = np.array([[A11, A12], [A12, A22]])
            A_inv = np.array([[A22, -A12], [-A12, A11]]) / (A11 * A22 - A12 * A12)
            B1 = cos[i] @ (self.h[:, i] - self.h_bar[i]) / self.N
            B2 = sin[i] @ (self.h[:, i] - self.h_bar[i]) / self.N
            B = np.array([B1, B2])
            C = A_inv @ B
            K[i] = C @ np.array([-sin[i], cos[i]])
            K_prime[i] = C @ np.array([-cos[i], -sin[i]])
        dI = K * (y - 0.5 * (self.h + self.h_bar)).T * dt
        correction = 0.5 * K * K_prime * dt

        d_theta = (dI + correction) / (self.sigma_W * self.sigma_W)
        self.theta += d_theta
        self.theta %= 2.0 * np.pi
        # update h_bar integral for force sensing
        self.h_bar_integral += dt * abs(self.h_bar)
        # record

        if self.recorder is not None:
            self.recorder["h_bar"].append(self.h_bar.copy())
            self.recorder["h_bar_integral"].append(self.h_bar_integral.copy())
            self.recorder["theta_phase"].append(self.theta.mean(axis=1).copy())
            self.recorder["correction"].append(self.theta.copy())


class OscillatorParticleFilterObservationModel:
    """Observation model using Fourier basis functions.

    Maps phase states to predicted sensor measurements using Fourier series
    with sine and cosine harmonics.

    Args:
        c: Cosine coefficients array of shape (M, m_c) where M is number of
           sensors and m_c is number of cosine harmonics per sensor.
        s: Sine coefficients array of shape (M, m_s) where M is number of
           sensors and m_s is number of sine harmonics per sensor.

    Example:
        >>> c = np.array([[1.0, 2.0], [3.0, 4.0]])  # 2 sensors, 2 cos terms
        >>> s = np.array([[0.5, 1.5], [2.5, 3.5]])  # 2 sensors, 2 sin terms
        >>> h_fun = OscillatorParticleFilterObservationModel(c, s)
    """

    def __init__(self, c: np.ndarray, s: np.ndarray) -> None:
        self.s = s
        self.c = c
        self.M = len(c)  # number of sensors
        self.ms = np.array([len(si) for si in s])
        self.mc = np.array([len(ci) for ci in c])

    def eval_h(self, theta: np.ndarray) -> np.ndarray:
        """Evaluate observation model h(θ).

        Computes predicted observations using Fourier basis functions:
        h_i(θ) = Σ c_{i,k} cos((k+2)θ) + Σ s_{i,k} sin((k+1)θ)

        Args:
            theta: Phase array of shape (M, N) where M is number of sensors
                   and N is number of particles.

        Returns:
            Observation array of shape (N, M).
        """
        h = []
        for i in range(self.M):
            # cos = np.array([np.cos((k+2)*theta[i]) for k in range(self.mc[i])])
            # sin = np.array([np.sin((k)*theta[i]) for k in range(self.ms[i])])
            # cos = np.array([np.cos(2*theta[i])])
            sin = np.array([np.sin((k + 1.0) * theta[i]) for k in range(self.ms[i])])
            cos = np.array([np.cos((k + 2.0) * theta[i]) for k in range(self.mc[i])])
            h_i = self.c[i] @ cos + self.s[i] @ sin
            h.append(h_i)
        h = np.array(h).T
        return h

    def eval_dh(self, theta: np.ndarray) -> np.ndarray:
        """Evaluate derivative of observation model dh/dθ.

        Args:
            theta: Phase array of shape (M, N) where M is number of sensors
                   and N is number of particles.

        Returns:
            Derivative array of shape (N, M).
        """
        dh = []
        for i in range(self.M):
            # cos = np.array([(k) * np.cos((k)*theta[i]) for k in range(self.ms[i])])
            # sin = np.array([(k+2) * np.sin((k+2)*theta[i]) for k in range(self.mc[i])])
            # sin = np.array([2 * np.sin(2*theta[i])])
            cos = np.array(
                [(k + 1.0) * np.cos((k + 1.0) * theta[i]) for k in range(self.ms[i])]
            )
            sin = np.array(
                [(k + 2.0) * np.sin((k + 2.0) * theta[i]) for k in range(self.mc[i])]
            )
            dh_i = -self.c[i] @ sin + self.s[i] @ cos
            dh.append(dh_i)
        dh = np.array(dh).T
        return dh

    def g_descent(self, dI: np.ndarray, gradient: np.ndarray) -> None:
        """Update coefficients using gradient descent.

        Args:
            dI: Gradient step size array of shape (M,).
            gradient: Gradient array of shape (M, 3) with columns
                     [sin_bar, sin2_bar, cos2_bar].
        """
        self.s[:, 0] -= dI * gradient[:, 0]
        self.s[:, 1] -= dI * gradient[:, 1]
        self.c[:, 0] -= dI * gradient[:, 2]
        # self.c[0,0] = 0
        # self.c[:,1] -= dI * gradient[:,1]
        # for i in range(self.M):
        #   self.s[i,0] -= dI[i] * gradient[i,0]
        #   self.s[i,1] -= dI[i] * gradient[i,1]
        #   self.s[i,2] -= dI[i] * gradient[i,2]
        #   # self.s[i,3] -= dI[i] * gradient[i,3]
        #   self.c[i,0] -= dI[i] * gradient[i,3]
        #   # self.c[i,1] -= dI[i] * gradient[i,5]
