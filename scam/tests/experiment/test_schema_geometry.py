import numpy as np
import pytest

from rodscam.experiment import (
    derive_contact_labels,
    integrate_strain_se3,
    load_episode,
    save_episode,
)
from rodscam.experiment.metrics import quaternion_geodesic_deg
from rodscam.experiment.simulation import generate_synthetic_episode


def test_episode_round_trip(tmp_path):
    episode = generate_synthetic_episode("round-trip", n_frames=10, n_stations=5)
    save_episode(episode, tmp_path / "episode")
    restored = load_episode(tmp_path / "episode")
    assert restored.metadata == episode.metadata
    np.testing.assert_allclose(restored.position_world_m, episode.position_world_m)
    np.testing.assert_array_equal(restored.contact_mask, episode.contact_mask)


def test_validation_rejects_nonmonotonic_time(tmp_path):
    episode = generate_synthetic_episode("invalid", n_frames=10, n_stations=5)
    episode.time_s[3] = episode.time_s[2]
    with pytest.raises(ValueError, match="strictly increasing"):
        save_episode(episode, tmp_path / "invalid")


def test_quaternion_error_is_sign_invariant():
    q = np.array([[[0.0, 0.0, 0.0, 1.0]]])
    np.testing.assert_allclose(quaternion_geodesic_deg(q, -q), 0.0)


def test_sphere_and_cylinder_contact_are_analytic():
    position = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
    station = np.array([0.0, 1.0, 2.0])
    sphere = {"type": "sphere", "center_world_m": [1.0, 0.2, 0.0], "radius_m": 0.1}
    cylinder = {
        "type": "cylinder",
        "center_world_m": [1.0, 0.2, 0.0],
        "orientation_world_quat_xyzw": [0, 0, 0, 1],
        "radius_m": 0.1,
        "length_m": 1.0,
    }
    for fixture in (sphere, cylinder):
        mask, present, primary, multiple = derive_contact_labels(
            position, station, fixture, arm_radius_m=0.1, tolerance_m=1e-12
        )
        np.testing.assert_array_equal(mask, [[False, True, False]])
        assert present[0] and primary[0] == 1.0 and not multiple[0]


def test_straight_strain_integration_is_exact():
    station = np.linspace(0, 0.3, 10)
    kappa = np.zeros((2, 10, 3))
    sigma = np.zeros_like(kappa)
    sigma[..., 0] = 1.0
    position, quaternion = integrate_strain_se3(kappa, sigma, station)
    np.testing.assert_allclose(
        position[..., 0], np.broadcast_to(station, (2, 10)), atol=1e-12
    )
    np.testing.assert_allclose(position[..., 1:], 0.0, atol=1e-12)
    np.testing.assert_allclose(
        quaternion, np.broadcast_to([0, 0, 0, 1], (2, 10, 4)), atol=1e-12
    )
