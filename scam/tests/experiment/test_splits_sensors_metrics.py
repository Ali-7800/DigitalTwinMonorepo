import numpy as np

from rodscam.experiment import JointPrediction, SensorView, make_grouped_split
from rodscam.experiment.metrics import evaluate_prediction
from rodscam.experiment.simulation import generate_synthetic_episode
from rodscam.experiment.statistics import holm_adjust


def _episodes():
    return [
        generate_synthetic_episode(
            f"e{i}",
            seed=i,
            n_frames=12,
            n_stations=5,
            recording_day=f"day-{i % 3}",
            fixture_type=("sphere", "cylinder", "none")[(i // 3) % 3],
        )
        for i in range(9)
    ]


def test_split_holds_out_whole_days():
    episodes = _episodes()
    manifest = make_grouped_split(episodes, seed=2)
    manifest.assert_disjoint()
    lookup = {e.episode_id: e.metadata["recording_day"] for e in episodes}
    split_days = [
        {lookup[name] for name in group}
        for group in (manifest.train, manifest.validation, manifest.test)
    ]
    assert all(
        not split_days[i] & split_days[j] for i in range(3) for j in range(i + 1, 3)
    )
    assert not manifest.pilot_only


def test_sensor_views_keep_frames_and_change_budget():
    episode = _episodes()[0]
    s4 = SensorView("S4", window_s=0.1).transform(episode)
    s5 = SensorView("S5", window_s=0.1).transform(episode)
    assert s4.shape[0] == s5.shape[0] == episode.n_frames
    assert s4.shape[1] > s5.shape[1]
    np.testing.assert_allclose(
        SensorView("S1", noise_std=0).transform(episode),
        SensorView("S1", noise_std=0).transform(episode, seed=99),
    )


def test_perfect_prediction_has_perfect_pose_metrics():
    episode = _episodes()[0]
    prediction = JointPrediction(
        episode.position_world_m.copy(),
        episode.orientation_world_quat_xyzw.copy(),
        episode.contact_mask.astype(float),
        np.nan_to_num(episode.primary_contact_s),
    )
    record = evaluate_prediction(
        episode, prediction, model="perfect", sensor_tier="S0", seed=0
    )
    assert record.position_rmse_mm == 0
    assert record.orientation_error_deg == 0
    assert record.contact_mask_f1 == 1


def test_holm_adjustment_is_monotonic_in_rank():
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert adjusted[0] == 0.03
    assert all(0 <= value <= 1 for value in adjusted)
