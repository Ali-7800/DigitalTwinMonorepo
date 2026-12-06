from fastapi.testclient import TestClient
import numpy as np

from .spirob_api import create_app


def test_force_step_and_reset():
    with TestClient(create_app()) as client:
        initial = client.get("/state").json()
        np.testing.assert_allclose(initial["tip_xyz_m"], [0, 0, -0.26243], atol=1e-6)
        command = {
            "expected_tick": initial["tick"],
            "forces_n": [1, 0, 0, 0, 0, 0],
            "frames": 6,
        }
        assert client.post("/step", json={**command, "forces_n": [1]}).status_code == 422
        assert client.post(
            "/step", json={**command, "forces_n": [-1, 0, 0, 0, 0, 0]}
        ).status_code == 422
        response = client.post("/step", json=command)
        assert response.status_code == 200, response.text
        state = response.json()
        assert state["tick"] == initial["tick"] + 6
        np.testing.assert_allclose(state["sim_time_s"], 0.1)
        np.testing.assert_allclose(state["applied_forces_n"], [0.2, 0, 0, 0, 0, 0])
        assert state["tip_xyz_m"][0] > initial["tip_xyz_m"][0]
        assert client.post("/step", json=command).status_code == 409
        assert client.get("/state").json() == state
        reset = client.post("/reset").json()
        assert reset["tick"] > state["tick"]
        assert reset["sim_time_s"] == 0
        assert reset["applied_forces_n"] == initial["applied_forces_n"]
        np.testing.assert_allclose(reset["tip_xyz_m"], initial["tip_xyz_m"])


def test_rollout(config="configs/maxwell.json"):
    a = {"forces_n": [2, 0, 0, 0, 0, 0], "frames": 2}
    b = {"forces_n": [0, 3, 0, 0, 0, 0]}
    with TestClient(create_app(device="cpu", config=config)) as client:
        base = client.post("/step", json={**a, "expected_tick": 0}).json()
        request = {"expected_tick": base["tick"], "candidates": [[a, b], [b], [a, b]]}
        assert client.post("/rollout", json={**request, "expected_tick": 0}).status_code == 409
        for invalid in ([], [[]], [[a], [{"forces_n": [0]}]], [[{**a, "frames": 0}]]):
            assert client.post("/rollout", json={**request, "candidates": invalid}).status_code == 422
        response = client.post("/rollout", json=request)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["base_tick"] == base["tick"]
        first, other, repeat = result["trajectories"]
        assert first == repeat
        assert other[0]["applied_forces_n"] != first[0]["applied_forces_n"]
        assert client.get("/state").json() == base
        tick = base["tick"]
        for action, predicted in zip((a, b), first, strict=True):
            actual = client.post("/step", json={**action, "expected_tick": tick}).json()
            np.testing.assert_allclose(actual["tip_xyz_m"], predicted["tip_xyz_m"], atol=1e-8)
            assert actual["applied_forces_n"] == predicted["applied_forces_n"]
            assert actual["sim_time_s"] == predicted["sim_time_s"]
            assert actual["tick"] == predicted["tick"]
            tick = actual["tick"]


if __name__ == "__main__":
    test_force_step_and_reset()
    test_rollout()
