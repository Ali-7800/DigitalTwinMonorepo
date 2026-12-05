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


if __name__ == "__main__":
    test_force_step_and_reset()
