from rodscam.experiment import make_grouped_split
from rodscam.experiment.workflow import (
    generate_simulation_dataset,
    make_paper_assets,
    run_baselines,
    write_dataset_manifest,
)


def test_end_to_end_quick_workflow(tmp_path):
    config = {
        "sample_rate_hz": 20,
        "sensor_tiers": ["S4", "S5"],
        "models": ["mean", "ridge"],
        "seeds": [3],
        "bootstrap_iterations": 20,
        "window_s": 0.1,
        "simulation": {
            "n_episodes": 9,
            "recording_days": 3,
            "n_frames": 12,
            "n_stations": 6,
            "n_tendons": 3,
            "fixtures": ["sphere", "cylinder", "none"],
        },
    }
    run = tmp_path / "run"
    for directory in (
        "episodes",
        "metrics",
        "predictions",
        "checkpoints",
        "figures",
        "tables",
        "logs",
    ):
        (run / directory).mkdir(parents=True, exist_ok=True)
    episodes = generate_simulation_dataset(config, run / "episodes", seed=3)
    write_dataset_manifest(episodes, run / "episodes", run / "dataset_manifest.json")
    split = make_grouped_split(episodes, seed=3)
    records = run_baselines(episodes, split, run, config)
    make_paper_assets(run)
    assert len(records) == 12
    assert (run / "metrics" / "summary.json").exists()
    assert "NaN" not in (run / "metrics" / "summary.json").read_text()
    assert (run / "metrics" / "paired_comparisons.json").exists()
    assert (run / "figures" / "benchmark_summary.pdf").exists()
    assert (run / "tables" / "benchmark_summary.tex").exists()
