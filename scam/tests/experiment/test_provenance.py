import pytest

from rodscam.experiment import create_run_directory, write_provenance


def test_run_directory_refuses_overwrite_and_changed_resume(tmp_path):
    config = {"run_id": "fixed", "seed": 1}
    run = create_run_directory(config, tmp_path)
    assert run.name == "fixed"
    with pytest.raises(FileExistsError):
        create_run_directory(config, tmp_path)
    assert create_run_directory(config, tmp_path, resume=True) == run
    with pytest.raises(ValueError, match="configuration hash changed"):
        create_run_directory({"run_id": "fixed", "seed": 2}, tmp_path, resume=True)


def test_provenance_refuses_changed_inputs_on_resume(tmp_path):
    run = create_run_directory({"run_id": "fixed"}, tmp_path)
    source = tmp_path / "input.csv"
    source.write_text("first", encoding="utf-8")
    write_provenance(run, config={"run_id": "fixed"}, inputs=[source], repo=tmp_path)
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="input hashes changed"):
        write_provenance(
            run, config={"run_id": "fixed"}, inputs=[source], repo=tmp_path
        )
