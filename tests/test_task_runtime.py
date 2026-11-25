"""stage-in / stage-out halves of a task pod, run against file:// storage."""
from __future__ import annotations

import json

import pytest

from pai_k8s.runtime import task_cli


def test_stage_in_then_stage_out_roundtrip(tmp_path, monkeypatch):
    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    (src / "sub" / "a.txt").write_text("hello")
    ml = tmp_path / "ml"
    status = tmp_path / "status"
    status.mkdir()
    monkeypatch.setenv("PAI_ML_ROOT", str(ml))
    monkeypatch.setenv("PAI_STATUS_DIR", str(status))
    monkeypatch.setenv("PAI_INPUTS", json.dumps({"training": src.as_uri()}))
    monkeypatch.setenv("PAI_HYPERPARAMETERS", json.dumps({"max_steps": "5"}))

    assert task_cli.stage_in() == 0
    assert (ml / "input" / "data" / "training" / "sub" / "a.txt").read_text() == "hello"
    assert json.loads((ml / "input" / "config" / "hyperparameters.json").read_text()) == {"max_steps": "5"}

    # "main" writes a model and exits 3.
    (ml / "model" / "w.bin").write_bytes(b"\x00\x01")
    (status / "exit-code").write_text("3\n")
    out = tmp_path / "out"
    monkeypatch.setenv("PAI_OUTPUT_URI", out.as_uri())
    assert task_cli.stage_out() == 3  # main's exit code is propagated
    assert (out / "model" / "w.bin").read_bytes() == b"\x00\x01"


def test_stage_in_missing_input_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("PAI_ML_ROOT", str(tmp_path / "ml"))
    monkeypatch.setenv("PAI_INPUTS", json.dumps({"training": (tmp_path / "nope").as_uri()}))
    with pytest.raises(FileNotFoundError):
        task_cli.stage_in()
