"""Check the timestep contract passed to SB3 without running a game."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest


@pytest.mark.parametrize("resume", [False, True])
def test_learn_requests_additional_steps(monkeypatch, tmp_path, resume):
    runtime = MagicMock()
    runtime.ACTION_SET_MAP = {"right_only": [["NOOP"]]}
    monkeypatch.setitem(sys.modules, "mario_runtime", runtime)
    monkeypatch.setitem(sys.modules, "rnd", MagicMock())
    spec = importlib.util.spec_from_file_location(
        "train_under_test", Path(__file__).resolve().parents[1] / "train_mario.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.PPO = MagicMock()
    model = module.PPO.load.return_value if resume else module.PPO.return_value
    model.num_timesteps = 1_000_000 if resume else 0
    module.resolve_device = MagicMock(return_value="cpu")
    module.resume_custom_objects = MagicMock(return_value={})
    module.apply_requested_action_bias = MagicMock()
    module.build_callbacks = MagicMock(return_value=[])
    module.CallbackList = MagicMock()
    argv = ["train_mario.py", "--timesteps", "100", "--run-dir", str(tmp_path)]
    if resume:
        argv.extend(["--resume-model", str(tmp_path / "checkpoint.zip")])
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    kwargs = model.learn.call_args.kwargs
    assert kwargs["total_timesteps"] == 100
    assert kwargs["reset_num_timesteps"] is not resume
    assert runtime.write_json.call_args.args[0]["target_total_timesteps"] == (
        1_000_100 if resume else 100
    )
