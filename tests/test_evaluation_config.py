"""Check evaluation overrides without loading a ROM or a trained policy."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.mark.parametrize("override, expected", [(None, 12), (0, 0), (4, 4)])
def test_evaluation_preserves_saved_noops_unless_overridden(monkeypatch, tmp_path, override, expected):
    runtime = MagicMock()
    config = SimpleNamespace(whole_game=False, initial_noops_exact=12, frame_stack=4)
    runtime.load_env_config_for_model.return_value = config
    runtime.build_rollout_summary.return_value = {
        "average_return": 0,
        "flags_cleared": 0,
        "median_max_x": 0,
    }
    monkeypatch.setitem(sys.modules, "mario_runtime", runtime)
    monkeypatch.setitem(sys.modules, "stable_baselines3", MagicMock())
    spec = importlib.util.spec_from_file_location(
        "evaluate_under_test", Path(__file__).resolve().parents[1] / "evaluate_mario.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = tmp_path / "model.zip"
    model.touch()
    argv = ["evaluate_mario.py", "--model", str(model), "--episodes", "0"]
    if override is not None:
        argv.extend(["--initial-noops-exact", str(override)])
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    assert config.initial_noops_exact == expected
    assert runtime.write_json.call_args.args[0]["initial_noops_exact"] == expected
