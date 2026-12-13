"""The test run itself must not pick up real keys."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from support_agent import observability
from support_agent.config import get_settings

ROOT = Path(__file__).parent.parent


def test_no_plugin_loads_the_env_file_into_the_tests() -> None:
    """The DeepEval plugin does that at startup, which would switch tracing on."""
    # A plain bool, so a failure never prints the environment.
    safe = "deepeval" not in sys.modules or os.environ.get("DEEPEVAL_DISABLE_DOTENV") == "1"
    assert safe
    assert get_settings().llm_api_key.get_secret_value() == "not-a-real-key"
    assert observability.get_client() is None


def test_importing_the_judge_does_not_load_the_env_file(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SHOULD_NOT_BE_LOADED=1\n", encoding="utf-8")
    code = "import os, evals.judge; print(os.environ.get('SHOULD_NOT_BE_LOADED'))"
    env = {k: v for k, v in os.environ.items() if not k.startswith("DEEPEVAL")}
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env={**env, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "None"


def test_the_model_runtime_sends_no_usage_data() -> None:
    """ONNX Runtime reports to its vendor unless this is set before it starts."""
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    code = (
        "import sys, os, support_agent; "
        "print(os.environ.get('ORT_DISABLE_TELEMETRY'), 'onnxruntime' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["1", "False"]
