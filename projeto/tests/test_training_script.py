import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


@pytest.mark.parametrize("mode", ["success", "train_error", "invalid_config"])
def test_training_script_uses_yaml_thresholds_and_stops_on_errors(tmp_path, mode):
    configs, binaries = tmp_path / "configs", tmp_path / "bin"
    configs.mkdir()
    binaries.mkdir()
    for index, threshold in enumerate((0.5, 0.8), start=1):
        config = {
            "model_type": "random_forest",
            "threshold": threshold,
            "random_state": None,
            "n_estimators": index * 5,
        }
        if mode == "invalid_config" and index == 2:
            config["threshold"] = 2
        (configs / f"random_forest-v{index}.yaml").write_text(yaml.safe_dump(config))
    fake_curl = binaries / "curl"
    fake_curl.write_text(
        f"#!{sys.executable}\n"
        + """
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
url = next(arg for arg in args if arg.startswith("https://"))
log = Path(os.environ["FAKE_CURL_LOG"])
if url.endswith("/health/live"):
    with log.open("a") as stream:
        stream.write(json.dumps({"url": url}) + "\\n")
    print('{"status":"alive","loaded_models":[]}')
    sys.exit(0)
request = json.loads(Path(args[args.index("--data-binary") + 1][1:]).read_text())
with log.open("a") as stream:
    stream.write(json.dumps({"url": url, "request": request}) + "\\n")
response_path = Path(args[args.index("--output") + 1])
if os.environ["FAKE_MODE"] == "train_error":
    response_path.write_text('{"error":{"code":"training_busy","message":"busy"}}')
    sys.exit(22)
response_path.write_text(json.dumps({
    "model_version": request["configuration_artifact"],
    "artifact_directory": "/outputs/training/example",
    "files": ["random_forest-example.joblib"],
}))
"""
    )
    fake_curl.chmod(0o755)
    log = tmp_path / "calls.jsonl"
    env = {
        **os.environ,
        "PATH": f"{binaries}{os.pathsep}{os.environ['PATH']}",
        "PYTHON_BIN": sys.executable,
        "API_URL": "https://example.invalid/",
        "TRAINING_CONFIG_DIR": str(configs),
        "TRAINING_RESULTS_DIR": str(tmp_path / "results"),
        "FAKE_CURL_LOG": str(log),
        "FAKE_MODE": mode,
    }
    script = Path(__file__).resolve().parents[1] / "examples/train_models.sh"
    result = subprocess.run(
        ["bash", str(script)],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    if mode == "invalid_config":
        assert result.returncode != 0
        assert calls == []  # Os dois YAMLs são validados antes do primeiro POST.
    elif mode == "train_error":
        assert result.returncode == 22
        assert len(calls) == 2  # Liveness + primeiro treino; não envia o segundo.
        assert "training_busy" in result.stderr
        assert len(list((tmp_path / "results").glob("*/v1-response.json"))) == 1
    else:
        assert result.returncode == 0, result.stderr
        assert len(calls) == 3
        assert calls[0]["url"].endswith("/health/live")
        assert [call["request"]["threshold"] for call in calls[1:]] == [0.5, 0.8]
        assert [call["request"]["configuration_artifact"] for call in calls[1:]] == [
            "random_forest-v1.yaml",
            "random_forest-v2.yaml",
        ]
        assert len(list((tmp_path / "results").glob("*/*-response.json"))) == 2
