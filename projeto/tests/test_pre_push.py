import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[2] / ".githooks/pre-push"


@pytest.mark.parametrize(
    "mode", ["success", "local_config", "upload_failure", "binary_tracked", "feature", "delete"]
)
def test_pre_push_blocks_git_when_upload_or_model_policy_fails(tmp_path, mode):
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(tmp_path), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q")
    (tmp_path / "app.py").write_text("# application\n")
    if mode == "binary_tracked":
        (tmp_path / "model.joblib").write_bytes(b"binary")
    git("add", ".")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "test",
    )
    commit = git("rev-parse", "HEAD")
    if mode == "local_config":
        git("config", "--local", "fraud.storageAccountUrl", "https://local.blob.core.windows.net")
        git("config", "--local", "fraud.storageContainer", "local-models")
    fake_python = tmp_path / "python"
    log = tmp_path / "sync.json"
    fake_python.write_text(
        f"#!{sys.executable}\n"
        + """
import json
import os
import sys
from pathlib import Path
if sys.argv[1] == "-c":
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
Path(os.environ["SYNC_LOG"]).write_text(json.dumps(sys.argv[1:]))
sys.exit(7 if os.environ["SYNC_MODE"] == "upload_failure" else 0)
"""
    )
    fake_python.chmod(0o755)
    branch = "refs/heads/feature" if mode == "feature" else "refs/heads/main"
    local = "0" * 40 if mode == "delete" else commit
    result = subprocess.run(
        ["bash", str(HOOK)],
        cwd=tmp_path,
        check=False,
        input=f"refs/heads/main {local} {branch} {'0' * 40}\n",
        text=True,
        capture_output=True,
        timeout=15,
        env={
            **os.environ,
            "PYTHON_BIN": str(fake_python),
            "MODEL_STORAGE_ACCOUNT_URL": (
                "https\\://<conta-storage>.blob.core.windows.net"
                if mode == "local_config"
                else "https://example.blob.core.windows.net"
            ),
            "MODEL_STORAGE_CONTAINER": "models",
            "SYNC_LOG": str(log),
            "SYNC_MODE": mode,
        },
    )
    if mode == "binary_tracked":
        assert result.returncode == 1
        assert "não podem ser enviados" in result.stderr
        assert not log.exists()
    elif mode in ("feature", "delete"):
        assert result.returncode == 0
        assert not log.exists()
    else:
        assert result.returncode == (7 if mode == "upload_failure" else 0), result.stderr
        arguments = json.loads(log.read_text())
        assert arguments[:4] == ["-m", "fraud_detection", "models", "sync"]
        assert arguments[arguments.index("--commit") + 1] == commit
        assert arguments[arguments.index("--account-url") + 1] == (
            "https://local.blob.core.windows.net"
            if mode == "local_config"
            else "https://example.blob.core.windows.net"
        )
        assert arguments[arguments.index("--container") + 1] == (
            "local-models" if mode == "local_config" else "models"
        )
