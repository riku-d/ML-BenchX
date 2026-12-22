"""The .env file, and the three things about it that could go wrong quietly.

Settings arrive from two places — the environment, and a file at the repository root —
and the interesting cases are all about which one wins and when. Each is a mistake that
would not announce itself: a stale file overruling production, the suite reading a
developer's own settings, or a key reaching somewhere it is read back out.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from app import config

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"


def _read_settings(env_file: Path | None, environ: dict[str, str], expr: str) -> str:
    """Import config in a fresh interpreter and print one expression.

    A subprocess because the file is read at import, and `config` is already imported
    here. Re-importing it in-process would not re-run the loader, so a test that did
    that would pass without testing anything.
    """
    env = {
        "PATH": os.environ["PATH"],
        "HOME": os.environ.get("HOME", ""),
        # So the loader is not skipped: it stands down when pytest is in sys.modules,
        # and a plain subprocess has no pytest.
        **environ,
    }
    if env_file is not None:
        env["MLBENCHX_ENV_FILE"] = str(env_file)
    out = subprocess.run(
        [sys.executable, "-c", f"from app import config; print({expr})"],
        cwd=BACKEND, env=env, capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_a_setting_in_the_file_is_read(tmp_path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("MLBENCHX_ONEHOT_MAX_CARDINALITY=25\n")

    assert _read_settings(env_file, {}, "config.ONEHOT_MAX_CARDINALITY") == "25"


def test_the_environment_beats_the_file(tmp_path) -> None:
    """The one that matters in production.

    A secret manager or a systemd unit puts the real value in the environment. A `.env`
    left in the image must not overrule it, or a deployment silently runs on whatever
    was committed months ago.
    """
    env_file = tmp_path / ".env"
    env_file.write_text("MLBENCHX_ONEHOT_MAX_CARDINALITY=25\n")

    got = _read_settings(
        env_file, {"MLBENCHX_ONEHOT_MAX_CARDINALITY": "7"},
        "config.ONEHOT_MAX_CARDINALITY",
    )
    assert got == "7", "the file overruled the environment"


def test_a_missing_file_is_not_an_error(tmp_path) -> None:
    """Nobody has to create one. The defaults are the product."""
    assert _read_settings(
        tmp_path / "does-not-exist.env", {}, "config.ONEHOT_MAX_CARDINALITY"
    ) == str(config.ONEHOT_MAX_CARDINALITY)


def test_the_suite_does_not_read_a_developers_own_file() -> None:
    """Why this is pinned.

    The suite asserts that the advisor is off and that labels are not sent. If a
    `.env` on one machine could reach these values, the same commit would pass there
    and fail elsewhere, and a green run would stop being evidence about the code.
    """
    assert "pytest" in sys.modules
    assert config.LLM_ENABLED is False
    assert config.LLM_SEND_CATEGORY_LABELS is False


def test_the_file_is_ignored_by_git() -> None:
    """It is where the key is meant to live, so it must not be committable.

    `.env.example` must stay committable, since it is the documentation.
    """
    def ignored(path: str) -> bool:
        return subprocess.run(
            ["git", "check-ignore", "-q", path], cwd=ROOT, capture_output=True
        ).returncode == 0

    assert ignored(".env"), ".env is committable — a key there could be committed"
    assert ignored("backend/.env")
    assert not ignored(".env.example"), ".env.example is the documentation"


def test_the_example_file_holds_no_key() -> None:
    example = (ROOT / ".env.example").read_text()

    assert "MLBENCHX_GEMINI_API_KEY=" in example, "the key should be listed"
    key_line = next(
        line for line in example.splitlines()
        if line.startswith("MLBENCHX_GEMINI_API_KEY=")
    )
    assert key_line == "MLBENCHX_GEMINI_API_KEY=", f"a value is filled in: {key_line!r}"
    assert "AIza" not in example, "something that looks like a Google key is in here"


def test_every_setting_the_example_names_exists(tmp_path) -> None:
    """A file that documents a variable the code does not read is worse than silence:
    someone sets it, nothing happens, and they go looking for the bug elsewhere."""
    example = (ROOT / ".env.example").read_text()
    named = {
        line.split("=", 1)[0].lstrip("# ").strip()
        for line in example.splitlines()
        if "MLBENCHX_" in line and "=" in line
    }
    assert named, "no settings found in the example file"

    from app.services.advisor import gemini

    for name in sorted(named):
        if name == gemini.ENV_KEY:
            # The one setting config.py deliberately does not define. The key is read
            # in gemini.py and nowhere else, so that it cannot reach a settings dump,
            # a log line or an error message by way of this module. Asserted rather
            # than excused, because "config.py does not define the key" is a property
            # worth keeping.
            assert not hasattr(config, name.removeprefix("MLBENCHX_"))
            continue
        constant = name.removeprefix("MLBENCHX_")
        assert hasattr(config, constant), (
            f".env.example names {name}, which config.py does not define"
        )


def test_a_value_in_the_file_does_not_reach_an_api_response(tmp_path) -> None:
    """The key is read in one module. Nothing should read it back out.

    Not a test of the loader so much as of the boundary the loader makes easier to
    cross: now that a key sits in a file the app reads at import, the question "can it
    come back out of an endpoint" is worth asking directly.
    """
    from fastapi.testclient import TestClient

    from app.main import app
    from app.services.advisor import gemini

    secret = "AIzaSyFAKE-not-a-real-key-000000000000000"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(gemini.ENV_KEY, secret)
        with TestClient(app) as client:
            bodies = [
                client.get("/api/advisor/status").text,
                client.get("/api/datasets").text,
                client.get("/api/health").text,
            ]

    for body in bodies:
        assert secret not in body
        assert secret[:8] not in body
