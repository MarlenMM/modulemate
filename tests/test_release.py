import subprocess
from pathlib import Path

import pytest

from scripts import check_release


@pytest.mark.parametrize(
    "name",
    [
        "local/weights.safetensors",
        "other/weights.GGUF",
        "notes/private.db-wal",
        "notes/private.sqlite3-shm",
        "project/.env.local",
        "trial/data/uploads.txt",
        ".streamlit/secrets.toml",
        "old/network.pt",
    ],
)
def test_private_artifacts_are_refused(name):
    assert check_release.forbidden(name)


def test_model_coefficients_and_example_are_publishable():
    assert not check_release.forbidden(".env.example")
    assert not check_release.forbidden("modulemate/models/evidence-reader.json")


@pytest.mark.parametrize(
    "example",
    [
        b"/Users/" + b"example/Documents",
        b"sk-" + b"X" * 35,
        b"ghp_" + b"Y" * 35,
        b"AIza" + b"Z" * 35,
    ],
)
def test_never_print_matched_text(example):
    issues = list(check_release.inspect_content(example, "file"))
    assert issues and example.decode() not in str(issues)


def test_history_check_finds_removed_personal_data(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "-c",
                "commit.gpgsign=false",
                *args,
            ],
            check=True,
            cwd=tmp_path,
        )

    monkeypatch.setattr(check_release, "ROOT", tmp_path)
    git("init", "-q")
    p = Path(tmp_path) / "previous.txt"
    p.write_text("/Users/" + "example/private/notes.txt")
    git("add", p.name)
    git("commit", "-qm", "fixture")
    git("rm", "-q", p.name)
    git("commit", "-qm", "removed")
    issues = check_release.inspect_history()
    assert (
        len(issues) == 1 and "personal home directory" in issues[0] and "example" not in issues[0]
    )
