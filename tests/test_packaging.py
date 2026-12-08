"""Source files must not be hidden from git by .gitignore."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("minkocc", "scripts", "tests", "configs", "docs", "docker")
SOURCE_SUFFIXES = (".py", ".yaml", ".md", ".sh", ".toml")


def test_no_source_file_is_git_ignored():
    """A bare ``data`` pattern once kept the whole ``minkocc/data`` package
    out of the repository, while everything worked in the working tree."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    listing = subprocess.run(
        ["git", "ls-files", "--others", "--ignored", "--exclude-standard", "--", *SOURCE_DIRS],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if listing.returncode != 0:
        pytest.skip("not a git checkout")
    hidden = [f for f in listing.stdout.splitlines() if f.endswith(SOURCE_SUFFIXES)]
    assert not hidden, f"ignored by .gitignore, so never committed: {hidden}"
