"""scripts/release.py works from any checkout, not only the one it was
written on: the assistant memory's folder follows from the repository path,
and the Drive payload may describe a master that is past the last tag."""

import importlib.util
import os
from pathlib import Path, PureWindowsPath

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "release.py"


@pytest.fixture(scope="module")
def release():
    spec = importlib.util.spec_from_file_location("release_script", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("repo, folder", [
    (r"C:\Users\RIG\Documents\Claude\PeakFinderFitting", "C--Users-RIG-Documents-Claude-PeakFinderFitting"),
    (r"C:\Users\grain\Documents\Claude\Projects\PeakFinderFitting",
     "C--Users-grain-Documents-Claude-Projects-PeakFinderFitting"),
    (r"G:\My Drive\207Bi_paper", "G--My-Drive-207Bi-paper"),
])
def test_the_memory_folder_follows_the_repository_path(release, repo, folder):
    assert release.memory_dir(PureWindowsPath(repo), Path("home")).parts[-3:] == ("projects", folder, "memory")


def test_no_computer_is_written_into_the_script(release):
    assert os.fspath(release.MEMORY) == os.fspath(release.memory_dir(release.REPO, Path.home()))
    assert "C--Users" not in _SCRIPT.read_text(encoding="utf-8")


def test_the_payload_says_whether_master_is_past_the_tag(release):
    at_tag = release.head_state("7.5.0", "aaa", "aaa", 0)
    assert "== tag **`v7.5.0`** (`aaa`)" in at_tag and "later" not in at_tag
    past = release.head_state("7.5.0", "bbb", "aaa", 1)
    assert "**`bbb`**" in past and "(`aaa`" in past and "plus 1 later commit that is not a release" in past
