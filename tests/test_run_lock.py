"""The one-apply-sathi-at-a-time lock. flock locks are per open file, so one process can test both
sides."""

import stat
from pathlib import Path

import pytest

from apply_sathi.run_lock import RUN_LOCK_FILENAME, RunLockBusy, hold_run_lock, run_lock_holder


def test_second_holder_is_refused_with_the_first_holders_id(tmp_path: Path) -> None:
    with (
        hold_run_lock(tmp_path, "alpha"),
        pytest.raises(RunLockBusy, match="apply-sathi is already running for alpha") as busy,
        hold_run_lock(tmp_path, "beta"),
    ):
        pytest.fail("the second holder must not get the lock")
    assert busy.value.holder == "alpha"


def test_lock_is_released_when_the_holder_exits(tmp_path: Path) -> None:
    with hold_run_lock(tmp_path, "alpha"):
        pass
    with hold_run_lock(tmp_path, "beta"):
        assert run_lock_holder(tmp_path) == "beta"


def test_lock_is_released_when_the_holder_raises(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError), hold_run_lock(tmp_path, "alpha"):
        raise RuntimeError("boom")
    assert run_lock_holder(tmp_path) is None


def test_holder_is_none_when_free_and_the_id_when_held(tmp_path: Path) -> None:
    assert run_lock_holder(tmp_path) is None
    with hold_run_lock(tmp_path, "alpha"):
        assert run_lock_holder(tmp_path) == "alpha"
    assert run_lock_holder(tmp_path) is None


def test_lock_file_is_private(tmp_path: Path) -> None:
    with hold_run_lock(tmp_path, "alpha"):
        mode = stat.S_IMODE((tmp_path / RUN_LOCK_FILENAME).stat().st_mode)
    assert mode == 0o600


def test_unreadable_holder_text_is_not_echoed(tmp_path: Path) -> None:
    (tmp_path / RUN_LOCK_FILENAME).write_text("\x1b[31mevil\n")
    with hold_run_lock(tmp_path, "alpha"):
        (tmp_path / RUN_LOCK_FILENAME).write_text("\x1b[31mevil\n")
        assert run_lock_holder(tmp_path) == "another profile"
