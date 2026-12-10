import plistlib
from pathlib import Path

import pytest

from apply_sathi.launch_agent import LABEL, install, plist_path, render_plist, uninstall
from apply_sathi.profiles import ProfileError


def render(tmp_path: Path) -> bytes:
    return render_plist(
        python=Path("/proj/.venv/bin/python"),
        project_root=Path("/proj"),
        profile_id="alpha",
        path_env="/opt/homebrew/bin:/usr/bin:/bin",
        log_dir=Path("/proj/data/logs"),
    )


def test_plist_runs_the_daemon_without_secrets(tmp_path: Path) -> None:
    data = plistlib.loads(render(tmp_path))
    assert data["Label"] == LABEL
    assert data["ProgramArguments"] == [
        "/proj/.venv/bin/python",
        "-m",
        "apply_sathi",
        "--root",
        "/proj",
        "run",
        "--profile",
        "alpha",
    ]
    assert data["EnvironmentVariables"] == {"PATH": "/opt/homebrew/bin:/usr/bin:/bin"}
    assert data["KeepAlive"] == {"SuccessfulExit": False}
    assert data["ThrottleInterval"] == 300
    assert data["Umask"] == 0o077


def test_plist_runs_the_given_profile_from_the_repo_root(tmp_path: Path) -> None:
    data = plistlib.loads(
        render_plist(
            python=Path("/usr/bin/python3"),
            project_root=tmp_path,
            profile_id="alpha",
            path_env="/usr/bin",
            log_dir=tmp_path / "profiles" / "alpha" / "data" / "logs",
        )
    )
    assert data["ProgramArguments"][-5:] == ["--root", str(tmp_path), "run", "--profile", "alpha"]
    assert data["WorkingDirectory"] == str(tmp_path)
    assert data["StandardErrorPath"].startswith(str(tmp_path / "profiles" / "alpha"))


def test_plist_holds_only_the_known_keys(tmp_path: Path) -> None:
    assert set(plistlib.loads(render(tmp_path))) == {
        "Label",
        "ProgramArguments",
        "WorkingDirectory",
        "EnvironmentVariables",
        "RunAtLoad",
        "KeepAlive",
        "ThrottleInterval",
        "Umask",
        "StandardOutPath",
        "StandardErrorPath",
    }


class FakeRun:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, args: list[str], check: bool) -> None:
        self.calls.append(args)


def test_install_and_uninstall(tmp_path: Path) -> None:
    path = plist_path(tmp_path)
    run = FakeRun()
    install(render(tmp_path), path, run=run)
    assert path.read_bytes() == render(tmp_path)
    assert run.calls[-1][:2] == ["/bin/launchctl", "bootstrap"]
    assert uninstall(path, run=run)
    assert not path.exists()
    assert run.calls[-1][1] == "bootout"
    assert not uninstall(path, run=run)


def test_second_install_boots_out_the_old_agent_first(tmp_path: Path) -> None:
    path = plist_path(tmp_path)
    run = FakeRun()
    install(render(tmp_path), path, run=run)
    run.calls.clear()
    install(render(tmp_path), path, run=run)
    assert [call[1] for call in run.calls] == ["bootout", "bootstrap"]


def test_plist_refuses_an_invalid_profile_id(tmp_path: Path) -> None:
    with pytest.raises(ProfileError, match="not a valid profile id"):
        render_plist(
            python=Path("/usr/bin/python3"),
            project_root=tmp_path,
            profile_id="External Drive Beta",
            path_env="/usr/bin",
            log_dir=tmp_path / "logs",
        )
