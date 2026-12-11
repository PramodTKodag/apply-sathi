import os
import plistlib
import subprocess
from pathlib import Path

import pytest

from apply_sathi.launch_agent import (
    LABEL,
    ServiceDisabledError,
    install,
    plist_path,
    render_plist,
    uninstall,
)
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


def print_disabled_output(*entries: str) -> str:
    """What `launchctl print-disabled gui/<uid>` prints, one `"label" => state` line each."""
    lines = "".join(f"\t\t{entry}\n" for entry in entries)
    return f"disabled services = {{\n{lines}\t}}\n"


class FakeRun:
    def __init__(self, disabled_output: str = "", fail_on: str | None = None) -> None:
        self.calls: list[list[str]] = []
        self.disabled_output = disabled_output
        self.fail_on = fail_on

    def __call__(
        self, args: list[str], check: bool, **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append(args)
        if args[1] == self.fail_on:
            raise subprocess.CalledProcessError(5, args)
        stdout = self.disabled_output if args[1] == "print-disabled" else ""
        return subprocess.CompletedProcess(args, 0, stdout=stdout)

    @property
    def subcommands(self) -> list[str]:
        return [call[1] for call in self.calls]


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
    assert run.subcommands == ["print-disabled", "bootout", "bootstrap"]


@pytest.mark.parametrize("state", ["disabled", "true"])  # "true" on older macOS
def test_install_refuses_a_service_macos_has_disabled(tmp_path: Path, state: str) -> None:
    path = plist_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"old")
    run = FakeRun(print_disabled_output(f'"{LABEL}" => {state}'))

    with pytest.raises(ServiceDisabledError) as refused:
        install(render(tmp_path), path, run=run)

    assert f"launchctl enable gui/{os.getuid()}/{LABEL}" in str(refused.value)
    assert run.calls == [["/bin/launchctl", "print-disabled", f"gui/{os.getuid()}"]]
    assert path.read_bytes() == b"old"  # nothing touched: the old agent stays as it was


@pytest.mark.parametrize(
    "entries",
    [
        (f'"{LABEL}" => enabled',),
        (f'"{LABEL}" => false',),
        (f'"{LABEL}.other" => disabled', '"com.example.agent" => disabled'),
        (),
    ],
)
def test_install_goes_ahead_unless_this_service_is_disabled(
    tmp_path: Path, entries: tuple[str, ...]
) -> None:
    path = plist_path(tmp_path)
    run = FakeRun(print_disabled_output(*entries))
    install(render(tmp_path), path, run=run)
    assert run.subcommands == ["print-disabled", "bootstrap"]
    assert path.read_bytes() == render(tmp_path)


def test_failed_disabled_check_leaves_the_old_agent_alone(tmp_path: Path) -> None:
    path = plist_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"old")
    run = FakeRun(fail_on="print-disabled")

    with pytest.raises(subprocess.CalledProcessError):
        install(render(tmp_path), path, run=run)

    assert run.subcommands == ["print-disabled"]
    assert path.read_bytes() == b"old"


def test_failed_bootstrap_removes_the_new_plist(tmp_path: Path) -> None:
    path = plist_path(tmp_path)
    run = FakeRun(fail_on="bootstrap")

    with pytest.raises(subprocess.CalledProcessError):
        install(render(tmp_path), path, run=run)

    assert not path.exists()  # no half-installed agent left to load at the next login


def test_failed_write_removes_the_partial_plist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = plist_path(tmp_path)

    def write_then_fail(self: Path, data: bytes) -> int:
        with self.open("wb") as handle:
            handle.write(data[:10])
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_bytes", write_then_fail)

    with pytest.raises(OSError, match="disk full"):
        install(render(tmp_path), path, run=FakeRun())

    assert not path.exists()


def test_plist_refuses_an_invalid_profile_id(tmp_path: Path) -> None:
    with pytest.raises(ProfileError, match="not a valid profile id"):
        render_plist(
            python=Path("/usr/bin/python3"),
            project_root=tmp_path,
            profile_id="External Drive Beta",
            path_env="/usr/bin",
            log_dir=tmp_path / "logs",
        )
