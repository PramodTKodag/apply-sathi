"""Render, install and remove the launchd LaunchAgent that keeps `apply-sathi run` alive."""

import os
import plistlib
import subprocess
from collections.abc import Callable
from pathlib import Path

from apply_sathi.profiles import validate_profile_id

LABEL = "local.apply-sathi"
LAUNCHCTL = "/bin/launchctl"
RESTART_THROTTLE_SECONDS = 300

Runner = Callable[..., object]


def plist_path(home: Path) -> Path:
    return home / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def render_plist(
    *, python: Path, project_root: Path, profile_id: str, path_env: str, log_dir: Path
) -> bytes:
    """Only paths, PATH and the profile id go in here. Secrets stay in Keychain."""
    validate_profile_id(profile_id)
    return plistlib.dumps(
        {
            "Label": LABEL,
            "ProgramArguments": [
                str(python),
                "-m",
                "apply_sathi",
                "--root",
                str(project_root),
                "run",
                "--profile",
                profile_id,
            ],
            "WorkingDirectory": str(project_root),
            "EnvironmentVariables": {"PATH": path_env},
            "RunAtLoad": True,
            "KeepAlive": {"SuccessfulExit": False},
            "ThrottleInterval": RESTART_THROTTLE_SECONDS,
            "Umask": 0o077,
            "StandardOutPath": str(log_dir / "launchd.out.log"),
            "StandardErrorPath": str(log_dir / "launchd.err.log"),
        }
    )


def _domain() -> str:
    return f"gui/{os.getuid()}"


def install(plist: bytes, path: Path, run: Runner = subprocess.run) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        run([LAUNCHCTL, "bootout", f"{_domain()}/{LABEL}"], check=False)
    path.write_bytes(plist)
    path.chmod(0o644)
    run([LAUNCHCTL, "bootstrap", _domain(), str(path)], check=True)


def uninstall(path: Path, run: Runner = subprocess.run) -> bool:
    if not path.exists():
        return False
    run([LAUNCHCTL, "bootout", f"{_domain()}/{LABEL}"], check=False)
    path.unlink()
    return True
