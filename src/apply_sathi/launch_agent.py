"""Render, install and remove the launchd LaunchAgent that keeps `apply-sathi run` alive."""

import contextlib
import os
import plistlib
import re
import subprocess
from collections.abc import Callable
from pathlib import Path

from apply_sathi.profiles import validate_profile_id

LABEL = "local.apply-sathi"
LAUNCHCTL = "/bin/launchctl"
RESTART_THROTTLE_SECONDS = 300
# A `launchctl print-disabled` line for this label; older macOS says "true" for disabled.
_DISABLED_ENTRY = re.compile(rf'^\s*"{re.escape(LABEL)}"\s*=>\s*(?:disabled|true)\s*$', re.M)

Runner = Callable[..., subprocess.CompletedProcess[str]]


class ServiceDisabledError(Exception):
    """macOS has the service turned off (`launchctl disable`), so launchd will not load it."""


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


def _is_disabled(run: Runner) -> bool:
    listing = run(
        [LAUNCHCTL, "print-disabled", _domain()], check=True, capture_output=True, text=True
    )
    return _DISABLED_ENTRY.search(listing.stdout) is not None


def install(plist: bytes, path: Path, run: Runner = subprocess.run) -> None:
    """Replace the agent and start it. Checks come first, so a refusal leaves the old one as is."""
    if _is_disabled(run):
        raise ServiceDisabledError(
            "macOS has the apply-sathi service turned off. Turn it back on with "
            f"`launchctl enable {_domain()}/{LABEL}`, then run this again"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        run([LAUNCHCTL, "bootout", f"{_domain()}/{LABEL}"], check=False)
    try:
        path.write_bytes(plist)
        path.chmod(0o644)
        run([LAUNCHCTL, "bootstrap", _domain(), str(path)], check=True)
    except BaseException:
        with contextlib.suppress(OSError):  # keep the real error, not a failed cleanup
            path.unlink(missing_ok=True)  # do not leave a half-installed agent to load at login
        raise


def uninstall(path: Path, run: Runner = subprocess.run) -> bool:
    if not path.exists():
        return False
    run([LAUNCHCTL, "bootout", f"{_domain()}/{LABEL}"], check=False)
    path.unlink()
    return True
