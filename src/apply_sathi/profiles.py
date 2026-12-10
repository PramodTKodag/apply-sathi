"""Profiles: one folder per person under <repo>/profiles/, plus which one the bot runs."""

import os
import re
import tempfile
from pathlib import Path

PROFILES_DIRNAME = "profiles"
ACTIVE_FILENAME = "active"
EXAMPLE_CONFIG_DIR = Path("config")
CONFIG_NAMES = ("profile", "search")
PROFILE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{1,30}$")
_PRIVATE_DIR_MODE = 0o700
_PRIVATE_FILE_MODE = 0o600


class ProfileError(Exception):
    """A profile id is invalid or missing, or no profile is active."""


def validate_profile_id(profile_id: str) -> str:
    """Ids end up in paths, Keychain service names and launchd arguments: keep them plain."""
    if not PROFILE_ID_PATTERN.fullmatch(profile_id):
        raise ProfileError(
            f"{profile_id!r} is not a valid profile id: use 2-31 lowercase letters, digits "
            "or '-', starting with a letter or digit"
        )
    return profile_id


def profiles_dir(repo_root: Path) -> Path:
    return repo_root / PROFILES_DIRNAME


def profile_root(repo_root: Path, profile_id: str) -> Path:
    return profiles_dir(repo_root) / validate_profile_id(profile_id)


def list_profile_ids(repo_root: Path) -> list[str]:
    directory = profiles_dir(repo_root)
    if not directory.is_dir():
        return []
    return sorted(
        entry.name
        for entry in directory.iterdir()
        if entry.is_dir() and not entry.is_symlink() and PROFILE_ID_PATTERN.fullmatch(entry.name)
    )


def read_active(repo_root: Path) -> str | None:
    try:
        text = (profiles_dir(repo_root) / ACTIVE_FILENAME).read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    return text or None


def write_active(repo_root: Path, profile_id: str) -> None:
    """Atomic: a reader sees the old id or the new one, never a half-written file."""
    _require_profile_dir(repo_root, profile_id)
    directory = profiles_dir(repo_root)
    descriptor, temp_name = tempfile.mkstemp(dir=directory, prefix=".active.")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(profile_id + "\n")
        os.replace(temp_name, directory / ACTIVE_FILENAME)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def resolve_profile(repo_root: Path, requested: str | None) -> str:
    """The profile a command acts on: the one asked for, else the active one."""
    profile_id = requested if requested is not None else read_active(repo_root)
    if profile_id is None:
        raise ProfileError(
            "No active profile. Run `apply-sathi profile use <id>`, or pass --profile <id>."
        )
    _require_profile_dir(repo_root, profile_id)
    return profile_id


def _require_profile_dir(repo_root: Path, profile_id: str) -> None:
    root = profile_root(repo_root, profile_id)
    if root.is_symlink():
        raise _symlinked_profile_error(profile_id, root)
    if not root.is_dir():
        raise ProfileError(
            f"Profile {profile_id!r} does not exist. Run `apply-sathi profile list`."
        )


def _symlinked_profile_error(profile_id: str, root: Path) -> ProfileError:
    """A symlinked profile would read and write wherever the link points, maybe another
    profile's data."""
    return ProfileError(
        f"Profile {profile_id!r} is a symlink ({root}). A profile must be a real folder "
        "under profiles/."
    )


def create_profile(repo_root: Path, profile_id: str) -> Path:
    """Make profiles/<id>/ from the example configs. Never overwrites an existing profile."""
    root = profile_root(repo_root, profile_id)
    examples = [repo_root / EXAMPLE_CONFIG_DIR / f"{name}.example.yaml" for name in CONFIG_NAMES]
    missing = [str(path) for path in examples if not path.is_file()]
    if missing:
        raise ProfileError("missing example config: " + ", ".join(missing))
    _private_dir(profiles_dir(repo_root))
    if root.is_symlink():
        raise _symlinked_profile_error(profile_id, root)
    try:
        root.mkdir(mode=_PRIVATE_DIR_MODE)
    except FileExistsError:
        raise ProfileError(f"Profile {profile_id!r} already exists: {root}") from None
    root.chmod(_PRIVATE_DIR_MODE)
    config_dir = root / "config"
    _private_dir(config_dir)
    for name, example in zip(CONFIG_NAMES, examples, strict=True):
        target = config_dir / f"{name}.yaml"
        with target.open("xb") as created:  # exclusive: never overwrites
            created.write(example.read_bytes())
        target.chmod(_PRIVATE_FILE_MODE)
    _private_dir(root / "data")
    return root


def profile_command(profile_id: str, command: str) -> str:
    """A command hint that works whichever profile is active."""
    return f"apply-sathi {command} --profile {profile_id}"


def _private_dir(path: Path) -> None:
    path.mkdir(mode=_PRIVATE_DIR_MODE, exist_ok=True)
    path.chmod(_PRIVATE_DIR_MODE)  # mkdir's mode is masked by umask; an existing dir may be wide
