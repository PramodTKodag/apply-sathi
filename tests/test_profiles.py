"""Profile folders and the active-profile pointer. Everything here is fake data."""

import stat
from pathlib import Path

import pytest

from apply_sathi.profiles import (
    ProfileError,
    create_profile,
    list_profile_ids,
    profile_command,
    profile_root,
    profiles_dir,
    read_active,
    resolve_profile,
    validate_profile_id,
    write_active,
)
from conftest import EXAMPLES_DIR


def make_repo(tmp_path: Path) -> Path:
    """A temp repo holding only the example configs, like a fresh clone."""
    (tmp_path / "config").mkdir(parents=True)
    for name in ("profile", "search"):
        source = EXAMPLES_DIR / f"{name}.example.yaml"
        (tmp_path / "config" / f"{name}.example.yaml").write_text(source.read_text())
    return tmp_path


@pytest.mark.parametrize("good", ["ab", "alpha", "user-2", "0x", "a" * 31])
def test_valid_profile_ids_pass(good: str) -> None:
    assert validate_profile_id(good) == good


@pytest.mark.parametrize(
    "bad", ["", "a", "-alpha", "Alpha", "al pha", "al/pha", "../x", "al.pha", "a" * 32]
)
def test_invalid_profile_ids_are_refused(bad: str) -> None:
    with pytest.raises(ProfileError, match="not a valid profile id"):
        validate_profile_id(bad)


def test_create_profile_copies_examples_with_private_permissions(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)

    root = create_profile(repo, "alpha")

    assert root == repo / "profiles" / "alpha"
    for name in ("profile", "search"):
        created = root / "config" / f"{name}.yaml"
        assert created.read_text() == (repo / "config" / f"{name}.example.yaml").read_text()
        assert stat.S_IMODE(created.stat().st_mode) == 0o600
    for directory in (repo / "profiles", root, root / "data"):
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700


def test_create_profile_refuses_an_existing_profile(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    create_profile(repo, "alpha")
    (repo / "profiles" / "alpha" / "config" / "profile.yaml").write_text("mine\n")

    with pytest.raises(ProfileError, match="already exists"):
        create_profile(repo, "alpha")

    assert (repo / "profiles" / "alpha" / "config" / "profile.yaml").read_text() == "mine\n"


def test_create_profile_needs_the_example_configs(tmp_path: Path) -> None:
    with pytest.raises(ProfileError, match="example config"):
        create_profile(tmp_path, "alpha")
    assert not (tmp_path / "profiles" / "alpha").exists()


def test_list_profile_ids_is_sorted_and_skips_non_profiles(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    create_profile(repo, "beta")
    create_profile(repo, "alpha")
    (repo / "profiles" / "Not-A-Profile").mkdir()

    assert list_profile_ids(repo) == ["alpha", "beta"]


def test_list_profile_ids_without_a_profiles_folder_is_empty(tmp_path: Path) -> None:
    assert list_profile_ids(tmp_path) == []


def test_write_active_then_read_active(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    create_profile(repo, "alpha")

    write_active(repo, "alpha")

    assert read_active(repo) == "alpha"
    assert [p.name for p in profiles_dir(repo).iterdir() if p.name.startswith(".active")] == []


def test_write_active_refuses_a_missing_profile(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    create_profile(repo, "alpha")
    with pytest.raises(ProfileError, match="does not exist"):
        write_active(repo, "beta")
    assert read_active(repo) is None


def test_resolve_profile_prefers_the_requested_one(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    create_profile(repo, "alpha")
    create_profile(repo, "beta")
    write_active(repo, "alpha")

    assert resolve_profile(repo, None) == "alpha"
    assert resolve_profile(repo, "beta") == "beta"


def test_resolve_profile_without_an_active_profile_explains(tmp_path: Path) -> None:
    with pytest.raises(ProfileError, match="No active profile"):
        resolve_profile(tmp_path, None)


def test_resolve_profile_refuses_a_missing_or_invalid_one(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    with pytest.raises(ProfileError, match="does not exist"):
        resolve_profile(repo, "ghost")
    (repo / "profiles").mkdir(exist_ok=True)
    (repo / "profiles" / "active").write_text("../etc\n")
    with pytest.raises(ProfileError, match="not a valid profile id"):
        resolve_profile(repo, None)


def test_profile_root_validates_the_id(tmp_path: Path) -> None:
    with pytest.raises(ProfileError):
        profile_root(tmp_path, "../escape")


def test_profile_command_names_the_profile() -> None:
    assert profile_command("alpha", "telegram link") == "apply-sathi telegram link --profile alpha"


def test_resolve_profile_refuses_a_symlinked_profile(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    create_profile(repo, "alpha")
    (profiles_dir(repo) / "beta").symlink_to(profiles_dir(repo) / "alpha")

    with pytest.raises(ProfileError, match="symlink"):
        resolve_profile(repo, "beta")


def test_resolve_profile_refuses_an_active_profile_that_is_a_symlink(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    create_profile(repo, "alpha")
    (profiles_dir(repo) / "beta").symlink_to(profiles_dir(repo) / "alpha")
    (profiles_dir(repo) / "active").write_text("beta\n")

    with pytest.raises(ProfileError, match="symlink"):
        resolve_profile(repo, None)


def test_write_active_refuses_a_symlinked_profile(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    create_profile(repo, "alpha")
    (profiles_dir(repo) / "beta").symlink_to(profiles_dir(repo) / "alpha")

    with pytest.raises(ProfileError, match="symlink"):
        write_active(repo, "beta")
    assert read_active(repo) is None


def test_list_profile_ids_skips_symlinked_profiles(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    create_profile(repo, "alpha")
    (profiles_dir(repo) / "beta").symlink_to(profiles_dir(repo) / "alpha")

    assert list_profile_ids(repo) == ["alpha"]


def test_create_profile_refuses_a_symlinked_profile_and_leaves_its_target_alone(
    tmp_path: Path,
) -> None:
    repo = make_repo(tmp_path / "repo")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    profiles_dir(repo).mkdir()
    (profiles_dir(repo) / "beta").symlink_to(elsewhere)

    with pytest.raises(ProfileError, match="symlink"):
        create_profile(repo, "beta")
    assert list(elsewhere.iterdir()) == []
