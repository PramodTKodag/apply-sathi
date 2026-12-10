"""Two profiles on one machine never see each other's data. Everything here is fake data."""

from pathlib import Path

import pytest
import yaml

from apply_sathi import cli
from apply_sathi.config import AppConfig, load_config
from apply_sathi.keychain import SecretName, SecretStore
from apply_sathi.runtime import linked_chat, open_store
from apply_sathi.scoring import build_scoring_system_prompt
from conftest import EXAMPLES_DIR, ready_profile, ready_search
from fakes import link_telegram
from test_keychain import MemoryKeyring

MARKERS = {"alpha": "Alphaville-7f3", "beta": "Betatown-9c1"}


def make_profile(repo: Path, profile_id: str) -> AppConfig:
    root = repo / "profiles" / profile_id
    (root / "config").mkdir(parents=True)
    for name, ready in (("profile", ready_profile), ("search", ready_search)):
        data = yaml.safe_load((EXAMPLES_DIR / f"{name}.example.yaml").read_text())
        ready(data)
        if name == "profile":
            data["facts"]["current_location"] = MARKERS[profile_id]
        (root / "config" / f"{name}.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    (root / "Resume.pdf").write_bytes(b"%PDF-1.4 placeholder")
    return load_config(repo, profile_id)


@pytest.fixture
def two_profiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, AppConfig]:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return {pid: make_profile(tmp_path, pid) for pid in MARKERS}


def all_text_under(root: Path) -> str:
    return "\n".join(
        path.read_bytes().decode("utf-8", "replace") for path in root.rglob("*") if path.is_file()
    )


def test_every_derived_path_stays_inside_its_own_profile(
    two_profiles: dict[str, AppConfig],
) -> None:
    for profile_id, config in two_profiles.items():
        root = config.root
        assert root.name == profile_id
        for derived in (
            config.data_dir,
            config.path(config.search.browser.profile_dir),
            config.path(config.profile.resume_path),
        ):
            assert derived.resolve().is_relative_to(root.resolve())


def test_secrets_and_telegram_link_do_not_cross(two_profiles: dict[str, AppConfig]) -> None:
    backend = MemoryKeyring()
    SecretStore("alpha", backend).set(SecretName.TELEGRAM_BOT_TOKEN, "111:alpha")
    link_telegram(two_profiles["alpha"])

    assert not SecretStore("beta", backend).has(SecretName.TELEGRAM_BOT_TOKEN)
    store = open_store(two_profiles["beta"])
    try:
        assert linked_chat(store) is None
    finally:
        store.close()


def test_claude_prompt_carries_only_its_own_profile(two_profiles: dict[str, AppConfig]) -> None:
    for profile_id, config in two_profiles.items():
        prompt = build_scoring_system_prompt(
            f"resume of {profile_id}",
            config.profile.disclosable_facts(),
            config.search.role_tracks,
        )
        other = next(pid for pid in MARKERS if pid != profile_id)
        assert MARKERS[profile_id] in prompt
        assert MARKERS[other] not in prompt
        assert f"resume of {other}" not in prompt


def test_cli_writes_only_into_the_chosen_profile(
    two_profiles: dict[str, AppConfig], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["--root", str(tmp_path), "status", "--profile", "alpha"]) == 0
    assert cli.main(["--root", str(tmp_path), "resume", "--profile", "alpha"]) == 0
    capsys.readouterr()

    beta_root = two_profiles["beta"].root
    assert not (beta_root / "data" / "logs").exists()
    assert MARKERS["alpha"] not in all_text_under(beta_root)
    assert MARKERS["beta"] not in all_text_under(two_profiles["alpha"].root)
