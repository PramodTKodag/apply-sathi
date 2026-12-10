"""Two profiles on one machine never see each other's data. Everything here is fake data."""

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from apply_sathi import cli
from apply_sathi.claude.backend import ClaudeTransient
from apply_sathi.config import AppConfig, load_config
from apply_sathi.keychain import SecretName, SecretStore
from apply_sathi.logging_setup import LOG_FILE_NAME, setup_logging
from apply_sathi.resume import extract_resume_text
from apply_sathi.runtime import DB_FILE, linked_chat, open_store
from apply_sathi.scoring import build_scoring_system_prompt
from conftest import EXAMPLES_DIR, ready_profile, ready_search
from fakes import link_telegram
from pdf_fixture import make_text_pdf
from test_daemon import FakePortal, Harness, card, detail, fit, harness
from test_keychain import MemoryKeyring

PROFILE_IDS = ("alpha", "beta")
MARKERS = {"alpha": "Alphaville-7f3", "beta": "Betatown-9c1"}  # facts.current_location
RESUME_MARKERS = {"alpha": "Alphalang-2d8", "beta": "Betascript-5e4"}  # resume text
JOB_MARKERS = {"alpha": "Alphacorp-1a6", "beta": "Betaworks-6b2"}  # the job the portal shows


def facts_of(profile_id: str) -> tuple[str, ...]:
    return MARKERS[profile_id], RESUME_MARKERS[profile_id], JOB_MARKERS[profile_id]


def other_than(profile_id: str) -> str:
    return next(pid for pid in PROFILE_IDS if pid != profile_id)


def resume_pdf(profile_id: str) -> bytes:
    return make_text_pdf(
        [
            "Senior backend engineer with eight years building Python services and APIs.",
            f"Skills: Python, PostgreSQL, Kafka, {RESUME_MARKERS[profile_id]}, microservices.",
            "Led a team of five engineers shipping payment and ledger platforms at scale.",
            "Education: B.Tech in Computer Science, graduated with distinction.",
        ]
    )


def make_profile(repo: Path, profile_id: str) -> AppConfig:
    root = repo / "profiles" / profile_id
    (root / "config").mkdir(parents=True)
    for name, ready in (("profile", ready_profile), ("search", ready_search)):
        data = yaml.safe_load((EXAMPLES_DIR / f"{name}.example.yaml").read_text())
        ready(data)
        if name == "profile":
            data["facts"]["current_location"] = MARKERS[profile_id]
        (root / "config" / f"{name}.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    (root / "Resume.pdf").write_bytes(resume_pdf(profile_id))
    return load_config(repo, profile_id)


@pytest.fixture(autouse=True)
def restore_root_logging() -> Iterator[None]:
    """Each pass sets up its profile's log file, as the CLI does; undo that afterwards."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    for handler in root.handlers:
        if handler not in handlers:
            handler.close()
    root.handlers[:] = handlers
    root.setLevel(level)


@pytest.fixture
def two_profiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, AppConfig]:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return {pid: make_profile(tmp_path, pid) for pid in PROFILE_IDS}


def all_text_under(root: Path) -> str:
    return "\n".join(
        path.read_bytes().decode("utf-8", "replace") for path in root.rglob("*") if path.is_file()
    )


def snapshot(root: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_config_carries_the_requested_profile_id(two_profiles: dict[str, AppConfig]) -> None:
    for profile_id, config in two_profiles.items():
        assert config.profile_id == profile_id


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
        other = other_than(profile_id)
        assert MARKERS[profile_id] in prompt
        assert MARKERS[other] not in prompt
        assert f"resume of {other}" not in prompt


async def dry_pass(config: AppConfig) -> Harness:
    """One practice run for `config`'s profile on its own DB, log file and resume."""
    profile_id = config.profile_id
    setup_logging(config.data_dir / "logs")
    job, deferred = card("1", f"Senior Backend Engineer at {JOB_MARKERS[profile_id]}"), card("2")
    portal = FakePortal(cards=[job, deferred], details={"1": detail(job), "2": detail(deferred)})
    store = open_store(config)
    try:
        h = harness(
            config,
            portal,
            store=store,
            resume_text=extract_resume_text(config.path(config.profile.resume_path)),
        )
        verdict = {"verdict": f"Python role, close to {MARKERS[profile_id]}"}  # Claude echoes it
        # The second job's scoring error is logged, so the log file has a line to check.
        timeout = ClaudeTransient(f"timed out scoring for {MARKERS[profile_id]}")
        h.claude.queue(fit(80) | verdict, fit(90) | verdict, timeout)
        await h.daemon.dry_run()
    finally:
        store.close()
    return h


def claude_text(h: Harness) -> str:
    return "\n".join(f"{r.system_prompt}\n{r.untrusted_payload}" for r in h.claude.requests)


def telegram_text(h: Harness) -> str:
    sent = [m.text for m in h.sender.sent] + [m.text for m in h.sender.edits]
    buttons = [
        f"{button.label} {button.data}"
        for message in [*h.sender.sent, *h.sender.edits]
        for row in message.rows
        for button in row
    ]
    return "\n".join(sent + buttons)


async def test_a_dry_run_per_profile_keeps_every_fact_in_its_own_profile(
    two_profiles: dict[str, AppConfig],
) -> None:
    alpha, beta = two_profiles["alpha"], two_profiles["beta"]
    beta_before = snapshot(beta.root)
    runs = {"alpha": await dry_pass(alpha)}
    assert snapshot(beta.root) == beta_before  # alpha's run never wrote into beta
    alpha_after = snapshot(alpha.root)
    runs["beta"] = await dry_pass(beta)
    assert snapshot(alpha.root) == alpha_after  # beta's run never wrote into alpha

    for profile_id, config in two_profiles.items():
        h, other = runs[profile_id], other_than(profile_id)
        files, prompts, messages = (
            all_text_under(config.root),
            claude_text(h),
            telegram_text(h),
        )
        # Positive controls: the pass really ran on this profile's own data.
        assert (config.data_dir / DB_FILE).is_file()
        log = (config.data_dir / "logs" / LOG_FILE_NAME).read_text()
        assert MARKERS[profile_id] in log
        assert h.claude.requests
        assert h.sender.sent
        assert MARKERS[profile_id] in prompts
        assert RESUME_MARKERS[profile_id] in prompts
        assert JOB_MARKERS[profile_id] in prompts
        assert JOB_MARKERS[profile_id] in messages
        assert MARKERS[profile_id] in messages
        db = (config.data_dir / DB_FILE).read_bytes().decode("utf-8", "replace")
        assert JOB_MARKERS[profile_id] in db
        assert MARKERS[profile_id] in db  # the verdict is stored with the job
        # Isolation: none of the other profile's facts anywhere in this one.
        for fact in facts_of(other):
            assert fact not in files, f"{other}'s {fact} in {profile_id}'s files"
            assert fact not in log, f"{other}'s {fact} in {profile_id}'s log"
            assert fact not in prompts, f"{other}'s {fact} in {profile_id}'s Claude prompts"
            assert fact not in messages, f"{other}'s {fact} in {profile_id}'s Telegram"


def test_cli_writes_only_into_the_chosen_profile(
    two_profiles: dict[str, AppConfig],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    backend = MemoryKeyring()  # never the real Keychain
    monkeypatch.setattr(cli, "SecretStore", lambda profile_id: SecretStore(profile_id, backend))
    alpha_root, beta_root = two_profiles["alpha"].root, two_profiles["beta"].root

    assert cli.main(["--root", str(tmp_path), "status", "--profile", "alpha"]) == 0
    assert cli.main(["--root", str(tmp_path), "resume", "--profile", "alpha"]) == 0
    capsys.readouterr()

    assert (alpha_root / "data" / "logs" / LOG_FILE_NAME).is_file()
    assert (alpha_root / "data" / DB_FILE).is_file()
    assert not (beta_root / "data" / "logs").exists()
    assert not (beta_root / "data" / DB_FILE).exists()
    assert MARKERS["alpha"] not in all_text_under(beta_root)
    assert MARKERS["beta"] not in all_text_under(two_profiles["alpha"].root)
