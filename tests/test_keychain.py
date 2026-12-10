import threading

import keyring.errors
import pytest

from apply_sathi.keychain import (
    SecretName,
    SecretNotSet,
    SecretStore,
    SecretUnavailable,
    service_name,
    shape_warning,
)
from apply_sathi.profiles import ProfileError


class MemoryKeyring:
    def __init__(self) -> None:
        self.items: dict[tuple[str, str], str] = {}

    def get_password(self, service_name: str, username: str) -> str | None:
        return self.items.get((service_name, username))

    def set_password(self, service_name: str, username: str, password: str) -> None:
        self.items[(service_name, username)] = password


class HangingKeyring(MemoryKeyring):
    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()

    def get_password(self, service_name: str, username: str) -> str | None:
        self.release.wait(5)
        return None


class FailingKeyring(MemoryKeyring):
    def get_password(self, service_name: str, username: str) -> str | None:
        raise keyring.errors.KeyringError("locked")


class CrashingKeyring(MemoryKeyring):
    def get_password(self, service_name: str, username: str) -> str | None:
        raise RuntimeError("backend exploded")

    def set_password(self, service_name: str, username: str, password: str) -> None:
        raise RuntimeError("backend exploded")


def test_set_then_get_round_trips_under_service_name() -> None:
    backend = MemoryKeyring()
    store = SecretStore("test-user", backend)
    store.set(SecretName.TELEGRAM_BOT_TOKEN, "  123:abc  ")
    assert backend.items[("apply-sathi/test-user", "telegram_bot_token")] == "123:abc"
    assert store.get(SecretName.TELEGRAM_BOT_TOKEN) == "123:abc"
    assert store.has(SecretName.TELEGRAM_BOT_TOKEN)


def test_missing_secret_names_the_command() -> None:
    store = SecretStore("test-user", MemoryKeyring())
    with pytest.raises(SecretUnavailable, match="apply-sathi secrets set anthropic"):
        store.get(SecretName.ANTHROPIC_API_KEY)
    assert not store.has(SecretName.ANTHROPIC_API_KEY)


def test_empty_value_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        SecretStore("test-user", MemoryKeyring()).set(SecretName.ANTHROPIC_API_KEY, "   ")


def test_hanging_keychain_times_out() -> None:
    backend = HangingKeyring()
    store = SecretStore("test-user", backend, timeout_seconds=0.1)
    with pytest.raises(SecretUnavailable, match="did not answer"):
        store.get(SecretName.TELEGRAM_BOT_TOKEN)
    backend.release.set()


def test_keyring_error_becomes_secret_unavailable() -> None:
    with pytest.raises(SecretUnavailable, match="locked"):
        SecretStore("test-user", FailingKeyring()).get(SecretName.TELEGRAM_BOT_TOKEN)


def test_non_keyring_error_on_get_becomes_secret_unavailable() -> None:
    with pytest.raises(SecretUnavailable, match="backend exploded") as excinfo:
        SecretStore("test-user", CrashingKeyring()).get(SecretName.TELEGRAM_BOT_TOKEN)
    assert isinstance(excinfo.value.__cause__, RuntimeError)


def test_non_keyring_error_on_set_becomes_secret_unavailable() -> None:
    with pytest.raises(SecretUnavailable, match="backend exploded") as excinfo:
        SecretStore("test-user", CrashingKeyring()).set(SecretName.TELEGRAM_BOT_TOKEN, "123:abc")
    assert isinstance(excinfo.value.__cause__, RuntimeError)


@pytest.mark.parametrize(
    ("name", "value", "warns"),
    [
        (SecretName.ANTHROPIC_API_KEY, "sk-ant-api03-abc", False),
        (SecretName.ANTHROPIC_API_KEY, "hello", True),
        (SecretName.TELEGRAM_BOT_TOKEN, "123456:" + "a" * 35, False),
        (SecretName.TELEGRAM_BOT_TOKEN, "not-a-token", True),
    ],
)
def test_shape_warning(name: SecretName, value: str, warns: bool) -> None:
    assert (shape_warning(name, value) is not None) is warns


def test_each_profile_has_its_own_keychain_service() -> None:
    backend = MemoryKeyring()
    SecretStore("alpha", backend).set(SecretName.TELEGRAM_BOT_TOKEN, "111:alpha")
    SecretStore("beta", backend).set(SecretName.TELEGRAM_BOT_TOKEN, "222:beta")

    assert backend.items[("apply-sathi/alpha", "telegram_bot_token")] == "111:alpha"
    assert backend.items[("apply-sathi/beta", "telegram_bot_token")] == "222:beta"
    assert SecretStore("alpha", backend).get(SecretName.TELEGRAM_BOT_TOKEN) == "111:alpha"


def test_a_profile_never_reads_another_profiles_secret() -> None:
    backend = MemoryKeyring()
    SecretStore("alpha", backend).set(SecretName.TELEGRAM_BOT_TOKEN, "111:alpha")
    assert not SecretStore("beta", backend).has(SecretName.TELEGRAM_BOT_TOKEN)


def test_missing_secret_message_names_the_profile() -> None:
    with pytest.raises(SecretNotSet, match="apply-sathi secrets set telegram --profile beta"):
        SecretStore("beta", MemoryKeyring()).get(SecretName.TELEGRAM_BOT_TOKEN)


def test_invalid_profile_id_is_refused() -> None:
    with pytest.raises(ProfileError):
        SecretStore("../x", MemoryKeyring())


def test_service_name_is_per_profile() -> None:
    assert service_name("alpha") == "apply-sathi/alpha"
