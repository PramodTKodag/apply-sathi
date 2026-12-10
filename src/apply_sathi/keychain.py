"""Secrets in the macOS Keychain, read with a timeout so a hidden prompt never hangs the tool."""

import re
import threading
from collections.abc import Callable
from enum import StrEnum
from typing import Protocol

import keyring

SERVICE_NAME = "apply-sathi"
DEFAULT_TIMEOUT_SECONDS = 10.0


class SecretName(StrEnum):
    TELEGRAM_BOT_TOKEN = "telegram_bot_token"  # noqa: S105 - secret name, not a secret
    ANTHROPIC_API_KEY = "anthropic_api_key"


SET_COMMANDS: dict[SecretName, str] = {
    SecretName.TELEGRAM_BOT_TOKEN: "apply-sathi secrets set telegram",
    SecretName.ANTHROPIC_API_KEY: "apply-sathi secrets set anthropic",
}

_EXPECTED_SHAPES: dict[SecretName, tuple[re.Pattern[str], str]] = {
    SecretName.TELEGRAM_BOT_TOKEN: (
        re.compile(r"^\d{5,15}:[A-Za-z0-9_-]{30,}$"),
        "Telegram bot tokens look like 123456789:AA... (from BotFather)",
    ),
    SecretName.ANTHROPIC_API_KEY: (
        re.compile(r"^sk-ant-api"),
        "Anthropic API keys start with sk-ant-api",
    ),
}


class SecretUnavailable(Exception):
    """A secret is missing or the Keychain could not be read."""


class SecretNotSet(SecretUnavailable):
    """The Keychain answered, and the secret is not in it."""


class KeyringBackend(Protocol):
    def get_password(self, service_name: str, username: str) -> str | None: ...

    def set_password(self, service_name: str, username: str, password: str) -> None: ...


def shape_warning(name: SecretName, value: str) -> str | None:
    pattern, hint = _EXPECTED_SHAPES[name]
    return None if pattern.search(value.strip()) else hint


class SecretStore:
    def __init__(
        self,
        backend: KeyringBackend | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self._backend = backend if backend is not None else keyring.get_keyring()
        self._timeout = timeout_seconds

    def get(self, name: SecretName) -> str:
        value = self._call(name, lambda: self._backend.get_password(SERVICE_NAME, name.value))
        if not value:
            raise SecretNotSet(f"{name.value} is not set. Run `{SET_COMMANDS[name]}`.")
        return str(value)

    def has(self, name: SecretName) -> bool:
        try:
            self.get(name)
        except SecretUnavailable:
            return False
        return True

    def set(self, name: SecretName, value: str) -> None:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("secret value is empty")
        self._call(name, lambda: self._backend.set_password(SERVICE_NAME, name.value, cleaned))

    def _call(self, name: SecretName, action: Callable[[], object]) -> object:
        outcome: dict[str, object] = {}

        def runner() -> None:
            try:
                outcome["value"] = action()
            except Exception as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=runner, name=f"keychain-{name.value}", daemon=True)
        thread.start()
        thread.join(self._timeout)
        if thread.is_alive():
            raise SecretUnavailable(
                f"Keychain did not answer within {self._timeout:g}s for {name.value}. Unlock the "
                "login keychain, or run the command once from Terminal and choose Always Allow."
            )
        error = outcome.get("error")
        if isinstance(error, Exception):
            raise SecretUnavailable(f"Keychain error for {name.value}: {error}") from error
        return outcome.get("value")
