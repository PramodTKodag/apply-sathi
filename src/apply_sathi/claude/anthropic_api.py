"""Claude through the Anthropic API with the user's API key, billed per token."""

import logging
from typing import Any

import anthropic
from pydantic import BaseModel, ValidationError

from apply_sathi.claude.backend import (
    ClaudeAuthError,
    ClaudeError,
    ClaudeInvalidOutput,
    ClaudeRefused,
    ClaudeRequest,
    ClaudeResult,
    ClaudeTransient,
    ClaudeUsage,
    ClaudeUsageLimited,
    build_user_message,
)

logger = logging.getLogger(__name__)

ANTHROPIC_API_BASE_URL = "https://api.anthropic.com"
_MAX_RETRIES = 2

_USAGE_LIMIT_ERRORS = (
    anthropic.EnforcedSpendLimitReachedError,
    anthropic.ContractSpendLimitReachedError,
    anthropic.PaymentRequiredError,
)
_AUTH_ERRORS = (
    anthropic.AuthenticationError,
    anthropic.PermissionDeniedError,
    anthropic.CredentialsError,
)
_TRANSIENT_ERRORS = (
    anthropic.RateLimitError,
    anthropic.APIConnectionError,
)


def map_api_error(exc: Exception) -> ClaudeError:
    """Order matters: spend-limit errors subclass RateLimitError / PaymentRequiredError.

    Only connection problems, rate limits and 5xx responses are retried. Every other failure
    is permanent for this request, so it maps to ClaudeInvalidOutput (do not retry the job).
    """
    name = type(exc).__name__
    if isinstance(exc, _USAGE_LIMIT_ERRORS):
        return ClaudeUsageLimited(f"Anthropic API spend limit reached ({name})")
    if isinstance(exc, _AUTH_ERRORS):
        return ClaudeAuthError(f"Anthropic API key rejected ({name})")
    if isinstance(exc, _TRANSIENT_ERRORS):
        return ClaudeTransient(f"Anthropic API temporarily unavailable ({name})")
    if isinstance(exc, anthropic.APIStatusError):
        if exc.status_code >= 500:
            return ClaudeTransient(f"Anthropic API server error ({name}, HTTP {exc.status_code})")
        return ClaudeInvalidOutput(
            f"Anthropic API rejected the request ({name}, HTTP {exc.status_code})"
        )
    return ClaudeInvalidOutput(f"Anthropic API call failed permanently ({name})")


class AnthropicApiBackend:
    name = "anthropic_api"

    def __init__(self, client: Any) -> None:
        self.client = client

    @classmethod
    def from_api_key(cls, api_key: str, timeout_seconds: float) -> AnthropicApiBackend:
        client = anthropic.AsyncAnthropic(
            api_key=api_key,
            base_url=ANTHROPIC_API_BASE_URL,
            timeout=timeout_seconds,
            max_retries=_MAX_RETRIES,
        )
        return cls(client)

    async def preflight(self) -> None:
        """Nothing to check here: the key is only proven by the first real call."""
        return None

    async def complete[R: BaseModel](self, request: ClaudeRequest[R]) -> ClaudeResult[R]:
        try:
            message = await self.client.messages.create(
                model=request.model,
                max_tokens=request.max_output_tokens,
                system=[
                    {
                        "type": "text",
                        "text": request.system_prompt,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                messages=[
                    {"role": "user", "content": build_user_message(request.untrusted_payload)}
                ],
                output_config={
                    "format": {
                        "type": "json_schema",
                        "schema": anthropic.transform_schema(request.response_model),
                    }
                },
            )
        except anthropic.AnthropicError as exc:
            error = map_api_error(exc)
            logger.warning("Anthropic API call failed: %s", error)
            raise error from exc
        if message.stop_reason == "refusal":
            raise ClaudeRefused("Claude declined this request")
        if message.stop_reason == "max_tokens":
            raise ClaudeInvalidOutput("Claude's output was cut off at max_tokens")
        text = "".join(block.text for block in message.content if block.type == "text")
        try:
            output = request.response_model.model_validate_json(text)
        except ValidationError:
            # The pydantic error text echoes model output, so it is neither logged nor chained.
            raise ClaudeInvalidOutput(
                "Claude's output does not match the response schema"
            ) from None
        usage = message.usage
        return ClaudeResult(
            output=output,
            usage=ClaudeUsage(
                input_tokens=usage.input_tokens or 0,
                output_tokens=usage.output_tokens or 0,
                cache_read_input_tokens=usage.cache_read_input_tokens or 0,
                cache_creation_input_tokens=usage.cache_creation_input_tokens or 0,
            ),
        )

    async def close(self) -> None:
        await self.client.close()
