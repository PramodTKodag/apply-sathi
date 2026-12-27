"""Structured inference through the public Responses API with ChatGPT plan usage."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from apply_sathi.chatgpt.auth import RECONNECT, RESOURCE, access_token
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

_LIMIT_CODES = ("subscription_sharing_usage_limit_exceeded", "rate_limit_exceeded")
_UNAVAILABLE = {"subscription_sharing_usage_unavailable", "subscription_sharing_user_unavailable"}


def _failure(error: object, status: int = 0) -> ClaudeError:
    code = error.get("code") if isinstance(error, dict) else None
    if status == 429 or code in _LIMIT_CODES:
        return ClaudeUsageLimited("ChatGPT usage limit reached. See ChatGPT Settings > Usage.")
    if status >= 500 or (isinstance(code, str) and code in _UNAVAILABLE):
        return ClaudeTransient("ChatGPT is temporarily unavailable.")
    if status in (401, 403) or code in (
        "subscription_sharing_invalid_user",
        "subscription_sharing_user_not_eligible",
        "chatpass_v2_scope_not_authorized",
        "chatpass_v2_invalid_authorization_context",
    ):
        return ClaudeAuthError(f"ChatGPT denied access to plan usage. {RECONNECT}")
    if status in (400, 404):
        return ClaudeAuthError(
            "ChatGPT rejected the request. Check the model in config/ai.yaml and run the check."
        )
    return ClaudeInvalidOutput("ChatGPT could not complete the response.")


def _strict_objects(node: object) -> None:
    if isinstance(node, dict):
        if node.get("type") == "object":
            node["additionalProperties"] = False
        for value in node.values():
            _strict_objects(value)
    elif isinstance(node, list):
        for value in node:
            _strict_objects(value)


async def _events(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
    data: list[str] = []
    async for line in response.aiter_lines():
        if line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
        elif not line and data:
            try:
                event = json.loads("\n".join(data))
            except ValueError:
                raise ClaudeInvalidOutput("ChatGPT returned an invalid stream event.") from None
            data.clear()
            if isinstance(event, dict):
                yield event


def _completed[R: BaseModel](value: dict[str, Any], model: type[R]) -> ClaudeResult[R]:
    try:
        text: list[str] = []
        for item in value["output"]:
            if item["type"] != "message":
                continue
            for part in item["content"]:
                if part["type"] == "refusal":
                    raise ClaudeRefused("ChatGPT declined this request.")
                if part["type"] == "output_text":
                    text.append(part["text"])
        output = model.model_validate_json("".join(text))
        usage = value.get("usage") or {}
        return ClaudeResult(
            output,
            ClaudeUsage(
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                cache_read_input_tokens=(usage.get("input_tokens_details") or {}).get(
                    "cached_tokens", 0
                ),
            ),
            provider="chatgpt",
        )
    except ValidationError, KeyError, TypeError, AttributeError:
        raise ClaudeInvalidOutput("ChatGPT output did not match the response schema.") from None


class ChatGPTBackend:
    name = "chatgpt"

    def __init__(
        self, directory: Path, model: str, timeout: float, client: httpx.AsyncClient
    ) -> None:
        self._directory = directory
        self._model = model
        self._timeout = timeout
        self._client = client

    async def preflight(self) -> None:
        # The startup request validates both plan access and structured inference.
        return None

    async def complete[R: BaseModel](self, request: ClaudeRequest[R]) -> ClaudeResult[R]:
        schema = request.response_model.model_json_schema()
        _strict_objects(schema)
        payload = {
            "model": self._model,
            "instructions": request.system_prompt,
            "input": [{"role": "user", "content": build_user_message(request.untrusted_payload)}],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": request.response_model.__name__,
                    "schema": schema,
                    "strict": True,
                }
            },
            "max_output_tokens": max(1024, request.max_output_tokens),
            "store": False,
            "stream": True,
        }
        try:
            async with asyncio.timeout(self._timeout):
                token = await asyncio.to_thread(access_token, self._directory)
                return await self._infer(payload, token, request.response_model)
        except TimeoutError, httpx.RequestError:
            raise ClaudeTransient("ChatGPT did not respond within the request budget.") from None

    async def _infer[R: BaseModel](
        self, payload: dict[str, Any], token: str, model: type[R]
    ) -> ClaudeResult[R]:
        async with self._client.stream(
            "POST",
            f"{RESOURCE}/responses",
            headers={"Authorization": f"Bearer {token}"},
            json=payload,
        ) as response:
            if not response.is_success:
                error = None
                try:
                    await response.aread()
                    body = response.json()
                    if isinstance(body, dict):
                        error = body.get("error")
                except ValueError:
                    pass
                raise _failure(error, response.status_code)
            async for event in _events(response):
                kind = event.get("type")
                result = event.get("response") or {}
                if not isinstance(result, dict):
                    raise ClaudeInvalidOutput("ChatGPT returned an invalid response event.")
                if kind == "response.completed":
                    return _completed(result, model)
                if kind == "response.failed":
                    raise _failure(result.get("error"))
                if kind == "error":
                    raise _failure(event)
                if kind == "response.incomplete":
                    raise ClaudeInvalidOutput("ChatGPT returned an incomplete response.")
        raise ClaudeTransient("ChatGPT stream ended before the request completed.")

    async def close(self) -> None:
        await self._client.aclose()
