"""Sign in with ChatGPT for local apps using OpenAI's documented OAuth flow."""

import base64
import hashlib
import json
import secrets
import tempfile
import time
import webbrowser
from collections.abc import Iterator
from contextlib import contextmanager
from fcntl import LOCK_EX, flock
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit
from uuid import uuid4

import httpx
import jwt
from pydantic import BaseModel, Field

from apply_sathi.claude.backend import ClaudeAuthError, ClaudeTransient

ISSUER = "https://auth.openai.com"
RESOURCE = "https://api.openai.com/v1"
AUTHORIZE = f"{ISSUER}/api/accounts/authorize"
TOKEN_ENDPOINT = f"{ISSUER}/api/accounts/oauth/token"
JWKS = f"{ISSUER}/.well-known/jwks.json"
CALLBACK = "/auth/callback"
INITIAL_CLIENT = "dynamic_agent_client"
PLAN_SCOPES = {"offline_access", "resource.invoke", "chatgpt.tokens.use.direct"}
RECONNECT = "Run `uv run apply-sathi chatgpt login` to authorize ChatGPT plan usage."


class Session(BaseModel):
    client_id: str
    subject: str
    id_token: str = Field(repr=False)
    access_token: str = Field(repr=False)
    refresh_token: str = Field(repr=False)
    scopes: set[str]
    expires_at: float


@contextmanager
def _credentials_lock(directory: Path) -> Iterator[None]:
    try:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        if directory.stat().st_mode & 0o077:
            raise ClaudeAuthError("ChatGPT credential directory must have mode 0700.")
        lock = (directory / "session.lock").open("a", encoding="utf-8")
    except OSError:
        raise ClaudeAuthError("Cannot open the local ChatGPT credential store.") from None
    with lock:
        flock(lock, LOCK_EX)
        yield


def _write_private(path: Path, value: str) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temporary:
        staged = Path(temporary.name)
        try:
            temporary.write(value)
            temporary.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def _read_session(directory: Path) -> Session | None:
    try:
        path = directory / "session.json"
        if path.stat().st_mode & 0o077:
            raise ClaudeAuthError("ChatGPT credentials must have mode 0600.")
        return Session.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except OSError, ValueError:
        raise ClaudeAuthError(f"Cannot read the local ChatGPT session. {RECONNECT}") from None


def _exchange(form: dict[str, str]) -> dict[str, Any]:
    try:
        response = httpx.post(
            TOKEN_ENDPOINT, data={**form, "resource": RESOURCE}, timeout=15, trust_env=False
        )
    except httpx.RequestError:
        raise ClaudeTransient("Could not reach ChatGPT sign-in.") from None
    if response.status_code >= 500 or response.status_code == 429:
        raise ClaudeTransient("ChatGPT sign-in is temporarily unavailable.")
    if not response.is_success:
        raise ClaudeAuthError(f"ChatGPT rejected the authorization. {RECONNECT}")
    try:
        result = response.json()
        if isinstance(result, dict):
            return result
    except ValueError:
        pass
    raise ClaudeAuthError("ChatGPT returned an invalid authorization response.")


def _save_tokens(directory: Path, identity: Session, tokens: dict[str, Any]) -> Session:
    try:
        scopes = tokens["scope"].split() if "scope" in tokens else identity.scopes
        if not PLAN_SCOPES.issubset(scopes):
            raise ClaudeAuthError(f"ChatGPT plan usage permission was not granted. {RECONNECT}")
        if tokens["token_type"].lower() != "bearer":
            raise ValueError("unexpected token type")
        session = Session(
            client_id=identity.client_id,
            subject=identity.subject,
            id_token=identity.id_token,
            access_token=tokens["access_token"],
            refresh_token=tokens.get("refresh_token", identity.refresh_token),
            scopes=scopes,
            expires_at=time.time() + int(tokens["expires_in"]),
        )
        if not session.access_token or not session.refresh_token:
            raise ValueError("missing credentials")
        if session.expires_at <= time.time():
            raise ValueError("expired credentials")
        _write_private(directory / "session.json", session.model_dump_json())
        return session
    except KeyError, TypeError, AttributeError, ValueError, OSError:
        raise ClaudeAuthError("ChatGPT credentials could not be saved.") from None


def access_token(directory: Path) -> str:
    # Both profiles and the login command share these rotating credentials.
    with _credentials_lock(directory):
        session = _read_session(directory)
        if session is None or not PLAN_SCOPES.issubset(session.scopes):
            raise ClaudeAuthError(f"ChatGPT is not connected. {RECONNECT}")
        if session.expires_at <= time.time() + 60:
            tokens = _exchange(
                {
                    "grant_type": "refresh_token",
                    "client_id": session.client_id,
                    "refresh_token": session.refresh_token,
                }
            )
            session = _save_tokens(directory, session, tokens)
        return session.access_token


def _browser_callback(params: dict[str, str]) -> tuple[dict[str, list[str]], str]:
    callback: dict[str, list[str]] = {}

    class Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            self.request.settimeout(5)
            super().setup()

        def log_message(self, *_args: object) -> None:
            # The request path includes the authorization code.
            return

        def do_GET(self) -> None:
            path = urlsplit(self.path)
            query = parse_qs(path.query)
            valid = path.path == CALLBACK and query.get("state") == [params["state"]]
            if valid:
                callback.update(query)
            self.send_response(200 if valid else 400)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(
                b"Return to Apply Sathi in your terminal." if valid else b"Invalid callback."
            )

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        redirect_uri = f"http://127.0.0.1:{server.server_port}{CALLBACK}"
        url = f"{AUTHORIZE}?{urlencode({**params, 'redirect_uri': redirect_uri})}"
        if not webbrowser.open(url):
            raise ClaudeAuthError("Could not open the default browser for ChatGPT sign-in.")
        server.timeout = 1
        deadline = time.monotonic() + 180
        while not callback and time.monotonic() < deadline:
            server.handle_request()
    if "error" in callback:
        raise ClaudeAuthError("ChatGPT sign-in was declined.")
    if len(callback.get("code", [])) != 1:
        raise ClaudeAuthError("ChatGPT sign-in did not complete within three minutes.")
    return callback, redirect_uri


def _verify_identity(token: str, client_id: str, nonce: str) -> str:
    try:
        header = jwt.get_unverified_header(token)
        if header.get("alg") != "RS256" or (
            not isinstance(header.get("kid"), str) or not header["kid"]
        ):
            raise jwt.InvalidTokenError()
        key = jwt.PyJWKClient(JWKS, timeout=15).get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            key.key,
            algorithms=["RS256"],
            issuer=ISSUER,
            audience=client_id,
            options={"require": ["exp", "iat", "sub", "nonce", "iss", "aud"]},
            leeway=30,
        )
        if not isinstance(claims["nonce"], str) or not secrets.compare_digest(
            claims["nonce"].encode(), nonce.encode()
        ):
            raise jwt.InvalidTokenError()
        if not isinstance(claims["sub"], str) or not claims["sub"].strip():
            raise jwt.InvalidTokenError()
        audience = claims["aud"]
        has_authorized_party = (isinstance(audience, list) and len(audience) > 1) or "azp" in claims
        if has_authorized_party and claims.get("azp") != client_id:
            raise jwt.InvalidTokenError()
        return claims["sub"]
    except jwt.PyJWTError, ValueError, TypeError:
        raise ClaudeAuthError("ChatGPT identity could not be verified.") from None


def login(directory: Path) -> None:
    with _credentials_lock(directory):
        previous = _read_session(directory)
        host_path = directory / "host.json"
        if not host_path.exists():
            _write_private(host_path, json.dumps(f"urn:uuid:{uuid4()}"))
        host_id = json.loads(host_path.read_text(encoding="utf-8"))

    verifier = secrets.token_urlsafe(64)
    nonce = secrets.token_urlsafe(32)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
    params = {
        "client_id": previous.client_id if previous else INITIAL_CLIENT,
        "ext_agent_host_id": host_id,
        "response_type": "code",
        "scope": " ".join(sorted(PLAN_SCOPES | {"openid", "profile", "email"})),
        "resource": RESOURCE,
        "state": secrets.token_urlsafe(32),
        "nonce": nonce,
        "code_challenge_method": "S256",
        "code_challenge": challenge.decode().rstrip("="),
    }
    if previous:
        params["id_token_hint"] = previous.id_token
    else:
        params["agent_name_hint"] = "Apply Sathi"
    callback, redirect_uri = _browser_callback(params)
    client_ids = callback.get("client_id", [previous.client_id] if previous else [])
    if len(client_ids) != 1 or not client_ids[0].startswith("oaiapp_"):
        raise ClaudeAuthError("ChatGPT did not return a valid registration.")
    client_id = client_ids[0]
    if previous and client_id != previous.client_id:
        raise ClaudeAuthError("ChatGPT returned a different registration.")
    tokens = _exchange(
        {
            "grant_type": "authorization_code",
            "client_id": client_id,
            "code": callback["code"][0],
            "code_verifier": verifier,
            "redirect_uri": redirect_uri,
        }
    )
    id_token = tokens.get("id_token")
    if not isinstance(id_token, str):
        raise ClaudeAuthError("ChatGPT did not return an identity token.")
    subject = _verify_identity(id_token, client_id, nonce)
    if previous and subject != previous.subject:
        raise ClaudeAuthError("ChatGPT returned a different account.")
    with _credentials_lock(directory):
        current = _read_session(directory)
        if current and (current.subject, current.client_id) != (subject, client_id):
            raise ClaudeAuthError("Another sign-in changed the ChatGPT account. Try again.")
        _save_tokens(
            directory,
            Session(
                client_id=client_id,
                subject=subject,
                id_token=id_token,
                access_token="",
                refresh_token="",
                scopes=set(),
                expires_at=0,
            ),
            tokens,
        )


def logout(directory: Path) -> None:
    with _credentials_lock(directory):
        (directory / "session.json").unlink(missing_ok=True)
