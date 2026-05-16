from __future__ import annotations

import base64
from http.cookies import SimpleCookie
import hashlib
import hmac
import json
import os
from pathlib import Path
from threading import Event, Thread
import time
from typing import Any

from fastapi import HTTPException, Request, Response

from services.account_service import account_service
from services.auth_service import auth_service
from services.config import config

BASE_DIR = Path(__file__).resolve().parents[1]
WEB_DIST_DIR = BASE_DIR / "web_dist"
SESSION_COOKIE_NAME = "chatgpt2api_session"
SESSION_TOKEN_PREFIX = "sess_"


def _session_max_age_seconds() -> int:
    try:
        return max(300, int(os.getenv("CHATGPT2API_SESSION_MAX_AGE_SECONDS", "86400")))
    except (TypeError, ValueError):
        return 86400


def _session_samesite() -> str:
    value = os.getenv("CHATGPT2API_SESSION_SAMESITE", "lax").strip().lower()
    return value if value in {"lax", "strict", "none"} else "lax"


def _b64encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode((value + padding).encode("ascii"))


def _session_signature(payload_b64: str) -> str:
    secret = str(config.auth_key or "").encode("utf-8")
    digest = hmac.new(secret, payload_b64.encode("ascii"), hashlib.sha256).digest()
    return _b64encode(digest)


def create_session_token(identity: dict[str, object]) -> str:
    now = int(time.time())
    max_age = _session_max_age_seconds()
    role = "admin" if identity.get("role") == "admin" else "user"
    payload = {
        "sub": str(identity.get("id") or ""),
        "role": role,
        "name": str(identity.get("name") or ""),
        "iat": now,
        "exp": now + max_age,
    }
    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b64 = _b64encode(payload_json)
    return f"{SESSION_TOKEN_PREFIX}{payload_b64}.{_session_signature(payload_b64)}"


def verify_session_token(token: str) -> dict[str, object] | None:
    value = str(token or "").strip()
    if not value.startswith(SESSION_TOKEN_PREFIX):
        return None
    payload_b64, dot, signature = value[len(SESSION_TOKEN_PREFIX):].partition(".")
    if not payload_b64 or not dot or not signature:
        return None
    expected_signature = _session_signature(payload_b64)
    if not hmac.compare_digest(signature, expected_signature):
        return None
    try:
        payload = json.loads(_b64decode(payload_b64).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    try:
        expires_at = int(payload.get("exp") or 0)
    except (TypeError, ValueError):
        return None
    if expires_at < int(time.time()):
        return None
    role = str(payload.get("role") or "").strip().lower()
    if role not in {"admin", "user"}:
        return None
    subject_id = str(payload.get("sub") or "").strip()
    if not subject_id:
        return None
    return {
        "id": subject_id,
        "role": role,
        "name": str(payload.get("name") or "").strip(),
    }


def _is_secure_request(request: Request) -> bool:
    forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",", 1)[0].strip().lower()
    if forwarded_proto:
        return forwarded_proto == "https"
    return request.url.scheme == "https"


def set_session_cookie(response: Response, request: Request, identity: dict[str, object]) -> None:
    samesite = _session_samesite()
    response.set_cookie(
        SESSION_COOKIE_NAME,
        create_session_token(identity),
        max_age=_session_max_age_seconds(),
        httponly=True,
        secure=_is_secure_request(request) or samesite == "none",
        samesite=samesite,
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(SESSION_COOKIE_NAME, path="/", samesite=_session_samesite())


def _cookie_value(cookie_header: str, name: str) -> str:
    cookie = SimpleCookie()
    try:
        cookie.load(cookie_header)
    except Exception:
        return ""
    morsel = cookie.get(name)
    return str(morsel.value or "").strip() if morsel is not None else ""


def inject_session_authorization(scope: dict[str, Any]) -> None:
    headers = list(scope.get("headers") or [])
    if any(key.lower() == b"authorization" for key, _ in headers):
        return
    cookie_header = ""
    for key, value in headers:
        if key.lower() == b"cookie":
            cookie_header = value.decode("latin1")
            break
    session_token = _cookie_value(cookie_header, SESSION_COOKIE_NAME)
    if not session_token:
        return
    headers.append((b"authorization", f"Bearer {session_token}".encode("latin1")))
    scope["headers"] = headers


def extract_bearer_token(authorization: str | None) -> str:
    scheme, _, value = str(authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not value.strip():
        return ""
    return value.strip()


def _legacy_admin_identity(token: str) -> dict[str, object] | None:
    auth_key = str(config.auth_key or "").strip()
    if auth_key and token == auth_key:
        return {"id": "admin", "name": "管理员", "role": "admin"}
    return None


def require_identity(authorization: str | None) -> dict[str, object]:
    token = extract_bearer_token(authorization)
    identity = verify_session_token(token) or _legacy_admin_identity(token) or auth_service.authenticate(token)
    if identity is None:
        raise HTTPException(status_code=401, detail={"error": "密钥无效或已失效，请重新登录"})
    return identity


def require_auth_key(authorization: str | None) -> None:
    require_identity(authorization)


def require_admin(authorization: str | None) -> dict[str, object]:
    identity = require_identity(authorization)
    if identity.get("role") != "admin":
        raise HTTPException(status_code=403, detail={"error": "需要管理员权限才能执行这个操作"})
    return identity


def resolve_image_base_url(request: Request) -> str:
    return config.base_url or f"{request.url.scheme}://{request.headers.get('host', request.url.netloc)}"


def raise_image_quota_error(exc: Exception) -> None:
    message = str(exc)
    if "no available image quota" in message.lower():
        raise HTTPException(status_code=429, detail={"error": "no available image quota"}) from exc
    raise HTTPException(status_code=502, detail={"error": message}) from exc


def sanitize_cpa_pool(pool: dict | None) -> dict | None:
    if not isinstance(pool, dict):
        return None
    return {key: value for key, value in pool.items() if key != "secret_key"}


def sanitize_cpa_pools(pools: list[dict]) -> list[dict]:
    return [sanitized for pool in pools if (sanitized := sanitize_cpa_pool(pool)) is not None]


def sanitize_sub2api_server(server: dict | None) -> dict | None:
    if not isinstance(server, dict):
        return None
    sanitized = {key: value for key, value in server.items() if key not in {"password", "api_key"}}
    sanitized["has_api_key"] = bool(str(server.get("api_key") or "").strip())
    return sanitized


def sanitize_sub2api_servers(servers: list[dict]) -> list[dict]:
    return [sanitized for server in servers if (sanitized := sanitize_sub2api_server(server)) is not None]


def start_limited_account_watcher(stop_event: Event) -> Thread:
    interval_seconds = config.refresh_account_interval_minute * 60

    def worker() -> None:
        while not stop_event.is_set():
            try:
                limited_tokens = account_service.list_limited_tokens()
                if limited_tokens:
                    print(f"[account-limited-watcher] checking {len(limited_tokens)} limited accounts")
                    account_service.refresh_accounts(limited_tokens)
            except Exception as exc:
                print(f"[account-limited-watcher] fail {exc}")
            stop_event.wait(interval_seconds)

    thread = Thread(target=worker, name="limited-account-watcher", daemon=True)
    thread.start()
    return thread


def resolve_web_asset(requested_path: str) -> Path | None:
    if not WEB_DIST_DIR.exists():
        return None
    clean_path = requested_path.strip("/")
    base_dir = WEB_DIST_DIR.resolve()
    candidates = [base_dir / "index.html"] if not clean_path else [
        base_dir / Path(clean_path),
        base_dir / clean_path / "index.html",
        base_dir / f"{clean_path}.html",
    ]
    for candidate in candidates:
        try:
            candidate.resolve().relative_to(base_dir)
        except ValueError:
            continue
        if candidate.is_file():
            return candidate
    return None
