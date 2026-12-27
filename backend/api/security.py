"""Authentication, RBAC, upload validation, and rate limiting."""

from __future__ import annotations

import base64
from collections import defaultdict
import hashlib
import hmac
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

SECRET_KEY = os.environ.get("AEROTWIN_SECRET_KEY", "aerotwin-dev-secret-change-in-prod").encode()
AUTH_REQUIRED = os.environ.get("AEROTWIN_AUTH_REQUIRED", "false").lower() == "true"
MAX_UPLOAD_BYTES = int(os.environ.get("AEROTWIN_MAX_UPLOAD_MB", "50")) * 1024 * 1024
ALLOWED_MESH_EXTS = {".stl", ".obj", ".vtk", ".ply", ".step", ".stp"}

_bearer = HTTPBearer(auto_error=False)


def hash_password(password: str, salt: Optional[str] = None) -> str:
    salt_bytes = (salt or os.urandom(16).hex()).encode()
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt_bytes, 120_000)
    return f"{salt_bytes.decode()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt, expected = stored_hash.split("$", 1)
    except ValueError:
        return False
    candidate = hash_password(password, salt=salt).split("$", 1)[1]
    return hmac.compare_digest(candidate, expected)


# Built-in demo users (override via env in production)
_USERS: Dict[str, Dict[str, str]] = {
    "admin": {
        "password_hash": hash_password(os.environ.get("AEROTWIN_ADMIN_PASSWORD", "aerotwin-admin")),
        "role": "admin",
    },
    "engineer": {
        "password_hash": hash_password(os.environ.get("AEROTWIN_ENGINEER_PASSWORD", "aerotwin-engineer")),
        "role": "engineer",
    },
    "viewer": {
        "password_hash": hash_password(os.environ.get("AEROTWIN_VIEWER_PASSWORD", "aerotwin-viewer")),
        "role": "viewer",
    },
}


def authenticate_user(username: str, password: str) -> Optional[Dict[str, str]]:
    user = _USERS.get(username)
    if user and verify_password(password, user["password_hash"]):
        return {"username": username, "role": user["role"]}
    return None


def create_access_token(username: str, role: str, ttl_s: int = 3600) -> str:
    payload = json.dumps({"sub": username, "role": role, "exp": int(time.time()) + ttl_s}).encode()
    b64 = base64.urlsafe_b64encode(payload).decode()
    sig = hmac.new(SECRET_KEY, b64.encode(), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def decode_access_token(token: str) -> Dict:
    try:
        b64, sig = token.split(".", 1)
        expected = hmac.new(SECRET_KEY, b64.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            raise ValueError("Invalid signature")
        data = json.loads(base64.urlsafe_b64decode(b64.encode()).decode())
        if data.get("exp", 0) < time.time():
            raise ValueError("Token expired")
        return data
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=f"Invalid token: {exc}"
        ) from exc


def require_role(allowed_roles: List[str]):
    """FastAPI dependency enforcing RBAC when AEROTWIN_AUTH_REQUIRED=true or token provided."""

    def _checker(
        creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
    ) -> Dict[str, str]:
        if creds is None:
            if AUTH_REQUIRED:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Authentication required",
                )
            return {"sub": "local-dev", "role": "admin"}

        claims = decode_access_token(creds.credentials)
        if claims.get("role") not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{claims.get('role')}' lacks permission",
            )
        return claims

    return _checker


def validate_mesh_upload(filename: str, size_bytes: int) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_MESH_EXTS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported mesh extension '{ext}'. Allowed: {sorted(ALLOWED_MESH_EXTS)}",
        )
    if size_bytes > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
        )
    return ext


class RateLimiter:
    """Simple sliding-window per-client IP rate limiter."""

    def __init__(self, max_requests: int = 120, window_s: int = 60) -> None:
        self.max_requests = max_requests
        self.window_s = window_s
        self._hits: Dict[str, List[float]] = defaultdict(list)

    def check(self, request: Request) -> None:
        ip = request.client.host if request.client else "unknown"
        now = time.time()
        cutoff = now - self.window_s
        recent = [t for t in self._hits[ip] if t > cutoff]
        if len(recent) >= self.max_requests:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded",
            )
        recent.append(now)
        self._hits[ip] = recent
