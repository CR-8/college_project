"""Authentication — JWT-based login + role-based access control.

Roles:
    admin     — Full access
    operator  — Read + scenario simulation
    viewer    — Read-only
"""

from __future__ import annotations

import hashlib
import hmac
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

# In production, store this securely (env var, secret manager)
# For the college project, use a configured secret or generate one
import os

SECRET_KEY = os.environ.get("JWT_SECRET_KEY", "citytwin-dev-secret-change-in-production")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRY_HOURS = 24

# Simple user database (in production, use a real DB)
_USERS: dict[str, dict[str, Any]] = {
    "admin": {"password": _hash_password("admin123"), "role": "admin"},
    "operator": {"password": _hash_password("operator123"), "role": "operator"},
    "viewer": {"password": _hash_password("viewer123"), "role": "viewer"},
}

_ROLE_PERMISSIONS = {
    "admin": ["read", "write", "simulate", "admin"],
    "operator": ["read", "simulate"],
    "viewer": ["read"],
}

router = APIRouter()
security = HTTPBearer(auto_error=False)


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def _create_token(username: str, role: str) -> str:
    """Create a simple JWT-like token (HMAC-signed payload)."""
    header = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"  # {"alg":"HS256","typ":"JWT"}
    payload = f"{{\"sub\":\"{username}\",\"role\":\"{role}\",\"iat\":{int(time.time())},\"exp\":{int(time.time() + ACCESS_TOKEN_EXPIRY_HOURS * 3600)}}}"
    payload_b64 = _b64encode(payload)
    signature = hmac.new(SECRET_KEY.encode(), f"{header}.{payload_b64}".encode(), hashlib.sha256).hexdigest()
    return f"{header}.{payload_b64}.{signature}"


def _b64encode(data: str) -> str:
    import base64
    return base64.urlsafe_b64encode(data.encode()).decode().rstrip("=")


def _decode_token(token: str) -> dict[str, Any] | None:
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        header, payload_b64, signature = parts
        expected_sig = hmac.new(SECRET_KEY.encode(), f"{header}.{payload_b64}".encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected_sig):
            return None
        import base64, json
        padded = payload_b64 + "=" * (4 - len(payload_b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded).decode())
        if payload.get("exp", 0) < time.time():
            return None
        return payload
    except Exception:
        return None


class LoginRequest(BaseModel):
    username: str
    password: str


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    expires_in_hours: int = ACCESS_TOKEN_EXPIRY_HOURS


@router.post("/login", response_model=LoginResponse)
async def login(req: LoginRequest) -> LoginResponse:
    user = _USERS.get(req.username)
    if not user or user["password"] != _hash_password(req.password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
    token = _create_token(req.username, user["role"])
    return LoginResponse(access_token=token, role=user["role"])


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> dict[str, Any]:
    if credentials is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    payload = _decode_token(credentials.credentials)
    if payload is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    return payload


def require_role(*roles: str):
    """Dependency factory: require one of the given roles."""
    async def _check(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        if user.get("role") not in roles:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient permissions")
        return user
    return _check


@router.get("/me")
async def me(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return {"username": user["sub"], "role": user["role"]}
