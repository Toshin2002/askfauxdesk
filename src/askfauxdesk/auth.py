"""Signed JWTs: who is calling the API and which role they have.

The API never takes the role from a request field: it reads it from a token signed with
JWT_SECRET (HS256). Changing any claim breaks the signature, so a client can't promote
itself. Tokens are stateless: the server stores nothing and checks the signature and the
expiry (`exp`) on every request, so keep lifetimes short.

For now, tokens come from a dev-only issuer, `askfauxdesk dev-token`, which needs the
secret from .env. In production a real identity provider would issue them after login.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt

from askfauxdesk.roles import ROLES, expand_role

ALGORITHM = "HS256"
ISSUER = "askfauxdesk-dev"  # the dev issuer; a real identity provider would have its own
DEFAULT_TTL_SECONDS = 3600  # one hour
MAX_TTL_SECONDS = 24 * 3600
MIN_SECRET_LENGTH = 32  # HS256 needs a key at least as long as its 256-bit output
REQUIRED_CLAIMS = ["exp", "iat", "iss", "sub", "role"]


class AuthConfigError(ValueError):
    """JWT_SECRET is missing or too short."""


class AuthError(ValueError):
    """The token is missing, forged, expired or has an invalid claim."""


def secret_from_env() -> str:
    secret = os.environ.get("JWT_SECRET", "").strip()
    if len(secret) < MIN_SECRET_LENGTH:
        raise AuthConfigError(
            f"JWT_SECRET must be set in .env to a random string of at least "
            f"{MIN_SECRET_LENGTH} characters. Generate one with: "
            'uv run python -c "import secrets; print(secrets.token_urlsafe(48))"'
        )
    return secret


@dataclass(frozen=True)
class User:
    subject: str
    role: str
    admin: bool

    @property
    def roles(self) -> list[str]:
        """The role expanded into the allowed_roles values it may see."""
        return expand_role(self.role)


def issue_token(
    role: str,
    secret: str,
    *,
    subject: str = "dev-user",
    admin: bool = False,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    now: datetime | None = None,
) -> str:
    """A signed token for `role` that expires after ttl_seconds (dev issuer only)."""
    if role not in ROLES:
        raise AuthError(f"unknown role {role!r}; use one of: {', '.join(ROLES)}")
    if not 1 <= ttl_seconds <= MAX_TTL_SECONDS:
        raise AuthError(f"ttl must be between 1 and {MAX_TTL_SECONDS} seconds")
    now = now or datetime.now(UTC)
    claims = {
        "iss": ISSUER,
        "sub": subject,
        "role": role,
        "admin": admin,
        "iat": now,
        "exp": now + timedelta(seconds=ttl_seconds),
        "jti": uuid.uuid4().hex,  # unique id: lets a future denylist revoke one token
    }
    return jwt.encode(claims, secret, algorithm=ALGORITHM)


def verify_token(token: str, secret: str) -> User:
    """The User in a valid token; AuthError if it is forged, expired or malformed."""
    try:
        claims = jwt.decode(
            token,
            secret,
            algorithms=[ALGORITHM],  # pinned: never trust the token's own "alg" header
            issuer=ISSUER,
            options={"require": REQUIRED_CLAIMS},
        )
    except jwt.ExpiredSignatureError as err:
        raise AuthError("token has expired") from err
    except jwt.InvalidTokenError as err:
        raise AuthError(f"invalid token: {err}") from err
    role = claims["role"]
    if role not in ROLES:
        raise AuthError(f"invalid token: unknown role {role!r}")
    return User(subject=str(claims["sub"]), role=role, admin=claims.get("admin") is True)
