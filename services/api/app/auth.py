"""Bearer-token authentication against the USER_TOKENS setting."""

from __future__ import annotations

import hmac

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from shared.config import UserTokens

_bearer = HTTPBearer(auto_error=False)


def user_for_token(user_tokens: UserTokens, token: str) -> str | None:
    """Constant-time lookup; checks every entry so timing does not reveal matches."""
    candidate = token.encode("utf-8")
    found: str | None = None
    for user, expected in user_tokens:
        if hmac.compare_digest(candidate, expected.encode("utf-8")):
            found = user
    return found


def current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> str:
    user = None
    if credentials is not None and credentials.scheme.lower() == "bearer":
        user = user_for_token(request.app.state.settings.user_tokens, credentials.credentials)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user
