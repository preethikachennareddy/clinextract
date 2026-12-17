"""API-key authentication."""

from __future__ import annotations

import hashlib
import hmac

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader

from src.config import Settings, get_settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def key_id(api_key: str) -> str:
    """Stable, non-reversible identifier for a key (raw keys are never stored)."""
    return hashlib.sha256(api_key.encode()).hexdigest()[:32]


def require_api_key(api_key: str | None = Security(api_key_header),
                    settings: Settings = Depends(get_settings)) -> str:
    if not api_key or not any(hmac.compare_digest(api_key, k) for k in settings.api_key_list):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing API key",
                            headers={"WWW-Authenticate": "API-Key"})
    return key_id(api_key)
