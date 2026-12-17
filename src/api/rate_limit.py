"""Per-API-key fixed-window rate limiting backed by Redis."""

from __future__ import annotations

import logging
import time
from functools import lru_cache

import redis
from fastapi import Depends, HTTPException, Response, status

from src.api.security import require_api_key
from src.config import Settings, get_settings

log = logging.getLogger(__name__)
WINDOW_SECONDS = 60


@lru_cache
def _redis_client(url: str) -> redis.Redis:
    return redis.Redis.from_url(url, socket_timeout=1, socket_connect_timeout=1)


def get_redis(settings: Settings = Depends(get_settings)) -> redis.Redis:
    return _redis_client(settings.redis_url)


def check_rate_limit(r: redis.Redis, key_id: str, limit: int, window: int = WINDOW_SECONDS) -> tuple[bool, int, int]:
    """Increment the counter for the current window. Returns (allowed, remaining, reset_in_seconds)."""
    now = int(time.time())
    bucket = now // window
    rkey = f"ratelimit:{key_id}:{bucket}"
    pipe = r.pipeline()
    pipe.incr(rkey)
    pipe.expire(rkey, window + 1)
    count, _ = pipe.execute()
    reset = window - (now % window)
    return int(count) <= limit, max(0, limit - int(count)), reset


def rate_limited(response: Response, key: str = Depends(require_api_key), r: redis.Redis = Depends(get_redis),
                 settings: Settings = Depends(get_settings)) -> str:
    limit = settings.rate_limit_per_minute
    try:
        allowed, remaining, reset = check_rate_limit(r, key, limit)
    except redis.RedisError as exc:
        if settings.rate_limit_fail_open:
            log.warning("rate limiter unavailable, failing open: %s", exc)
            return key
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "rate limiter unavailable") from exc
    response.headers.update({"X-RateLimit-Limit": str(limit), "X-RateLimit-Remaining": str(remaining),
                             "X-RateLimit-Reset": str(reset)})
    if not allowed:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "rate limit exceeded",
                            headers={"Retry-After": str(reset), "X-RateLimit-Limit": str(limit),
                                     "X-RateLimit-Remaining": "0"})
    return key
