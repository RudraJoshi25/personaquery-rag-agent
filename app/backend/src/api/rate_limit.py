# src/api/rate_limit.py
"""
In-process per-client rate limiter (sliding window).

SINGLE-INSTANCE ONLY. State lives in this process's memory and does NOT
coordinate across replicas. A multi-replica production deployment MUST replace
this with a shared store (e.g. Redis INCR + EXPIRE, or a token-bucket in
Redis), otherwise each replica enforces the limit independently and a client
could send up to limit * N_replicas. This is intentional for portfolio /
single-instance scale — do not mistake it for distributed rate limiting.
"""
from __future__ import annotations

import hashlib
import ipaddress
import secrets
import threading
import time
from collections import deque

from fastapi import HTTPException, Request

from src.core.config import (
    RATE_LIMIT_REQUESTS,
    RATE_LIMIT_WINDOW_S,
    TRUST_PROXY,
    TRUSTED_PROXY_HOPS,
    VISITOR_DAILY_ANSWERS,
)
from src.core.logging import log_event
from src.rag.cache import TTLCache


class InProcessRateLimiter:
    def __init__(self, limit: int, window_s: float,
                 maxsize: int = 10_000, ttl_s: float = 120.0):
        self.limit = limit
        self.window_s = window_s
        # Bounded: an attacker rotating IPs can't grow memory without limit.
        # ttl_s must exceed window_s, or an active client's history expires
        # mid-window. LRU eviction under a flood only ever forgets a client
        # (a fresh window), never blocks one.
        self._hits = TTLCache(maxsize=maxsize, ttl_s=max(ttl_s, window_s))
        self._lock = threading.Lock()

    def check(self, client: str) -> tuple[bool, float]:
        """Return (allowed, retry_after_s). Records the hit when allowed."""
        now = time.monotonic()
        cutoff = now - self.window_s
        with self._lock:
            dq = self._hits.get(client)
            if dq is None:
                dq = deque()
            while dq and dq[0] < cutoff:
                dq.popleft()
            self._hits.set(client, dq)  # refreshes TTL + LRU position
            if len(dq) >= self.limit:
                retry_after = self.window_s - (now - dq[0])
                return False, max(0.0, retry_after)
            dq.append(now)
            return True, 0.0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


_limiter: InProcessRateLimiter | None = None
# One visitor's share of the model quota, spent only when a model call is due.
answer_quota = InProcessRateLimiter(VISITOR_DAILY_ANSWERS, 24 * 3600)


def get_limiter() -> InProcessRateLimiter:
    global _limiter
    if _limiter is None:
        _limiter = InProcessRateLimiter(RATE_LIMIT_REQUESTS, RATE_LIMIT_WINDOW_S)
    return _limiter


def _same_visitor(addr: str) -> str:
    """One IPv6 visitor holds a whole /64 and could rotate through it."""
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return addr
    if ip.version == 6 and ip.ipv4_mapped is None:
        return str(ipaddress.ip_network((ip, 64), strict=False))
    return addr


def client_id(request: Request) -> str:
    # Anything left of what our proxies appended is client-supplied, so count
    # from the RIGHT: trusting the first hop let anyone mint a fresh identity
    # per request. TRUSTED_PROXY_HOPS is how many entries our own proxies add
    # after the caller's; see src/core/config.py for each host's value.
    # Joined, because a client can send the header twice and get() returns
    # only the first line, which would be theirs.
    xff = ",".join(request.headers.getlist("x-forwarded-for"))
    peer = request.client.host if request.client else "unknown"
    if TRUST_PROXY and xff:
        hops = [h.strip() for h in xff.split(",") if h.strip()]
        if len(hops) > TRUSTED_PROXY_HOPS:
            return _same_visitor(hops[-(TRUSTED_PROXY_HOPS + 1)])
    # Header shorter than the proxy chain: it didn't come through our
    # proxies as expected, so its entries can't be trusted.
    return _same_visitor(peer)


# New per process and never logged, so a logged id can't be matched back to an
# address by hashing all of IPv4, or followed across restarts.
_LOG_SALT = secrets.token_bytes(16)


def _log_id(client: str) -> str:
    return hashlib.blake2b(client.encode(), key=_LOG_SALT, digest_size=4).hexdigest()


def rate_limit_dep(request: Request) -> str:
    """FastAPI dependency: throttle per client, raise a clean 429 with Retry-After."""
    limiter = get_limiter()
    cid = client_id(request)
    allowed, retry_after = limiter.check(cid)
    if not allowed:
        log_event("WARN", "rate_limited", client=_log_id(cid), retry_after_s=round(retry_after, 1))
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please slow down and try again shortly.",
            headers={"Retry-After": str(int(retry_after) + 1)},
        )
    return cid
