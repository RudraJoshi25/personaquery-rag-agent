# src/api/body_limit.py
"""Refuse a large request body before it is read into memory. Counted as it
arrives, because a client need not send an honest Content-Length."""
from __future__ import annotations

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class BodyLimit:
    def __init__(self, app: ASGIApp, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        body, first = b"", None
        while True:
            msg = await receive()
            if msg["type"] != "http.request":  # the client went away
                first = msg
                break
            body += msg.get("body", b"")
            if len(body) > self.max_bytes:
                return await JSONResponse({"detail": "Request too large."}, status_code=413)(scope, receive, send)
            if not msg.get("more_body"):
                first = {"type": "http.request", "body": body, "more_body": False}
                break

        async def replay() -> Message:
            nonlocal first
            if first is not None:
                msg, first = first, None
                return msg
            return await receive()

        await self.app(scope, replay, send)
