"""Security utilities: signed session cookies, rate limiting, concurrency/budget caps, and security headers."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Optional

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

SESSION_COOKIE_NAME = "scout_session"


class SessionManager:
    """Issues and verifies HMAC-SHA256 signed session tokens stored in HttpOnly cookies."""

    def __init__(self, secret: Optional[str] = None) -> None:
        raw_secret = secret or os.getenv("SESSION_SECRET", "")
        self._secret = raw_secret.encode("utf-8") if raw_secret else secrets.token_bytes(32)

    def sign(self, session_id: str) -> str:
        sig = hmac.new(self._secret, session_id.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{session_id}.{sig}"

    def verify(self, token: Optional[str]) -> Optional[str]:
        if not token or "." not in token:
            return None
        session_id, provided_sig = token.rsplit(".", 1)
        if not session_id or len(session_id) < 16:
            return None
        expected_sig = hmac.new(self._secret, session_id.encode("utf-8"), hashlib.sha256).hexdigest()
        if hmac.compare_digest(provided_sig, expected_sig):
            return session_id
        return None

    def get_or_create_session(self, request: Request) -> tuple[str, bool]:
        """Return (session_id, is_new)."""
        existing = self.verify(request.cookies.get(SESSION_COOKIE_NAME))
        if existing:
            return existing, False
        return secrets.token_urlsafe(24), True

    def attach_cookie(self, response: Response, session_id: str, request: Request) -> None:
        is_https = (
            request.url.scheme == "https"
            or request.headers.get("x-forwarded-proto", "").lower() == "https"
        )
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=self.sign(session_id),
            httponly=True,
            samesite="lax",
            secure=is_https,
            max_age=60 * 60 * 24 * 7,
            path="/",
        )


class AbuseGuard:
    """In-memory per-IP rate limiter, per-session run lock, concurrency cap, and daily budget cap."""

    def __init__(
        self,
        *,
        max_scans_per_ip_per_hour: int = 12,
        max_concurrent_scans: int = 4,
        daily_scan_budget: int = 200,
    ) -> None:
        self.max_scans_per_ip_per_hour = max_scans_per_ip_per_hour
        self.max_concurrent_scans = max_concurrent_scans
        self.daily_scan_budget = daily_scan_budget
        self._lock = threading.Lock()
        self._ip_timestamps: dict[str, deque[float]] = defaultdict(deque)
        self._active_sessions: set[str] = set()
        self._active_count = 0
        self._budget_day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        self._daily_count = 0

    def acquire_scan_slot(self, client_ip: str, session_id: str) -> Optional[str]:
        """Try to reserve a scan slot. Returns None if allowed, or error reason if blocked."""
        now = time.time()
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._lock:
            if today != self._budget_day:
                self._budget_day = today
                self._daily_count = 0

            if self._daily_count >= self.daily_scan_budget:
                return "Daily scan budget reached. Please try again tomorrow."

            if session_id in self._active_sessions:
                return "A market scan is already in progress for your session. Please wait for it to finish."

            if self._active_count >= self.max_concurrent_scans:
                return "Server is currently at max concurrent scan capacity. Please retry in a few seconds."

            window = self._ip_timestamps[client_ip]
            while window and now - window[0] > 3600:
                window.popleft()
            if len(window) >= self.max_scans_per_ip_per_hour:
                return "Hourly rate limit reached for your IP address. Please try again later."

            window.append(now)
            self._active_sessions.add(session_id)
            self._active_count += 1
            self._daily_count += 1
            return None

    def release_scan_slot(self, session_id: str) -> None:
        with self._lock:
            self._active_sessions.discard(session_id)
            self._active_count = max(0, self._active_count - 1)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach browser security headers to every HTTP response."""

    async def dispatch(self, request: Request, call_next):  # type: ignore[override]
        response: Response = await call_next(request)
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' https://cdn.tailwindcss.com; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com data:; "
            "img-src 'self' data:; "
            "connect-src 'self'; "
            "frame-ancestors 'none'; "
            "base-uri 'self'; "
            "object-src 'none'"
        )
        return response


def extract_client_ip(request: Request) -> str:
    """Resolve client IP respecting X-Forwarded-For behind Render/Cloudflare."""
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        first = xff.split(",")[0].strip()
        if first:
            return first
    if request.client and request.client.host:
        return request.client.host
    return "unknown"
