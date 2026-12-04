"""
API-key authentication (Section 5.4 security hardening pass: "authentication/
authorisation on the API surface").

Two dependencies, deliberately different defaults:

- `require_api_key` (admin endpoints, backend/api/admin.py): always enforced. If API_KEY
  isn't configured, admin endpoints refuse every request with 503 rather than silently
  accepting unauthenticated writes - the new attack surface this milestone adds is
  secure-by-default, not opt-in.
- `optional_api_key` (POST /api/chat): enforced only when API_KEY is set. Unset (the
  default, matching every existing test and the demo client in frontend/) preserves the
  current open-demo behaviour exactly; setting API_KEY turns this into a real gate without
  any code change, which is the "production hardening, same codebase" pattern this project
  already uses for its LLM/embedding/translation providers (Section 1.10).
"""
from __future__ import annotations

from fastapi import Header, HTTPException, status

from backend.core.config import settings


def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    if not settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Admin API is not configured (API_KEY is unset).",
        )
    if x_api_key != settings.api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing API key.")


def optional_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing API key.")
