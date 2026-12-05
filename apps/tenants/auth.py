"""Tenant API tokens: ``Authorization: Bearer <token>``; only a sha256 of the token is stored.

sha256 (not a slow password hash) is enough here: tokens are 256 random bits, so there is no
dictionary to brute-force, and a fast hash keeps the per-request lookup to one indexed query.
"""

from __future__ import annotations

import hashlib
import secrets

from rest_framework.authentication import BaseAuthentication, get_authorization_header
from rest_framework.exceptions import AuthenticationFailed
from rest_framework.request import Request

from apps.tenants.models import Tenant

TOKEN_PREFIX = "sal_"  # makes a leaked token easy to recognise in logs and secret scanners


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def issue_token(tenant: Tenant) -> str:
    """Create a new token for the tenant, replacing the old one. The plain token is shown once."""
    token = TOKEN_PREFIX + secrets.token_urlsafe(32)
    tenant.api_token_hash = hash_token(token)
    tenant.save(update_fields=["api_token_hash"])
    return token


class TenantPrincipal:
    """``request.user`` for API calls: the tenant itself, not a Django user."""

    is_authenticated = True
    is_anonymous = False

    def __init__(self, tenant: Tenant) -> None:
        self.tenant = tenant

    def __str__(self) -> str:
        return f"tenant:{self.tenant.slug}"


class TenantTokenAuthentication(BaseAuthentication):
    """Sets ``request.user`` to a TenantPrincipal and ``request.auth`` to the Tenant."""

    keyword = b"bearer"

    def authenticate(self, request: Request) -> tuple[TenantPrincipal, Tenant] | None:
        parts = get_authorization_header(request).split()
        if not parts or parts[0].lower() != self.keyword:
            return None  # no credentials: IsAuthenticated turns this into 401
        if len(parts) != 2:
            raise AuthenticationFailed("Invalid Authorization header.")
        try:
            token = parts[1].decode("ascii")
        except UnicodeDecodeError as error:
            raise AuthenticationFailed("Invalid token.") from error
        # An index lookup on the digest, not a constant-time compare. Timing could at most hint at
        # digest prefixes, which says nothing useful about a 256-bit random token.
        tenant = Tenant.objects.filter(api_token_hash=hash_token(token)).first()
        if tenant is None:
            raise AuthenticationFailed("Invalid token.")
        return TenantPrincipal(tenant), tenant

    def authenticate_header(self, request: Request) -> str:
        # Present => DRF answers 401 (with WWW-Authenticate) instead of 403 for missing credentials.
        return 'Bearer realm="api"'
