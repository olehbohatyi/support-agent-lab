"""Two plain pages for development: a chat with the trace next to it (ADR-022) and the statistics (ADR-028).

They are clients of the API like any other: they hold no data and no token. The person
pastes a tenant token, which stays in the memory of the open tab.
"""

from __future__ import annotations

import secrets

from django.conf import settings
from django.http import Http404, HttpRequest, HttpResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET

from apps.tenants.seed import demo_customers


@require_GET
def chat_page(request: HttpRequest) -> HttpResponse:
    return _page(request, "chat", {"tenants": demo_customers()})


@require_GET
def statistics_page(request: HttpRequest) -> HttpResponse:
    return _page(request, "statistics")


def _page(request: HttpRequest, name: str, context: dict[str, object] | None = None) -> HttpResponse:
    if not settings.DEBUG:
        raise Http404  # a development tool, not a customer channel
    # The page shows text written by customers and by a model. The script puts it in as text, never
    # as HTML; the policy is the second layer: only this page's own script runs, and it can only
    # talk to this server, so nothing injected could run or send the token away.
    nonce = secrets.token_urlsafe(16)
    response = render(
        request, f"conversations/{name}.html", {"csp_nonce": nonce, "page": name, **(context or {})}
    )
    response["Content-Security-Policy"] = (
        f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
        "connect-src 'self'; form-action 'none'; base-uri 'none'; frame-ancestors 'none'"
    )
    response["Cache-Control"] = "no-store"
    return response
