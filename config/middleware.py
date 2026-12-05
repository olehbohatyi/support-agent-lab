"""Request id for every request: taken from ``X-Request-ID`` when valid, generated otherwise.

The id goes into the agent run, the logs and the response header, so one customer message
can be followed from the HTTP call to every model and tool step.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable

from django.http import HttpRequest, HttpResponse

HEADER = "X-Request-ID"
_VALID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class RequestIdMiddleware:
    def __init__(self, get_response: Callable[[HttpRequest], HttpResponse]) -> None:
        self.get_response = get_response

    def __call__(self, request: HttpRequest) -> HttpResponse:
        supplied = request.headers.get(HEADER, "")
        # Only a well-formed id is trusted: it ends up in logs and in a database column.
        request.client_request_id = supplied if _VALID.match(supplied) else None  # type: ignore[attr-defined]
        request.request_id = request.client_request_id or uuid.uuid4().hex  # type: ignore[attr-defined]
        response = self.get_response(request)
        response[HEADER] = request.request_id  # type: ignore[attr-defined]
        return response
