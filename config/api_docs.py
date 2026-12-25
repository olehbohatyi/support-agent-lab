"""The OpenAPI schema and Swagger UI, development only (ADR-023)."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any

from django.conf import settings
from django.http import Http404, HttpRequest
from django.http.response import HttpResponseBase
from drf_spectacular.extensions import OpenApiAuthenticationExtension
from drf_spectacular.views import SpectacularAPIView, SpectacularSwaggerView

View = Callable[..., HttpResponseBase]


def debug_only(view: View) -> View:
    @wraps(view)
    def wrapped(request: HttpRequest, *args: Any, **kwargs: Any) -> HttpResponseBase:
        if not settings.DEBUG:
            raise Http404
        return view(request, *args, **kwargs)

    return wrapped


class TenantTokenScheme(OpenApiAuthenticationExtension):  # type: ignore[no-untyped-call]
    """Tells the schema what TenantTokenAuthentication expects. Registers itself on import."""

    target_class = "apps.tenants.auth.TenantTokenAuthentication"
    name = "tenantToken"

    def get_security_definition(self, auto_schema: Any) -> dict[str, str]:
        return {
            "type": "http",
            "scheme": "bearer",
            "description": "The tenant's API token, from `manage.py issue_token <tenant>`.",
        }


schema_view = debug_only(SpectacularAPIView.as_view())
swagger_view = debug_only(SpectacularSwaggerView.as_view(url_name="api-schema"))
