"""An API client that checks every response against the OpenAPI schema."""

from __future__ import annotations

from functools import cache
from typing import Any

from django.urls import resolve
from drf_spectacular.generators import SchemaGenerator
from jsonschema import Draft202012Validator
from rest_framework.test import APIClient


@cache
def openapi_schema() -> dict[str, Any]:
    return SchemaGenerator().get_schema(request=None, public=True)


class DocumentedClient(APIClient):
    """Fails the test on a status code or a body that the documentation does not describe."""

    def request(self, **kwargs: Any) -> Any:
        response = super().request(**kwargs)
        path = "/" + resolve(kwargs["PATH_INFO"]).route.replace("<int:", "{").replace(">", "}")
        method = kwargs["REQUEST_METHOD"].lower()
        documented = openapi_schema()["paths"][path][method]["responses"]
        status = str(response.status_code)
        assert status in documented, f"{method} {path} answers {status}, which is not documented"
        body_schema = documented[status]["content"]["application/json"]["schema"]
        # The components go along, so that "#/components/..." references resolve.
        whole = {**body_schema, "components": openapi_schema()["components"]}
        Draft202012Validator(whole).validate(response.json())
        return response
