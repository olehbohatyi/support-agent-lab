"""The OpenAPI schema and Swagger UI. That responses match the schema is checked in test_api.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from django.core.management import call_command
from django.test import Client

from config.urls import urlpatterns
from tests.openapi import openapi_schema


def test_the_schema_is_valid_and_builds_without_warnings(tmp_path: Path) -> None:
    call_command("spectacular", validate=True, fail_on_warn=True, file=str(tmp_path / "openapi.yaml"))


def test_every_endpoint_is_documented_and_needs_the_token() -> None:
    routes = [str(p.pattern) for p in urlpatterns if str(p.pattern).startswith("api/v1/")]
    paths = openapi_schema()["paths"]

    assert set(paths) == {"/" + r.replace("<int:", "{").replace(">", "}") for r in routes}
    for operations in paths.values():
        for operation in operations.values():
            assert operation["security"] == [{"tenantToken": []}]
            assert "401" in operation["responses"]


@pytest.mark.parametrize("path", ["/api/schema/", "/api/docs/"])
def test_the_docs_exist_only_in_development(client: Client, settings: Any, path: str) -> None:
    assert client.get(path).status_code == 404
    settings.DEBUG = True
    assert client.get(path).status_code == 200


def test_swagger_loads_nothing_from_other_servers(client: Client, settings: Any) -> None:
    settings.DEBUG = True
    html = client.get("/api/docs/").content.decode()
    assert "/static/drf_spectacular_sidecar/swagger-ui-dist/" in html
    assert "https://" not in html
