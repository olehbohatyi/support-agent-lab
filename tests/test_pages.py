"""The development pages: they hold no secrets and allow no script but their own."""

from __future__ import annotations

import re
from typing import Any

import pytest
from django.test import Client

from apps.crm_mock.models import Customer
from apps.tenants.auth import issue_token
from apps.tenants.models import Tenant
from apps.tenants.seed import seed_demo

PAGES = ["/chat/", "/statistics/"]


@pytest.mark.parametrize("page", PAGES)
def test_the_page_does_not_exist_outside_development(client: Client, settings: Any, page: str) -> None:
    settings.DEBUG = False
    assert client.get(page).status_code == 404


def test_the_page_offers_every_demo_customer_and_holds_no_token(
    db: None, client: Client, settings: Any
) -> None:
    settings.DEBUG = True
    seed_demo()
    tokens = [issue_token(tenant) for tenant in Tenant.objects.all()]

    html = client.get("/chat/").content.decode()

    customers = html[html.index('<select id="customer"') :]
    offered = set(re.findall(r'<option value="([^"]+)">', customers[: customers.index("</select>")]))
    assert offered == {
        c.customer_number for t in Tenant.objects.all() for c in Customer.objects.for_tenant(t)
    }
    hashes = list(Tenant.objects.values_list("api_token_hash", flat=True))
    assert not [secret for secret in (*tokens, *hashes) if secret in html]


@pytest.mark.parametrize("page", PAGES)
def test_only_the_pages_own_script_may_run(client: Client, settings: Any, page: str) -> None:
    settings.DEBUG = True
    first, second = client.get(page), client.get(page)

    policy = first["Content-Security-Policy"]
    match = re.search(r"script-src 'nonce-([^']+)';", policy)
    assert match and f'<script nonce="{match[1]}">' in first.content.decode()
    assert "default-src 'none'" in policy and "connect-src 'self'" in policy and "unsafe" not in policy
    assert policy != second["Content-Security-Policy"]  # a fresh nonce each time


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize(
    "risky", ["innerHTML", "insertAdjacentHTML", "localStorage", "sessionStorage", "cookie"]
)
def test_the_script_never_parses_html_or_stores_the_token(
    client: Client, settings: Any, risky: str, page: str
) -> None:
    settings.DEBUG = True
    assert risky not in client.get(page).content.decode()
