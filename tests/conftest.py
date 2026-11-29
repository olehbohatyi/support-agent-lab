"""Test-wide guards."""

import os
import socket
from collections.abc import Iterator
from typing import Any

import pytest

# The test database may run on another host in CI (e.g. a service called "postgres").
_ALLOWED_HOSTS = {"localhost", "127.0.0.1", "::1", os.environ.get("POSTGRES_HOST", "localhost")}


def _check(host: object, what: str) -> None:
    if isinstance(host, bytes):
        host = host.decode()
    if isinstance(host, str) and host not in _ALLOWED_HOSTS and not host.startswith("/"):
        raise RuntimeError(f"external network access in tests is not allowed ({what} {host!r})")


@pytest.fixture(autouse=True)
def no_external_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A tripwire: DNS lookups and TCP connects to anything but the test DB host fail loudly.

    It covers socket.connect, socket.connect_ex and socket.getaddrinfo, which is how httpx2
    (and so the Anthropic SDK) and psycopg reach the network. Raw sockets that skip these,
    or C extensions with their own resolver, are not covered.
    """
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def guarded_connect(self: socket.socket, address: Any) -> Any:
        _check(address[0] if isinstance(address, tuple) else address, "connect to")
        return real_connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: Any) -> Any:
        _check(address[0] if isinstance(address, tuple) else address, "connect to")
        return real_connect_ex(self, address)

    def guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        _check(host, "resolve")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    yield
