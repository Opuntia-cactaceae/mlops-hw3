"""Offline test boundary, installed before application modules are imported."""

import ipaddress
import os
import socket
import sys
from urllib.parse import urlsplit

import psycopg
import pytest
import pytest_asyncio
from psycopg.conninfo import conninfo_to_dict

# Do not inherit live credentials or telemetry from .env.
os.environ.update(
    {
        "LLM_PROVIDER": "mock",
        "LLM_ALLOW_LIVE": "false",
        "GROQ_API_KEY": "",
        "LLM_API_KEY": "",
        "OTEL_ENABLED": "false",
        "DATABASE_URL": os.environ.get(
            "TEST_DATABASE_URL", "postgresql+psycopg://mlops:mlops@localhost:15433/mlops_hw3_test"
        ),
        "NIMBUSDESK_TOKEN_ALICE": "test-token-alice",
        "NIMBUSDESK_TOKEN_ANTON": "test-token-anton",
        "NIMBUSDESK_TOKEN_OLGA": "test-token-olga",
        "NIMBUSDESK_TOKEN_BORIS": "test-token-boris",
        "FAULT_INJECTION_ENABLED": "true",
        "NIMBUSDESK_FAULT_LOST_RESPONSE": "true",
        "HF_HUB_OFFLINE": "1",
        "MOCK_SCENARIO": "success",
        "MOCK_DELAY_PER_CHUNK": "0",
    }
)

_original_connect = psycopg.connect
_original_socket_connect = socket.socket.connect
_original_socket_connect_ex = socket.socket.connect_ex
_original_getaddrinfo = socket.getaddrinfo


def guarded_database(conninfo="", **kwargs):
    info = conninfo_to_dict(
        conninfo,
        **{k: v for k, v in kwargs.items() if k in {"dbname", "host", "port", "user", "password"}},
    )
    if not info.get("dbname", "").endswith("_test"):
        raise RuntimeError("Tests may connect only to a *_test database")
    return _original_connect(conninfo, **kwargs)


def _check_address(address):
    if isinstance(address, tuple):
        host = address[0]
        try:
            allowed = ipaddress.ip_address(host).is_loopback
        except ValueError:
            allowed = host == "localhost"
        if not allowed:
            raise RuntimeError("External network is forbidden in automatic tests")


def guarded_connect(sock, address):
    _check_address(address)
    return _original_socket_connect(sock, address)


def guarded_connect_ex(sock, address):
    _check_address(address)
    return _original_socket_connect_ex(sock, address)


def guarded_getaddrinfo(host, port, *args, **kwargs):
    _check_address((host, port))
    return _original_getaddrinfo(host, port, *args, **kwargs)


psycopg.connect = guarded_database
psycopg.Connection.connect = staticmethod(guarded_database)
socket.getaddrinfo = guarded_getaddrinfo
socket.socket.connect = guarded_connect
socket.socket.connect_ex = guarded_connect_ex


def pytest_collection_modifyitems(items):
    for item in items:
        if "integration" in item.path.parts:
            item.add_marker(pytest.mark.integration)


@pytest.fixture(autouse=True)
def isolate_test_state(request):
    if "integration" not in request.node.keywords:
        yield
        module = sys.modules.get("tests.fixtures.mock_groq")
        if module is not None:
            module.scenarios.clear()
            module.last_request.clear()
        return
    from app.config import get_settings
    from app.db.connection import psycopg_url
    from tools.reset_eval_state import reset_mutable_state

    url = get_settings().database_url
    assert urlsplit(url).path.endswith("_test")

    def clean():
        with psycopg.connect(psycopg_url(url)) as db:
            tables = db.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname='public' AND (tablename LIKE 'llm_%%' OR tablename LIKE 'quota_%%')"
            ).fetchall()
            from psycopg import sql

            if tables:
                db.execute(
                    sql.SQL("TRUNCATE {} CASCADE").format(
                        sql.SQL(",").join(sql.Identifier(row[0]) for row in tables)
                    )
                )
        reset_mutable_state(url)

    clean()
    try:
        yield
    finally:
        clean()


@pytest_asyncio.fixture(autouse=True)
async def start_database_backed_services(request, isolate_test_state):
    if "integration" not in request.node.keywords:
        yield
        return
    from contextlib import AsyncExitStack

    from app.main import app as agent_app
    from services.nimbusdesk.main import app as nimbusdesk_app

    async with AsyncExitStack() as stack:
        await stack.enter_async_context(agent_app.router.lifespan_context(agent_app))
        await stack.enter_async_context(nimbusdesk_app.router.lifespan_context(nimbusdesk_app))
        yield
