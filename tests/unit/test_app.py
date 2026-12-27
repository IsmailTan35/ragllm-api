"""Application setup: automatic loading of routers and resilience to a broken module."""

import json
import sys
from uuid import uuid4

import pytest
from fastapi import APIRouter

from app import main
from app.routers import chat


@pytest.fixture
def router_package(tmp_path, monkeypatch):
    """Sets up a temporary router package; returns (package name, folder)."""
    name = f"fake_routers_{uuid4().hex[:8]}"
    package = tmp_path / name
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    yield name, package
    for module in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
        del sys.modules[module]


GOOD = "from fastapi import APIRouter\nrouter = APIRouter()\n\n@router.get('/{name}')\nasync def f():\n    return 1\n"


def test_loads_all_modules_in_name_order(router_package):
    name, package = router_package
    (package / "zebra.py").write_text(GOOD.format(name="zebra"), encoding="utf-8")
    (package / "alpha.py").write_text(GOOD.format(name="alpha"), encoding="utf-8")
    (package / "_helpers.py").write_text("raise RuntimeError('yüklenmemeli')\n", encoding="utf-8")
    modules, errors = main.load_router_modules(name)
    assert [m.__name__ for m in modules] == [f"{name}.alpha", f"{name}.zebra"]
    assert errors == {}
    assert all(isinstance(m.router, APIRouter) for m in modules)


def test_broken_modules_are_logged_and_skipped(router_package, caplog):
    name, package = router_package
    (package / "good.py").write_text(GOOD.format(name="good"), encoding="utf-8")
    (package / "half_written.py").write_text("def broken(:\n", encoding="utf-8")
    (package / "bad_import.py").write_text("import olmayan_paket_xyz\n", encoding="utf-8")
    (package / "raises.py").write_text("raise RuntimeError('açılışta patladı')\n", encoding="utf-8")
    (package / "no_router.py").write_text("x = 1\n", encoding="utf-8")
    (package / "zz_last.py").write_text(GOOD.format(name="last"), encoding="utf-8")

    with caplog.at_level("ERROR"):
        modules, errors = main.load_router_modules(name)

    # Those that come after broken modules are loaded too.
    assert [m.__name__.rsplit(".", 1)[-1] for m in modules] == ["good", "zz_last"]
    assert set(errors) == {"half_written", "bad_import", "raises", "no_router"}
    assert errors["half_written"].startswith("SyntaxError")
    assert errors["bad_import"].startswith("ModuleNotFoundError")
    assert "açılışta patladı" in errors["raises"]
    assert "Could not load router: half_written" in caplog.text


def test_real_app_has_all_existing_endpoints():
    assert main.app.state.router_errors == {}
    paths = main.app.openapi()["paths"]
    routes = {(method.upper(), path) for path, methods in paths.items() for method in methods}
    expected = {
        ("GET", "/api/health"),
        ("GET", "/api/documents"),
        ("POST", "/api/documents"),
        ("DELETE", "/api/documents/{document_id}"),
        ("POST", "/api/search"),
        ("GET", "/api/conversations"),
        ("GET", "/api/conversations/{conversation_id}"),
        ("DELETE", "/api/conversations/{conversation_id}"),
        ("POST", "/api/chat"),
        ("GET", "/api/traces"),
        ("GET", "/api/traces/{trace_id}"),
    }
    assert expected <= routes


def test_hooks_failure_does_not_stop_other_modules():
    import asyncio
    from types import SimpleNamespace

    called = []

    async def ok():
        called.append("ok")

    async def boom():
        raise RuntimeError("bağlanamadı")

    modules = [
        SimpleNamespace(__name__="app.routers.first", startup=boom),
        SimpleNamespace(__name__="app.routers.second"),
        SimpleNamespace(__name__="app.routers.third", startup=ok),
    ]
    errors: dict[str, str] = {}
    asyncio.run(main._call_hooks(modules, "startup", errors))
    assert called == ["ok"]
    assert errors == {"first": "startup: RuntimeError: bağlanamadı"}


def test_make_title():
    assert chat.make_title("kısa soru") == "kısa soru"
    assert chat.make_title("x" * 60) == "x" * 60
    long = chat.make_title("kelime " * 20)
    assert len(long) <= 60 and long.endswith("...")
    assert not long[:-3].endswith(" ")


def test_encode_event_is_one_ndjson_line_with_turkish_and_uuid():
    uid = uuid4()
    line = chat.encode_event({"type": "meta", "conversation_id": uid, "text": "çğış\nİ"})
    assert line.endswith("\n") and line.count("\n") == 1
    assert "çğış" in line
    assert json.loads(line) == {"type": "meta", "conversation_id": str(uid), "text": "çğış\nİ"}
