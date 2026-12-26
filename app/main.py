"""Builds the application. The endpoints are not here; they live under `app/routers/`.

Every module in `app/routers/` (those whose name does not start with `_`) is loaded automatically:
- `router`: a `fastapi.APIRouter`; it is added to the application.
- `startup()` / `shutdown()` (optional, async): called at startup and at shutdown.
If a module cannot be imported or its `startup` fails, the error is logged and the others keep working;
the broken modules show up in the `router_errors` field of the `GET /api/health` response.
"""

import importlib
import logging
import pkgutil
from contextlib import asynccontextmanager
from types import ModuleType

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import db, migrate
from .config import settings
from .llm import ollama

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ragllm")

ROUTERS_PACKAGE = "app.routers"


def load_router_modules(package_name: str = ROUTERS_PACKAGE) -> tuple[list[ModuleType], dict[str, str]]:
    """Imports the router modules in the package in name order.

    Returns (loaded modules, {module name: error text}). A module that defines no `router` is an error too.
    """
    package = importlib.import_module(package_name)
    modules: list[ModuleType] = []
    errors: dict[str, str] = {}
    for info in sorted(pkgutil.iter_modules(package.__path__), key=lambda m: m.name):
        if info.name.startswith("_"):
            continue
        try:
            module = importlib.import_module(f"{package_name}.{info.name}")
        except Exception as exc:  # noqa: BLE001 - a half-written module must not take down the whole API
            log.exception("Router yüklenemedi: %s", info.name)
            errors[info.name] = f"{type(exc).__name__}: {exc}"
            continue
        if not isinstance(getattr(module, "router", None), APIRouter):
            log.error("Router yüklenemedi: %s içinde `router` (APIRouter) yok", info.name)
            errors[info.name] = "modülde `router` (APIRouter) tanımlı değil"
            continue
        modules.append(module)
    return modules, errors


async def _call_hooks(modules: list[ModuleType], hook: str, errors: dict[str, str]) -> None:
    for module in modules:
        func = getattr(module, hook, None)
        if func is None:
            continue
        name = module.__name__.rsplit(".", 1)[-1]
        try:
            await func()
        except Exception as exc:  # noqa: BLE001 - one module's startup error must not stop the others
            log.exception("%s.%s() hata verdi", name, hook)
            errors[name] = f"{hook}: {type(exc).__name__}: {exc}"


def create_app() -> FastAPI:
    modules, errors = load_router_modules()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await db.init()
        applied = await migrate.run()
        if applied:
            log.info("%d migration uygulandı: %s", len(applied), ", ".join(applied))
        await _call_hooks(modules, "startup", errors)
        yield
        await _call_hooks(list(reversed(modules)), "shutdown", errors)
        await ollama.client.aclose()
        await db.close()

    app = FastAPI(title="RagLLM", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.router_errors = errors
    for module in modules:
        app.include_router(module.router)
    log.info(
        "Router'lar yüklendi: %s%s",
        ", ".join(m.__name__.rsplit(".", 1)[-1] for m in modules),
        f" (yüklenemeyen: {', '.join(errors)})" if errors else "",
    )
    return app


app = create_app()
