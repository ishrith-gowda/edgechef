"""fastapi application factory for the edgechef web ui."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from edgechef.audio.tts import BaseTTS, NullTTS
from edgechef.ui.routes import create_router

if TYPE_CHECKING:
    from edgechef.pipeline.cooking_pipeline import CookingPipeline

STATIC_DIR = Path(__file__).parent / "static"
TEMPLATES_DIR = Path(__file__).parent / "templates"


def create_app(pipeline: CookingPipeline, tts: BaseTTS | None = None) -> FastAPI:
    """create and configure the FastAPI application.

    args:
        pipeline: running CookingPipeline instance
        tts: optional tts backend (speaks guidance aloud)

    returns:
        configured FastAPI app
    """
    app = FastAPI(title="EdgeChef", version="0.1.0")

    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    _tts = tts or NullTTS()

    router = create_router(pipeline=pipeline, tts=_tts, templates=templates)
    app.include_router(router)

    return app
