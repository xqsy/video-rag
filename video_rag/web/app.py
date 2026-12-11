from __future__ import annotations

from asyncio import to_thread
from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path
from threading import Event, Thread

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from loguru import logger
from starlette.types import Scope

from video_rag.services import VideoLibraryService
from video_rag.web import dependencies
from video_rag.web.routes import chat, library, media, search

STATIC_DIR = Path(__file__).resolve().with_name("static")


class WebAssets(StaticFiles):
    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        if path.endswith(".js"):
            response.headers["Cache-Control"] = "no-cache"
        return response


def run_indexing_worker(service: VideoLibraryService, stop: Event) -> None:
    while not stop.is_set():
        try:
            if service.process_next_job() or service.finish_pending_summary():
                continue
        except Exception:
            logger.exception("Could not read the indexing queue")
        stop.wait(0.5)


@asynccontextmanager
async def lifespan(app: FastAPI):
    service = dependencies.get_library_service()
    service.repository.collections.repair_invalid_topics()
    service.repository.interrupt_jobs()
    stop = Event()
    worker = Thread(target=run_indexing_worker, args=(service, stop), daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        await to_thread(worker.join)


app = FastAPI(title="Video RAG Web", lifespan=lifespan)
app.mount("/static", WebAssets(directory=STATIC_DIR), name="static")
app.include_router(library.router)
app.include_router(media.router)
app.include_router(search.router)
app.include_router(chat.router)


@app.get("/")
def index() -> HTMLResponse:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    version = sha256((STATIC_DIR / "app.js").read_bytes()).hexdigest()[:12]
    html = html.replace('src="/static/app.js"', f'src="/static/app.js?v={version}"')
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})
