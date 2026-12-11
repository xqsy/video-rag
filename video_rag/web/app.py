from __future__ import annotations

from asyncio import to_thread
from contextlib import asynccontextmanager
from functools import lru_cache
from hashlib import sha256
from mimetypes import guess_type
from pathlib import Path
import re
from sqlite3 import IntegrityError
from threading import Event, Thread
from typing import Annotated

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator
from loguru import logger

from video_rag.config import settings
from video_rag.generation.citations import parse_timecode
from video_rag.generation.prompts import video_chat_history
from video_rag.ingest.asr import ASRProfile
from video_rag.ingest.youtube import parse_youtube_id
from video_rag.library_chat import LibraryChatAssistant
from video_rag.pipeline import VideoRAGPipeline
from video_rag.schemas import (
    ChatTurn, FrameReference, LibraryChat, LibraryChatDetail, LibraryChatScope, LibraryChatTurn,
    VideoCollection, VideoMeta, VideoSource,
)
from video_rag.services import VideoLibraryService

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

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
    service = get_library_service()
    service.repository.repair_invalid_topics()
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
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class HistoryTurn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class ReindexRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    profile: ASRProfile = "draft"


class RetryRequest(ReindexRequest):
    allow_audio_download: bool | None = None


class FramePayload(BaseModel):
    frame_id: str
    seconds: float
    chunk_start: float
    chunk_end: float
    excerpt: str
    description: str


class SummaryResponse(BaseModel):
    summary: str | None = None
    frames: list[FramePayload] = Field(default_factory=list)


class LibraryState(BaseModel):
    busy: bool
    videos: list[VideoMeta]
    collections: list[VideoCollection]


class CollectionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(min_length=1, max_length=160)
    video_ids: list[str] = Field(default_factory=list)


class YouTubeRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048)
    allow_audio_download: bool = True


class VideoScopeRequest(LibraryChatScope):
    model_config = ConfigDict(str_strip_whitespace=True)


class LibrarySearchRequest(VideoScopeRequest):
    question: str = Field(min_length=1, max_length=4000)


class AnswerRequest(LibrarySearchRequest):
    video_id: str | None = Field(default=None, min_length=1)
    history: list[HistoryTurn] = Field(default_factory=list)

    @model_validator(mode="after")
    def requires_chat_scope(self):
        if sum(item is not None for item in (self.video_id, self.video_ids, self.collection_id)) != 1:
            raise ValueError("Выберите видео, несколько видео или подборку.")
        return self


class AnswerPayload(BaseModel):
    answer_text: str
    citations: list[str]
    frames: list[FrameReference] = Field(default_factory=list)
    sources: list[VideoSource] = Field(default_factory=list)
    cited_text: str | None = None


class LibraryChatUpdate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    title: str | None = Field(default=None, min_length=1, max_length=160)
    scope: LibraryChatScope | None = None


class LibraryChatImport(LibraryChatUpdate):
    import_key: str = Field(min_length=1)
    turns: list[LibraryChatTurn] = Field(min_length=1)


VIDEO_CHAT_PROFILE_HEADER = Header(alias="X-Video-Chat-Profile", pattern=r"^[a-f0-9]{32}$")
VideoChatProfile = Annotated[str, VIDEO_CHAT_PROFILE_HEADER]
OptionalVideoChatProfile = Annotated[str | None, VIDEO_CHAT_PROFILE_HEADER]


class VideoChatQuestion(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=4000)
    request_id: str = Field(pattern=r"^[a-f0-9]{32}$")


class LibraryChatQuestion(VideoChatQuestion):
    question: str = Field(min_length=1, max_length=8000)


class VideoChatImport(BaseModel):
    turns: list[ChatTurn] = Field(min_length=1)


def parse_language(value: str) -> str | None:
    code = value.strip().lower()
    if code and not re.fullmatch(r"[a-z]{2,3}", code):
        raise HTTPException(status_code=422, detail="Введите код языка, например pl, или оставьте поле пустым.")
    return code or None


@lru_cache(maxsize=1)
def get_library_service() -> VideoLibraryService:
    return VideoLibraryService()


@lru_cache(maxsize=1)
def get_pipeline() -> VideoRAGPipeline:
    return VideoRAGPipeline(library=get_library_service())


@app.get("/")
def index() -> HTMLResponse:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    for script in ("library-chat.js", "app.js"):
        version = sha256((STATIC_DIR / script).read_bytes()).hexdigest()[:12]
        html = html.replace(f'src="/static/{script}"', f'src="/static/{script}?v={version}"')
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


@app.get("/api/videos", response_model=list[VideoMeta])
def list_videos() -> list[VideoMeta]:
    return get_library_service().list_videos()


@app.get("/api/library/state", response_model=LibraryState)
def get_library_state() -> LibraryState:
    service = get_library_service()
    videos = service.list_videos()
    busy = service.has_active_library_jobs or any(
        video.status in ("new", "processing")
        or (video.status == "indexed" and video.summary_status == "pending")
        for video in videos
    )
    return LibraryState(busy=busy, videos=videos, collections=service.repository.list_collections())


@app.post("/api/videos/upload", response_model=VideoMeta)
def upload_video(
    file: UploadFile = File(...),
    profile: ASRProfile = Form("draft"),
    language: str = Form(""),
) -> VideoMeta:
    filename = file.filename or "video.bin"
    language_code = parse_language(language)
    payload = file.file.read()
    file.file.close()
    if not payload:
        raise HTTPException(status_code=400, detail="Файл пустой.")

    service = get_library_service()
    try:
        saved_path = service.save_upload(filename, payload)
        video = service.ingest_file(
            saved_path,
            profile=profile,
            language=language_code,
            title=filename,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Не удалось обработать файл: {exc}") from exc
    return video


@app.post("/api/videos/batch", response_model=list[VideoMeta], status_code=202)
def upload_batch(
    files: list[UploadFile] = File(...),
    profile: ASRProfile = Form("draft"),
    language: str = Form(""),
    collection_title: str = Form("", max_length=160),
) -> list[VideoMeta]:
    return get_library_service().save_batch(
        [(Path(file.filename or "video.bin").name, file.file) for file in files],
        profile, parse_language(language), collection_title.strip() or None,
    )


@app.post("/api/videos/{video_id}/reindex", response_model=VideoMeta)
def reindex_video(video_id: str, request: ReindexRequest) -> VideoMeta:
    service = get_library_service()
    try:
        return service.reindex_video(video_id, profile=request.profile)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Не удалось переиндексировать видео: {exc}") from exc


@app.post("/api/videos/youtube", response_model=VideoMeta, status_code=202)
def add_youtube(request: YouTubeRequest) -> VideoMeta:
    try:
        video_id = parse_youtube_id(request.url)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Введите ссылку на отдельный ролик YouTube.") from exc
    return get_library_service().add_youtube(video_id, request.allow_audio_download)


@app.post("/api/videos/{video_id}/original", response_model=VideoMeta, status_code=202)
def attach_original(video_id: str, file: UploadFile = File(...)) -> VideoMeta:
    if file.size == 0:
        raise HTTPException(status_code=400, detail="Файл пустой.")
    try:
        return get_library_service().attach_original(video_id, file.filename or "video.bin", file.file)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/videos/{video_id}/retry", response_model=VideoMeta, status_code=202)
def retry_video(video_id: str, request: RetryRequest) -> VideoMeta:
    try:
        return get_library_service().queue_retry(video_id, request.profile, request.allow_audio_download)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.delete("/api/videos/{video_id}")
def delete_video(video_id: str) -> dict[str, str]:
    try:
        get_library_service().delete_video(video_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"status": "ok"}


@app.get("/api/videos/{video_id}", response_model=VideoMeta)
def get_video(video_id: str) -> VideoMeta:
    video = get_library_service().get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Видео не найдено.")
    return video


@app.get("/api/collections", response_model=list[VideoCollection])
def list_collections() -> list[VideoCollection]:
    return get_library_service().repository.list_collections()


@app.post("/api/videos/{video_id}/topic", response_model=VideoCollection)
def categorize_video(video_id: str) -> VideoCollection:
    try:
        return get_library_service().assign_topic(video_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Не удалось определить тему: {exc}") from exc


@app.post("/api/collections", response_model=VideoCollection, status_code=201)
def create_collection(request: CollectionRequest) -> VideoCollection:
    return save_collection(request)


@app.put("/api/collections/{collection_id}", response_model=VideoCollection)
def update_collection(collection_id: int, request: CollectionRequest) -> VideoCollection:
    return save_collection(request, collection_id)


def save_collection(request: CollectionRequest, collection_id: int | None = None) -> VideoCollection:
    try:
        return get_library_service().repository.save_collection(
            request.title, request.video_ids, collection_id,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except IntegrityError as exc:
        raise HTTPException(status_code=422, detail="Некоторые видео отсутствуют в библиотеке.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/videos/{video_id}/summary", response_model=SummaryResponse)
def get_summary(video_id: str) -> SummaryResponse:
    service = get_library_service()
    return summary_response(service, video_id, service.get_summary(video_id))


def summary_response(service: VideoLibraryService, video_id: str, summary: str | None) -> SummaryResponse:
    frames = service.repository.list_frames(video_id) if summary else []
    return SummaryResponse(summary=summary, frames=[FramePayload(**frame.model_dump()) for frame in frames])


@app.post("/api/videos/{video_id}/summary", response_model=SummaryResponse)
def generate_summary(video_id: str) -> SummaryResponse:
    service = get_library_service()
    try:
        summary = service.generate_summary(video_id, force=True, summarize=get_pipeline().summarize)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка генерации конспекта: {exc}") from exc
    return summary_response(service, video_id, summary)


@app.get("/api/videos/{video_id}/preview", response_model=None)
def get_preview(video_id: str) -> FileResponse | RedirectResponse:
    service = get_library_service()
    video = service.get_video(video_id)
    if video is not None:
        if video.youtube_id and re.fullmatch(r"[A-Za-z0-9_-]{11}", video.youtube_id):
            return RedirectResponse(
                f"https://i.ytimg.com/vi/{video.youtube_id}/mqdefault.jpg",
                headers={"Cache-Control": "public, max-age=300"},
            )
        path = service.preview_path(video)
        if path is not None:
            return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=300"})
    raise HTTPException(status_code=404, detail="Превью недоступно.")


@app.get("/api/videos/{video_id}/frames/{frame_id}")
def get_frame(video_id: str, frame_id: str) -> FileResponse:
    path = get_library_service().frame_path(video_id, frame_id)
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="Кадр не найден.")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})


@app.post("/api/chat/answer", response_model=AnswerPayload)
def answer_question(request: AnswerRequest) -> AnswerPayload:
    service = get_library_service()
    if request.video_id:
        video = service.get_video(request.video_id)
        if video is None:
            raise HTTPException(status_code=404, detail="Видео не найдено.")
        videos = [video]
    else:
        try:
            videos = service.select_videos(request.video_ids, request.collection_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    if not any(video.status == "indexed" for video in videos):
        raise HTTPException(status_code=400, detail="В области диалога пока нет готовых видео.")
    history = [(item.question, item.answer) for item in request.history]
    try:
        pipeline = get_pipeline()
        answer = (
            pipeline.answer(request.question, request.video_id, history)
            if request.video_id else pipeline.answer_scope(request.question, videos, history)
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка генерации ответа: {exc}") from exc
    return AnswerPayload(
        answer_text=answer.answer_text, citations=answer.citations, frames=answer.frames,
        sources=answer.sources, cited_text=answer.cited_text,
    )


@app.post("/api/library/search", response_model=list[VideoSource])
def search_library(request: LibrarySearchRequest) -> list[VideoSource]:
    try:
        videos = get_library_service().select_videos(request.video_ids, request.collection_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return get_pipeline().search_library(request.question, videos)


def require_chat_video(service: VideoLibraryService, video_id: str) -> VideoMeta:
    video = service.get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Видео не найдено.")
    return video


@app.get("/api/videos/{video_id}/chat")
def get_video_chat(video_id: str, profile: VideoChatProfile, response: Response) -> list[ChatTurn]:
    service = get_library_service()
    require_chat_video(service, video_id)
    response.headers["Cache-Control"] = "no-store"
    return service.repository.get_video_chat_turns(video_id, profile)


@app.post("/api/videos/{video_id}/chat/import", status_code=204)
def import_video_chat(video_id: str, request: VideoChatImport, profile: VideoChatProfile) -> Response:
    service = get_library_service()
    require_chat_video(service, video_id)
    try:
        service.repository.import_video_chat(video_id, profile, request.turns)
    except IntegrityError as exc:
        raise HTTPException(status_code=404, detail="Видео не найдено.") from exc
    return Response(status_code=204)


@app.delete("/api/videos/{video_id}/chat", status_code=204)
def clear_video_chat(video_id: str, profile: VideoChatProfile) -> Response:
    service = get_library_service()
    require_chat_video(service, video_id)
    try:
        service.repository.clear_video_chat(video_id, profile)
    except IntegrityError as exc:
        raise HTTPException(status_code=404, detail="Видео не найдено.") from exc
    return Response(status_code=204)


@app.post("/api/videos/{video_id}/chat/turns")
def answer_in_video_chat(
    video_id: str, request: VideoChatQuestion, profile: VideoChatProfile,
) -> ChatTurn:
    service = get_library_service()
    video = require_chat_video(service, video_id)
    if video.status != "indexed":
        raise HTTPException(status_code=400, detail="В области диалога пока нет готовых видео.")
    repository = service.repository
    try:
        chat_id, revision = repository.open_video_chat(video_id, profile)
    except IntegrityError as exc:
        raise HTTPException(status_code=404, detail="Видео не найдено.") from exc
    existing = repository.get_video_chat_turn(chat_id, request.request_id)
    if existing is not None:
        return existing
    turns = repository.get_video_chat_turns(video_id, profile, limit=settings.history_max_turns)
    try:
        answer = get_pipeline().answer(request.question, video_id, video_chat_history(turns))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка генерации ответа: {exc}") from exc
    turn = ChatTurn(question=request.question, answer=answer)
    try:
        return repository.append_video_chat_turn(chat_id, revision, request.request_id, turn)
    except LookupError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/library/chats", response_model=list[LibraryChat])
def list_library_chats() -> list[LibraryChat]:
    return get_library_service().repository.list_library_chats()


@app.post("/api/library/chats", response_model=LibraryChat, status_code=201)
def create_library_chat(request: LibraryChatUpdate) -> LibraryChat:
    return get_library_service().repository.create_library_chat(
        request.title or "Новый чат", request.scope or LibraryChatScope(),
    )


@app.post("/api/library/chats/import", response_model=LibraryChat)
def import_library_chat(request: LibraryChatImport) -> LibraryChat:
    try:
        return get_library_service().repository.create_library_chat(
            request.title or "Групповой чат", request.scope or LibraryChatScope(),
            import_key=sha256(request.import_key.encode("utf-8")).hexdigest(), turns=request.turns,
        )
    except LookupError as exc:
        raise HTTPException(status_code=410, detail=str(exc)) from exc


@app.get("/api/library/chats/{chat_id}", response_model=LibraryChatDetail)
def get_library_chat(chat_id: int) -> LibraryChatDetail:
    try:
        return get_library_service().repository.get_library_chat(chat_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.patch("/api/library/chats/{chat_id}", response_model=LibraryChat)
def update_library_chat(chat_id: int, request: LibraryChatUpdate) -> LibraryChat:
    try:
        return get_library_service().repository.update_library_chat(chat_id, request.title, request.scope)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/library/chats/{chat_id}", status_code=204)
def delete_library_chat(chat_id: int) -> Response:
    try:
        get_library_service().repository.delete_library_chat(chat_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(status_code=204)


@app.post("/api/library/chats/{chat_id}/turns")
def answer_in_library_chat(
    chat_id: int, request: LibraryChatQuestion, profile: OptionalVideoChatProfile = None,
) -> LibraryChatTurn:
    service = get_library_service()
    repository = service.repository
    existing = repository.get_library_chat_turn(chat_id, request.request_id)
    if existing is not None:
        return existing
    try:
        detail = repository.get_library_chat(chat_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    videos = service.list_videos()
    try:
        assistant = LibraryChatAssistant(service, get_pipeline())
        answer, draft = assistant.respond(
            request.question, videos, repository.list_collections(), detail.turns,
            topic_title=detail.chat.title, video_chat_profile=profile,
        )
        turn = LibraryChatTurn(question=request.question, answer=answer)
        if draft:
            return repository.append_library_chat_turn(
                chat_id, request.request_id, turn, draft.title, draft.video_ids,
            )
        return repository.append_library_chat_turn(chat_id, request.request_id, turn)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Состав библиотеки изменился. Повтори запрос.") from exc
    except Exception as exc:
        logger.exception("Could not answer in library chat {}", chat_id)
        raise HTTPException(status_code=500, detail="Не удалось получить ответ от чата с библиотекой.") from exc


@app.get("/api/videos/{video_id}/transcript/json")
def download_transcript_json(video_id: str) -> Response:
    service = get_library_service()
    payload = service.export_transcript_json(video_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Транскрипт не найден.")
    return Response(
        content=payload,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{video_id}.json"'},
    )


@app.get("/api/videos/{video_id}/transcript/srt")
def download_transcript_srt(video_id: str) -> Response:
    service = get_library_service()
    payload = service.export_transcript_srt(video_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Транскрипт не найден.")
    return Response(
        content=payload,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{video_id}.srt"'},
    )


@app.get("/api/videos/{video_id}/file")
def stream_video(video_id: str) -> FileResponse:
    video = get_library_service().get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Видео не найдено.")
    source = Path(video.source_path)
    if not video.source_path or not source.is_file():
        raise HTTPException(status_code=404, detail="Файл видео не найден на диске.")
    media_type = guess_type(str(source))[0] or "application/octet-stream"
    return FileResponse(source, media_type=media_type, filename=source.name, content_disposition_type="inline")


@app.get("/api/videos/{video_id}/jump/{timecode}")
def jump_timecode(video_id: str, timecode: str) -> dict[str, object]:
    video = get_library_service().get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Видео не найдено.")
    try:
        seconds = int(parse_timecode(timecode))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"video_id": video_id, "timecode": timecode, "seconds": seconds}
