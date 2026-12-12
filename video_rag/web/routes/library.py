from __future__ import annotations

import re
from pathlib import Path
from sqlite3 import IntegrityError
from typing import Annotated

import av
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from video_rag.ingest.asr import ASRProfile
from video_rag.ingest.youtube import parse_youtube_id
from video_rag.schemas import VideoCollection, VideoMeta
from video_rag.web import dependencies

router = APIRouter()


class ReindexRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    profile: ASRProfile = "draft"


class RetryRequest(ReindexRequest):
    allow_audio_download: bool | None = None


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


def validate_video(file: UploadFile) -> None:
    name = Path(file.filename or "").name
    formats = {".mp4": "mov", ".mov": "mov", ".mkv": "matroska", ".webm": "matroska"}
    container = formats.get(Path(name).suffix.lower())
    if container and file.size != 0:
        try:
            with av.open(file.file, mode="r", format=container) as media:
                for stream in media.streams.video:
                    if stream.disposition & av.stream.Disposition.attached_pic:
                        continue
                    if next(media.decode(stream), None) is not None:
                        return
        except (av.FFmpegError, ValueError):
            pass
        finally:
            file.file.seek(0)
    raise HTTPException(
        status_code=415,
        detail=f"«{name}» не удалось прочитать как видео. Выберите MP4, MKV, MOV или WebM.",
    )


def parse_language(value: str) -> str | None:
    code = value.strip().lower()
    if code and not re.fullmatch(r"[a-z]{2,3}", code):
        raise HTTPException(
            status_code=422, detail="Введите код языка, например pl, или оставьте поле пустым."
        )
    return code or None


@router.get("/api/videos", response_model=list[VideoMeta])
def list_videos() -> list[VideoMeta]:
    return dependencies.get_library_service().list_videos()


@router.get("/api/library/state", response_model=LibraryState)
def get_library_state() -> LibraryState:
    service = dependencies.get_library_service()
    videos = service.list_videos()
    busy = service.has_active_library_jobs or any(
        video.status in ("new", "processing")
        or (video.status == "indexed" and video.summary_status == "pending")
        for video in videos
    )
    return LibraryState(
        busy=busy, videos=videos, collections=service.repository.collections.list_collections()
    )


@router.post("/api/videos/upload", response_model=VideoMeta)
def upload_video(
    file: Annotated[UploadFile, File()],
    profile: Annotated[ASRProfile, Form()] = "draft",
    language: Annotated[str, Form()] = "",
) -> VideoMeta:
    validate_video(file)
    filename = file.filename or "video.bin"
    language_code = parse_language(language)
    payload = file.file.read()
    file.file.close()
    if not payload:
        raise HTTPException(status_code=400, detail="Файл пустой.")

    service = dependencies.get_library_service()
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


@router.post("/api/videos/batch", response_model=list[VideoMeta], status_code=202)
def upload_batch(
    files: Annotated[list[UploadFile], File()],
    profile: Annotated[ASRProfile, Form()] = "draft",
    language: Annotated[str, Form()] = "",
    collection_title: Annotated[str, Form(max_length=160)] = "",
) -> list[VideoMeta]:
    for file in files:
        validate_video(file)
    return dependencies.get_library_service().save_batch(
        [(Path(file.filename or "video.bin").name, file.file) for file in files],
        profile,
        parse_language(language),
        collection_title.strip() or None,
    )


@router.post("/api/videos/{video_id}/reindex", response_model=VideoMeta)
def reindex_video(video_id: str, request: ReindexRequest) -> VideoMeta:
    service = dependencies.get_library_service()
    try:
        return service.reindex_video(video_id, profile=request.profile)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Не удалось переиндексировать видео: {exc}"
        ) from exc


@router.post("/api/videos/youtube", response_model=VideoMeta, status_code=202)
def add_youtube(request: YouTubeRequest) -> VideoMeta:
    try:
        video_id = parse_youtube_id(request.url)
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail="Введите ссылку на отдельный ролик YouTube."
        ) from exc
    return dependencies.get_library_service().add_youtube(video_id, request.allow_audio_download)


@router.post("/api/videos/{video_id}/original", response_model=VideoMeta, status_code=202)
def attach_original(video_id: str, file: Annotated[UploadFile, File()]) -> VideoMeta:
    validate_video(file)
    try:
        return dependencies.get_library_service().attach_original(
            video_id, file.filename or "video.bin", file.file
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/videos/{video_id}/retry", response_model=VideoMeta, status_code=202)
def retry_video(video_id: str, request: RetryRequest) -> VideoMeta:
    try:
        return dependencies.get_library_service().queue_retry(
            video_id, request.profile, request.allow_audio_download
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.delete("/api/videos/{video_id}")
def delete_video(video_id: str) -> dict[str, str]:
    try:
        dependencies.get_library_service().delete_video(video_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"status": "ok"}


@router.get("/api/videos/{video_id}", response_model=VideoMeta)
def get_video(video_id: str) -> VideoMeta:
    video = dependencies.get_library_service().get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Видео не найдено.")
    return video


@router.get("/api/collections", response_model=list[VideoCollection])
def list_collections() -> list[VideoCollection]:
    return dependencies.get_library_service().repository.collections.list_collections()


@router.post("/api/videos/{video_id}/topic", response_model=VideoCollection)
def categorize_video(video_id: str) -> VideoCollection:
    try:
        return dependencies.get_library_service().enrichment.assign_topic(video_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Не удалось определить тему: {exc}") from exc


@router.post("/api/collections", response_model=VideoCollection, status_code=201)
def create_collection(request: CollectionRequest) -> VideoCollection:
    return save_collection(request)


@router.put("/api/collections/{collection_id}", response_model=VideoCollection)
def update_collection(collection_id: int, request: CollectionRequest) -> VideoCollection:
    return save_collection(request, collection_id)


def save_collection(
    request: CollectionRequest, collection_id: int | None = None
) -> VideoCollection:
    try:
        return dependencies.get_library_service().repository.collections.save_collection(
            request.title,
            request.video_ids,
            collection_id,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except IntegrityError as exc:
        raise HTTPException(
            status_code=422, detail="Некоторые видео отсутствуют в библиотеке."
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
