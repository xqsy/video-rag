from __future__ import annotations

import re
from mimetypes import guess_type
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from video_rag.generation.citations import parse_timecode
from video_rag.services import VideoLibraryService
from video_rag.web import dependencies

router = APIRouter()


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


@router.get("/api/videos/{video_id}/summary", response_model=SummaryResponse)
def get_summary(video_id: str) -> SummaryResponse:
    service = dependencies.get_library_service()
    return summary_response(service, video_id, service.get_summary(video_id))


def summary_response(
    service: VideoLibraryService, video_id: str, summary: str | None
) -> SummaryResponse:
    frames = service.repository.list_frames(video_id) if summary else []
    return SummaryResponse(
        summary=summary, frames=[FramePayload(**frame.model_dump()) for frame in frames]
    )


@router.post("/api/videos/{video_id}/summary", response_model=SummaryResponse)
def generate_summary(video_id: str) -> SummaryResponse:
    service = dependencies.get_library_service()
    try:
        summary = service.enrichment.generate_summary(
            video_id, force=True, summarize=dependencies.get_pipeline().summarize
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка генерации конспекта: {exc}") from exc
    return summary_response(service, video_id, summary)


@router.get("/api/videos/{video_id}/preview", response_model=None)
def get_preview(video_id: str) -> FileResponse | RedirectResponse:
    service = dependencies.get_library_service()
    video = service.get_video(video_id)
    if video is not None:
        if video.youtube_id and re.fullmatch(r"[A-Za-z0-9_-]{11}", video.youtube_id):
            return RedirectResponse(
                f"https://i.ytimg.com/vi/{video.youtube_id}/mqdefault.jpg",
                headers={"Cache-Control": "public, max-age=300"},
            )
        path = service.media.preview_path(video)
        if path is not None:
            return FileResponse(
                path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=300"}
            )
    raise HTTPException(status_code=404, detail="Превью недоступно.")


@router.get("/api/videos/{video_id}/frames/{frame_id}")
def get_frame(video_id: str, frame_id: str) -> FileResponse:
    path = dependencies.get_library_service().media.frame_path(video_id, frame_id)
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="Кадр не найден.")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})


@router.get("/api/videos/{video_id}/transcript/json")
def download_transcript_json(video_id: str) -> Response:
    service = dependencies.get_library_service()
    payload = service.media.export_transcript_json(video_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Транскрипт не найден.")
    return Response(
        content=payload,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{video_id}.json"'},
    )


@router.get("/api/videos/{video_id}/transcript/srt")
def download_transcript_srt(video_id: str) -> Response:
    service = dependencies.get_library_service()
    payload = service.media.export_transcript_srt(video_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Транскрипт не найден.")
    return Response(
        content=payload,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{video_id}.srt"'},
    )


@router.get("/api/videos/{video_id}/file")
def stream_video(video_id: str) -> FileResponse:
    video = dependencies.get_library_service().get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Видео не найдено.")
    source = Path(video.source_path)
    if not video.source_path or not source.is_file():
        raise HTTPException(status_code=404, detail="Файл видео не найден на диске.")
    media_type = guess_type(str(source))[0] or "application/octet-stream"
    return FileResponse(
        source, media_type=media_type, filename=source.name, content_disposition_type="inline"
    )


@router.get("/api/videos/{video_id}/jump/{timecode}")
def jump_timecode(video_id: str, timecode: str) -> dict[str, object]:
    video = dependencies.get_library_service().get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Видео не найдено.")
    try:
        seconds = int(parse_timecode(timecode))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"video_id": video_id, "timecode": timecode, "seconds": seconds}
