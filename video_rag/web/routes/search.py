from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from video_rag.schemas import FrameReference, LibraryChatScope, VideoSource
from video_rag.web import dependencies

router = APIRouter()


class HistoryTurn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class VideoScopeRequest(LibraryChatScope):
    model_config = ConfigDict(str_strip_whitespace=True)


class LibrarySearchRequest(VideoScopeRequest):
    question: str = Field(min_length=1, max_length=4000)


class AnswerRequest(LibrarySearchRequest):
    video_id: str | None = Field(default=None, min_length=1)
    history: list[HistoryTurn] = Field(default_factory=list)

    @model_validator(mode="after")
    def requires_chat_scope(self):
        if (
            sum(item is not None for item in (self.video_id, self.video_ids, self.collection_id))
            != 1
        ):
            raise ValueError("Выберите видео, несколько видео или подборку.")
        return self


class AnswerPayload(BaseModel):
    answer_text: str
    citations: list[str]
    frames: list[FrameReference] = Field(default_factory=list)
    sources: list[VideoSource] = Field(default_factory=list)
    cited_text: str | None = None


@router.post("/api/chat/answer", response_model=AnswerPayload)
def answer_question(request: AnswerRequest) -> AnswerPayload:
    service = dependencies.get_library_service()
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
        pipeline = dependencies.get_pipeline()
        answer = (
            pipeline.answer(request.question, request.video_id, history)
            if request.video_id
            else pipeline.answer_scope(request.question, videos, history)
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка генерации ответа: {exc}") from exc
    return AnswerPayload(
        answer_text=answer.answer_text,
        citations=answer.citations,
        frames=answer.frames,
        sources=answer.sources,
        cited_text=answer.cited_text,
    )


@router.post("/api/library/search", response_model=list[VideoSource])
def search_library(request: LibrarySearchRequest) -> list[VideoSource]:
    try:
        videos = dependencies.get_library_service().select_videos(
            request.video_ids, request.collection_id
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return dependencies.get_pipeline().search_library(request.question, videos)
