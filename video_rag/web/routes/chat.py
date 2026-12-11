from __future__ import annotations

from hashlib import sha256
from sqlite3 import IntegrityError
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import Response
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from video_rag.chat.history import referenced_frames
from video_rag.config import settings
from video_rag.generation.prompts import video_chat_history
from video_rag.library_chat import LibraryChatAssistant
from video_rag.schemas import (
    ChatTurn,
    LibraryChat,
    LibraryChatDetail,
    LibraryChatScope,
    LibraryChatTurn,
    VideoMeta,
)
from video_rag.services import VideoLibraryService
from video_rag.web import dependencies

router = APIRouter()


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


def require_chat_video(service: VideoLibraryService, video_id: str) -> VideoMeta:
    video = service.get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Видео не найдено.")
    return video


@router.get("/api/videos/{video_id}/chat")
def get_video_chat(video_id: str, profile: VideoChatProfile, response: Response) -> list[ChatTurn]:
    service = dependencies.get_library_service()
    require_chat_video(service, video_id)
    response.headers["Cache-Control"] = "no-store"
    return service.repository.video_chats.get_video_chat_turns(video_id, profile)


@router.post("/api/videos/{video_id}/chat/import", status_code=204)
def import_video_chat(
    video_id: str, request: VideoChatImport, profile: VideoChatProfile
) -> Response:
    service = dependencies.get_library_service()
    require_chat_video(service, video_id)
    try:
        service.repository.video_chats.import_video_chat(video_id, profile, request.turns)
    except IntegrityError as exc:
        raise HTTPException(status_code=404, detail="Видео не найдено.") from exc
    return Response(status_code=204)


@router.delete("/api/videos/{video_id}/chat", status_code=204)
def clear_video_chat(video_id: str, profile: VideoChatProfile) -> Response:
    service = dependencies.get_library_service()
    require_chat_video(service, video_id)
    try:
        service.repository.video_chats.clear_video_chat(video_id, profile)
    except IntegrityError as exc:
        raise HTTPException(status_code=404, detail="Видео не найдено.") from exc
    return Response(status_code=204)


@router.post("/api/videos/{video_id}/chat/turns")
def answer_in_video_chat(
    video_id: str,
    request: VideoChatQuestion,
    profile: VideoChatProfile,
) -> ChatTurn:
    service = dependencies.get_library_service()
    video = require_chat_video(service, video_id)
    if video.status != "indexed":
        raise HTTPException(status_code=400, detail="В области диалога пока нет готовых видео.")
    repository = service.repository
    try:
        chat_id, revision = repository.video_chats.open_video_chat(video_id, profile)
    except IntegrityError as exc:
        raise HTTPException(status_code=404, detail="Видео не найдено.") from exc
    existing = repository.video_chats.get_video_chat_turn(chat_id, request.request_id)
    if existing is not None:
        return existing
    turns = repository.video_chats.get_video_chat_turns(
        video_id, profile, limit=settings.history_max_turns
    )
    try:
        answer = dependencies.get_pipeline().answer(
            request.question,
            video_id,
            video_chat_history(turns),
            previous_frames=referenced_frames(request.question, turns),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка генерации ответа: {exc}") from exc
    turn = ChatTurn(question=request.question, answer=answer)
    try:
        return repository.video_chats.append_video_chat_turn(
            chat_id, revision, request.request_id, turn
        )
    except LookupError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/api/library/chats", response_model=list[LibraryChat])
def list_library_chats() -> list[LibraryChat]:
    return dependencies.get_library_service().repository.library_chats.list_library_chats()


@router.post("/api/library/chats", response_model=LibraryChat, status_code=201)
def create_library_chat(request: LibraryChatUpdate) -> LibraryChat:
    return dependencies.get_library_service().repository.library_chats.create_library_chat(
        request.title or "Новый чат",
        request.scope or LibraryChatScope(),
    )


@router.post("/api/library/chats/import", response_model=LibraryChat)
def import_library_chat(request: LibraryChatImport) -> LibraryChat:
    try:
        return dependencies.get_library_service().repository.library_chats.create_library_chat(
            request.title or "Групповой чат",
            request.scope or LibraryChatScope(),
            import_key=sha256(request.import_key.encode("utf-8")).hexdigest(),
            turns=request.turns,
        )
    except LookupError as exc:
        raise HTTPException(status_code=410, detail=str(exc)) from exc


@router.get("/api/library/chats/{chat_id}", response_model=LibraryChatDetail)
def get_library_chat(chat_id: int) -> LibraryChatDetail:
    try:
        return dependencies.get_library_service().repository.library_chats.get_library_chat(chat_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch("/api/library/chats/{chat_id}", response_model=LibraryChat)
def update_library_chat(chat_id: int, request: LibraryChatUpdate) -> LibraryChat:
    try:
        return dependencies.get_library_service().repository.library_chats.update_library_chat(
            chat_id, request.title, request.scope
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/api/library/chats/{chat_id}", status_code=204)
def delete_library_chat(chat_id: int) -> Response:
    try:
        dependencies.get_library_service().repository.library_chats.delete_library_chat(chat_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(status_code=204)


@router.post("/api/library/chats/{chat_id}/turns")
def answer_in_library_chat(
    chat_id: int,
    request: LibraryChatQuestion,
    profile: OptionalVideoChatProfile = None,
) -> LibraryChatTurn:
    service = dependencies.get_library_service()
    repository = service.repository
    existing = repository.library_chats.get_library_chat_turn(chat_id, request.request_id)
    if existing is not None:
        return existing
    try:
        detail = repository.library_chats.get_library_chat(chat_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    videos = service.list_videos()
    try:
        assistant = LibraryChatAssistant(service, dependencies.get_pipeline())
        answer, draft = assistant.respond(
            request.question,
            videos,
            repository.collections.list_collections(),
            detail.turns,
            topic_title=detail.chat.title,
            video_chat_profile=profile,
        )
        turn = LibraryChatTurn(question=request.question, answer=answer)
        if draft:
            return repository.library_chats.append_library_chat_turn(
                chat_id,
                request.request_id,
                turn,
                draft.title,
                draft.video_ids,
            )
        return repository.library_chats.append_library_chat_turn(chat_id, request.request_id, turn)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except IntegrityError as exc:
        raise HTTPException(
            status_code=409, detail="Состав библиотеки изменился. Повтори запрос."
        ) from exc
    except Exception as exc:
        logger.exception("Could not answer in library chat {}", chat_id)
        raise HTTPException(
            status_code=500, detail="Не удалось получить ответ от чата с библиотекой."
        ) from exc
