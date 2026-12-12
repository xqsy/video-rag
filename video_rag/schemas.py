from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


SummaryStatus = Literal["idle", "pending", "ready", "failed"]


class VideoMeta(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    video_id: str
    source_path: str
    title: str
    duration_seconds: float | None = None
    language: str | None = None
    status: Literal["new", "processing", "indexed", "failed"] = "new"
    requested_language: str | None = None
    profile: Literal["draft", "final"] = "draft"
    error: str | None = None
    youtube_id: str | None = None
    allow_audio_download: bool = False
    visual_error: str | None = None
    processing_revision: int = 0
    summary_status: SummaryStatus = "idle"


class VideoCollection(BaseModel):
    collection_id: int
    title: str
    video_ids: list[str] = Field(default_factory=list)
    thematic: bool = False


class Chunk(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    chunk_id: str
    video_id: str
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    text: str


class FrameReference(BaseModel):
    frame_id: str
    video_id: str
    seconds: float = Field(ge=0)


class KeyFrame(FrameReference):
    path: str
    chunk_id: str
    chunk_start: float
    chunk_end: float
    excerpt: str
    description: str = ""


class FrameResult(BaseModel):
    frame: KeyFrame
    score: float


class VideoSource(BaseModel):
    video_id: str
    title: str
    seconds: float = Field(ge=0)
    text: str
    frame_id: str | None = None


class RetrievalResult(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    chunk: Chunk
    score: float
    rank: int = Field(ge=1)


EMPTY_FRAME_ANSWER = (
    "Кадры найдены, но модель не вернула описание. Попросите ещё раз проверить эти кадры."
)


class Answer(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    video_id: str
    question: str
    answer_text: str
    citations: list[str] = Field(default_factory=list)
    frames: list[FrameReference] = Field(default_factory=list)
    sources: list[VideoSource] = Field(default_factory=list)
    cited_text: str | None = None

    @model_validator(mode="after")
    def recover_empty_frame_answer(self):
        # Older chats may contain str(None) in both fields.
        if self.frames and self.answer_text.lower() in {"", "none", "null"}:
            self.answer_text = EMPTY_FRAME_ANSWER
            self.cited_text = None
        return self


class LibraryChatScope(BaseModel):
    collection_id: int | None = Field(default=None, ge=1)
    video_ids: list[str] | None = None

    @model_validator(mode="after")
    def single_scope(self):
        if self.collection_id is not None and self.video_ids is not None:
            raise ValueError("Выберите отдельные видео или одну подборку.")
        return self


class LibraryChat(BaseModel):
    chat_id: int
    title: str
    scope: LibraryChatScope


class ChatTurn(BaseModel):
    question: str
    answer: Answer


class LibraryChatTurn(ChatTurn):
    collection: VideoCollection | None = None


class LibraryChatDetail(BaseModel):
    chat: LibraryChat
    turns: list[LibraryChatTurn]
