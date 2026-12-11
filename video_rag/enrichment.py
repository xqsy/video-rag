from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from threading import Lock

from video_rag.generation.llm import OpenRouterLLM
from video_rag.generation.summary_prompts import has_summary_content
from video_rag.generation.topics import classify_topic, is_video_title_topic, normalize_topic_title
from video_rag.schemas import VideoCollection, VideoMeta
from video_rag.storage.media import MediaFiles
from video_rag.storage.sqlite import VideoLibraryRepository


class VideoEnrichment:
    def __init__(
        self,
        repository: VideoLibraryRepository,
        media: MediaFiles,
        job_lock: AbstractContextManager[bool],
        summarize: Callable[[str], str],
    ) -> None:
        self.repository = repository
        self.media = media
        self._job_lock = job_lock
        self._summarize = summarize
        self.topic_model = OpenRouterLLM()
        self._topic_lock = Lock()
        self._summary_lock = Lock()

    def assign_topic(self, video_id: str) -> VideoCollection:
        with self._topic_lock:
            video = self.repository.get_video(video_id)
            if video is None:
                raise LookupError("Видео не найдено.")
            if video.status != "indexed":
                raise ValueError("Видео ещё не проиндексировано.")
            collections = [
                item
                for item in self.repository.collections.list_collections()
                if item.thematic and normalize_topic_title(item.title)
            ]
            copied = [
                item.collection_id
                for item in collections
                if video_id in item.video_ids and is_video_title_topic(item.title, video.title)
            ]
            collections = [item for item in collections if item.collection_id not in copied]
            assigned = next((item for item in collections if video_id in item.video_ids), None)
            if assigned and not copied:
                return assigned
            transcript = self.media.load_transcript(video_id)
            if transcript is None:
                raise ValueError("Транскрипт видео отсутствует.")
            topic = classify_topic(
                self.topic_model,
                video.title,
                transcript,
                self.repository.get_summary(video_id),
                [item.title for item in collections],
            )
            return self.repository.collections.assign_topic(video_id, topic, replace=copied)

    def generate_summary(
        self,
        video_id: str,
        *,
        force: bool = False,
        summarize: Callable[[str], str] | None = None,
    ) -> str:
        video = self.repository.get_video(video_id)
        if video is None:
            raise LookupError("Видео не найдено.")
        if video.status != "indexed":
            raise ValueError("Видео ещё не проиндексировано.")
        refresh = force and video.summary_status != "pending"
        with self._summary_lock:
            with self._job_lock:
                current = self.repository.get_video(video_id)
                if (
                    current is None
                    or current.status != "indexed"
                    or current.processing_revision != video.processing_revision
                ):
                    raise ValueError("Видео изменилось. Попробуйте ещё раз.")
                saved = self.repository.get_summary(video_id)
                if saved and not refresh and has_summary_content(saved):
                    self.repository.set_summary_status(video_id, "ready")
                    return saved
                self.repository.set_summary_status(video_id, "pending")
            try:
                summary = (summarize or self._summarize)(video_id)
                if not has_summary_content(summary):
                    raise RuntimeError("Конспект пуст.")
            except Exception:
                with self._job_lock:
                    if self._summary_is_current(video):
                        status = "ready" if saved and has_summary_content(saved) else "failed"
                        self.repository.set_summary_status(video_id, status)
                raise
            with self._job_lock:
                if not self._summary_is_current(video):
                    raise ValueError("Видео изменилось. Попробуйте ещё раз.")
                self.repository.save_summary(video_id, summary)
            return summary

    def _summary_is_current(self, video: VideoMeta) -> bool:
        current = self.repository.get_video(video.video_id)
        return bool(
            current
            and current.status == "indexed"
            and current.processing_revision == video.processing_revision
        )
