from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from shutil import copyfileobj
from threading import Lock
from typing import BinaryIO
from uuid import uuid4

from loguru import logger

from video_rag.config import settings
from video_rag.enrichment import VideoEnrichment
from video_rag.ingest.asr import ASRProfile, WhisperTranscriber
from video_rag.ingest.files import remove_data_file, remove_video_files, unique_video_path
from video_rag.ingest.frames import KeyFrameExtractor
from video_rag.ingest.indexing import VideoIndexer
from video_rag.ingest.youtube import YouTubeSource
from video_rag.pipeline import VideoRAGPipeline
from video_rag.retrieval.dense import DenseRetriever
from video_rag.schemas import VideoMeta
from video_rag.storage.media import MediaFiles
from video_rag.storage.sqlite import VideoLibraryRepository
from video_rag.utils import ensure_parent_dir, slugify


class VideoLibraryService:
    def __init__(
        self,
        repository: VideoLibraryRepository | None = None,
        retriever: DenseRetriever | None = None,
        transcriber: WhisperTranscriber | None = None,
        youtube: YouTubeSource | None = None,
        frame_extractor: KeyFrameExtractor | None = None,
    ) -> None:
        settings.ensure_directories()
        self.repository = repository or VideoLibraryRepository()
        self.retriever = retriever or DenseRetriever()
        self.transcriber = transcriber or WhisperTranscriber()
        self.youtube = youtube or YouTubeSource()
        self.frame_extractor = frame_extractor or KeyFrameExtractor()
        self._indexer = VideoIndexer(
            self.repository,
            self.retriever,
            self.transcriber,
            self.youtube,
            self.frame_extractor,
        )
        self._job_lock = Lock()
        self.media = MediaFiles(self.repository, self._job_lock)
        self._active_library_jobs = 0
        self.enrichment = VideoEnrichment(
            self.repository,
            self.media,
            self._job_lock,
            lambda video_id: VideoRAGPipeline(library=self).summarize(video_id),
        )

    def save_batch(
        self,
        files: Sequence[tuple[str, BinaryIO]],
        profile: ASRProfile,
        language: str | None,
        collection_title: str | None,
    ) -> list[VideoMeta]:
        videos = []
        try:
            for name, stream in files:
                video_id = uuid4().hex
                suffix = Path(name).suffix or ".bin"
                target = (settings.videos_dir / f"{video_id}{suffix}").resolve()
                video = VideoMeta(
                    video_id=video_id,
                    source_path=str(target),
                    title=name,
                    profile=profile,
                    requested_language=language,
                )
                videos.append(video)
                with target.open("xb") as destination:
                    copyfileobj(stream, destination)
            self.repository.register_batch(videos, collection_title)
        except Exception:
            for video in videos:
                remove_data_file(Path(video.source_path))
            raise
        return videos

    def process_next_job(self) -> bool:
        with self._job_lock:
            video = self.repository.next_job()
        if video is None:
            return False
        try:
            self._process_video(video, force=True)
        except Exception:
            logger.exception("Could not index video {}", video.video_id)
        return True

    def finish_pending_summary(self) -> bool:
        video = self.repository.pending_summary()
        if video is None:
            return False
        with self._track_library_job():
            self._enrich_video(video)
        return True

    @property
    def has_active_library_jobs(self) -> bool:
        with self._job_lock:
            return self._active_library_jobs > 0

    @contextmanager
    def _track_library_job(self):
        with self._job_lock:
            self._active_library_jobs += 1
        try:
            yield
        finally:
            with self._job_lock:
                self._active_library_jobs -= 1

    def add_youtube(self, youtube_id: str, allow_audio_download: bool) -> VideoMeta:
        video = VideoMeta(
            video_id=uuid4().hex,
            source_path="",
            title=f"YouTube · {youtube_id}",
            youtube_id=youtube_id,
            allow_audio_download=allow_audio_download,
        )
        self.repository.upsert_video(video)
        return video

    def attach_original(self, video_id: str, filename: str, stream: BinaryIO) -> VideoMeta:
        with self._job_lock:
            video = self.get_video(video_id)
            if video is None or not video.youtube_id:
                raise FileNotFoundError("Запись YouTube не найдена.")
            if video.status in ("new", "processing"):
                raise ValueError("Дождитесь окончания обработки видео.")
            suffix = Path(filename).suffix or ".bin"
            target = (settings.videos_dir / f"{video_id}-{uuid4().hex}{suffix}").resolve()
            updated = video.model_copy(
                update={"source_path": str(target), "status": "new", "error": None}
            )
            try:
                with target.open("xb") as destination:
                    copyfileobj(stream, destination)
                self.repository.upsert_video(updated)
            except Exception:
                remove_data_file(target)
                raise
            if video.source_path:
                remove_data_file(Path(video.source_path))
        return updated

    def queue_retry(
        self,
        video_id: str,
        profile: ASRProfile,
        allow_audio_download: bool | None = None,
    ) -> VideoMeta:
        with self._job_lock:
            video = self.repository.queue_retry(video_id, profile, allow_audio_download)
            if video is not None:
                return video
            if self.get_video(video_id) is None:
                raise FileNotFoundError("Видео не найдено.")
            raise ValueError("Видео уже в очереди или обрабатывается.")

    def save_upload(self, filename: str, payload: bytes) -> Path:
        suffix = Path(filename).suffix or ".bin"
        stem = slugify(Path(filename).stem)
        target = unique_video_path(stem, suffix)
        ensure_parent_dir(target)
        target.write_bytes(payload)
        return target

    def ingest_file(
        self,
        source_path: str | Path,
        profile: ASRProfile = "draft",
        language: str | None = None,
        force: bool = False,
        title: str | None = None,
        video_id: str | None = None,
    ) -> VideoMeta:
        source = Path(source_path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Source file not found: {source}")

        with self._job_lock:
            resolved_video_id = self._resolve_video_id(source, preferred=video_id)
            existing = self.get_video(resolved_video_id)
            processing_meta = VideoMeta(
                video_id=resolved_video_id,
                source_path=str(source),
                title=title or source.stem,
                status="processing",
                requested_language=language,
                profile=profile,
                processing_revision=existing.processing_revision + 1 if existing else 1,
            )
            self.repository.upsert_video(processing_meta)
        return self._process_video(processing_meta, force)

    def _process_video(self, video: VideoMeta, force: bool) -> VideoMeta:
        with self._track_library_job():
            indexed = self._indexer.index(video, force)
            self._enrich_video(indexed)
            return self.get_video(indexed.video_id) or indexed

    def _enrich_video(self, video: VideoMeta) -> None:
        if video.summary_status == "pending":
            try:
                self.enrichment.generate_summary(video.video_id)
            except Exception:
                logger.exception("Could not summarize video {}", video.video_id)
        if settings.auto_topic_collections:
            try:
                self.enrichment.assign_topic(video.video_id)
            except Exception:
                logger.exception("Could not classify video {}", video.video_id)

    def reindex_video(self, video_id: str, profile: ASRProfile = "draft") -> VideoMeta:
        with self._job_lock:
            video = self.get_video(video_id)
            if video is None:
                raise FileNotFoundError("Видео не найдено.")
            if video.status in ("new", "processing"):
                raise ValueError("Видео уже в очереди или обрабатывается.")
            processing = video.model_copy(
                update={
                    "status": "processing",
                    "profile": profile,
                    "error": None,
                    "processing_revision": video.processing_revision + 1,
                    "summary_status": "idle",
                }
            )
            self.repository.upsert_video(processing)
        return self._process_video(processing, force=True)

    def list_videos(self) -> list[VideoMeta]:
        return self.repository.list_videos()

    def select_videos(
        self,
        video_ids: Sequence[str] | None = None,
        collection_id: int | None = None,
    ) -> list[VideoMeta]:
        videos = {video.video_id: video for video in self.list_videos()}
        if collection_id is not None:
            collection = next(
                (
                    item
                    for item in self.repository.collections.list_collections()
                    if item.collection_id == collection_id
                ),
                None,
            )
            if collection is None:
                raise LookupError("Подборка не найдена.")
            return [videos[video_id] for video_id in collection.video_ids if video_id in videos]
        if video_ids is None:
            return list(videos.values())
        if any(video_id not in videos for video_id in video_ids):
            raise LookupError("Некоторые выбранные видео отсутствуют в библиотеке.")
        return [videos[video_id] for video_id in dict.fromkeys(video_ids)]

    def get_video(self, video_id: str) -> VideoMeta | None:
        return self.repository.get_video(video_id)

    def get_summary(self, video_id: str) -> str | None:
        return self.repository.get_summary(video_id=video_id)

    def delete_video(self, video_id: str) -> None:
        with self._job_lock:
            video = self.repository.get_video(video_id)
            if video is None:
                return
            if video.status == "processing":
                raise ValueError("Дождитесь окончания обработки видео.")
            if hasattr(self.retriever.store, "delete_video"):
                self.retriever.store.delete_video(video_id)
            self.retriever.index_frames(video_id, [])
            frames = self.repository.list_frames(video_id)
            self.repository.delete_video(video_id)
            remove_video_files(video, frames)

    def _resolve_video_id(self, source: Path, preferred: str | None = None) -> str:
        if preferred:
            return preferred
        base = slugify(source.stem)
        candidate = base
        counter = 2
        while True:
            existing = self.repository.get_video(candidate)
            if existing is None or Path(existing.source_path) == source:
                return candidate
            candidate = f"{base}-{counter}"
            counter += 1
