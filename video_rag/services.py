from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from pathlib import Path
import re
from shutil import copyfileobj
from threading import Lock
from typing import BinaryIO
from uuid import uuid4

from loguru import logger

from video_rag.config import settings
from video_rag.generation.llm import OpenRouterLLM
from video_rag.generation.topics import classify_topic, is_video_title_topic, normalize_topic_title
from video_rag.ingest.asr import ASRProfile, TranscriptionResult, WhisperTranscriber
from video_rag.ingest.audio import extract_audio
from video_rag.ingest.chunker import chunk_transcription
from video_rag.ingest.frames import KeyFrameExtractor, extract_frame
from video_rag.ingest.youtube import YouTubeImportError, YouTubeSource
from video_rag.pipeline import VideoRAGPipeline
from video_rag.retrieval.dense import DenseRetriever
from video_rag.schemas import VideoCollection, VideoMeta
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
        self.topic_model = OpenRouterLLM()
        self._job_lock = Lock()
        self._active_library_jobs = 0
        self._topic_lock = Lock()
        self._summary_lock = Lock()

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
                    video_id=video_id, source_path=str(target), title=name,
                    profile=profile, requested_language=language,
                )
                videos.append(video)
                with target.open("xb") as destination:
                    copyfileobj(stream, destination)
            self.repository.register_batch(videos, collection_title)
        except Exception:
            for video in videos:
                self._safe_unlink(Path(video.source_path))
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
            video_id=uuid4().hex, source_path="", title=f"YouTube · {youtube_id}",
            youtube_id=youtube_id, allow_audio_download=allow_audio_download,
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
            updated = video.model_copy(update={"source_path": str(target), "status": "new", "error": None})
            try:
                with target.open("xb") as destination:
                    copyfileobj(stream, destination)
                self.repository.upsert_video(updated)
            except Exception:
                self._safe_unlink(target)
                raise
            if video.source_path:
                self._safe_unlink(Path(video.source_path))
        return updated

    def queue_retry(
        self, video_id: str, profile: ASRProfile, allow_audio_download: bool | None = None,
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
        target = self._unique_video_path(stem, suffix)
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
            indexed = self._index_video(video, force)
            self._enrich_video(indexed)
            return self.get_video(indexed.video_id) or indexed

    def _index_video(self, video: VideoMeta, force: bool) -> VideoMeta:
        try:
            if video.youtube_id and not video.source_path:
                info = self.youtube.metadata(video.youtube_id)
                video = video.model_copy(update={"title": info.get("title") or video.title})
                transcription = self._transcribe_youtube(video, info, force)
            else:
                transcription = self._transcribe_local(video, video.source_path, force)
            chunks = chunk_transcription(transcription)
            if not chunks:
                raise ValueError("Речь не распознана. Проверьте звуковую дорожку и выбранный язык.")
            if hasattr(self.retriever.store, "delete_video"):
                self.retriever.store.delete_video(video.video_id)
            self.retriever.index_chunks(chunks)
            self.repository.clear_summary(video.video_id)
            frames, visual_error = self.frame_extractor.extract(video, transcription, chunks)
            previous_frames = self.repository.list_frames(video.video_id)
            try:
                self.retriever.index_frames(video.video_id, frames)
                self.repository.replace_frames(video.video_id, frames)
            except Exception:
                for frame in frames:
                    self._safe_unlink(Path(frame.path))
                raise
            for frame in previous_frames:
                self._safe_unlink(Path(frame.path))
            self._delete_chat_frames(video.video_id)
            indexed_meta = video.model_copy(update={
                "duration_seconds": transcription.duration_seconds,
                "language": transcription.language,
                "status": "indexed",
                "error": None,
                "visual_error": visual_error,
                "summary_status": "pending" if settings.auto_summaries else "idle",
            })
            self.repository.upsert_video(indexed_meta)
        except Exception as exc:
            self.repository.upsert_video(
                video.model_copy(update={"status": "failed", "error": str(exc)[-700:]})
            )
            raise
        return indexed_meta

    def _enrich_video(self, video: VideoMeta) -> None:
        if video.summary_status == "pending":
            try:
                self.generate_summary(video.video_id)
            except Exception:
                logger.exception("Could not summarize video {}", video.video_id)
        if settings.auto_topic_collections:
            try:
                self.assign_topic(video.video_id)
            except Exception:
                logger.exception("Could not classify video {}", video.video_id)

    def _transcribe_local(self, video: VideoMeta, path: str | Path, force: bool) -> TranscriptionResult:
        audio_path = extract_audio(path, settings.audio_dir / f"{video.video_id}.wav")
        return self.transcriber.transcribe(
            audio_path=audio_path, video_id=video.video_id, profile=video.profile,
            language=video.requested_language, force=force,
        )

    def _transcribe_youtube(self, video: VideoMeta, info: dict, force: bool) -> TranscriptionResult:
        try:
            transcription = self.youtube.transcript(video, info)
        except YouTubeImportError:
            if not video.allow_audio_download:
                raise
            transcription = None
        if transcription is not None:
            path = settings.transcripts_dir / f"{video.video_id}__youtube__{video.profile}.json"
            path.write_text(transcription.model_dump_json(indent=2), encoding="utf-8")
            return transcription
        if video.allow_audio_download:
            with self.youtube.original_audio(video.youtube_id, info) as audio_path:
                return self._transcribe_local(video, audio_path, force)
        raise YouTubeImportError(
            "Нет доступных субтитров на языке оригинала. Загрузите исходный аудио- или видеофайл."
        )

    def reindex_video(self, video_id: str, profile: ASRProfile = "draft") -> VideoMeta:
        with self._job_lock:
            video = self.get_video(video_id)
            if video is None:
                raise FileNotFoundError("Видео не найдено.")
            if video.status in ("new", "processing"):
                raise ValueError("Видео уже в очереди или обрабатывается.")
            processing = video.model_copy(update={
                "status": "processing", "profile": profile, "error": None,
                "processing_revision": video.processing_revision + 1, "summary_status": "idle",
            })
            self.repository.upsert_video(processing)
        return self._process_video(processing, force=True)

    def list_videos(self) -> list[VideoMeta]:
        return self.repository.list_videos()

    def select_videos(
        self, video_ids: Sequence[str] | None = None, collection_id: int | None = None,
    ) -> list[VideoMeta]:
        videos = {video.video_id: video for video in self.list_videos()}
        if collection_id is not None:
            collection = next((
                item for item in self.repository.list_collections() if item.collection_id == collection_id
            ), None)
            if collection is None:
                raise LookupError("Подборка не найдена.")
            return [videos[video_id] for video_id in collection.video_ids if video_id in videos]
        if video_ids is None:
            return list(videos.values())
        if any(video_id not in videos for video_id in video_ids):
            raise LookupError("Некоторые выбранные видео отсутствуют в библиотеке.")
        return [videos[video_id] for video_id in dict.fromkeys(video_ids)]

    def assign_topic(self, video_id: str) -> VideoCollection:
        with self._topic_lock:
            video = self.get_video(video_id)
            if video is None:
                raise LookupError("Видео не найдено.")
            if video.status != "indexed":
                raise ValueError("Видео ещё не проиндексировано.")
            collections = [
                item for item in self.repository.list_collections()
                if item.thematic and normalize_topic_title(item.title)
            ]
            copied = [
                item.collection_id for item in collections
                if video_id in item.video_ids and is_video_title_topic(item.title, video.title)
            ]
            collections = [item for item in collections if item.collection_id not in copied]
            assigned = next((item for item in collections if video_id in item.video_ids), None)
            if assigned and not copied:
                return assigned
            transcript = self.load_transcript(video_id)
            if transcript is None:
                raise ValueError("Транскрипт видео отсутствует.")
            topic = classify_topic(
                self.topic_model, video.title, transcript, self.get_summary(video_id),
                [item.title for item in collections],
            )
            return self.repository.assign_topic(video_id, topic, replace=copied)

    def get_video(self, video_id: str) -> VideoMeta | None:
        return self.repository.get_video(video_id)

    def get_summary(self, video_id: str) -> str | None:
        return self.repository.get_summary(video_id=video_id)

    def generate_summary(
        self, video_id: str, *, force: bool = False, summarize: Callable[[str], str] | None = None,
    ) -> str:
        video = self.get_video(video_id)
        if video is None:
            raise LookupError("Видео не найдено.")
        if video.status != "indexed":
            raise ValueError("Видео ещё не проиндексировано.")
        refresh = force and video.summary_status != "pending"
        with self._summary_lock:
            with self._job_lock:
                current = self.get_video(video_id)
                if current is None or current.status != "indexed" or current.processing_revision != video.processing_revision:
                    raise ValueError("Видео изменилось. Попробуйте ещё раз.")
                saved = self.get_summary(video_id)
                if saved and not refresh:
                    self.repository.set_summary_status(video_id, "ready")
                    return saved
                self.repository.set_summary_status(video_id, "pending")
            try:
                summary = (summarize or VideoRAGPipeline(library=self).summarize)(video_id)
                if not summary.strip():
                    raise RuntimeError("Конспект пуст.")
            except Exception:
                with self._job_lock:
                    if self._summary_is_current(video):
                        self.repository.set_summary_status(video_id, "ready" if saved else "failed")
                raise
            with self._job_lock:
                if not self._summary_is_current(video):
                    raise ValueError("Видео изменилось. Попробуйте ещё раз.")
                self.repository.save_summary(video_id, summary)
            return summary

    def _summary_is_current(self, video: VideoMeta) -> bool:
        current = self.get_video(video.video_id)
        return bool(current and current.status == "indexed" and current.processing_revision == video.processing_revision)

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
            for frame in frames:
                self._safe_unlink(Path(frame.path))
            self._delete_chat_frames(video_id)
            for path in (settings.frames_dir / video_id).glob("preview-*.jpg"):
                self._safe_unlink(path)
            if video.source_path:
                self._safe_unlink(Path(video.source_path))
            self._safe_unlink(settings.audio_dir / f"{video_id}.wav")
            for transcript_path in self._transcript_paths(video_id):
                self._safe_unlink(transcript_path)

    def load_transcript(self, video_id: str) -> TranscriptionResult | None:
        transcript_paths = self._transcript_paths(video_id)
        if not transcript_paths:
            return None
        latest = sorted(transcript_paths, key=lambda path: path.stat().st_mtime, reverse=True)[0]
        return TranscriptionResult.model_validate_json(latest.read_text(encoding="utf-8"))

    def preview_path(self, video: VideoMeta) -> Path | None:
        if not video.source_path:
            return None
        source = Path(video.source_path)
        if source.suffix.lower() in {".wav", ".mp3", ".m4a"} or not source.is_file():
            return None
        try:
            modified = source.stat().st_mtime_ns
        except FileNotFoundError:
            return None
        target = settings.frames_dir / video.video_id / f"preview-{modified}.jpg"
        if target.is_file():
            return target
        temporary = target.with_name(f"thumbnail-{uuid4().hex}.jpg")
        seconds = min(video.duration_seconds * 0.18, 12) if video.duration_seconds else 1
        if not extract_frame(source, seconds, temporary, max_width=384):
            if seconds == 0 or not extract_frame(source, 0, temporary, max_width=384):
                return None
        with self._job_lock:
            current = self.get_video(video.video_id)
            if not current or current.source_path != video.source_path:
                temporary.unlink(missing_ok=True)
                return None
            temporary.replace(target)
        return target

    def frame_path(self, video_id: str, frame_id: str) -> Path | None:
        video = self.get_video(video_id)
        if video is None or video.status != "indexed":
            return None
        if re.fullmatch(r"chat-\d{12,}", frame_id):
            return settings.frames_dir / video_id / f"{frame_id}.jpg"
        frame = self.repository.get_frame(video_id, frame_id)
        return Path(frame.path) if frame else None

    def _delete_chat_frames(self, video_id: str) -> None:
        for path in (settings.frames_dir / video_id).glob("chat-*.jpg"):
            self._safe_unlink(path)

    def export_transcript_json(self, video_id: str) -> str | None:
        transcript = self.load_transcript(video_id)
        if transcript is None:
            return None
        return transcript.model_dump_json(indent=2)

    def export_transcript_srt(self, video_id: str) -> str | None:
        transcript = self.load_transcript(video_id)
        if transcript is None:
            return None
        blocks: list[str] = []
        for index, segment in enumerate(transcript.segments, start=1):
            blocks.append(
                "\n".join(
                    [
                        str(index),
                        f"{self._format_srt_timestamp(segment.start)} --> {self._format_srt_timestamp(segment.end)}",
                        segment.text.strip(),
                    ]
                )
            )
        return "\n\n".join(blocks)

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

    def _unique_video_path(self, stem: str, suffix: str) -> Path:
        candidate = settings.videos_dir / f"{stem}{suffix}"
        counter = 2
        while candidate.exists():
            candidate = settings.videos_dir / f"{stem}-{counter}{suffix}"
            counter += 1
        return candidate

    def _transcript_paths(self, video_id: str) -> list[Path]:
        return list(settings.transcripts_dir.glob(f"{video_id}__*__*.json"))

    def _safe_unlink(self, path: Path) -> None:
        try:
            resolved = path.expanduser().resolve()
        except FileNotFoundError:
            return
        if not resolved.is_file():
            return
        if settings.data_dir.resolve() not in resolved.parents:
            return
        resolved.unlink(missing_ok=True)

    def _format_srt_timestamp(self, seconds: float) -> str:
        milliseconds = max(0, int(round(seconds * 1000)))
        hours, remainder = divmod(milliseconds, 3_600_000)
        minutes, remainder = divmod(remainder, 60_000)
        secs, millis = divmod(remainder, 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
