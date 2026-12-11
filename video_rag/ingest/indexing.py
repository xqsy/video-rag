from __future__ import annotations

from pathlib import Path

from video_rag.config import settings
from video_rag.ingest.asr import TranscriptionResult, WhisperTranscriber
from video_rag.ingest.audio import extract_audio
from video_rag.ingest.chunker import chunk_transcription
from video_rag.ingest.files import remove_chat_frames, remove_data_file
from video_rag.ingest.frames import KeyFrameExtractor
from video_rag.ingest.youtube import YouTubeImportError, YouTubeSource
from video_rag.retrieval.dense import DenseRetriever
from video_rag.schemas import VideoMeta
from video_rag.storage.sqlite import VideoLibraryRepository


class VideoIndexer:
    def __init__(
        self,
        repository: VideoLibraryRepository,
        retriever: DenseRetriever,
        transcriber: WhisperTranscriber,
        youtube: YouTubeSource,
        frame_extractor: KeyFrameExtractor,
    ) -> None:
        self.repository = repository
        self.retriever = retriever
        self.transcriber = transcriber
        self.youtube = youtube
        self.frame_extractor = frame_extractor

    def index(self, video: VideoMeta, force: bool) -> VideoMeta:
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
                    remove_data_file(Path(frame.path))
                raise
            for frame in previous_frames:
                remove_data_file(Path(frame.path))
            remove_chat_frames(video.video_id)
            indexed_meta = video.model_copy(
                update={
                    "duration_seconds": transcription.duration_seconds,
                    "language": transcription.language,
                    "status": "indexed",
                    "error": None,
                    "visual_error": visual_error,
                    "summary_status": "pending" if settings.auto_summaries else "idle",
                }
            )
            self.repository.upsert_video(indexed_meta)
        except Exception as exc:
            self.repository.upsert_video(
                video.model_copy(update={"status": "failed", "error": str(exc)[-700:]})
            )
            raise
        return indexed_meta

    def _transcribe_local(
        self, video: VideoMeta, path: str | Path, force: bool
    ) -> TranscriptionResult:
        audio_path = extract_audio(path, settings.audio_dir / f"{video.video_id}.wav")
        return self.transcriber.transcribe(
            audio_path=audio_path,
            video_id=video.video_id,
            profile=video.profile,
            language=video.requested_language,
            force=force,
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
