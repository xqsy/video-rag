from __future__ import annotations

import re
from contextlib import AbstractContextManager
from pathlib import Path
from uuid import uuid4

from video_rag.config import settings
from video_rag.ingest.asr import TranscriptionResult
from video_rag.ingest.files import transcript_paths
from video_rag.ingest.frames import extract_frame
from video_rag.schemas import VideoMeta
from video_rag.storage.sqlite import VideoLibraryRepository


class MediaFiles:
    def __init__(
        self,
        repository: VideoLibraryRepository,
        job_lock: AbstractContextManager,
    ) -> None:
        self.repository = repository
        self._job_lock = job_lock

    def load_transcript(self, video_id: str) -> TranscriptionResult | None:
        paths = transcript_paths(video_id)
        if not paths:
            return None
        latest = sorted(paths, key=lambda path: path.stat().st_mtime, reverse=True)[0]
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
            current = self.repository.get_video(video.video_id)
            if not current or current.source_path != video.source_path:
                temporary.unlink(missing_ok=True)
                return None
            temporary.replace(target)
        return target

    def frame_path(self, video_id: str, frame_id: str) -> Path | None:
        video = self.repository.get_video(video_id)
        if video is None or video.status != "indexed":
            return None
        if re.fullmatch(r"chat-\d{12,}", frame_id):
            return settings.frames_dir / video_id / f"{frame_id}.jpg"
        frame = self.repository.get_frame(video_id, frame_id)
        return Path(frame.path) if frame else None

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

    def _format_srt_timestamp(self, seconds: float) -> str:
        milliseconds = max(0, int(round(seconds * 1000)))
        hours, remainder = divmod(milliseconds, 3_600_000)
        minutes, remainder = divmod(remainder, 60_000)
        secs, millis = divmod(remainder, 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
