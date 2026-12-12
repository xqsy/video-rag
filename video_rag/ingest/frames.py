from __future__ import annotations

import re
import subprocess
from collections.abc import Sequence
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from loguru import logger

from video_rag.config import settings
from video_rag.generation.llm import OpenRouterLLM
from video_rag.generation.vision import describe_frame_messages
from video_rag.ingest.asr import TranscriptionResult, TranscriptionSegment
from video_rag.ingest.youtube import YouTubeImportError, YouTubeSource
from video_rag.schemas import Chunk, FrameReference, KeyFrame, VideoMeta

if TYPE_CHECKING:
    from video_rag.storage.sqlite import VideoLibraryRepository


VISUAL_CUE = re.compile(
    r"\b(?:посмотр(?:и|ите)|покаж\w*|показыва\w*|на (?:эт\w+ )?(?:карт[еуы]|слайд\w*|экран\w*|"
    r"график\w*|схем\w*|рисунк\w*|диаграмм\w*|изображени\w*)|сейчас (?:видно|увидим)|"
    r"look at|let me show|(?:on|in) (?:the |this )?(?:slide|screen|chart|diagram|map)|"
    r"spójrz\w*|zobacz\w*|pokaż\w*|na (?:mapie|slajdzie|ekranie|wykresie))\b",
    re.IGNORECASE,
)


def extract_frame(source: str | Path, seconds: float, target: Path, *, max_width: int = 1024) -> bool:
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-ss",
        f"{seconds:.3f}",
        "-i",
        str(source),
        "-map",
        "0:V:0",
        "-an",
        "-frames:v",
        "1",
        "-vf",
        f"scale=min({max_width}\\,iw):-2",
        "-threads",
        "1",
        "-q:v",
        "3",
        "-y",
        str(target),
    ]
    try:
        result = subprocess.run(command, capture_output=True, check=False, timeout=30)
        if result.returncode == 0 and target.is_file() and target.stat().st_size:
            return True
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("FFmpeg snapshot at {:.3f}s failed: {}", seconds, type(exc).__name__)
    target.unlink(missing_ok=True)
    return False


def sample_chat_frames(
    video: VideoMeta,
    anchor: float,
    sequence: bool,
    prefer_after: bool = False,
    *,
    from_end: bool = False,
    youtube: YouTubeSource | None = None,
) -> list[tuple[FrameReference, Path]]:
    if from_end:
        window = min(40, anchor)
        offsets = (-window, -window / 2, -min(2, window / 4))
    elif sequence:
        offsets = (0.8, 3.2, 5.6) if prefer_after else (-0.5, 2.0, 4.5)
    else:
        offsets = (0.5,)
    return sample_frames_at(video, [anchor + offset for offset in offsets], youtube=youtube)


def sample_frames_at(
    video: VideoMeta, timestamps: Sequence[float], *, youtube: YouTubeSource | None = None,
) -> list[tuple[FrameReference, Path]]:
    source = Path(video.source_path) if video.source_path and Path(video.source_path).is_file() else None
    samples = []
    for seconds in sorted({max(0, round(timestamp, 3)) for timestamp in timestamps}):
        if source is None and video.duration_seconds and seconds >= video.duration_seconds:
            continue
        frame_id = f"chat-{round(seconds * 1000):012d}"
        path = (settings.frames_dir / video.video_id / f"{frame_id}.jpg").resolve()
        samples.append(
            (FrameReference(frame_id=frame_id, video_id=video.video_id, seconds=seconds), path)
        )

    pending = [(frame, path) for frame, path in samples if not path.is_file()]
    if source:
        for frame, path in pending:
            _save_chat_frame(source, frame.seconds, path)
    elif pending and youtube and video.youtube_id:
        sections = _sections_for_frames([frame.seconds for frame, _ in pending])
        try:
            with youtube.frame_sections(video.youtube_id, sections) as clips:
                for clip, start, end in clips:
                    for frame, path in pending:
                        if start <= frame.seconds < end and not path.is_file():
                            _save_chat_frame(clip, frame.seconds - start, path)
        except YouTubeImportError as exc:
            logger.warning("Could not get YouTube sections for {}: {}", video.youtube_id, exc)
    return [(frame, path) for frame, path in samples if path.is_file()]


def _sections_for_frames(timestamps: Sequence[float]) -> list[tuple[float, float]]:
    sections: list[tuple[float, float]] = []
    for seconds in timestamps:
        start, end = max(0, seconds - 0.25), seconds + 0.75
        if sections and end - sections[-1][0] <= 6:
            sections[-1] = (sections[-1][0], end)
        else:
            sections.append((start, end))
    return sections


def _save_chat_frame(source: Path, seconds: float, path: Path) -> None:
    temporary = path.with_name(f"sample-{uuid4().hex}.jpg")
    if extract_frame(source, seconds, temporary, max_width=1920):
        temporary.replace(path)


def _candidate_frames(
    transcript: TranscriptionResult,
    chunks: Sequence[Chunk],
    limit: int,
) -> list[tuple[float, TranscriptionSegment, Chunk]]:
    if limit == 0:
        return []
    candidates = []
    for segment in transcript.segments:
        if not VISUAL_CUE.search(segment.text):
            continue
        seconds = round(segment.start + min(0.7, (segment.end - segment.start) / 2), 3)
        if candidates and seconds - candidates[-1][0] < 3:
            continue
        containing = [chunk for chunk in chunks if chunk.start <= seconds <= chunk.end]
        if containing:
            closest = min(
                containing, key=lambda chunk: abs((chunk.start + chunk.end) / 2 - seconds)
            )
            candidates.append((seconds, segment, closest))
    stride = max(1, ceil(len(candidates) / limit))
    return candidates[::stride]


class KeyFrameExtractor:
    def __init__(self, llm: OpenRouterLLM | None = None) -> None:
        self.llm = llm or OpenRouterLLM()

    def extract(
        self,
        video: VideoMeta,
        transcript: TranscriptionResult,
        chunks: Sequence[Chunk],
    ) -> tuple[list[KeyFrame], str | None]:
        if not video.source_path:
            return [], None
        model = settings.openrouter_vision_model
        visual_error = None
        frames = []
        for seconds, segment, chunk in _candidate_frames(
            transcript, chunks, settings.key_frames_max_per_video
        ):
            frame_id = f"{round(seconds * 1000):012d}"
            path = (
                settings.frames_dir / video.video_id / f"{frame_id}-{uuid4().hex}.jpg"
            ).resolve()
            if not extract_frame(Path(video.source_path), seconds, path):
                continue
            description = ""
            if model and not visual_error:
                try:
                    description = self.llm.generate(
                        describe_frame_messages(path),
                        model=model,
                        max_tokens=260,
                        reasoning_effort="none",
                    )
                except Exception:
                    logger.exception("Could not describe frame {}", frame_id)
                    visual_error = (
                        "Не удалось получить описания кадров. Проверьте модель и лимиты OpenRouter."
                    )
            frames.append(
                KeyFrame(
                    frame_id=frame_id,
                    video_id=video.video_id,
                    seconds=seconds,
                    path=str(path),
                    chunk_id=chunk.chunk_id,
                    chunk_start=chunk.start,
                    chunk_end=chunk.end,
                    excerpt=segment.text,
                    description=description,
                )
            )
        return frames, visual_error


def choose_frames(
    repository: VideoLibraryRepository,
    youtube: YouTubeSource,
    video: VideoMeta,
    anchor: float,
    sequence: bool,
    *,
    prefer_after: bool = False,
    preferred_frame_id: str | None = None,
    preferred_chunk_id: str | None = None,
    from_end: bool = False,
    search_chunks: Sequence[Chunk] = (),
    allow_cached_fallback: bool = False,
) -> list[tuple[FrameReference, Path]]:
    images = []
    if not sequence:
        frames = [
            item
            for item in repository.list_frames(video.video_id)
            if Path(item.path).is_file()
            and (
                abs(item.seconds - anchor) <= 2
                or item.frame_id == preferred_frame_id
                or item.chunk_id == preferred_chunk_id
            )
        ]
        chosen = min(
            frames,
            key=lambda item: (item.frame_id != preferred_frame_id, abs(item.seconds - anchor)),
            default=None,
        )
        if chosen:
            images = [(FrameReference(**chosen.model_dump()), Path(chosen.path))]
    if not images:
        chunk = None
        if sequence and not (prefer_after or from_end):
            chunk = next(
                (
                    item
                    for item in search_chunks
                    if item.video_id == video.video_id
                    and item.start <= anchor < item.end
                    and item.end - item.start >= 12
                ),
                None,
            )
        if chunk is not None:
            duration = chunk.end - chunk.start
            images = sample_frames_at(
                video,
                [chunk.start + 0.5, chunk.start + duration / 2, chunk.start + duration * 0.75],
                youtube=youtube,
            )
        else:
            images = sample_chat_frames(
                video,
                anchor,
                sequence,
                prefer_after,
                from_end=from_end,
                youtube=youtube,
            )
    if not images and allow_cached_fallback:
        images = _cached_frames_near(video, anchor, sequence, prefer_after, from_end)
    return images


def _cached_frames_near(
    video: VideoMeta, anchor: float, sequence: bool, prefer_after: bool, from_end: bool
) -> list[tuple[FrameReference, Path]]:
    candidates = []
    for path in (settings.frames_dir / video.video_id).glob("chat-*.jpg"):
        milliseconds = path.stem.removeprefix("chat-")
        if not milliseconds.isascii() or not milliseconds.isdecimal() or not path.is_file():
            continue
        seconds = int(milliseconds) / 1000
        if prefer_after and seconds <= anchor:
            continue
        if from_end and not anchor - 40 <= seconds < anchor:
            continue
        candidates.append(
            (FrameReference(video_id=video.video_id, frame_id=path.stem, seconds=seconds), path)
        )
    nearest = sorted(candidates, key=lambda item: abs(item[0].seconds - anchor))
    return sorted(nearest[: 3 if sequence else 1], key=lambda item: item[0].seconds)
