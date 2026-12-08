from __future__ import annotations

import re
import subprocess
from collections.abc import Sequence
from math import ceil
from pathlib import Path
from uuid import uuid4

from loguru import logger

from video_rag.config import settings
from video_rag.generation.llm import OpenRouterLLM
from video_rag.generation.vision import describe_frame_messages
from video_rag.ingest.asr import TranscriptionResult, TranscriptionSegment
from video_rag.schemas import Chunk, FrameReference, KeyFrame, VideoMeta

VISUAL_CUE = re.compile(
    r"\b(?:посмотр(?:и|ите)|покаж\w*|показыва\w*|на (?:эт\w+ )?(?:карт[еуы]|слайд\w*|экран\w*|"
    r"график\w*|схем\w*|рисунк\w*|диаграмм\w*|изображени\w*)|сейчас (?:видно|увидим)|"
    r"look at|let me show|(?:on|in) (?:the |this )?(?:slide|screen|chart|diagram|map)|"
    r"spójrz\w*|zobacz\w*|pokaż\w*|na (?:mapie|slajdzie|ekranie|wykresie))\b",
    re.IGNORECASE,
)


def extract_frame(source: Path, seconds: float, target: Path, *, max_width: int = 1024) -> bool:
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
        logger.warning("FFmpeg snapshot failed: {}", exc)
    target.unlink(missing_ok=True)
    return False


def sample_chat_frames(
    video: VideoMeta,
    anchor: float,
    sequence: bool,
    prefer_after: bool = False,
) -> list[tuple[FrameReference, Path]]:
    if not video.source_path:
        return []
    offsets = (0.8, 3.2, 5.6) if prefer_after else (-0.5, 2.0, 4.5)
    if not sequence:
        offsets = (0.5,)
    samples = []
    for seconds in sorted({max(0, round(anchor + offset, 3)) for offset in offsets}):
        frame_id = f"chat-{round(seconds * 1000):012d}"
        path = (settings.frames_dir / video.video_id / f"{frame_id}.jpg").resolve()
        if not path.is_file():
            temporary = path.with_name(f"sample-{uuid4().hex}.jpg")
            if not extract_frame(Path(video.source_path), seconds, temporary):
                continue
            temporary.replace(path)
        samples.append(
            (FrameReference(frame_id=frame_id, video_id=video.video_id, seconds=seconds), path)
        )
    return samples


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
