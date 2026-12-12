from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from video_rag.config import settings
from video_rag.generation.chat_effort import visual_reasoning_effort
from video_rag.generation.citations import SOURCE_MARKER
from video_rag.generation.llm import EmptyModelResponse, Message, OpenRouterLLM
from video_rag.generation.prompts import format_timestamp
from video_rag.generation.vision import (
    parse_visual_search,
    render_visual_timeline,
    visual_answer_messages,
)
from video_rag.ingest.frames import sample_frames_at
from video_rag.schemas import EMPTY_FRAME_ANSWER, FrameReference, VideoMeta, VideoSource

if TYPE_CHECKING:
    from video_rag.services import VideoLibraryService


VISUAL_UNAVAILABLE = (
    "В доступных материалах недостаточно сведений, чтобы подтвердить визуальную деталь."
)
VISUAL_SEARCH_ROUNDS = 2


def analyze_visual_timeline(
    library: VideoLibraryService,
    llm: OpenRouterLLM,
    messages: Sequence[Message],
    images: list[tuple[FrameReference, Path]],
    videos: dict[str, VideoMeta],
    *,
    sources: dict[str, VideoSource],
    question: str,
    fixed_time: bool = False,
    from_end: bool = False,
    after: dict[str, float] | None = None,
) -> tuple[str, list[FrameReference]] | None:
    catalog = {f"V{number}": video for number, video in enumerate(videos.values(), 1)}
    catalog_text = "\n".join(
        f"[{label}] «{video.title}»"
        + (
            f" · длительность {format_timestamp(video.duration_seconds)}"
            if video.duration_seconds
            else ""
        )
        + (
            f" · искать после {format_timestamp(after[video.video_id])}"
            if after and video.video_id in after
            else ""
        )
        for label, video in catalog.items()
    )
    video_labels = {video.video_id: label for label, video in catalog.items()}
    transcripts = {}
    labels: list[str] = []
    last_batch = images.copy()
    remaining = 0 if fixed_time else VISUAL_SEARCH_ROUNDS
    searched = False
    note = ""
    partial = ""
    while True:
        excerpts = {}
        timelines = []
        for video_id in dict.fromkeys(frame.video_id for frame, _ in images):
            if video_id not in transcripts:
                transcripts[video_id] = library.media.load_transcript(video_id)
            transcript = transcripts[video_id]
            segments = transcript.segments if transcript else []
            times = [frame.seconds for frame, _ in images if frame.video_id == video_id]
            nearby = "\n".join(
                f"[{format_timestamp(item.start)}] {item.text}"
                for item in segments
                if any(item.start <= seconds + 2 and item.end >= seconds - 2 for seconds in times)
            )
            excerpts[video_id] = nearby
            if segments and not fixed_time:
                timelines.append(f"[{video_labels[video_id]}]\n{render_visual_timeline(segments)}")
        for frame, _ in images[len(labels) :]:
            label = f"S{len(sources) + 1}"
            sources[label] = VideoSource(
                **frame.model_dump(),
                title=videos[frame.video_id].title,
                text=excerpts[frame.video_id],
            )
            labels.append(label)
        excerpt_text = "\n\n".join(
            f"[{video_labels[video_id]}] «{videos[video_id].title}»\n{nearby}"
            for video_id, nearby in excerpts.items()
            if nearby
        )
        try:
            raw = llm.generate(
                messages=visual_answer_messages(
                    messages,
                    images,
                    excerpt_text,
                    labels,
                    timeline="\n\n".join([catalog_text, *timelines, note])
                    if not fixed_time
                    else "",
                    search_remaining=remaining,
                ),
                model=settings.openrouter_vision_model,
                reasoning_effort=visual_reasoning_effort(question),
                max_tokens=settings.answer_max_tokens,
            )
        except EmptyModelResponse:
            logger.warning("No final text for {} video frames after retry", len(images))
            return EMPTY_FRAME_ANSWER, [frame for frame, _ in last_batch]
        except Exception:
            logger.exception("Could not analyze video frames")
            return (
                (partial or VISUAL_UNAVAILABLE, [frame for frame, _ in last_batch])
                if searched
                else None
            )
        request = parse_visual_search(raw)
        if request is None:
            if not searched:
                return raw, [frame for frame, _ in images]
            cited = {label.upper() for label in SOURCE_MARKER.findall(raw)}
            selected = [
                frame
                for (frame, _), label in zip(images, labels, strict=True)
                if label in cited
            ]
            return raw, selected or [frame for frame, _ in last_batch]

        label, times, partial = request
        if not remaining:
            return partial or VISUAL_UNAVAILABLE, [frame for frame, _ in last_batch]
        remaining -= 1
        searched = True
        video = catalog.get(label)
        fresh = []
        if video:
            if video.video_id not in transcripts:
                transcripts[video.video_id] = library.media.load_transcript(video.video_id)
            transcript = transcripts[video.video_id]
            duration = video.duration_seconds or (transcript.duration_seconds if transcript else 0)
            earliest = max((after or {}).get(video.video_id, 0), duration - 40 if from_end else 0)
            checked = {
                int(frame.seconds) for frame, _ in images if frame.video_id == video.video_id
            }
            timestamps = [
                time for time in times if earliest <= time < duration and int(time) not in checked
            ]
            fresh = (
                sample_frames_at(video, timestamps, youtube=library.youtube) if timestamps else []
            )
        if fresh:
            images.extend(fresh)
            last_batch = fresh
        note = (
            "" if fresh else "Запрошенные отметки уже проверены, недоступны или вне области поиска."
        )
