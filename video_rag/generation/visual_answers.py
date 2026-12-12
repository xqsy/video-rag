from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from video_rag.generation.citations import (
    extract_citations,
    parse_timecode,
    verify_citations,
)
from video_rag.generation.llm import Message, OpenRouterLLM
from video_rag.generation.prompts import format_timestamp, normalize_answer_text
from video_rag.generation.vision import (
    AFTER_PHRASES,
)
from video_rag.generation.visual_timeline import VISUAL_UNAVAILABLE, analyze_visual_timeline
from video_rag.ingest.frames import choose_frames
from video_rag.schemas import (
    Answer,
    Chunk,
    FrameReference,
    FrameResult,
    RetrievalResult,
    VideoMeta,
    VideoSource,
)

if TYPE_CHECKING:
    from video_rag.services import VideoLibraryService


YOUTUBE_FRAMES_UNAVAILABLE = (
    "Не удалось получить кадры с YouTube. Можно прикрепить видео через «Добавить исходный файл»."
)


class VisualAnswers:
    def __init__(self, library: VideoLibraryService | None, llm: OpenRouterLLM) -> None:
        self.library = library
        self.llm = llm

    def history_images(
        self, frames: Sequence[FrameReference], videos: dict[str, VideoMeta]
    ) -> list[tuple[FrameReference, Path]]:
        if not self.library:
            return []
        images = []
        for frame in frames:
            if frame.video_id in videos:
                path = self.library.media.frame_path(frame.video_id, frame.frame_id)
                if path and path.is_file():
                    images.append((frame, path))
        return images

    def answer_scope(
        self,
        sequence: bool,
        requested: list[str],
        partial: str,
        messages: Sequence[Message],
        sources: dict[str, VideoSource],
        videos: dict[str, VideoMeta],
        *,
        requested_time: float | None = None,
        from_end: bool = False,
        after: dict[str, float] | None = None,
        search_chunks: Sequence[Chunk] = (),
        history_images: Sequence[tuple[FrameReference, Path]] = (),
    ) -> tuple[str, list[FrameReference]]:
        if not self.library:
            return f"{partial}\n\n{VISUAL_UNAVAILABLE}".strip(), []
        images = list(history_images)
        selected = {}
        if not images:
            for label in requested:
                if source := sources.get(label):
                    selected.setdefault(source.video_id, source)
            if not selected and not requested and 0 < len(videos) <= (2 if from_end else 1):
                selected = dict.fromkeys(videos)
        unavailable = []
        for video_id, source in list(selected.items())[: 1 if sequence and not from_end else 2]:
            video = videos[video_id]
            if (
                requested_time is not None
                and video.duration_seconds
                and requested_time >= video.duration_seconds
            ):
                return "Этот таймкод за пределами видео.", []
            at_end = from_end and bool(video.duration_seconds and video.duration_seconds > 0)
            previous_time = (after or {}).get(video_id) if sequence and not at_end else None
            anchor = video.duration_seconds if at_end else requested_time
            if anchor is None:
                anchor = (
                    previous_time
                    if previous_time is not None
                    else (source.seconds if source else 0)
                )
            frames = choose_frames(
                self.library.repository,
                self.library.youtube,
                video,
                anchor,
                sequence or at_end,
                from_end=at_end,
                prefer_after=previous_time is not None and requested_time is None,
                preferred_frame_id=source.frame_id if source and requested_time is None else None,
                search_chunks=search_chunks,
                allow_cached_fallback=requested_time is None,
            )
            if not frames and video.youtube_id and not video.source_path:
                unavailable.append(video)
            images.extend(frames)
        if not images:
            detail = self._youtube_frame_error(unavailable) if unavailable else VISUAL_UNAVAILABLE
            return f"{partial}\n\n{detail}".strip(), []
        analysis = analyze_visual_timeline(
            self.library,
            self.llm,
            messages,
            images,
            videos,
            sources=sources,
            fixed_time=bool(history_images) or requested_time is not None,
            from_end=from_end,
            after=after,
        )
        if analysis is None:
            return f"{partial}\n\n{VISUAL_UNAVAILABLE}".strip(), []
        content, frames = analysis
        checked = {frame.video_id for frame, _ in images}
        unavailable = [video for video in unavailable if video.video_id not in checked]
        if unavailable:
            content = f"{content}\n\n{self._youtube_frame_error(unavailable)}"
        return content, frames

    @staticmethod
    def _youtube_frame_error(videos: Sequence[VideoMeta]) -> str:
        titles = ", ".join(f"«{video.title}»" for video in videos)
        return (
            f"Не удалось получить кадры с YouTube для {titles}. "
            "Можно прикрепить видео через «Добавить исходный файл»."
        )

    def answer_video(
        self,
        video_id: str,
        question: str,
        messages: Sequence[Message],
        results: Sequence[RetrievalResult],
        frame_hits: Sequence[FrameResult],
        request: tuple[bool, float | None, str],
        history: Sequence[tuple[str, str]],
        *,
        from_end: bool = False,
        user_time: bool = False,
        scan_chunk: bool = False,
        previous_frames: Sequence[FrameReference] = (),
    ) -> Answer:
        sequence, requested_time, partial = request
        video = self.library.get_video(video_id)
        if video is None or video.status != "indexed":
            return self._visual_unavailable(video_id, question, partial, results)

        images = self.history_images(previous_frames, {video_id: video})
        reusing_images = bool(images)
        anchors = extract_citations(history[-1][1]) if history else []
        previous_time = parse_timecode(anchors[0]) if anchors else None
        from_end = from_end and bool(video.duration_seconds and video.duration_seconds > 0)
        use_previous = (
            sequence
            and not from_end
            and not user_time
            and previous_time is not None
            and (
                requested_time is None
                or abs(requested_time - previous_time) <= 2
                or any(phrase in question.casefold() for phrase in AFTER_PHRASES)
            )
        )
        if user_time and requested_time is not None:
            if video.duration_seconds and requested_time >= video.duration_seconds:
                return self._visual_unavailable(
                    video_id,
                    question,
                    partial,
                    results,
                    detail="Этот таймкод за пределами видео.",
                )
            grounded_time = requested_time
        else:
            grounded_time = (
                requested_time
                if requested_time is not None
                and any(
                    item.chunk.start - 1 <= requested_time <= item.chunk.end + 1 for item in results
                )
                else None
            )
        anchor = next(
            (
                value
                for value in (
                    video.duration_seconds if from_end else None,
                    previous_time if use_previous else None,
                    grounded_time,
                    frame_hits[0].frame.seconds if frame_hits else None,
                    results[0].chunk.start if results else previous_time,
                )
                if value is not None
            ),
            0.0,
        )
        if not images:
            images = choose_frames(
                self.library.repository,
                self.library.youtube,
                video,
                anchor,
                sequence or from_end,
                prefer_after=use_previous,
                from_end=from_end,
                preferred_chunk_id=results[0].chunk.chunk_id
                if results and requested_time is None
                else None,
                search_chunks=[item.chunk for item in results] if scan_chunk else (),
                allow_cached_fallback=not user_time,
            )
        if not images:
            detail = (
                YOUTUBE_FRAMES_UNAVAILABLE
                if video.youtube_id and not video.source_path
                else VISUAL_UNAVAILABLE
            )
            return self._visual_unavailable(video_id, question, partial, results, detail=detail)
        analysis = analyze_visual_timeline(
            self.library,
            self.llm,
            messages,
            images,
            {video_id: video},
            fixed_time=reusing_images or user_time,
            from_end=from_end,
            after={video_id: previous_time} if use_previous else None,
        )
        if analysis is None:
            return self._visual_unavailable(video_id, question, partial, results)
        content, frames = analysis
        text = normalize_answer_text(content, question, response_language="русском")
        frame_times = {format_timestamp(frame.seconds) for frame in frames}
        verified_speech = set(verify_citations(text, results))
        citations = [
            item
            for item in extract_citations(text)
            if item in frame_times or item in verified_speech
        ]
        return Answer(
            video_id=video_id,
            question=question,
            answer_text=text,
            citations=citations,
            frames=frames,
        )

    def _visual_unavailable(
        self,
        video_id: str,
        question: str,
        partial: str,
        results: Sequence[RetrievalResult],
        *,
        detail: str = VISUAL_UNAVAILABLE,
    ) -> Answer:
        text = f"{partial}\n\n{detail}".strip()
        return Answer(
            video_id=video_id,
            question=question,
            answer_text=text,
            citations=verify_citations(partial, results),
        )
