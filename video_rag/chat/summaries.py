from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

from video_rag.chat import library_answer
from video_rag.chat.planning import ChatPlan
from video_rag.generation.citations import TIMECODE, parse_timecode
from video_rag.schemas import Answer, VideoMeta, VideoSource

if TYPE_CHECKING:
    from video_rag.pipeline import VideoRAGPipeline
    from video_rag.services import VideoLibraryService


SUMMARY_SECTIONS = {"points": "Тезисы", "decisions": "Решения", "timeline": "Таймлайн"}


SUMMARY_HEADING = re.compile(r"(?m)^##\s+(Тезисы|Решения|Таймлайн)\s*$")


SUMMARY_CITATION = re.compile(rf"\[(({TIMECODE})(?:\s*[-–—]\s*{TIMECODE})?)\]")


def summarize_videos(
    library: VideoLibraryService,
    pipeline: VideoRAGPipeline,
    question: str,
    videos: Sequence[VideoMeta],
    plan: ChatPlan,
) -> Answer:
    if not videos:
        return library_answer(question, "Для какого видео показать конспект? Укажи его название.")
    blocks = []
    cited_blocks = []
    sources = []
    for video in videos:
        summary = library.get_summary(video.video_id)
        if not summary:
            summary = library.enrichment.generate_summary(
                video.video_id, summarize=pipeline.summarize
            )
        if plan.sections:
            summary = _summary_sections(summary, plan.sections)
        block = f"## {video.title}\n\n{summary}"
        blocks.append(block)
        cited_blocks.append(_link_summary(block, video, sources))
    answer = library_answer(question, "\n\n".join(blocks))
    answer.sources = sources
    answer.cited_text = "\n\n".join(cited_blocks) if sources else None
    return answer


def _summary_sections(summary: str, sections: Sequence[str]) -> str:
    headings = list(SUMMARY_HEADING.finditer(summary))
    blocks = {}
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(summary)
        blocks[heading[1]] = summary[heading.start() : end].strip()
    return "\n\n".join(
        blocks.get(title, f"Раздел «{title}» в этом конспекте отсутствует.")
        for title in (SUMMARY_SECTIONS[section] for section in dict.fromkeys(sections))
    )


def _link_summary(text: str, video: VideoMeta, sources: list[VideoSource]) -> str:
    def link(match: re.Match[str]) -> str:
        sources.append(
            VideoSource(
                video_id=video.video_id,
                title=video.title,
                seconds=parse_timecode(match[2]),
                text="",
            )
        )
        return f"[[S{len(sources)}|{match[1]}]]"

    return SUMMARY_CITATION.sub(link, text)
