from __future__ import annotations

import re
from collections.abc import Sequence

from video_rag.generation.prompts import format_timestamp
from video_rag.schemas import RetrievalResult, VideoSource

TIMECODE = r"(?:\d{2,}:)?\d{2}:\d{2}"
TIMECODE_OR_RANGE = rf"({TIMECODE})(?:[ \t]*[-–—][ \t]*{TIMECODE})?"
TIMECODE_PATTERN = re.compile(rf"\[{TIMECODE_OR_RANGE}\]|\*\*{TIMECODE_OR_RANGE}\*\*")
SOURCE_MARKER = re.compile(r"\[\[?(S\d+)\]\]?", re.IGNORECASE)


def parse_timecode(value: str) -> float:
    parts = [int(part) for part in value.split(":")]
    if len(parts) == 2:
        minutes, seconds = parts
        return float(minutes * 60 + seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return float(hours * 3600 + minutes * 60 + seconds)
    raise ValueError(f"Unsupported timecode: {value}")


def extract_citations(text: str) -> list[str]:
    seen: set[str] = set()
    citations: list[str] = []
    for bracketed, bold in TIMECODE_PATTERN.findall(text):
        citation = bracketed or bold
        if citation not in seen:
            seen.add(citation)
            citations.append(citation)
    return citations


def verify_citations(text: str, results: Sequence[RetrievalResult]) -> list[str]:
    starts = {format_timestamp(item.chunk.start) for item in results}
    return [stamp for stamp in extract_citations(text) if stamp in starts]


def resolve_video_citations(raw: str, sources: dict[str, VideoSource]) -> tuple[str, list[str]]:
    times = {key: format_timestamp(source.seconds) for key, source in sources.items()}
    allowed = set(times.values())

    def replace_label(match: re.Match[str]) -> str:
        stamp = times.get(match[1].upper())
        return f"[{stamp}]" if stamp else ""

    def check_time(match: re.Match[str]) -> str:
        stamp = match[1] or match[2]
        return f"[{stamp}]" if stamp in allowed else ""

    text = SOURCE_MARKER.sub(replace_label, TIMECODE_PATTERN.sub(check_time, raw))
    text = re.sub(r" +([,.!?])", r"\1", text).strip()
    return text, extract_citations(text)
