from __future__ import annotations

import re
from collections.abc import Sequence

from video_rag.schemas import RetrievalResult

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


def verify_citations(
    text: str, results: Sequence[RetrievalResult], tolerance_seconds: float = 2.0
) -> list[str]:
    valid: list[str] = []
    for citation in extract_citations(text):
        seconds = parse_timecode(citation)
        if any(
            result.chunk.start - tolerance_seconds
            <= seconds
            <= result.chunk.end + tolerance_seconds
            for result in results
        ):
            valid.append(citation)
    return valid
