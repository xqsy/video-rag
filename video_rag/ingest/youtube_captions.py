import re

from video_rag.ingest.asr import TranscriptionSegment


def original_formats(info: dict) -> list[dict]:
    return [
        item
        for item in info.get("formats", [])
        if item.get("acodec") not in (None, "none")
        and re.search(r"\boriginal\b", item.get("format_note") or "", re.IGNORECASE)
    ]


def language_key(code: str) -> str:
    return code.lower().split("-")[0]


def original_language(info: dict) -> str | None:
    for item in original_formats(info):
        if item.get("language"):
            return item["language"]
    if info.get("language"):
        return info["language"]
    # YouTube may tag every auto-dub as -orig. Order does not indicate priority.
    languages = {
        code.removesuffix("-orig")
        for code in info.get("automatic_captions", {})
        if code.endswith("-orig")
    }
    return next(iter(languages)) if len(languages) == 1 else None


def caption_tracks(info: dict, language: str):
    manual = info.get("subtitles", {})
    automatic = info.get("automatic_captions", {})
    for code in sorted(manual, key=lambda value: value != language):
        if language_key(code) == language_key(language):
            yield manual[code]

    def priority(code: str) -> tuple[bool, bool]:
        return not code.endswith("-orig"), code.removesuffix("-orig") != language

    for code in sorted(automatic, key=priority):
        if language_key(code) == language_key(language):
            yield automatic[code]


def caption_segments(payload: dict) -> list[TranscriptionSegment]:
    segments = []
    for event in payload.get("events", []):
        text = " ".join("".join(item.get("utf8", "") for item in event.get("segs", [])).split())
        start = event.get("tStartMs", 0) / 1000
        end = start + event.get("dDurationMs", 0) / 1000
        if text and end > start:
            segments.append(TranscriptionSegment(id=len(segments), start=start, end=end, text=text))
    return sorted(segments, key=lambda segment: (segment.start, segment.end))
