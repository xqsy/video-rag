from video_rag.ingest.asr import TranscriptionSegment


def original_formats(info: dict) -> list[dict]:
    return [
        item
        for item in info.get("formats", [])
        if item.get("acodec") not in (None, "none")
        and "(original)" in (item.get("format_note") or "").lower()
    ]


def language_key(code: str) -> str:
    return code.lower().split("-")[0]


def original_language(info: dict) -> str | None:
    return next(
        (item["language"] for item in original_formats(info) if item.get("language")),
        None,
    ) or next(
        (
            code.removesuffix("-orig")
            for code in info.get("automatic_captions", {})
            if code.endswith("-orig")
        ),
        info.get("language"),
    )


def caption_tracks(info: dict, language: str):
    manual = info.get("subtitles", {})
    automatic = info.get("automatic_captions", {})
    for code in sorted(manual, key=lambda value: value != language):
        if language_key(code) == language_key(language):
            yield manual[code]
    for code in sorted(automatic, key=lambda value: value != f"{language}-orig"):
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
