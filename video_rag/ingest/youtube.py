from __future__ import annotations

import json
import re
from contextlib import contextmanager
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError

from video_rag.ingest.asr import TranscriptionResult, TranscriptionSegment
from video_rag.schemas import VideoMeta


class YouTubeImportError(RuntimeError):
    pass


def parse_youtube_id(url: str) -> str:
    parts = urlsplit(url.strip())
    path = parts.path.strip("/").split("/")
    video_id = ""
    if parts.scheme in ("https", "http") and not parts.username and not parts.password:
        if parts.hostname == "youtu.be" and len(path) == 1:
            video_id = path[0]
        elif parts.hostname in ("youtube.com", "www.youtube.com", "m.youtube.com"):
            if path == ["watch"]:
                video_id = parse_qs(parts.query).get("v", [""])[0]
            elif len(path) == 2 and path[0] in ("shorts", "embed", "live"):
                video_id = path[1]
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Введите ссылку на отдельный ролик YouTube.")
    return video_id


def youtube_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def _original_formats(info: dict) -> list[dict]:
    return [
        item
        for item in info.get("formats", [])
        if item.get("acodec") not in (None, "none")
        and "(original)" in (item.get("format_note") or "").lower()
    ]


def _language_key(code: str) -> str:
    return code.lower().split("-")[0]


def _original_language(info: dict) -> str | None:
    return next(
        (item["language"] for item in _original_formats(info) if item.get("language")),
        None,
    ) or next(
        (
            code.removesuffix("-orig")
            for code in info.get("automatic_captions", {})
            if code.endswith("-orig")
        ),
        info.get("language"),
    )


def _caption_tracks(info: dict, language: str):
    manual = info.get("subtitles", {})
    automatic = info.get("automatic_captions", {})
    for code in sorted(manual, key=lambda value: value != language):
        if _language_key(code) == _language_key(language):
            yield manual[code]
    for code in sorted(automatic, key=lambda value: value != f"{language}-orig"):
        if _language_key(code) == _language_key(language):
            yield automatic[code]


def _caption_segments(payload: dict) -> list[TranscriptionSegment]:
    segments = []
    for event in payload.get("events", []):
        text = " ".join("".join(item.get("utf8", "") for item in event.get("segs", [])).split())
        start = event.get("tStartMs", 0) / 1000
        end = start + event.get("dDurationMs", 0) / 1000
        if text and end > start:
            segments.append(TranscriptionSegment(id=len(segments), start=start, end=end, text=text))
    return sorted(segments, key=lambda segment: (segment.start, segment.end))


class YouTubeSource:
    def _client(self, **options) -> YoutubeDL:
        node = which("node")
        return YoutubeDL(
            {
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
                "socket_timeout": 15,
                "retries": 0,
                "extractor_retries": 0,
                "js_runtimes": {"node": {"path": node}} if node else {"deno": {}},
                **options,
            }
        )

    @contextmanager
    def _request(self):
        try:
            yield
        except Exception as exc:
            detail = str(exc).casefold()
            if "429" in detail or "rate limit" in detail or "too many requests" in detail:
                reason = "YouTube ограничил частоту запросов. Повторите попытку позже"
            elif any(
                word in detail for word in ("sign in", "bot", "403", "private", "unavailable")
            ):
                reason = "YouTube ограничил доступ к этому материалу"
            elif isinstance(exc, DownloadError):
                reason = "YouTube не предоставил данные ролика"
            else:
                reason = "Не удалось получить данные с YouTube"
            raise YouTubeImportError(f"{reason}. Загрузите исходный аудио- или видеофайл.") from exc

    def metadata(self, video_id: str) -> dict:
        with self._request(), self._client(ignore_no_formats_error=True) as client:
            return client.extract_info(youtube_url(video_id), download=False)

    def transcript(self, video: VideoMeta, info: dict) -> TranscriptionResult | None:
        language = _original_language(info)
        if not language:
            return None
        for track in _caption_tracks(info, language):
            for entry in track:
                if entry.get("ext") != "json3":
                    continue
                url = entry["url"]
                if "tlang" in parse_qs(urlsplit(url).query):
                    continue
                with self._request(), self._client() as client, client.urlopen(url) as response:
                    segments = _caption_segments(json.load(response))
                if segments:
                    return TranscriptionResult(
                        video_id=video.video_id,
                        source_path=youtube_url(video.youtube_id),
                        audio_path="",
                        model_name="youtube",
                        profile=video.profile,
                        language=language,
                        duration_seconds=info.get("duration") or max(item.end for item in segments),
                        segments=segments,
                    )
        return None

    @contextmanager
    def original_audio(self, video_id: str, info: dict):
        language = _original_language(info)
        candidates = [
            item
            for item in info.get("formats", [])
            if item.get("acodec") not in (None, "none") and item.get("vcodec") == "none"
        ]
        original_ids = {item["format_id"] for item in _original_formats(info)}
        if original_ids:
            candidates = [item for item in candidates if item["format_id"] in original_ids]
        elif language:
            candidates = [
                item
                for item in candidates
                if _language_key(item.get("language") or "") == _language_key(language)
            ]
        elif len({item.get("language") for item in candidates}) > 1:
            candidates = []
        if not candidates:
            raise YouTubeImportError(
                "Оригинальный звук недоступен. Загрузите исходный аудио- или видеофайл."
            )
        with TemporaryDirectory(prefix="video-rag-youtube-") as directory:
            target = Path(directory) / "audio.%(ext)s"
            with (
                self._request(),
                self._client(
                    format=candidates[-1]["format_id"],
                    outtmpl=str(target),
                ) as client,
            ):
                audio = client.extract_info(youtube_url(video_id), download=True)
                path = Path(client.prepare_filename(audio))
            yield path
