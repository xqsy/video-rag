import json
import re
from io import BytesIO
from pathlib import Path

import pytest
from yt_dlp import YoutubeDL

from video_rag.config import settings
from video_rag.generation.citations import extract_citations
from video_rag.generation.llm import OpenRouterRateLimitError
from video_rag.ingest.youtube import FRAME_VIDEO_FORMAT, YouTubeSource
from video_rag.pipeline import VideoRAGPipeline


@pytest.mark.parametrize("automatic", [False, True])
def test_youtube_import_uses_original_captions(library, monkeypatch, automatic):
    client, service = library
    requested = []
    translated = [{"ext": "json3", "url": "https://example.test/ru?tlang=ru"}]
    original = [{"ext": "json3", "url": "https://example.test/pl?lang=pl"}]
    info = {
        "title": "Most w Polsce",
        "duration": 12,
        "subtitles": {"ru": translated} if automatic else {"ru": translated, "pl": original},
        "automatic_captions": {"ru": translated, "pl-orig": original} if automatic else {},
        "language": "pl",
    }

    class FakeYoutubeDL:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def extract_info(self, url, download):
            assert url == "https://www.youtube.com/watch?v=abcdefghijk" and not download
            return info

        def urlopen(self, url):
            requested.append(url)
            return BytesIO(
                b'{"events":[{"tStartMs":1000,"dDurationMs":2000,'
                b'"segs":[{"utf8":"Trasa prowadzi przez most."}]}]}'
            )

    monkeypatch.setattr(YouTubeSource, "_client", lambda self, **kwargs: FakeYoutubeDL())
    added = client.post("/api/videos/youtube", json={"url": "https://youtu.be/abcdefghijk"})
    assert added.status_code == 202
    video_id = added.json()["video_id"]
    assert added.json()["youtube_id"] == "abcdefghijk"
    assert service.process_next_job()
    video = client.get(f"/api/videos/{video_id}").json()
    assert (video["status"], video["language"], video["title"]) == ("indexed", "pl", info["title"])
    assert requested == [original[0]["url"]]
    transcript = client.get(f"/api/videos/{video_id}/transcript/json").json()
    assert transcript["segments"] == [
        {"id": 0, "start": 1.0, "end": 3.0, "text": "Trasa prowadzi przez most."},
    ]
    assert not service.transcriber.languages
    preview = client.get(f"/api/videos/{video_id}/preview", follow_redirects=False)
    assert preview.headers["location"] == "https://i.ytimg.com/vi/abcdefghijk/mqdefault.jpg"
    assert client.get(f"/api/videos/{video_id}/file").status_code == 404
    assert client.get(f"/api/videos/{video_id}/jump/00:01").json()["seconds"] == 1
    assert client.post(f"/api/videos/{video_id}/summary").status_code == 200


def test_hour_long_youtube_video_is_indexed_and_summarized_in_batches(library, monkeypatch):
    client, service = library
    duration = 3600
    captions_url = "https://example.test/lecture.json3"
    events = [
        {
            "tStartMs": start * 1000,
            "dDurationMs": 15000,
            "segs": [{"utf8": f"Объяснение темы на секунде {start}."}],
        }
        for start in range(0, duration, 15)
    ]

    class FakeYoutubeDL:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def extract_info(self, url, download):
            assert not download
            return {
                "title": "Часовая лекция",
                "duration": duration,
                "language": "ru",
                "subtitles": {"ru": [{"ext": "json3", "url": captions_url}]},
            }

        def urlopen(self, url):
            assert url == captions_url
            return BytesIO(json.dumps({"events": events}).encode("utf-8"))

    chunk_batches = []
    merge_batches = []

    class SummaryModel:
        def generate(self, messages, *, reasoning_effort, **kwargs):
            prompt = messages[-1]["content"]
            if reasoning_effort == "none":
                starts = re.findall(r"Таймкод: \[([\d:]+)-", prompt)
                chunk_batches.append(starts)
                times = [starts[0], starts[-1]]
            else:
                assert reasoning_effort == "low"
                merge_batches.append(prompt.count("\n\n---\n\n") + 1)
                times = extract_citations(prompt)
                if len(merge_batches) == 1:
                    times = times[:1]
                if len(merge_batches) == 2:
                    raise OpenRouterRateLimitError("Temporary rate limit")
            timeline = "\n".join(f"- [{time}] Обсудили тему {time}." for time in times)
            return f"## Тезисы\n- Объяснение темы {times[0]}.\n\n## Таймлайн\n{timeline}"

    monkeypatch.setattr(YouTubeSource, "_client", lambda self, **kwargs: FakeYoutubeDL())
    monkeypatch.setattr(settings, "auto_summaries", True)
    pipeline = VideoRAGPipeline(library=service, llm=SummaryModel())
    monkeypatch.setattr(service.enrichment, "_summarize", pipeline.summarize)

    response = client.post("/api/videos/youtube", json={"url": "https://youtu.be/abcdefghijk"})
    assert response.status_code == 202
    video_id = response.json()["video_id"]
    assert service.process_next_job()

    video = client.get(f"/api/videos/{video_id}").json()
    assert (video["status"], video["duration_seconds"], video["summary_status"]) == (
        "indexed", duration, "ready"
    )
    assert len(service.retriever.store.list_chunks(video_id)) == 98
    assert len(chunk_batches) == 17
    assert merge_batches == [6, 6, 5]
    saved = client.get(f"/api/videos/{video_id}/summary").json()["summary"]
    assert "[59:45] Обсудили тему 59:45." in saved
    citations = extract_citations(saved)
    assert [time for time in citations if time in {group[0] for group in chunk_batches}] == [
        group[0] for group in chunk_batches
    ]


def test_youtube_download_permission_original_audio_and_file_recovery(
    library, monkeypatch, wav_payload, map_payload
):
    client, service = library
    downloads = []
    info = {
        "title": "Most",
        "subtitles": {"pl": [{"ext": "json3", "url": "https://example.test/unavailable-caption"}]},
        "formats": [
            {
                "format_id": "pl",
                "acodec": "opus",
                "vcodec": "none",
                "language": "pl",
                "format_note": "(original)",
            },
            {
                "format_id": "ru",
                "acodec": "opus",
                "vcodec": "none",
                "language": "ru",
                "format_note": "dubbed",
            },
        ],
    }

    class FakeYoutubeDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def extract_info(self, url, download):
            if url.endswith("lmnopqrstuv"):
                raise RuntimeError("HTTP 429: Too Many Requests")
            if download:
                downloads.append(self.options["format"])
                Path(self.prepare_filename(info)).write_bytes(wav_payload)
            return info

        def prepare_filename(self, data):
            return self.options["outtmpl"].replace("%(ext)s", "wav")

        def urlopen(self, url):
            raise RuntimeError("HTTP 403: captions unavailable")

    monkeypatch.setattr(YouTubeSource, "_client", lambda self, **kwargs: FakeYoutubeDL(kwargs))
    for suffix, permitted, status in (
        ("abcdefghijk", False, "failed"),
        ("abcdefghijk", None, "indexed"),
        ("lmnopqrstuv", False, "failed"),
    ):
        request = {"url": f"https://youtu.be/{suffix}"}
        if permitted is not None:
            request["allow_audio_download"] = permitted
        added = client.post("/api/videos/youtube", json=request).json()
        video_id = added["video_id"]
        assert service.process_next_job()
        video = client.get(f"/api/videos/{video_id}").json()
        assert video["status"] == status
        if suffix == "abcdefghijk" and permitted is False:
            assert (
                client.post(
                    f"/api/videos/{video_id}/retry",
                    json={"allow_audio_download": True},
                ).status_code
                == 202
            )
            assert service.process_next_job()
            assert client.get(f"/api/videos/{video_id}").json()["status"] == "indexed"
    assert downloads == ["pl", "pl"]
    assert "частоту" in video["error"]
    assert (
        client.post(
            f"/api/videos/{video_id}/original",
            files={
                "file": ("original.mp4", map_payload),
            },
        ).status_code
        == 202
    )
    assert service.process_next_job()
    assert client.get(f"/api/videos/{video_id}").json()["status"] == "indexed"
    assert client.get(f"/api/videos/{video_id}").json()["youtube_id"] == "lmnopqrstuv"
    assert (
        client.post(
            "/api/videos/youtube",
            json={
                "url": "https://youtube.com.example.org/watch?v=abcdefghijk",
            },
        ).status_code
        == 422
    )


@pytest.mark.parametrize("has_hls", [True, False])
def test_youtube_frame_format_prefers_hls_when_offered(has_hls):
    formats = [
        {
            "format_id": "progressive",
            "url": "https://video.example.invalid/full.mp4",
            "protocol": "https",
            "vcodec": "avc1",
            "acodec": "none",
            "ext": "mp4",
            "height": 1080,
        }
    ]
    if has_hls:
        formats.append(
            {
                "format_id": "hls",
                "url": "https://video.example.invalid/index.m3u8",
                "protocol": "m3u8_native",
                "vcodec": "avc1",
                "acodec": "mp4a",
                "ext": "mp4",
                "height": 720,
            }
        )
    metadata = {"id": "fixture", "title": "Video", "formats": formats}
    with YoutubeDL({"format": FRAME_VIDEO_FORMAT, "quiet": True}) as downloader:
        selected = downloader.process_ie_result(metadata, download=False)
    assert selected["format_id"] == ("hls" if has_hls else "progressive")


def test_original_language_with_multiple_auto_dubs():
    from video_rag.ingest.youtube_captions import caption_tracks, original_language

    info = {
        "language": "en-US",
        "automatic_captions": {"ar-orig": ["ar"], "en": ["auto"], "en-orig": ["source"]},
    }
    assert original_language(info) == "en-US"
    assert next(caption_tracks(info, "en-US")) == ["source"]
    del info["language"]
    assert original_language(info) is None
    info["formats"] = [
        {"language": "ar", "acodec": "opus", "format_note": "Arabic, low"},
        {"language": "en-US", "acodec": "opus", "format_note": "English original (default), low"},
    ]
    assert original_language(info) == "en-US"
