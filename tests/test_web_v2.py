import shutil
import subprocess
import wave
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from io import BytesIO
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from yt_dlp import YoutubeDL

from video_rag.config import settings
from video_rag.generation.llm import OpenRouterLLM
from video_rag.ingest.asr import TranscriptionResult, TranscriptionSegment
from video_rag.ingest.youtube import FRAME_VIDEO_FORMAT, YouTubeImportError, YouTubeSource
from video_rag.library_chat import CollectionDraft
from video_rag.pipeline import VideoRAGPipeline
from video_rag.retrieval.dense import DenseRetriever
from video_rag.schemas import Answer, Chunk, VideoMeta
from video_rag.services import VideoLibraryService
from video_rag.storage.sqlite import VideoLibraryRepository

web = import_module("video_rag.web.app")


class FixtureTranscriber:
    def __init__(self):
        self.fail_once = set()
        self.languages = {}
        self.text = "Trasa prowadzi przez most."

    def transcribe(self, audio_path, video_id, profile, language, force):
        self.languages[video_id] = language
        if video_id in self.fail_once:
            self.fail_once.remove(video_id)
            raise RuntimeError("Временная ошибка распознавания")
        result = TranscriptionResult(
            video_id=video_id,
            source_path=str(audio_path),
            audio_path=str(audio_path),
            model_name="fixture",
            profile=profile,
            language=language or "pl",
            duration_seconds=4,
            segments=[
                TranscriptionSegment(id=0, start=1, end=3, text=self.text),
            ],
        )
        (settings.transcripts_dir / f"{video_id}__fixture__{profile}.json").write_text(
            result.model_dump_json(),
            encoding="utf-8",
        )
        return result


class FixtureEmbedder:
    def embed_passages(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        if "Лесная" in text or "Лесной" in text:
            return [0.0, 1.0]
        return [1.0, 0.0]


class FixtureLLM:
    def generate(self, messages, temperature=0.2, max_tokens=1200, *, reasoning_effort=None):
        assert "на русском языке" in messages[0]["content"]
        prompt = messages[-1]["content"]
        assert "Trasa prowadzi przez most." in prompt or "Посмотрите на карту." in prompt
        if "Сформируй структурированный конспект" in prompt:
            return "Тезисы\n- Маршрут идёт через мост.\nТаймлайн\n- [00:01] Маршрут"
        return "Маршрут идёт через мост [00:01]."


@pytest.fixture
def library(tmp_path, monkeypatch):
    for name in ("videos", "audio", "transcripts", "chroma"):
        monkeypatch.setattr(settings, f"{name}_dir", tmp_path / name)
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "sqlite_path", tmp_path / "library.db")
    monkeypatch.setattr(settings, "openrouter_vision_model", None)
    monkeypatch.setattr(settings, "auto_topic_collections", False)
    monkeypatch.setattr(settings, "auto_summaries", False)
    service = VideoLibraryService(
        retriever=DenseRetriever(embedder=FixtureEmbedder()),
        transcriber=FixtureTranscriber(),
    )
    monkeypatch.setattr(web, "get_library_service", lambda: service)
    monkeypatch.setattr(
        web,
        "get_pipeline",
        lambda: VideoRAGPipeline(retriever=service.retriever, llm=FixtureLLM()),
    )
    return TestClient(web.app), service


@pytest.fixture
def wav_payload(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg is required for media integration tests")
    path = tmp_path / "source.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(bytes(4 * 16000 * 2))
    return path.read_bytes()


@pytest.fixture
def map_payload(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg is required for media integration tests")
    path = tmp_path / "map.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=white:s=320x180:r=10:d=8",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono",
            "-t",
            "8",
            "-vf",
            "drawbox=x=12:y=75:w=296:h=30:color=red:t=fill",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
    )
    return path.read_bytes()


def test_index_references_current_chat_scripts(library):
    client, _ = library
    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["cache-control"] == "no-store"
    for script in ("library-chat.js", "app.js"):
        asset = client.get(f"/static/{script}")
        assert asset.status_code == 200
        version = sha256(asset.content).hexdigest()[:12]
        assert f'src="/static/{script}?v={version}"' in page.text


def test_batch_retry_and_collection_persist(library, wav_payload):
    client, service = library
    files = [("files", (name, wav_payload)) for name in ("one.wav", "two.wav", "three.wav")]
    response = client.post("/api/videos/batch", files=files, data={"collection_title": "Маршруты"})
    assert response.status_code == 202
    video_ids = [video["video_id"] for video in response.json()]
    failed_id = video_ids[1]
    service.transcriber.fail_once.add(failed_id)
    assert [service.process_next_job() for _ in range(4)] == [True, True, True, False]
    statuses = {video["video_id"]: video["status"] for video in client.get("/api/videos").json()}
    assert statuses == dict(zip(video_ids, ["indexed", "failed", "indexed"], strict=False))

    original = client.get("/api/collections").json()[0]
    assert original["video_ids"] == video_ids
    assert (
        client.post(f"/api/videos/{failed_id}/retry", json={"profile": "final"}).status_code == 202
    )
    assert service.process_next_job()
    assert client.get(f"/api/videos/{failed_id}").json()["status"] == "indexed"
    assert client.get("/api/collections").json() == [original]

    separate = client.post("/api/videos/batch", files=[files[0]]).json()[0]["video_id"]
    assert client.get("/api/collections").json() == [original]
    manual = client.post(
        "/api/collections", json={"title": "Ручная", "video_ids": [video_ids[0], separate]}
    )
    assert manual.status_code == 201
    collection_id = manual.json()["collection_id"]
    updated = client.put(
        f"/api/collections/{collection_id}",
        json={"title": "Обновлённая", "video_ids": [separate, failed_id]},
    )
    assert updated.status_code == 200
    reopened = VideoLibraryRepository(Path(service.repository.db_path))
    assert reopened.list_collections()[-1].model_dump() == updated.json()


def test_original_language_and_russian_chat_and_summary(library, wav_payload):
    client, service = library
    files = [("files", ("polski.wav", wav_payload))]
    for form, requested_language in (({}, None), ({"language": " PL "}, "pl")):
        video_id = client.post("/api/videos/batch", files=files, data=form).json()[0]["video_id"]
        assert service.process_next_job()
        assert service.transcriber.languages[video_id] == requested_language
        transcript = client.get(f"/api/videos/{video_id}/transcript/json").json()
        assert transcript["language"] == "pl"
        assert transcript["segments"][0]["text"] == "Trasa prowadzi przez most."
        answer = client.post(
            "/api/chat/answer",
            json={
                "video_id": video_id,
                "question": "Где проходит маршрут?",
            },
        ).json()
        assert answer["citations"] == ["00:01"]
        assert answer["answer_text"] == "Маршрут идёт через мост [00:01]."
        summary = client.post(f"/api/videos/{video_id}/summary").json()
        assert "Маршрут идёт через мост." in summary["summary"]
        assert client.get(f"/api/videos/{video_id}/summary").json() == summary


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


def test_youtube_download_permission_original_audio_and_file_recovery(
    library, monkeypatch, wav_payload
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
            assert client.post(
                f"/api/videos/{video_id}/retry", json={"allow_audio_download": True},
            ).status_code == 202
            assert service.process_next_job()
            assert client.get(f"/api/videos/{video_id}").json()["status"] == "indexed"
    assert downloads == ["pl", "pl"]
    assert "частоту" in video["error"]
    assert (
        client.post(
            f"/api/videos/{video_id}/original",
            files={
                "file": ("original.wav", wav_payload),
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


def test_frame_description_is_searchable_and_replaced(library, map_payload, monkeypatch):
    client, service = library
    service.transcriber.text = "Посмотрите на карту."
    captions = iter(["Красная линия обозначает улицу Лесная.", "Улица Лесная выделена красным."])
    monkeypatch.setattr(settings, "openrouter_vision_model", "fixture-vision")

    def describe(messages, model, max_tokens):
        assert model == "fixture-vision"
        image = messages[0]["content"][1]["image_url"]["url"]
        assert image.startswith("data:image/jpeg;base64,/9j/")
        return next(captions)

    monkeypatch.setattr(service.frame_extractor.llm, "generate", describe)
    new = client.post("/api/videos/batch", files=[("files", ("map.mp4", map_payload))]).json()[0]
    video_id = new["video_id"]
    assert service.process_next_job()
    [hit] = service.retriever.retrieve_frames("Что показали на Лесной?", video_id)
    assert hit.score == pytest.approx(1.0)
    assert hit.frame.seconds == 1.7
    assert hit.frame.excerpt == "Посмотрите на карту."
    assert hit.frame.chunk_id == service.retriever.store.list_chunks(video_id)[0].chunk_id
    result = client.post("/api/library/search", json={"question": "Что показали на Лесной?"}).json()
    assert result[0]["frame_id"] == hit.frame.frame_id
    summary = client.post(f"/api/videos/{video_id}/summary").json()
    [frame] = summary["frames"]
    assert frame["frame_id"] == hit.frame.frame_id
    url = f"/api/videos/{video_id}/frames/{frame['frame_id']}"
    assert client.get(url).content.startswith(b"\xff\xd8")

    assert client.post(f"/api/videos/{video_id}/retry", json={}).status_code == 202
    assert service.process_next_job()
    [reindexed] = service.retriever.retrieve_frames("Лесная", video_id)
    assert reindexed.frame.frame_id == hit.frame.frame_id
    assert reindexed.frame.description == "Улица Лесная выделена красным."
    assert not Path(hit.frame.path).exists()
    assert client.delete(f"/api/videos/{video_id}").status_code == 200
    assert not service.retriever.retrieve_frames("Лесная", video_id)
    assert not service.retriever.retrieve("карта", video_id)
    assert client.get(url).status_code == 404


def test_vision_error_keeps_speech_and_key_frame(library, map_payload, monkeypatch):
    client, service = library
    service.transcriber.text = "Посмотрите на карту."
    monkeypatch.setattr(settings, "openrouter_vision_model", "fixture-vision")

    def fail(*args, **kwargs):
        raise RuntimeError("429")

    monkeypatch.setattr(service.frame_extractor.llm, "generate", fail)
    video_id = client.post(
        "/api/videos/batch",
        files=[
            ("files", ("map.mp4", map_payload)),
        ],
    ).json()[0]["video_id"]
    assert service.process_next_job()
    video = client.get(f"/api/videos/{video_id}").json()
    assert video["status"] == "indexed" and video["visual_error"]
    assert len(service.repository.list_frames(video_id)) == 1
    assert not service.retriever.retrieve_frames("Лесная", video_id)


@pytest.mark.parametrize("vision_model", [None, "fixture-vision"])
def test_visual_chat_routes_speech_images_and_follow_up(library, map_payload, monkeypatch, vision_model):
    client, service = library
    service.transcriber.text = "Посмотрите на карту."
    # Build a key frame locally before enabling the model for chat.
    video_id = client.post("/api/videos/batch", files=[("files", ("map.mp4", map_payload))]).json()[
        0
    ]["video_id"]
    assert service.process_next_job()
    primary_model = "fixture-primary"
    monkeypatch.setattr(settings, "openrouter_model", primary_model)
    monkeypatch.setattr(settings, "openrouter_vision_model", vision_model)
    sent = []

    def route(model, messages):
        sent.append((model, messages))
        prompt = messages[-1]["content"]
        if isinstance(prompt, list):
            assert model == (vision_model or primary_model)
            images = [item for item in prompt if item["type"] == "image_url"]
            assert len(images) in (1, 3)
            assert "Посмотрите на карту." in prompt[0]["text"] or len(images) == 3
            if len(images) == 3:
                return "На кадрах остаётся красная линия. Дальнейший маршрут не показан [00:01]."
            return "Видна красная линия [00:01]. Название прочесть нельзя."
        assert model == primary_model
        if "[[КАДР S1]]" in messages[0]["content"]:
            return "По одной речи цвет не определить.\n\n[[КАДР S1]]"
        if "после этого" in prompt:
            return "По одной речи дальнейшее действие не определить.\n\n[[СЕРИЯ 00:01]]"
        if "какого цвета" in prompt:
            return "[[КАДР 00:01]]"
        return "Попросили посмотреть на карту [00:01]."

    def complete(*, model, messages, **kwargs):
        message = SimpleNamespace(content=route(model, messages))
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=message)])

    llm = OpenRouterLLM(api_key="test-key")
    monkeypatch.setattr(llm, "_create_completion", complete)
    pipeline = VideoRAGPipeline(llm=llm, library=service)
    monkeypatch.setattr(web, "get_pipeline", lambda: pipeline)

    def ask(question, history=None):
        response = client.post(
            "/api/chat/answer",
            json={
                "video_id": video_id,
                "question": question,
                "history": history or [],
            },
        )
        assert response.status_code == 200
        return response.json()

    speech = ask("Что попросил диктор?")
    assert speech["citations"] == ["00:01"] and not speech["frames"]
    assert len(sent) == 1 and all(isinstance(item["content"], str) for item in sent[0][1])
    question = "А какого цвета линия?"
    still = ask(question)
    assert still["citations"] == ["00:01"]
    assert still["frames"][0]["seconds"] == 1.7
    assert "Название прочесть нельзя." in still["answer_text"]
    follow_up = ask(
        "А что произошло после этого?", [{"question": question, "answer": still["answer_text"]}]
    )
    assert [item["seconds"] for item in follow_up["frames"]] == [1.8, 4.2, 6.6]
    assert follow_up["answer_text"].startswith("На кадрах остаётся красная линия.")
    assert "[[СЕРИЯ" not in follow_up["answer_text"]
    parts = sent[-1][1][-1]["content"]
    assert [item["text"] for item in parts[1::2]] == [
        "Кадр [00:01]",
        "Кадр [00:04]",
        "Кадр [00:06]",
    ]
    for frame in follow_up["frames"]:
        assert client.get(f"/api/videos/{video_id}/frames/{frame['frame_id']}").status_code == 200

    scoped = client.post(
        "/api/chat/answer", json={"video_ids": [video_id], "question": question},
    )
    assert scoped.status_code == 200
    [frame] = scoped.json()["frames"]
    assert frame["seconds"] == 1.7
    assert "[[КАДР" not in scoped.json()["answer_text"]


@pytest.mark.parametrize("has_hls", [True, False])
def test_youtube_frame_format_prefers_hls_when_offered(has_hls):
    formats = [{
        "format_id": "progressive", "url": "https://video.example.invalid/full.mp4", "protocol": "https",
        "vcodec": "avc1", "acodec": "none", "ext": "mp4", "height": 1080,
    }]
    if has_hls:
        formats.append({
            "format_id": "hls", "url": "https://video.example.invalid/index.m3u8", "protocol": "m3u8_native",
            "vcodec": "avc1", "acodec": "mp4a", "ext": "mp4", "height": 720,
        })
    metadata = {"id": "fixture", "title": "Video", "formats": formats}
    with YoutubeDL({"format": FRAME_VIDEO_FORMAT, "quiet": True}) as downloader:
        selected = downloader.process_ie_result(metadata, download=False)
    assert selected["format_id"] == ("hls" if has_hls else "progressive")


@pytest.fixture
def map_stream(map_payload):
    class VideoHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            requested_range = self.headers.get("Range")
            start, end = 0, len(map_payload) - 1
            if requested_range:
                before, _, after = requested_range.removeprefix("bytes=").partition("-")
                start = int(before)
                if after:
                    end = min(end, int(after))
            self.send_response(206 if requested_range else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            if requested_range:
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(map_payload)}")
            self.end_headers()
            self.wfile.write(map_payload[start:end + 1])

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), VideoHandler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/map.mp4"
        finally:
            server.shutdown()
            thread.join()


def test_chat_reads_youtube_frames_on_request_without_automatic_citations(
    library, map_payload, map_stream, monkeypatch,
):
    client, service = library
    source_id = client.post("/api/videos/batch", files=[("files", ("screen.mp4", map_payload))]).json()[
        0
    ]["video_id"]
    assert service.process_next_job()
    video = service.get_video(source_id)
    service.repository.upsert_video(video.model_copy(update={
        "source_path": "", "youtube_id": "abcdefghijk", "duration_seconds": 8,
    }))

    lookups = []
    downloads = []
    clip_paths = []
    block_stream = False
    native_download = service.youtube._download_frame_sections

    class MetadataClient:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def extract_info(self, url, *, download, process):
            assert not download and not process
            lookups.append(url)
            return {
                "id": "abcdefghijk", "title": "screen", "duration": 8,
                "extractor": "youtube", "webpage_url": url,
                "formats": [{
                    "format_id": "fixture", "url": map_stream, "protocol": "http",
                    "ext": "mp4", "vcodec": "avc1", "acodec": "none", "height": 180,
                }],
            }

    def download_sections(info, ranges, target):
        downloads.append([(item["start_time"], item["end_time"]) for item in ranges])
        if block_stream:
            raise YouTubeImportError("Поток недоступен.")
        native_download(info, ranges, target)
        clip_paths.extend(target.glob("*.mp4"))

    monkeypatch.setattr(service.youtube, "_client", MetadataClient)
    monkeypatch.setattr(service.youtube, "_download_frame_sections", download_sections)
    monkeypatch.setattr("video_rag.ingest.youtube.FRAME_VIDEO_FORMAT", "best[protocol=http]")

    class ScreenLLM:
        def generate(self, messages, **kwargs):
            content = messages[-1]["content"]
            if isinstance(content, str):
                assert "Вопрос пользователя: привет" in content
                return "Здравствуйте! Чем помочь по видео?"
            images = [item for item in content if item["type"] == "image_url"]
            assert images and all(item["image_url"]["url"].startswith("data:image/jpeg;base64,/9j/")
                                  for item in images)
            return "Переписанный текст."

    pipeline = VideoRAGPipeline(llm=ScreenLLM(), library=service)
    monkeypatch.setattr(web, "get_pipeline", lambda: pipeline)

    def ask(question, history=()):
        response = client.post("/api/chat/answer", json={
            "video_id": source_id, "question": question, "history": history,
        })
        assert response.status_code == 200
        return response.json()

    greeting = ask("привет")
    assert not greeting["citations"] and not greeting["frames"] and not lookups
    question = "Можешь отправить код, который получился в конце урока?"
    final = ask(question)
    assert [frame["seconds"] for frame in final["frames"]] == [0, 4, 6]
    assert not final["citations"]
    retry = ask("А ты можешь прочитать их с кадров?", [{"question": question, "answer": "Проверь [00:01]."}])
    assert retry["frames"] == final["frames"]

    slide = ask("Как подписаны оси графика на экране в 00:02?")
    assert [frame["seconds"] for frame in slide["frames"]] == [1.5, 4, 6.5]
    assert lookups == ["https://www.youtube.com/watch?v=abcdefghijk"]
    assert downloads == [[(0, 4.75), (5.75, 6.75)], [(1.25, 7.25)]]
    assert len(clip_paths) == 3 and all(not Path(path).exists() for path in clip_paths)

    block_stream = True
    missing = ask("Что видно на кадре в 00:03?")
    assert "Добавить исходный файл" in missing["answer_text"]
    assert not missing["frames"] and not missing["citations"]
    assert not ask("Что видно на кадре в 00:05?")["frames"]
    assert len(lookups) == 1 and len(downloads) == 3


def test_visual_search_reaches_new_timestamps_in_both_chat_modes(library, map_payload, monkeypatch):
    client, service = library
    videos = {}
    for title, speech in (
        ("water.mp4", "Посмотрите на карту. Сначала показана симуляция."),
        ("rope.mp4", "Разбор ограничений и расчёта движения."),
    ):
        service.transcriber.text = speech
        [upload] = client.post("/api/videos/batch", files=[("files", (title, map_payload))]).json()
        assert service.process_next_job()
        video = service.get_video(upload["video_id"])
        service.repository.upsert_video(video.model_copy(update={"duration_seconds": 8}))
        videos[title] = video.video_id

    class VisualSearchLLM:
        def __init__(self):
            self.single_attempts = 0

        def generate(self, messages, **kwargs):
            prompt = messages[-1]["content"]
            if isinstance(prompt, str):
                if "Каталог видео:" in prompt:
                    return '{"action":"answer"}'
                if "[[КАДР S1]]" in messages[0]["content"]:
                    follow_up = "Вопрос пользователя: А что показали после этого?" in prompt
                    title = "rope.mp4" if follow_up else "water.mp4"
                    block = prompt.split(f"Видео «{title}»\n", 1)[1]
                    command = "СЕРИЯ" if follow_up else "КАДР"
                    return f"[[{command} {block.split()[0].strip('[]')}]]"
                return "[[КАДР 00:01]]"

            timeline = prompt[0]["text"]
            shots = [part["text"] for part in prompt[1:] if part["type"] == "text"]
            if "«rope.mp4»" in timeline:
                if shot := next((line for line in shots if "[00:07]" in line), ""):
                    assert "Разбор ограничений и расчёта движения" in timeline
                    return f"На новом кадре виден редактор [{shot.split()[0].strip('[]')}]."
                target = next(line for line in timeline.splitlines() if "«rope.mp4» ·" in line)
                return f"На первом кадре только симуляция.\n[[ПОИСК {target.split()[0].strip('[]')} 00:07]]"

            assert "Сначала показана симуляция" in timeline
            assert "[V2]" not in timeline
            self.single_attempts += 1
            if self.single_attempts == 1:
                return "[[ПОИСК V2 00:07]]"
            if self.single_attempts == 2:
                assert "вне области поиска" in timeline
                return "[[ПОИСК V1 00:01 00:06 99:59]]"
            assert shots == ["Кадр [00:01]", "Кадр [00:06]"]
            return "На новом кадре виден редактор [00:06]."

    llm = VisualSearchLLM()
    pipeline = VideoRAGPipeline(llm=llm, library=service)
    monkeypatch.setattr(web, "get_pipeline", lambda: pipeline)
    question = "Есть ли в записи фрагмент с исходниками симуляции?"
    single = client.post("/api/chat/answer", json={"video_id": videos["water.mp4"], "question": question})
    assert single.status_code == 200
    [frame] = single.json()["frames"]
    assert (frame["seconds"], frame["video_id"]) == (6, videos["water.mp4"])
    assert single.json()["citations"] == ["00:06"]
    assert llm.single_attempts == 3

    chat_id = client.post("/api/library/chats", json={"title": "Симуляции"}).json()["chat_id"]
    turn = client.post(f"/api/library/chats/{chat_id}/turns", json={
        "question": question, "request_id": "8" * 32,
    })
    assert turn.status_code == 200
    answer = turn.json()["answer"]
    assert answer["answer_text"] == "На новом кадре виден редактор."
    [frame] = answer["frames"]
    [source] = answer["sources"]
    assert (frame["seconds"], frame["video_id"]) == (7, videos["rope.mp4"])
    assert source["frame_id"] == frame["frame_id"]

    follow_up = client.post(f"/api/library/chats/{chat_id}/turns", json={
        "question": "А что показали после этого?", "request_id": "9" * 32,
    })
    assert follow_up.status_code == 200
    [next_frame] = follow_up.json()["answer"]["frames"]
    assert (next_frame["seconds"], next_frame["video_id"]) == (7.8, videos["rope.mp4"])


def test_what_is_shown_triggers_frame_search_even_without_routing_marker(library, map_payload, monkeypatch):
    client, service = library
    [upload] = client.post("/api/videos/batch", files=[("files", ("rope.mp4", map_payload))]).json()
    assert service.process_next_job()
    video_id = upload["video_id"]
    video = service.get_video(video_id)
    service.repository.upsert_video(video.model_copy(update={"duration_seconds": 8}))

    class RefusingTextLLM:
        def generate(self, messages, **kwargs):
            prompt = messages[-1]["content"]
            if isinstance(prompt, str):
                if "Каталог видео:" in prompt:
                    question = prompt.rsplit("Текущая реплика: ", 1)[1]
                    if question.startswith("Был ли код"):
                        assert "1. Торговые стратегии" in prompt
                        return '{"action":"answer","videos":[1]}'
                    if "не озвучивает" in question:
                        assert "Был ли код в видео про торговые стратегии?" in prompt
                        return '{"action":"answer","follow_up":true}'
                    return '{"action":"answer"}'
                assert "Другое видео" not in prompt.rsplit("Контекст:\n", 1)[-1]
                return "Показан ли код на экране, по расшифровке подтвердить нельзя."
            shots = [part["text"] for part in prompt[1:] if part["type"] == "text"]
            if not any("[00:07]" in shot for shot in shots):
                return "[[ПОИСК V1 00:07]]"
            if "не озвучивает" in prompt[0]["text"]:
                return "На кадре виден документ с таблицей."
            return "На кадре виден редактор кода."

    pipeline = VideoRAGPipeline(llm=RefusingTextLLM(), library=service)
    monkeypatch.setattr(web, "get_pipeline", lambda: pipeline)
    question = "а в видео показывается код физики веревки? если да то можешь отправить его в чат"
    single = client.post("/api/chat/answer", json={"video_id": video_id, "question": question})
    assert single.status_code == 200
    assert single.json()["answer_text"] == "На кадре виден редактор кода."
    assert [frame["seconds"] for frame in single.json()["frames"]] == [7]

    chat_id = client.post("/api/library/chats", json={"title": "Симуляции"}).json()["chat_id"]
    turn = client.post(f"/api/library/chats/{chat_id}/turns", json={
        "question": question, "request_id": "a" * 32,
    })
    assert turn.status_code == 200
    answer = turn.json()["answer"]
    assert answer["answer_text"] == "На кадре виден редактор кода."
    assert [frame["seconds"] for frame in answer["frames"]] == [7]

    service.repository.upsert_video(video.model_copy(update={
        "title": "Торговые стратегии", "duration_seconds": 8,
    }))
    service.repository.upsert_video(VideoMeta(
        video_id="other", source_path="", title="Другое видео", status="indexed",
    ))
    chat_id = client.post("/api/library/chats", json={}).json()["chat_id"]
    url = f"/api/library/chats/{chat_id}/turns"
    response = client.post(url, json={
        "question": "Был ли код в видео про торговые стратегии?",
        "request_id": "b" * 32,
    })
    assert response.status_code == 200
    previous = response.json()["answer"]
    assert not previous["sources"] and not previous["frames"]
    assert previous["video_id"] == video_id

    follow_up = client.post(url, json={
        "question": "а может в этом видео есть какой то документ, который диктор не озвучивает, "
        "можешь ответить в чате что в нем",
        "request_id": "c" * 32,
    })
    assert follow_up.status_code == 200
    continued = follow_up.json()["answer"]
    assert continued["answer_text"] == "На кадре виден документ с таблицей."
    assert [(frame["video_id"], frame["seconds"]) for frame in continued["frames"]] == [(video_id, 7)]


@pytest.mark.parametrize("remote_count", [0, 1, 2])
def test_final_code_checks_each_relevant_lesson(library, map_payload, monkeypatch, remote_count):
    client, service = library
    local_ids = set()
    remote_ids = []
    remote_titles = []
    for index, youtube_id in enumerate(("abcdefghijk", "lmnopqrstuv")):
        title = f"Изучение C# - Урок {index + 1}.mp4"
        [upload] = client.post("/api/videos/batch", files=[("files", (title, map_payload))]).json()
        assert service.process_next_job()
        video = service.get_video(upload["video_id"])
        updates = {"duration_seconds": 8}
        if index < remote_count:
            updates.update(source_path="", youtube_id=youtube_id)
            remote_ids.append(youtube_id)
            remote_titles.append(video.title)
        else:
            local_ids.add(video.video_id)
        service.repository.upsert_video(video.model_copy(update=updates))

    stream_attempts = []

    def blocked(youtube_id, sections):
        stream_attempts.append(youtube_id)
        raise YouTubeImportError("Поток недоступен.")

    monkeypatch.setattr(service.youtube, "frame_sections", blocked)

    class FinalCodeLLM:
        def generate(self, messages, **kwargs):
            prompt = messages[-1]["content"]
            if isinstance(prompt, str):
                if "Каталог видео:" in prompt:
                    return '{"action":"answer","videos":[1,2]}'
                return "В расшифровках нет полного итогового кода."
            shots = [part["text"].split()[-1] for part in prompt[1:] if part["type"] == "text"]
            assert shots == ["[00:00]", "[00:04]", "[00:06]"] * len(local_ids)
            return "Проверены финальные кадры доступных уроков."

    pipeline = VideoRAGPipeline(llm=FinalCodeLLM(), library=service)
    monkeypatch.setattr(web, "get_pipeline", lambda: pipeline)
    chat_id = client.post("/api/library/chats", json={"title": "Уроки C#"}).json()["chat_id"]
    question = "а вот у нас есть видео по обучению C#, можешь предоставить мне итоговый код уроков?"
    response = client.post(f"/api/library/chats/{chat_id}/turns", json={
        "question": question, "request_id": "b" * 32,
    })
    assert response.status_code == 200
    answer = response.json()["answer"]
    assert {frame["video_id"] for frame in answer["frames"]} == local_ids
    assert "В расшифровках нет полного итогового кода." not in answer["answer_text"]
    assert sorted(stream_attempts) == sorted(remote_ids)
    if remote_ids:
        assert "Не удалось получить кадры с YouTube" in answer["answer_text"]
        assert all(title in answer["answer_text"] for title in remote_titles)


def test_search_library_and_saved_scope(library, wav_payload):
    client, service = library
    videos = client.post(
        "/api/videos/batch",
        files=[
            ("files", (name, wav_payload))
            for name in ("Север.wav", "Юг.wav", "Центр.wav", "Очередь.wav")
        ],
    ).json()
    for _ in range(3):
        assert service.process_next_job()
    first, second, third, queued = [video["video_id"] for video in videos]
    query = {"question": "Где говорили о маршруте через мост?"}
    global_hits = client.post("/api/library/search", json=query).json()
    assert {hit["video_id"] for hit in global_hits} == {first, second, third}
    assert {hit["title"] for hit in global_hits} == {"Север.wav", "Юг.wav", "Центр.wav"}
    assert all(hit["seconds"] == 1 for hit in global_hits)
    collection = client.post(
        "/api/collections",
        json={
            "title": "Два маршрута",
            "video_ids": [first, second, queued],
        },
    ).json()
    selection = client.post(
        "/api/library/search",
        json={
            **query,
            "collection_id": collection["collection_id"],
        },
    ).json()
    assert {hit["video_id"] for hit in selection} == {first, second}
    assert client.post("/api/library/search", json={**query, "video_ids": []}).json() == []


def test_library_state_reports_busy_until_topic_is_saved(library, monkeypatch):
    client, service = library
    repository = service.repository
    url = "/api/library/state"
    assert client.get(url).json() == {"busy": False, "videos": [], "collections": []}

    video = VideoMeta(video_id="north", source_path="", title="Северный маршрут")
    repository.upsert_video(video)
    assert client.get(url).json()["busy"] is True
    assigning = Event()
    complete = Event()

    def index_job(queued, force):
        assert force
        indexed = queued.model_copy(update={"status": "indexed"})
        repository.upsert_video(indexed)
        return indexed

    def assign_topic(video_id):
        assigning.set()
        assert complete.wait(5)
        return repository.save_collection("Маршруты", [video_id])

    monkeypatch.setattr(settings, "auto_topic_collections", True)
    monkeypatch.setattr(service, "_index_video", index_job)
    monkeypatch.setattr(service, "assign_topic", assign_topic)
    with ThreadPoolExecutor(max_workers=1) as executor:
        job = executor.submit(service.process_next_job)
        try:
            assert assigning.wait(5)
            snapshot = client.get(url).json()
            assert snapshot["videos"][0]["status"] == "indexed"
            assert snapshot["videos"][0]["summary_status"] == "idle"
            assert snapshot["busy"] is True
            assert snapshot["collections"] == []
        finally:
            complete.set()
        assert job.result(5)

    snapshot = client.get(url).json()
    assert snapshot["busy"] is False
    assert snapshot["collections"][0]["video_ids"] == ["north"]
    repository.set_summary_status("north", "pending")
    assert client.get(url).json()["busy"] is True
    repository.set_summary_status("north", "failed")
    assert client.get(url).json()["busy"] is False


def test_library_chat_persists_topics_sources_and_actions(library, monkeypatch):
    client, service = library
    names = {"north": "Северный маршрут", "south": "Южный маршрут"}
    for video_id, name in names.items():
        service.repository.upsert_video(VideoMeta(
            video_id=video_id, source_path="", title=name, status="indexed",
        ))
        service.retriever.index_chunks([Chunk(
            chunk_id=video_id, video_id=video_id, start=1.0, end=3.0, text="Пешеходный маршрут через мост.",
        )])
    service.repository.save_summary("north", (
        "## Тезисы\n\n- Пешеходный маршрут.\n\n## Решения\n\n- Использовать мост."
        "\n\n## Таймлайн\n\n- [00:01-00:03] Переход через мост."
    ))
    calls = []
    long_reply = (
        "Обсудили дорожные знаки.\n"
        + "У моста есть указатель на пешеходный переход. " * 100
        + "\nВстречаемся у западного входа."
    )

    class ChatModel:
        def generate(self, messages, **kwargs):
            system, prompt = (item["content"] for item in messages)
            calls.append(prompt)
            if "Определи действие" in system:
                question = prompt.rsplit("Текущая реплика: ", 1)[1]
                if question.startswith("Покажи таймлайн"):
                    assert "1. Северный маршрут" in prompt
                    return '{"action":"summary","videos":[1],"sections":["timeline"]}'
                if question.startswith("Покажи тезисы"):
                    return '{"action":"summary","videos":[1],"sections":["points","decisions"]}'
                if question.startswith("Пришли полный"):
                    return '{"action":"summary","videos":[1]}'
                if question.startswith("О чём мы говорили"):
                    return '{"action":"video_chat","videos":[1]}'
                if question.startswith("Учти переписку"):
                    return (
                        '{"action":"answer","videos":[1],"use_video_chat":true,'
                        '"query":"пешеходный маршрут через мост"}'
                    )
                if question.startswith("Создай подборку"):
                    return '{"action":"create_collection","query":"пешеходный маршрут через мост","title":"Мосты"}'
                if question.startswith("Предложи подборку"):
                    return '{"action":"propose_collection","videos":[1],"title":"Черновик"}'
                return '{"action":"answer","query":"маршрут через мост"}'
            if "подбери видео для подборки" in system:
                assert "Пешеходный маршрут через мост." in prompt
                return '{"videos":[1,2,900]}'
            if (
                "предыдущем обсуждении" in system
                or "Переписка по видео, на которую ссылается пользователь" in prompt
            ):
                assert long_reply in prompt
                assert "Этот контекст из другого чата" not in prompt
                return "В чате по видео «Северный маршрут» договорились встретиться у западного входа."
            assert "Северный маршрут" in prompt and "Южный маршрут" in prompt
            assert kwargs["max_tokens"] == settings.library_chat_answer_max_tokens
            label = prompt.split("Видео «Северный маршрут»\n", 1)[1].split("]", 1)[0]
            return f"В видео «Северный маршрут» показан переход через мост {label}]."

    pipeline = VideoRAGPipeline(library=service, llm=ChatModel())
    monkeypatch.setattr(web, "get_pipeline", lambda: pipeline)
    profile = "a" * 32
    headers = {"X-Video-Chat-Profile": profile}
    for video_id, reply in (("north", long_reply), ("south", "Этот контекст из другого чата")):
        question = "Что обсудили?"
        imported = client.post(f"/api/videos/{video_id}/chat/import", headers=headers, json={
            "turns": [{
                "question": question,
                "answer": {"video_id": video_id, "question": question, "answer_text": reply},
            }],
        })
        assert imported.status_code == 204, imported.text

    history_reads = []
    get_turns = service.repository.get_video_chat_turns

    def read_history(video_id, chat_profile, limit=-1):
        history_reads.append((video_id, chat_profile, limit))
        return get_turns(video_id, chat_profile, limit)

    monkeypatch.setattr(service.repository, "get_video_chat_turns", read_history)
    thread = client.post("/api/library/chats", json={"scope": {"video_ids": ["north"]}}).json()
    second_thread = client.post("/api/library/chats", json={"title": "Другая тема"}).json()
    url = f"/api/library/chats/{thread['chat_id']}"

    def ask(index, question):
        response = client.post(f"{url}/turns", headers=headers, json={
            "request_id": f"{index:032x}", "question": question,
        })
        assert response.status_code == 200, response.text
        return response.json()

    result = ask(1, "Сравни видео про маршруты")
    assert result["answer"]["sources"][0]["seconds"] == 1
    assert result["answer"]["sources"][0]["video_id"] == "north"
    assert "[[S1]]" in result["answer"]["cited_text"]
    assert client.get(url).json()["chat"]["title"] == "Сравни видео про маршруты"
    assert history_reads == []

    assert client.patch(url, json={"scope": {"video_ids": ["north"]}, "title": "Мои маршруты"}).status_code == 200
    summary = ask(2, "Покажи таймлайн Северного маршрута")["answer"]
    assert "## Таймлайн" in summary["answer_text"]
    assert "## Тезисы" not in summary["answer_text"]
    assert summary["cited_text"].endswith("[[S1|00:01-00:03]] Переход через мост.")
    assert summary["sources"][0]["video_id"] == "north"
    sections = ask(6, "Покажи тезисы и решения Северного маршрута")["answer"]["answer_text"]
    assert "## Тезисы" in sections and "## Решения" in sections and "## Таймлайн" not in sections
    full_summary = ask(7, "Пришли полный конспект Северного маршрута")["answer"]["answer_text"]
    assert "## Тезисы" in full_summary and "## Решения" in full_summary and "## Таймлайн" in full_summary
    history_question = "О чём мы говорили в чате Северного маршрута?"
    context = ask(3, history_question)["answer"]
    assert context["video_id"] == "north"
    assert "у западного входа" in context["answer_text"]

    content_question = "Учти переписку Северного маршрута и скажи, куда идти."
    content = ask(8, content_question)["answer"]
    assert "у западного входа" in content["answer_text"]
    assert history_reads == [("north", profile, 20)] * 2

    proposal = ask(4, "Предложи подборку Северного маршрута")
    assert proposal["collection"] is None
    assert client.get("/api/collections").json() == []
    assert client.patch(url, json={"scope": {}}).status_code == 200
    created = ask(5, "Создай подборку «Мосты»")
    assert set(created["collection"]["video_ids"]) == set(names)
    before_retry = len(calls)
    assert ask(5, "Создай подборку «Мосты»") == created
    assert len(calls) == before_retry
    assert client.get("/api/collections").json() == [created["collection"]]

    reopened = VideoLibraryRepository(settings.sqlite_path)
    persisted = reopened.get_library_chat(thread["chat_id"])
    assert persisted.chat.title == "Мои маршруты"
    assert len(persisted.turns) == 8
    assert reopened.get_library_chat(second_thread["chat_id"]).turns == []


def test_video_chat_import_save_retry_and_clear(library, monkeypatch):
    client, service = library
    video_id = "north"
    service.repository.upsert_video(VideoMeta(
        video_id=video_id, source_path="", title="Северный маршрут", status="indexed",
    ))
    profile = "a" * 32
    headers = {"X-Video-Chat-Profile": profile}
    url = f"/api/videos/{video_id}/chat"
    previous_question = "Где встречаемся?"
    previous_answer = "У западного входа."
    old_history = {"turns": [{
        "question": previous_question,
        "answer": {"video_id": video_id, "question": previous_question, "answer_text": previous_answer},
    }]}
    assert client.post(f"{url}/import", headers=headers, json=old_history).status_code == 204
    assert client.post(f"{url}/import", headers=headers, json=old_history).status_code == 204
    assert client.get(url, headers=headers).json() == [
        {"question": previous_question, "answer": {
            **old_history["turns"][0]["answer"],
            "citations": [], "frames": [], "sources": [], "cited_text": None,
        }},
    ]
    assert client.get(url, headers={"X-Video-Chat-Profile": "b" * 32}).json() == []
    assert client.get(url).status_code == 422

    calls = []
    started = Event()
    release = Event()

    def answer(question, selected_video, history):
        assert selected_video == video_id
        calls.append(history)
        if question == "Когда?":
            started.set()
            assert release.wait(5)
        return Answer(video_id=video_id, question=question, answer_text="В полдень.")

    monkeypatch.setattr(web, "get_pipeline", lambda: SimpleNamespace(answer=answer))
    payload = {"question": "Во сколько?", "request_id": "1" * 32}
    saved = client.post(f"{url}/turns", headers=headers, json=payload)
    assert saved.status_code == 200, saved.text
    assert client.post(f"{url}/turns", headers=headers, json=payload).json() == saved.json()
    assert calls == [[(previous_question, previous_answer)]]
    reopened = VideoLibraryRepository(settings.sqlite_path)
    assert reopened.get_video_chat_turns(video_id, profile)[-1].answer.answer_text == "В полдень."

    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(
            client.post, f"{url}/turns", headers=headers,
            json={"question": "Когда?", "request_id": "2" * 32},
        )
        try:
            assert started.wait(5)
            assert client.delete(url, headers=headers).status_code == 204
        finally:
            release.set()
        assert pending.result(timeout=5).status_code == 409
    assert client.post(f"{url}/import", headers=headers, json=old_history).status_code == 204
    assert client.get(url, headers=headers).json() == []


def test_grouped_chat_import_keeps_original_turns_on_retry(library):
    client, service = library
    payload = {
        "title": "Старый чат",
        "scope": {"video_ids": ["north"]},
        "import_key": "browser:selection:north",
        "turns": [{
            "question": "Что было в начале?",
            "answer": {
                "video_id": "", "question": "Что было в начале?", "answer_text": "Вступление.",
            },
        }],
    }
    original = client.post("/api/library/chats/import", json=payload).json()
    assert client.post("/api/library/chats/import", json=payload).json() == original
    assert client.get("/api/library/chats").json() == [original]
    detail = client.get(f"/api/library/chats/{original['chat_id']}").json()
    assert [turn["answer"]["answer_text"] for turn in detail["turns"]] == ["Вступление."]

    chat_id = original["chat_id"]
    url = f"/api/library/chats/{chat_id}"
    assert client.delete(url).status_code == 204
    assert client.get(url).status_code == 404
    assert client.patch(url, json={"title": "Старый чат"}).status_code == 404
    assert client.get("/api/library/chats").json() == []
    assert service.repository.get_library_chat_turn(chat_id, "import-0") is None
    assert client.post("/api/library/chats/import", json=payload).status_code == 410
    assert client.post("/api/library/chats", json={}).json()["chat_id"] > chat_id


def test_deleted_library_chat_rejects_an_answer_already_in_progress(library, monkeypatch):
    client, service = library
    service.repository.upsert_video(VideoMeta(
        video_id="north", source_path="", title="Северный маршрут", status="indexed",
    ))
    chat_id = client.post("/api/library/chats", json={}).json()["chat_id"]
    url = f"/api/library/chats/{chat_id}"
    started = Event()
    release = Event()

    def respond(_assistant, question, *_args, **_kwargs):
        started.set()
        assert release.wait(5)
        return (
            Answer(video_id="", question=question, answer_text="Подборка готова."),
            CollectionDraft(title="Маршруты", video_ids=["north"]),
        )

    monkeypatch.setattr(web.LibraryChatAssistant, "respond", respond)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(client.post, f"{url}/turns", json={
            "request_id": "1" * 32, "question": "Создай подборку маршрутов.",
        })
        try:
            assert started.wait(5)
            assert client.delete(url).status_code == 204
        finally:
            release.set()
        assert pending.result(5).status_code == 404
    assert client.get("/api/collections").json() == []


def test_library_chat_reads_saved_collections_and_switches_subjects(library, monkeypatch):
    client, service = library
    records = [
        ("code", "Изучение C# для начинающих", "Метод позволяет читать строку."),
        ("physics", "Демонстрация падения", "Тела падают с одинаковым ускорением."),
    ]
    for video_id, name, _ in records:
        service.repository.upsert_video(VideoMeta(
            video_id=video_id, source_path="", title=name, status="new",
        ))
    code = service.repository.save_collection("Основы C", ["code"])
    physics = service.repository.save_collection("Симуляции", ["physics"])
    service.repository.save_collection("Избранное", [])

    class CatalogModel:
        def generate(self, messages, **kwargs):
            system, prompt = (item["content"] for item in messages)
            if "Определи действие" in system:
                question = prompt.rsplit("Текущая реплика: ", 1)[1]
                assert "Основы C (1 видео) — Изучение C# для начинающих" in prompt
                assert "Симуляции" in prompt and "Избранное" in prompt
                if question.startswith("Есть ли"):
                    return f'{{"action":"browse_collections","collections":[{code.collection_id}]}}'
                if question.startswith("Что входит"):
                    assert "Подходящие подборки." in prompt and "**Основы C**" in prompt
                    return (
                        f'{{"action":"browse_collections","collections":[{code.collection_id}],'
                        '"follow_up":true,"include_members":true}'
                    )
                if question.startswith("Покажи все"):
                    return '{"action":"browse_collections","list_all":true}'
                if question.startswith("Теперь в подборке"):
                    return f'{{"action":"answer","collections":[{physics.collection_id}]}}'
                if question.startswith("А какой"):
                    return '{"action":"answer","videos":[1],"follow_up":true}'
                return '{"action":"answer","videos":[1]}'

            context = prompt.rsplit("Контекст:\n", 1)[1]
            assert "История диалога" in prompt
            if "теперь про C#" in context:
                assert "Демонстрация падения" in prompt
                assert "Демонстрация падения" not in context
                return "Изучение C# для начинающих [S1]."
            assert "Тела падают с одинаковым ускорением." in context
            assert "Изучение C#" not in context
            if "А какой" in context:
                assert "Говорится о падении" in prompt
            else:
                assert "Основы C" in prompt
            return "Говорится о падении [S1]."

    pipeline = VideoRAGPipeline(library=service, llm=CatalogModel())
    queries = []
    original_retrieve = pipeline.retriever.retrieve_scope

    def retrieve(query, video_ids, **options):
        queries.append((query, list(video_ids)))
        return original_retrieve(query, video_ids, **options)

    monkeypatch.setattr(pipeline.retriever, "retrieve_scope", retrieve)
    monkeypatch.setattr(web, "get_pipeline", lambda: pipeline)
    thread = client.post("/api/library/chats", json={
        "scope": {"collection_id": physics.collection_id}, "title": "Симуляции",
    }).json()

    def ask(index, question):
        response = client.post(f"/api/library/chats/{thread['chat_id']}/turns", json={
            "request_id": f"{index:032x}", "question": question,
        })
        assert response.status_code == 200, response.text
        return response.json()["answer"]

    relevant = ask(1, "Есть ли у нас подборки по программированию?")
    assert "Основы C" in relevant["answer_text"] and "Симуляции" not in relevant["answer_text"]
    members = ask(2, "Что входит в эту подборку?")
    assert "Изучение C# для начинающих" in members["answer_text"]
    all_collections = ask(3, "Покажи все подборки")
    assert all(name in all_collections["answer_text"] for name in ("Основы C", "Симуляции", "Избранное"))

    for video_id, name, transcript in records:
        service.repository.upsert_video(VideoMeta(
            video_id=video_id, source_path="", title=name, status="indexed",
        ))
        service.retriever.index_chunks([Chunk(
            chunk_id=video_id, video_id=video_id, start=1.0, end=3.0, text=transcript,
        )])
    physics_question = "Теперь в подборке «Симуляции», где показано падение?"
    physics_answer = ask(4, physics_question)
    assert physics_answer["sources"][0]["video_id"] == "physics"
    assert queries[-1] == (physics_question, ["physics"])
    follow_up = ask(5, "А какой момент в этом видео?")
    assert follow_up["sources"][0]["video_id"] == "physics"
    assert "Говорится о падении" in queries[-1][0]
    code_question = "А теперь про C#, где показан этот метод? Я спрашиваю теперь про C#."
    code_answer = ask(6, code_question)
    assert code_answer["sources"][0]["video_id"] == "code"
    assert queries[-1] == (code_question, ["code"])


def test_compare_each_selected_video_and_validate_source_labels(library, wav_payload, monkeypatch):
    client, service = library
    names = ("Мост.wav", "Тоннель.wav", "Третий.wav")
    videos = client.post(
        "/api/videos/batch", files=[("files", (name, wav_payload)) for name in names]
    ).json()
    first, second, third = [item["video_id"] for item in videos]
    for text in (
        "В первом ролике путь через мост.",
        "Во втором ролике путь через тоннель.",
        "Запасной маршрут.",
    ):
        service.transcriber.text = text
        assert service.process_next_job()

    class ComparisonLLM:
        def generate(self, messages, temperature=0.2, max_tokens=1200, *, reasoning_effort=None):
            context = messages[-1]["content"]
            assert "Третий.wav" not in context and "Запасной маршрут." not in context
            assert "Мост.wav" in context and "Тоннель.wav" in context
            assert "путь через мост" in context and "путь через тоннель" in context
            if "ограничение высоты" in context:
                assert reasoning_effort == "low"
                return (
                    "У моста есть сведения о маршруте [S1]. "
                    "Для тоннеля ограничение высоты не указано."
                )
            assert reasoning_effort == "high"
            return "Во втором ролике путь через тоннель [S2], в первом через мост [S1]. [S999]"

    pipeline = VideoRAGPipeline(llm=ComparisonLLM(), library=service)
    monkeypatch.setattr(web, "get_pipeline", lambda: pipeline)
    ids = [first, second]
    response = client.post(
        "/api/chat/answer",
        json={
            "video_ids": ids,
            "question": "Чем отличаются способы проезда?",
        },
    )
    assert response.status_code == 200
    answer = response.json()
    assert answer["answer_text"] == "Во втором ролике путь через тоннель, в первом через мост."
    assert answer["cited_text"] == "Во втором ролике путь через тоннель [[S1]], в первом через мост [[S2]]."
    assert [item["video_id"] for item in answer["sources"]] == [second, first]
    assert [item["seconds"] for item in answer["sources"]] == [1, 1]
    collection = client.post(
        "/api/collections", json={"title": "Сравнение", "video_ids": ids}
    ).json()
    limited = client.post(
        "/api/chat/answer",
        json={
            "collection_id": collection["collection_id"],
            "question": "Указано ограничение высоты?",
        },
    ).json()
    assert "ограничение высоты не указано" in limited["answer_text"]
    assert [item["video_id"] for item in limited["sources"]] == [first]
    assert "маршруте [[S1]]" in limited["cited_text"]
    assert third not in {item["video_id"] for item in limited["sources"]}


def test_thematic_group_uses_summary_and_can_assign_automatically(
    library, wav_payload, monkeypatch
):
    client, service = library
    names = ("Мост.wav", "Объезд.wav")
    calls = []

    def determine_topic(messages, temperature, max_tokens):
        calls.append(messages[-1]["content"])
        return "Маршруты" if len(calls) == 1 else "маршруты"

    monkeypatch.setattr(service.topic_model, "generate", determine_topic)
    items = client.post(
        "/api/videos/batch", files=[("files", (name, wav_payload)) for name in names]
    ).json()
    first, second = [item["video_id"] for item in items]
    assert service.process_next_job()
    assert client.post(f"/api/videos/{first}/summary").status_code == 200
    group = client.post(f"/api/videos/{first}/topic").json()
    assert "Trasa prowadzi przez most." in calls[0] and "Маршрут идёт через мост." in calls[0]
    assert group["thematic"] and group["video_ids"] == [first]
    assert client.post(f"/api/videos/{first}/topic").json() == group
    assert len(calls) == 1
    monkeypatch.setattr(settings, "auto_topic_collections", True)
    assert service.process_next_job()
    assert "Существующие темы: Маршруты" in calls[1]
    [updated] = client.get("/api/collections").json()
    assert updated["collection_id"] == group["collection_id"]
    assert updated["title"] == "Маршруты" and updated["video_ids"] == [first, second]


def test_thematic_group_replaces_a_copied_title(library, wav_payload, monkeypatch):
    client, service = library
    title = "Зритель придумал необычный маршрут.wav"
    [item] = client.post(
        "/api/videos/batch", files=[("files", (title, wav_payload))]
    ).json()
    assert service.process_next_job()
    video_id = item["video_id"]
    copied = service.repository.assign_topic(video_id, title.removesuffix(".wav"))
    monkeypatch.setattr(service.topic_model, "generate", lambda *args, **kwargs: "**None**")
    assert client.post(f"/api/videos/{video_id}/topic").status_code == 400
    assert client.get("/api/collections").json() == [copied.model_dump()]
    replies = iter([title.removesuffix(".wav"), "Городские маршруты"])
    monkeypatch.setattr(service.topic_model, "generate", lambda *args, **kwargs: next(replies))
    topic = client.post(f"/api/videos/{video_id}/topic").json()
    assert topic["title"] == "Городские маршруты"
    assert topic["collection_id"] == copied.collection_id
    rejected = client.put(
        f"/api/collections/{topic['collection_id']}", json={"title": "NULL", "video_ids": []}
    )
    assert rejected.status_code == 422
    assert client.get("/api/collections").json() == [topic]


def test_upload_prepares_summary_topic_and_preview(library, map_payload, monkeypatch):
    client, service = library
    monkeypatch.setattr(settings, "auto_summaries", True)
    monkeypatch.setattr(settings, "auto_topic_collections", True)
    summary = "## Тезисы\n\n- В видео показан маршрут."
    summaries = []

    def summarize(_pipeline, video_id):
        assert service.get_video(video_id).summary_status == "pending"
        count = len(summaries)
        summaries.append(video_id)
        if count == 2:
            raise RuntimeError("Temporary model failure")
        return summary

    def pick_topic(messages, **kwargs):
        prompt = messages[-1]["content"]
        if "Запасная запись" not in prompt:
            assert summary in prompt
        return "Городские маршруты"

    monkeypatch.setattr(VideoRAGPipeline, "summarize", summarize)
    monkeypatch.setattr(service.topic_model, "generate", pick_topic)
    items = client.post("/api/videos/batch", files=[
        ("files", ("Первая запись.mp4", map_payload)),
        ("files", ("Вторая запись.mp4", map_payload)),
        ("files", ("Запасная запись.mp4", map_payload)),
    ]).json()
    for item in items:
        assert service.process_next_job()
    ids = [item["video_id"] for item in items]
    assert summaries == ids
    for video_id in ids[:2]:
        video = client.get(f"/api/videos/{video_id}").json()
        assert (video["status"], video["summary_status"], video["processing_revision"]) == ("indexed", "ready", 1)
        assert client.get(f"/api/videos/{video_id}/summary").json()["summary"] == summary
    failed = client.get(f"/api/videos/{ids[-1]}").json()
    assert (failed["status"], failed["summary_status"]) == ("indexed", "failed")
    [topic] = client.get("/api/collections").json()
    assert topic["video_ids"] == ids
    preview_url = f"/api/videos/{ids[0]}/preview"
    preview = client.get(preview_url)
    assert preview.headers["content-type"] == "image/jpeg"
    assert preview.content.startswith(b"\xff\xd8")
    assert client.get(preview_url).content == preview.content
