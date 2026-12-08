import shutil
import subprocess
import wave
from importlib import import_module
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from video_rag.config import settings
from video_rag.ingest.asr import TranscriptionResult, TranscriptionSegment
from video_rag.ingest.youtube import YouTubeSource
from video_rag.pipeline import VideoRAGPipeline
from video_rag.retrieval.dense import DenseRetriever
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


def test_visual_chat_routes_speech_images_and_follow_up(library, map_payload, monkeypatch):
    client, service = library
    service.transcriber.text = "Посмотрите на карту."
    # Build a key frame locally before enabling the model for chat.
    monkeypatch.setattr(settings, "openrouter_vision_model", None)
    video_id = client.post("/api/videos/batch", files=[("files", ("map.mp4", map_payload))]).json()[
        0
    ]["video_id"]
    assert service.process_next_job()
    monkeypatch.setattr(settings, "openrouter_vision_model", "fixture-vision")
    sent = []

    class RoutingLLM:
        def generate(self, messages, model=None, temperature=0.2, max_tokens=1200, *, reasoning_effort=None):
            sent.append((model, messages))
            prompt = messages[-1]["content"]
            if model:
                images = [item for item in prompt if item["type"] == "image_url"]
                assert "Посмотрите на карту." in prompt[0]["text"] or len(images) == 3
                if len(images) == 3:
                    return (
                        "На кадрах остаётся красная линия. Дальнейший маршрут не показан [00:01]."
                    )
                return "Видна красная линия [00:01]. Название прочесть нельзя."
            if "после этого" in prompt:
                return "[[СЕРИЯ]]"
            if "какого цвета" in prompt:
                return "[[КАДР 00:01]]"
            return "Попросили посмотреть на карту [00:01]."

    pipeline = VideoRAGPipeline(llm=RoutingLLM(), library=service)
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
    parts = sent[-1][1][-1]["content"]
    assert [item["text"] for item in parts[1::2]] == [
        "Кадр [00:01]",
        "Кадр [00:04]",
        "Кадр [00:06]",
    ]
    for frame in follow_up["frames"]:
        assert client.get(f"/api/videos/{video_id}/frames/{frame['frame_id']}").status_code == 200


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
                assert reasoning_effort == "none"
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
