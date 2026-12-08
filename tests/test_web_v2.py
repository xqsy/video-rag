from importlib import import_module
from pathlib import Path
import shutil
import wave

from fastapi.testclient import TestClient
import pytest

from video_rag.config import settings
from video_rag.ingest.asr import TranscriptionResult, TranscriptionSegment
from video_rag.pipeline import VideoRAGPipeline
from video_rag.retrieval.dense import DenseRetriever
from video_rag.services import VideoLibraryService
from video_rag.storage.sqlite import VideoLibraryRepository
web = import_module("video_rag.web.app")


class FixtureTranscriber:
    def __init__(self):
        self.fail_once = set()
        self.languages = {}

    def transcribe(self, audio_path, video_id, profile, language, force):
        self.languages[video_id] = language
        if video_id in self.fail_once:
            self.fail_once.remove(video_id)
            raise RuntimeError("Временная ошибка распознавания")
        result = TranscriptionResult(
            video_id=video_id, source_path=str(audio_path), audio_path=str(audio_path),
            model_name="fixture", profile=profile, language=language or "pl",
            duration_seconds=4, segments=[
                TranscriptionSegment(id=0, start=1, end=3, text="Trasa prowadzi przez most."),
            ],
        )
        (settings.transcripts_dir / f"{video_id}__fixture__{profile}.json").write_text(
            result.model_dump_json(), encoding="utf-8",
        )
        return result


class FixtureEmbedder:
    def embed_passages(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class FixtureLLM:
    def generate(self, messages, temperature=0.2, max_tokens=1200):
        assert "на русском языке" in messages[0]["content"]
        prompt = messages[-1]["content"]
        assert "Trasa prowadzi przez most." in prompt
        if "Сформируй структурированный конспект" in prompt:
            return "Тезисы\n- Маршрут идёт через мост.\nТаймлайн\n- [00:01] Маршрут"
        return "Маршрут идёт через мост [00:01]."


@pytest.fixture
def library(tmp_path, monkeypatch):
    for name in ("videos", "audio", "transcripts", "chroma"):
        monkeypatch.setattr(settings, f"{name}_dir", tmp_path / name)
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "sqlite_path", tmp_path / "library.db")
    service = VideoLibraryService(
        retriever=DenseRetriever(embedder=FixtureEmbedder()), transcriber=FixtureTranscriber(),
    )
    monkeypatch.setattr(web, "get_library_service", lambda: service)
    monkeypatch.setattr(
        web, "get_pipeline", lambda: VideoRAGPipeline(retriever=service.retriever, llm=FixtureLLM()),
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
    assert statuses == dict(zip(video_ids, ["indexed", "failed", "indexed"]))

    original = client.get("/api/collections").json()[0]
    assert original["video_ids"] == video_ids
    assert client.post(f"/api/videos/{failed_id}/retry", json={"profile": "final"}).status_code == 202
    assert service.process_next_job()
    assert client.get(f"/api/videos/{failed_id}").json()["status"] == "indexed"
    assert client.get("/api/collections").json() == [original]

    separate = client.post("/api/videos/batch", files=[files[0]]).json()[0]["video_id"]
    assert client.get("/api/collections").json() == [original]
    manual = client.post("/api/collections", json={"title": "Ручная", "video_ids": [video_ids[0], separate]})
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
        answer = client.post("/api/chat/answer", json={
            "video_id": video_id, "question": "Где проходит маршрут?",
        }).json()
        assert answer["citations"] == ["00:01"]
        assert answer["answer_text"] == "Маршрут идёт через мост [00:01]."
        summary = client.post(f"/api/videos/{video_id}/summary").json()
        assert "Маршрут идёт через мост." in summary["summary"]
        assert client.get(f"/api/videos/{video_id}/summary").json() == summary
