from pathlib import Path

import pytest

from video_rag.config import settings


def test_frame_description_is_searchable_and_replaced(library, map_payload, monkeypatch):
    client, service = library
    service.transcriber.text = "Посмотрите на карту."
    captions = iter(["Красная линия обозначает улицу Лесная.", "Улица Лесная выделена красным."])
    monkeypatch.setattr(settings, "openrouter_vision_model", "fixture-vision")

    def describe(messages, model, max_tokens, reasoning_effort):
        assert reasoning_effort == "none"
        assert model == "fixture-vision"
        image = messages[-1]["content"][1]["image_url"]["url"]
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
