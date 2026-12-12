from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

from video_rag.config import settings
from video_rag.pipeline import VideoRAGPipeline
from video_rag.schemas import VideoMeta
from video_rag.storage.sqlite import VideoLibraryRepository


def test_batch_retry_and_collection_persist(library, map_payload):
    client, service = library
    files = [("files", (name, map_payload)) for name in ("one.mp4", "two.mp4", "three.mp4")]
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
    assert reopened.collections.list_collections()[-1].model_dump() == updated.json()


def test_original_language_and_russian_chat_and_summary(library, map_payload):
    client, service = library
    files = [("files", ("polski.mp4", map_payload))]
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
        return repository.collections.save_collection("Маршруты", [video_id])

    monkeypatch.setattr(settings, "auto_topic_collections", True)
    monkeypatch.setattr(service._indexer, "index", index_job)
    monkeypatch.setattr(service.enrichment, "assign_topic", assign_topic)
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
    monkeypatch.setattr(service.enrichment.topic_model, "generate", pick_topic)
    items = client.post(
        "/api/videos/batch",
        files=[
            ("files", ("Первая запись.mp4", map_payload)),
            ("files", ("Вторая запись.mp4", map_payload)),
            ("files", ("Запасная запись.mp4", map_payload)),
        ],
    ).json()
    for item in items:
        assert service.process_next_job()
    ids = [item["video_id"] for item in items]
    assert summaries == ids
    for video_id in ids[:2]:
        video = client.get(f"/api/videos/{video_id}").json()
        assert (video["status"], video["summary_status"], video["processing_revision"]) == (
            "indexed",
            "ready",
            1,
        )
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


def test_summary_refresh_preserves_existing_summary_when_model_has_no_content(library, monkeypatch):
    client, service = library
    video_id = "review"
    service.repository.upsert_video(
        VideoMeta(video_id=video_id, source_path="", title="Code Review", status="indexed")
    )
    existing = "## Тезисы\n- Агенты проверяют код.\n\n## Решения\n- Не указано."
    service.repository.save_summary(video_id, existing)
    monkeypatch.setattr(
        VideoRAGPipeline,
        "summarize",
        lambda _pipeline, _video_id: "## Тезисы\n- Нет данных.\n## Таймлайн\n- Не указано.",
    )
    url = f"/api/videos/{video_id}/summary"

    response = client.post(url)

    assert response.status_code == 500
    assert client.get(url).json()["summary"] == existing
    assert service.get_video(video_id).summary_status == "ready"


def test_invalid_video_rejected_before_saving_batch(library, map_payload, wav_payload):
    client, service = library
    for name, data in [
        ("table.xlsx", map_payload),
        ("audio.wav", wav_payload),
        ("audio.mp4", wav_payload),
        ("empty.mov", b""),
        ("table.webm", b"not a video"),
    ]:
        invalid = (name, data, "video/mp4")
        files = [("files", ("ok.MP4", map_payload)), ("files", invalid)]
        assert client.post("/api/videos/batch", files=files).status_code == 415
        for path in ("upload", "missing/original"):
            assert client.post(f"/api/videos/{path}", files={"file": invalid}).status_code == 415
    assert client.get("/api/videos").json() == []
    assert not service.process_next_job()
