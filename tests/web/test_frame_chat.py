from pathlib import Path
from types import SimpleNamespace

import pytest

from video_rag.config import settings
from video_rag.generation.llm import OpenRouterLLM
from video_rag.ingest.youtube import YouTubeImportError
from video_rag.pipeline import VideoRAGPipeline
from video_rag.web import dependencies


@pytest.mark.parametrize("vision_model", [None, "fixture-vision"])
def test_visual_chat_routes_speech_images_and_follow_up(
    library, map_payload, monkeypatch, vision_model
):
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
    monkeypatch.setattr(dependencies, "get_pipeline", lambda: pipeline)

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
    assert all(item["text"].startswith("[S") for item in parts[1::2])
    assert [item["text"].split(" ", 1)[1] for item in parts[1::2]] == [
        "Кадр [00:01]",
        "Кадр [00:04]",
        "Кадр [00:06]",
    ]
    for frame in follow_up["frames"]:
        assert client.get(f"/api/videos/{video_id}/frames/{frame['frame_id']}").status_code == 200

    scoped = client.post(
        "/api/chat/answer",
        json={"video_ids": [video_id], "question": question},
    )
    assert scoped.status_code == 200
    [frame] = scoped.json()["frames"]
    assert frame["seconds"] == 1.7
    assert "[[КАДР" not in scoped.json()["answer_text"]


def test_chat_reads_youtube_frames_on_request_without_automatic_citations(
    library,
    map_payload,
    map_stream,
    monkeypatch,
):
    client, service = library
    source_id = client.post(
        "/api/videos/batch", files=[("files", ("screen.mp4", map_payload))]
    ).json()[0]["video_id"]
    assert service.process_next_job()
    video = service.get_video(source_id)
    service.repository.upsert_video(
        video.model_copy(
            update={
                "source_path": "",
                "youtube_id": "abcdefghijk",
                "duration_seconds": 8,
            }
        )
    )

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
                "id": "abcdefghijk",
                "title": "screen",
                "duration": 8,
                "extractor": "youtube",
                "webpage_url": url,
                "formats": [
                    {
                        "format_id": "fixture",
                        "url": map_stream,
                        "protocol": "http",
                        "ext": "mp4",
                        "vcodec": "avc1",
                        "acodec": "none",
                        "height": 180,
                    }
                ],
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
            assert images and all(
                item["image_url"]["url"].startswith("data:image/jpeg;base64,/9j/")
                for item in images
            )
            return "Переписанный текст."

    pipeline = VideoRAGPipeline(llm=ScreenLLM(), library=service)
    monkeypatch.setattr(dependencies, "get_pipeline", lambda: pipeline)

    def ask(question, history=()):
        response = client.post(
            "/api/chat/answer",
            json={
                "video_id": source_id,
                "question": question,
                "history": history,
            },
        )
        assert response.status_code == 200
        return response.json()

    greeting = ask("привет")
    assert not greeting["citations"] and not greeting["frames"] and not lookups
    question = "Можешь отправить код, который получился в конце урока?"
    final = ask(question)
    assert [frame["seconds"] for frame in final["frames"]] == [0, 4, 6]
    assert not final["citations"]
    retry = ask(
        "А ты можешь прочитать их с кадров?", [{"question": question, "answer": "Проверь [00:01]."}]
    )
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

    cached = ask(
        "проверь по картинкек",
        [{"question": "Что показано?", "answer": "Это видно в [00:01]."}],
    )
    assert cached["answer_text"] == "Переписанный текст."
    assert len(cached["frames"]) == 3
    assert len(lookups) == 1 and len(downloads) == 3


@pytest.mark.parametrize(
    ("question", "follow_up_question"),
    [
        (
            "А у нас есть видео про доту? Какие там герои у предметов в конце игры",
            "Ну вот у самого курседа какие предметы были",
        ),
        ("Какие узоры были на ткани в конце урока?", "А на левом краю какие были?"),
        ("Какая форма у кристалла в конце опыта?", "А какая у второго образца?"),
    ],
)
def test_final_state_checks_frames_without_explicit_request(
    library, map_payload, monkeypatch, question, follow_up_question
):
    from video_rag.schemas import EMPTY_FRAME_ANSWER, Answer

    client, service = library
    video_id = client.post(
        "/api/videos/batch", files=[("files", ("match.mp4", map_payload))]
    ).json()[0]["video_id"]
    assert service.process_next_job()
    efforts = []

    def complete(*, messages, reasoning_effort, **kwargs):
        parts = messages[-1]["content"]
        if isinstance(parts, str):
            assert "[[ФИНАЛ S1]]" in messages[0]["content"]
            message = SimpleNamespace(content="[[ФИНАЛ S1]]")
            return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=message)])
        assert any(part["type"] == "image_url" for part in parts)
        efforts.append(reasoning_effort)
        message = SimpleNamespace(content=None)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="length", message=message)])

    llm = OpenRouterLLM(api_key="test-key")
    monkeypatch.setattr(llm, "_create_completion", complete)
    pipeline = VideoRAGPipeline(llm=llm, library=service)
    video = service.get_video(video_id)
    answer = pipeline.answer_scope(question, [video], library_search=True)
    assert efforts == ["high", "low"]
    assert answer.answer_text == EMPTY_FRAME_ANSWER
    assert [frame.seconds for frame in answer.frames] == [0, 2, 3]
    saved = Answer.model_validate(dict(answer.model_dump(), answer_text="None", cited_text="None"))
    assert saved.answer_text == EMPTY_FRAME_ANSWER and saved.cited_text is None
    follow_up = pipeline.answer_scope(
        follow_up_question, [video],
        history=[(question, "В речи нет сведений.")], library_search=True,
    )
    assert follow_up.frames == answer.frames
    assert efforts == ["high", "low"] * 2


def test_visible_state_routing_respects_speech_and_time():
    from video_rag.generation.vision import direct_visual_request

    previous = "Какие были предметы в конце игры?"
    assert direct_visual_request("Какие предметы упомянули в конце?", previous) is None
    assert direct_visual_request("А в начале какие предметы?", previous) is None
    assert direct_visual_request("Какая музыка звучит в конце?", "") is None


def test_final_frame_marker_for_single_video():
    from video_rag.generation.vision import parse_visual_request

    assert parse_visual_request("[[ФИНАЛ]]") == (True, None, "", True)
    assert parse_visual_request("[[СЕРИЯ 01:15]]") == (True, 75.0, "", False)
