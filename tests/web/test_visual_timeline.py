import pytest

from video_rag.ingest.youtube import YouTubeImportError
from video_rag.pipeline import VideoRAGPipeline
from video_rag.schemas import VideoMeta
from video_rag.web import dependencies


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
            assert [s.split(" ", 1)[1] for s in shots] == ["Кадр [00:01]", "Кадр [00:06]"]
            return f"На новом кадре виден редактор {shots[-1].split()[0]}."

    llm = VisualSearchLLM()
    pipeline = VideoRAGPipeline(llm=llm, library=service)
    monkeypatch.setattr(dependencies, "get_pipeline", lambda: pipeline)
    question = "Есть ли в записи фрагмент с исходниками симуляции?"
    single = client.post(
        "/api/chat/answer", json={"video_id": videos["water.mp4"], "question": question}
    )
    assert single.status_code == 200
    [frame] = single.json()["frames"]
    assert (frame["seconds"], frame["video_id"]) == (6, videos["water.mp4"])
    assert single.json()["citations"] == ["00:06"]
    assert llm.single_attempts == 3

    chat_id = client.post("/api/library/chats", json={"title": "Симуляции"}).json()["chat_id"]
    turn = client.post(
        f"/api/library/chats/{chat_id}/turns",
        json={
            "question": question,
            "request_id": "8" * 32,
        },
    )
    assert turn.status_code == 200
    answer = turn.json()["answer"]
    assert answer["answer_text"] == "На новом кадре виден редактор."
    [frame] = answer["frames"]
    [source] = answer["sources"]
    assert (frame["seconds"], frame["video_id"]) == (7, videos["rope.mp4"])
    assert source["frame_id"] == frame["frame_id"]

    follow_up = client.post(
        f"/api/library/chats/{chat_id}/turns",
        json={
            "question": "А что показали после этого?",
            "request_id": "9" * 32,
        },
    )
    assert follow_up.status_code == 200
    [next_frame] = follow_up.json()["answer"]["frames"]
    assert (next_frame["seconds"], next_frame["video_id"]) == (7.8, videos["rope.mp4"])


@pytest.mark.parametrize(
    "question",
    ["Удалось ли закончить работу?", "проверь по картинкек"],
)
def test_checks_frames_without_text_matches(library, map_payload, monkeypatch, question):
    client, service = library
    [upload] = client.post("/api/videos/batch", files=[("files", ("work.mp4", map_payload))]).json()
    assert service.process_next_job()
    video_id = upload["video_id"]
    monkeypatch.setattr(service.retriever, "retrieve_scope", lambda *args, **kwargs: ([], []))

    class FrameLLM:
        def generate(self, messages, **kwargs):
            content = messages[-1]["content"]
            if isinstance(content, str):
                if question == "проверь по картинкек":
                    return "Для проверки недостаточно текста."
                return "[[КАДР]]"
            assert any(part["type"] == "image_url" for part in content)
            return "На кадре видна красная полоса."

    pipeline = VideoRAGPipeline(llm=FrameLLM(), library=service)
    monkeypatch.setattr(dependencies, "get_pipeline", lambda: pipeline)
    for scope in ({"video_id": video_id}, {"video_ids": [video_id]}):
        response = client.post("/api/chat/answer", json={**scope, "question": question})
        assert response.status_code == 200
        answer = response.json()
        assert answer["answer_text"] == "На кадре видна красная полоса."
        assert answer["frames"][0]["video_id"] == video_id


def test_what_is_shown_triggers_frame_search_even_without_routing_marker(
    library, map_payload, monkeypatch
):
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
    monkeypatch.setattr(dependencies, "get_pipeline", lambda: pipeline)
    question = "а в видео показывается код физики веревки? если да то можешь отправить его в чат"
    single = client.post("/api/chat/answer", json={"video_id": video_id, "question": question})
    assert single.status_code == 200
    assert single.json()["answer_text"] == "На кадре виден редактор кода."
    assert [frame["seconds"] for frame in single.json()["frames"]] == [7]

    chat_id = client.post("/api/library/chats", json={"title": "Симуляции"}).json()["chat_id"]
    turn = client.post(
        f"/api/library/chats/{chat_id}/turns",
        json={
            "question": question,
            "request_id": "a" * 32,
        },
    )
    assert turn.status_code == 200
    answer = turn.json()["answer"]
    assert answer["answer_text"] == "На кадре виден редактор кода."
    assert [frame["seconds"] for frame in answer["frames"]] == [7]

    service.repository.upsert_video(
        video.model_copy(
            update={
                "title": "Торговые стратегии",
                "duration_seconds": 8,
            }
        )
    )
    service.repository.upsert_video(
        VideoMeta(
            video_id="other",
            source_path="",
            title="Другое видео",
            status="indexed",
        )
    )
    chat_id = client.post("/api/library/chats", json={}).json()["chat_id"]
    url = f"/api/library/chats/{chat_id}/turns"
    response = client.post(
        url,
        json={
            "question": "Был ли код в видео про торговые стратегии?",
            "request_id": "b" * 32,
        },
    )
    assert response.status_code == 200
    previous = response.json()["answer"]
    assert not previous["sources"] and not previous["frames"]
    assert previous["video_id"] == video_id

    follow_up = client.post(
        url,
        json={
            "question": "а может в этом видео есть какой то документ, который диктор не озвучивает, "
            "можешь ответить в чате что в нем",
            "request_id": "c" * 32,
        },
    )
    assert follow_up.status_code == 200
    continued = follow_up.json()["answer"]
    assert continued["answer_text"] == "На кадре виден документ с таблицей."
    assert [(frame["video_id"], frame["seconds"]) for frame in continued["frames"]] == [
        (video_id, 7)
    ]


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
    monkeypatch.setattr(dependencies, "get_pipeline", lambda: pipeline)
    chat_id = client.post("/api/library/chats", json={"title": "Уроки C#"}).json()["chat_id"]
    question = "а вот у нас есть видео по обучению C#, можешь предоставить мне итоговый код уроков?"
    response = client.post(
        f"/api/library/chats/{chat_id}/turns",
        json={
            "question": question,
            "request_id": "b" * 32,
        },
    )
    assert response.status_code == 200
    answer = response.json()["answer"]
    assert {frame["video_id"] for frame in answer["frames"]} == local_ids
    assert "В расшифровках нет полного итогового кода." not in answer["answer_text"]
    assert sorted(stream_attempts) == sorted(remote_ids)
    if remote_ids:
        assert "Не удалось получить кадры с YouTube" in answer["answer_text"]
        assert all(title in answer["answer_text"] for title in remote_titles)
