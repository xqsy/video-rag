from unittest.mock import Mock

import pytest

from video_rag.config import settings
from video_rag.pipeline import VideoRAGPipeline
from video_rag.schemas import Chunk, RetrievalResult


class FakeStore:
    def list_chunks(self, video_id: str):
        return [
            Chunk(chunk_id="c1", video_id=video_id, start=0.0, end=10.0, text="Intro"),
            Chunk(chunk_id="c2", video_id=video_id, start=10.0, end=20.0, text="Budget"),
            Chunk(chunk_id="c3", video_id=video_id, start=20.0, end=30.0, text="Decision"),
        ]


class FakeRetriever:
    def __init__(self) -> None:
        self.store = FakeStore()
        self.last_question = None

    def retrieve(self, question: str, video_id: str | None = None, top_k: int | None = None):
        self.last_question = question
        return [
            RetrievalResult(
                chunk=Chunk(
                    chunk_id="c2",
                    video_id=video_id or "video-1",
                    start=10.0,
                    end=20.0,
                    text="Budget discussion fragment",
                ),
                score=0.95,
                rank=1,
            )
        ]


class FakeLLM:
    def __init__(self) -> None:
        self.calls = []

    def generate(
        self, messages, temperature: float = 0.2, max_tokens: int = 700, *,
        reasoning_effort=None, require_complete=False,
    ):
        self.calls.append({
            "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
        })
        prompt = messages[-1]["content"]
        if "Сформируй структурированный конспект" in prompt:
            return "Тезисы\n- Итог\nТаймлайн\n- [00:10-00:20] Эпизод"
        if "Собери финальный конспект" in prompt:
            return "Тезисы\n- Финальный итог\nТаймлайн\n- [00:10-00:20] Эпизод"
        return "Бюджет обсуждался в середине записи [S1]."


def test_pipeline_answer_returns_verified_citations() -> None:
    pipeline = VideoRAGPipeline(retriever=FakeRetriever(), llm=FakeLLM())
    answer = pipeline.answer("Когда обсуждали бюджет?", "video-1")

    assert answer.video_id == "video-1"
    assert answer.citations == ["00:10"]
    assert "[00:10]" in answer.answer_text


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Где объясняется формула?", "low"),
        ("Как называется метод?", "low"),
        ("Почему выбрали этот метод?", "high"),
        ("Чем эти подходы отличаются друг от друга?", "high"),
    ],
)
def test_pipeline_selects_reasoning_for_chat(question, expected) -> None:
    llm = FakeLLM()
    VideoRAGPipeline(retriever=FakeRetriever(), llm=llm).answer(question, "video-1")

    [call] = llm.calls
    assert call["reasoning_effort"] == expected
    assert call["max_tokens"] == settings.answer_max_tokens


def test_pipeline_answer_uses_history_in_retrieval_query() -> None:
    retriever = FakeRetriever()
    pipeline = VideoRAGPipeline(retriever=retriever, llm=FakeLLM())
    pipeline.answer(
        "А что решили потом?",
        "video-1",
        history=[("Когда обсуждали бюджет?", "Бюджет обсуждался [00:12].")],
    )

    assert retriever.last_question is not None
    assert "Текущий вопрос: А что решили потом?" in retriever.last_question
    assert "Пользователь: Когда обсуждали бюджет?" in retriever.last_question


def test_pipeline_summarize_uses_full_video_chunks() -> None:
    llm = FakeLLM()
    pipeline = VideoRAGPipeline(retriever=FakeRetriever(), llm=llm)
    summary = pipeline.summarize("video-1")

    assert "## Тезисы" in summary
    assert "## Решения" in summary
    assert "## Таймлайн" in summary
    assert "## Тезисы\n- Итог" in summary
    assert "[00:10-00:20]" in summary
    assert [call["reasoning_effort"] for call in llm.calls] == ["none"]


def test_pipeline_uses_reasoning_only_to_merge_partial_summaries(monkeypatch) -> None:
    monkeypatch.setattr(settings, "summary_group_size", 1)
    llm = FakeLLM()
    summary = VideoRAGPipeline(retriever=FakeRetriever(), llm=llm).summarize("video-1")

    assert "Финальный итог" in summary
    assert [call["reasoning_effort"] for call in llm.calls] == ["none", "none", "none", "low"]


def test_pipeline_recovers_from_empty_group_and_empty_merge(monkeypatch) -> None:
    monkeypatch.setattr(settings, "summary_group_size", 2)
    llm = Mock()
    llm.generate.side_effect = [
        "## Тезисы\n- Не указано.\n## Таймлайн\n- Не указано.",
        "## Тезисы\n- Первый тезис.\n## Таймлайн\n- [00:01] Вступление.",
        "## Тезисы\n- Второй тезис.\n## Таймлайн\n- [00:20] Итог.",
        "## Тезисы\n- Содержательных тезисов не зафиксировано.\n"
        "## Решения\n- Содержательных решений не зафиксировано.\n"
        "## Таймлайн\n- Содержательных отметок по времени не зафиксировано.",
    ]

    summary = VideoRAGPipeline(retriever=FakeRetriever(), llm=llm).summarize("video-1")

    assert summary == (
        "## Тезисы\n- Первый тезис.\n- Второй тезис.\n\n"
        "## Решения\n- Не указано.\n\n"
        "## Таймлайн\n- [00:01] Вступление.\n- [00:20] Итог."
    )
    first, retry, second, merge = [call.kwargs for call in llm.generate.call_args_list]
    assert "Intro" in first["messages"][-1]["content"]
    assert "Intro" in retry["messages"][-1]["content"]
    assert retry["reasoning_effort"] == "none"
    assert "Decision" in second["messages"][-1]["content"]
    assert merge["reasoning_effort"] == "low"


def test_single_chat_preserves_quotes_and_links_only_real_sources() -> None:
    llm = Mock()
    llm.generate.return_value = '«Around the World», «Mention @user» [S1]. [S999] [00:12]'
    answer = VideoRAGPipeline(retriever=FakeRetriever(), llm=llm).answer("Что сказано?", "v")
    assert answer.answer_text == '«Around the World», «Mention @user» [00:10].'
    assert answer.citations == ["00:10"]
    assert "[S1] Фрагмент" in llm.generate.call_args.kwargs["messages"][1]["content"]


def test_summary_retries_missing_timeline_and_keeps_complete_parts_on_cutoff(monkeypatch):
    from video_rag.generation.llm import IncompleteModelResponse

    monkeypatch.setattr(settings, "summary_group_size", 2)
    llm = Mock()
    llm.generate.side_effect = [
        "## Тезисы\n- Фраза оборвалась на",
        "## Тезисы\n- Начало.\n## Таймлайн\n- [00:00] Введение.",
        "## Тезисы\n- Вывод.\n## Таймлайн\n- [00:20] Итог.",
        IncompleteModelResponse(),
    ]
    summary = VideoRAGPipeline(retriever=FakeRetriever(), llm=llm).summarize("v")
    assert "оборвалась" not in summary
    assert "[00:00]" in summary and "[00:20]" in summary
    assert all(call.kwargs["require_complete"] for call in llm.generate.call_args_list)
