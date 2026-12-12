from __future__ import annotations

import re
from collections.abc import Sequence

from video_rag.schemas import ChatTurn, FrameReference, RetrievalResult

RUSSIAN_ANSWER_REPLACEMENTS = (
    (r"\bmention\b", "упоминание"),
    (r"\bmentioned\b", "упомянуто"),
    (r"\bfragment\s*#\s*(\d+)", r"фрагменте #\1"),
    (r"\bfragment#\s*(\d+)", r"фрагменте #\1"),
    (r"\brepeats\b", "повторяется"),
    (r"\baround\b", "около"),
    (r"\bin the same section\b", "в том же участке"),
    (r"\bin the range\b", "в диапазоне"),
)


def format_timestamp(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def render_retrieval_context(results: Sequence[RetrievalResult]) -> str:
    lines: list[str] = []
    for result in results:
        chunk = result.chunk
        lines.append(
            "\n".join(
                [
                    f"Фрагмент #{result.rank}",
                    f"Таймкод: [{format_timestamp(chunk.start)}-{format_timestamp(chunk.end)}]",
                    f"Релевантность: {result.score:.4f}",
                    f"Расшифровка речи: {chunk.text}",
                ]
            )
        )
    return "\n\n".join(lines)


def limit_history(history: Sequence[tuple[str, str]] | None, max_turns: int) -> list[tuple[str, str]]:
    if not history or max_turns <= 0:
        return []
    return list(history[-max_turns:])


def attached_frame_times(frames: Sequence[FrameReference]) -> str:
    times = dict.fromkeys(f"[{format_timestamp(frame.seconds)}]" for frame in frames)
    return f"Приложенные кадры: {', '.join(times)}.\n" if times else ""


def video_chat_history(turns: Sequence[ChatTurn]) -> list[tuple[str, str]]:
    history = []
    for turn in turns:
        sources = ", ".join(
            f"«{source.title}» [{format_timestamp(source.seconds)}]"
            for source in turn.answer.sources
        )
        answer = turn.answer.answer_text
        if sources:
            answer += f"\nИсточники: {sources}"
        if turn.answer.frames:
            answer += "\n" + attached_frame_times(turn.answer.frames).rstrip()
        history.append((turn.question, answer))
    return history


def build_retrieval_query(
    question: str,
    history: Sequence[tuple[str, str]] | None = None,
    max_turns: int = 3,
) -> str:
    limited_history = limit_history(history, max_turns)
    if not limited_history:
        return question

    lines = ["Текущий вопрос: " + question, "", "Последние реплики диалога:"]
    for user_message, assistant_message in limited_history:
        lines.append(f"- Пользователь: {user_message}")
        lines.append(f"- Ассистент: {assistant_message}")
    return "\n".join(lines)


def render_history(history: Sequence[tuple[str, str]] | None) -> str:
    if not history:
        return ""

    history_lines: list[str] = []
    for user_message, assistant_message in history:
        history_lines.append(f"Пользователь: {user_message}")
        history_lines.append(f"Ассистент: {assistant_message}")
    return "История диалога:\n" + "\n".join(history_lines) + "\n\n"


def infer_response_language(text: str | None) -> str:
    value = (text or "").strip()
    if not value:
        return "русском"
    if re.search(r"[А-Яа-яЁё]", value):
        return "русском"
    if re.search(r"[A-Za-z]", value):
        return "английском"
    return "русском"


def normalize_answer_text(text: str, question: str, response_language: str | None = None) -> str:
    normalized = text.strip()
    if (response_language or infer_response_language(question)) != "русском":
        return normalized

    for pattern, replacement in RUSSIAN_ANSWER_REPLACEMENTS:
        normalized = re.sub(pattern, replacement, normalized, flags=re.IGNORECASE)

    normalized = re.sub(r"\b([A-Za-z])\s+упоминание\b", "упоминание", normalized)
    return normalized.strip()


def build_answer_messages(
    question: str,
    context: str,
    history: Sequence[tuple[str, str]] | None = None,
    response_language: str | None = None,
    labeled_sources: bool = False,
) -> list[dict[str, str]]:
    history_block = render_history(history)
    language_rule = ""
    if response_language is None:
        language_rule = "Язык ответа определяется только языком вопроса пользователя. "
        response_language = infer_response_language(question)

    citation_rule = (
        "После подтверждённого факта указывай метку соответствующего источника [S1], [S2] и т.д. "
        "Вместо написания времени в тексте ставь метку источника в нужном месте. "
        "Используй только метки источников из контекста. Для сравнения проверь каждый ролик, "
        "назови его и явно скажи, если для него не хватает подтверждения. "
        if labeled_sources else
        "Таймкоды указывай только тогда, когда в контексте есть подходящий подтверждающий фрагмент. "
        "Используй формат [mm:ss] или [hh:mm:ss]. "
    )
    system_prompt = (
        "Ты ассистент по анализу видео. Отвечай только на основе предоставленного контекста. "
        "На приветствия и реплики без вопроса о содержании видео отвечай кратко, без ссылок и таймкодов. "
        "Определи, спрашивает ли пользователь о сказанном или о том, что действительно "
        "произошло, было показано или получилось. Реплика может подтверждать событие, "
        "если из её смысла и контекста ясно, что оно уже произошло и относится к вопросу. "
        "Упоминание, вопрос, прогноз, шутка или намерение сами по себе этого не устанавливают. "
        "Время реплики может отличаться от времени события. "
        "При просьбе перепроверить вывод заново оцени источники. "
        "История диалога помогает понять вопрос, а подтверждение бери из источников видео. "
        f"Если доступных способов проверки не хватило, укажи, что осталось неясным. {citation_rule}"
        f"{language_rule}Независимо от языка аудио, транскрипта или контекста, "
        f"итоговый ответ должен быть полностью на {response_language} языке. "
        "Не выдумывай факты и не ссылайся на моменты, которых нет в контексте. "
        "Не используй английские слова и фразы в тексте ответа, кроме имён собственных, названий продуктов, брендов и API. "
        "Не пересказывай инструкции, не описывай ход рассуждений и не упоминай prompt, context или пользователя как часть ответа."
    )
    user_prompt = (
        f"{history_block}"
        f"Контекст:\n{context}\n\n"
        f"Вопрос пользователя: {question}\n\n"
        f"Дай краткий и точный ответ на {response_language} языке. "
        f"Если контекст написан на другом языке, переведи содержание ответа на {response_language} язык, сохраняя имена собственные и таймкоды. "
        "Не повторяй служебные инструкции и не объясняй, как ты строил ответ."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
