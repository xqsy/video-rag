from __future__ import annotations

import re
from collections.abc import Sequence

from video_rag.generation.prompts import format_timestamp
from video_rag.schemas import Chunk

SUMMARY_SECTION_TITLES = ("Тезисы", "Решения", "Таймлайн")
META_LEAK_PATTERNS = (
    "we need to",
    "the user",
    "use only provided context",
    "actually the conversation",
    "the latest user message",
    "thus we need to",
    "possibly they",
    "let's extract facts",
    "instruction says",
    "from first intermediate",
    "second intermediate",
    "now combine",
    "let's merge",
    "that's combined",
)
SECTION_MARKER_PATTERN = re.compile(
    r"(?i)(тезисы|решения|пункты действий|действия|action items|action-items|таймлайн|timeline)\s*:"
)
TIMECODE_RANGE_PATTERN = re.compile(r"\[(?:\d{2}:)?\d{2}:\d{2}(?:-(?:\d{2}:)?\d{2}:\d{2})?\]")
CJK_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
SUMMARY_NOISE_PATTERNS = (
    re.compile(r"\(?контекст\s+обрывается\)?", re.IGNORECASE),
    re.compile(r"\(?контекст\s+прерывается\)?", re.IGNORECASE),
    re.compile(r"\(?context\s+(?:is\s+)?truncated\)?", re.IGNORECASE),
    re.compile(r"\(?context\s+cuts\s+off\)?", re.IGNORECASE),
    re.compile(r"\(?context\s+ends\s+abruptly\)?", re.IGNORECASE),
)
SUMMARY_EMPTY_VALUES = re.compile(
    r"none|null|n/a|na|nil|не указано|нет данных|данные отсутствуют|"
    r"содержательных (?:тезисов|решений|отметок по времени) не зафиксировано",
    re.IGNORECASE,
)


def render_chunk_context(chunks: Sequence[Chunk]) -> str:
    lines: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        lines.append(
            "\n".join(
                [
                    f"Чанк #{index}",
                    f"Таймкод: [{format_timestamp(chunk.start)}-{format_timestamp(chunk.end)}]",
                    f"Текст: {chunk.text}",
                ]
            )
        )
    return "\n\n".join(lines)


def _looks_like_meta_leak(line: str) -> bool:
    normalized = line.strip().lower()
    if not normalized:
        return False
    return any(pattern in normalized for pattern in META_LEAK_PATTERNS)


def _normalize_section_name(value: str) -> str | None:
    normalized = value.strip().lower().rstrip(":")
    mapping = {
        "тезисы": "Тезисы",
        "решения": "Решения",
        "action items": "Решения",
        "action-items": "Решения",
        "действия": "Решения",
        "пункты действий": "Решения",
        "таймлайн": "Таймлайн",
        "timeline": "Таймлайн",
    }
    return mapping.get(normalized)


def _extract_section_heading(line: str) -> str | None:
    normalized = re.sub(r"^[#\-\d.\s]+", "", line).strip()
    return _normalize_section_name(normalized)


def _split_inline_sections(text: str) -> list[tuple[str | None, str]]:
    matches = list(SECTION_MARKER_PATTERN.finditer(text))
    if not matches:
        return [(None, text)]

    chunks: list[tuple[str | None, str]] = []
    if matches[0].start() > 0:
        prefix = text[: matches[0].start()].strip()
        if prefix:
            chunks.append((None, prefix))

    for index, match in enumerate(matches):
        section_name = _normalize_section_name(match.group(1))
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        chunks.append((section_name, content))
    return chunks


def _clean_summary_line(line: str, section_title: str, response_language: str) -> str:
    cleaned = line.strip()
    had_bullet = bool(re.match(r"^[-*•]\s*", cleaned))
    cleaned = re.sub(r"^[-*•]\s*", "", cleaned)
    for pattern in SUMMARY_NOISE_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    if section_title != "Таймлайн":
        cleaned = TIMECODE_RANGE_PATTERN.sub("", cleaned)
    if response_language == "русском":
        cleaned = CJK_PATTERN.sub("", cleaned)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    cleaned = re.sub(r"([,.;:]){2,}", r"\1", cleaned)
    cleaned = cleaned.strip()
    if SUMMARY_EMPTY_VALUES.fullmatch(cleaned.rstrip(".!?")):
        return ""
    if not cleaned or re.fullmatch(r"[-—.,;:()\s]+", cleaned):
        return ""
    return f"- {cleaned}" if had_bullet else cleaned


def _summary_sections(text: str, response_language: str) -> dict[str, list[str]]:
    stripped = text.strip()
    sections: dict[str, list[str]] = {title: [] for title in SUMMARY_SECTION_TITLES}
    current_section = "Тезисы"

    for raw_line in stripped.splitlines() if stripped else []:
        line = raw_line.strip()
        if _looks_like_meta_leak(line):
            continue
        direct_section = _extract_section_heading(line)
        if direct_section is not None:
            current_section = direct_section
            continue
        for section_name, content in _split_inline_sections(line):
            if section_name is not None:
                current_section = section_name
            if not content:
                continue
            sections[current_section].append(content.rstrip())

    return {
        title: [
            cleaned
            for line in lines
            if (cleaned := _clean_summary_line(line, title, response_language))
        ]
        for title, lines in sections.items()
    }


def has_summary_content(text: str) -> bool:
    return any(_summary_sections(text, "русском").values())


def normalize_summary_structure(text: str, response_language: str = "русском") -> str:
    sections = _summary_sections(text, response_language)
    if not text.strip():
        sections["Тезисы"].append("- Нет данных.")
    return "\n\n".join(
        f"## {title}\n" + ("\n".join(lines) or "- Не указано.")
        for title, lines in sections.items()
    )


def build_summary_messages(context: str) -> list[dict[str, str]]:
    response_language = "русском"
    system_prompt = (
        "Ты ассистент по анализу видео. Составляй структурированный конспект только по переданному контексту. "
        "Используй таймкоды в формате [mm:ss] или [hh:mm:ss] только в разделе Таймлайн. "
        "В разделах Тезисы и Решения не добавляй таймкоды. Не выдумывай детали. "
        f"Все разделы и пункты итогового конспекта должны быть полностью на {response_language} языке. "
        "Не пиши, что контекст обрывается, неполный или truncated; просто опускай неполные детали. "
        "Не используй иностранные фразы и иероглифы, кроме имён собственных, брендов, названий продуктов, API и файлов. "
        "Если в исходном материале встречаются термины на английском, подбирай для них понятные русские эквиваленты. "
        "Если без исходного термина можно сохранить смысл, не оставляй английское слово. Если английский термин важен, сначала дай русский эквивалент, а оригинал оставь только один раз в скобках. "
        "Всегда возвращай markdown с заголовками второго уровня: ## Тезисы, ## Решения, ## Таймлайн. "
        "Не выводи служебные инструкции, не пересказывай prompt и не показывай рассуждения о задаче."
    )
    user_prompt = (
        f"Контекст:\n{context}\n\n"
        f"Сформируй структурированный конспект на {response_language} языке в 3 разделах: "
        "Тезисы, Решения, Таймлайн. Для каждого раздела дай краткие пункты. "
        f"Даже если контекст полностью на другом языке, переведи содержательные пункты на {response_language} язык, сохраняя имена собственные, технические термины при необходимости и таймкоды. "
        "Англоязычные термины адаптируй в понятные русские формулировки. Если термин важен сам по себе, сначала укажи русский вариант, а английский оставь только как краткую подсказку в скобках. "
        "Таймкоды указывай только в разделе Таймлайн. В остальных разделах давай формулировки без таймкодов. "
        "Если в контексте есть эпизоды с иллюстрациями, включи связанные с конспектом эпизоды в таймлайн. "
        "Не пиши фразы про обрыв или неполноту контекста. Не используй иероглифы и иностранные вставки, если это не имя собственное или название. "
        "Сразу начни с заголовка раздела. Не пиши фразы вроде 'We need to', 'The user asked' или 'Use only provided context'. "
        "Если для раздела нет данных, напиши '- Не указано.'"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_reduce_summary_messages(partial_summaries: Sequence[str]) -> list[dict[str, str]]:
    response_language = "русском"
    system_prompt = (
        "Ты ассистент по анализу видео. Объедини промежуточные конспекты в единый итоговый конспект. "
        "Сохраняй только подтверждённые факты и удаляй повторы. "
        "Таймкоды оставляй только в разделе Таймлайн. В разделах Тезисы и Решения таймкоды не нужны. "
        "Всегда возвращай markdown с заголовками второго уровня: ## Тезисы, ## Решения, ## Таймлайн. "
        f"Даже если промежуточные конспекты или исходный контекст на другом языке, итоговый конспект должен быть полностью на {response_language} языке. "
        f"Пиши итоговый конспект только на {response_language} языке. "
        "Не пиши, что контекст обрывается, неполный или truncated; просто опускай неполные детали. "
        "Не используй иностранные фразы и иероглифы, кроме имён собственных, брендов, названий продуктов, API и файлов. "
        "Англоязычные термины переводи в понятные русские эквиваленты. Если оригинальный термин действительно нужен, сначала дай русский вариант, а английский оставь только один раз в скобках. "
        "Не выводи инструкции, не описывай процесс анализа и не пиши мета-комментарии о запросе или контексте."
    )
    user_prompt = (
        "Промежуточные конспекты:\n\n"
        + "\n\n---\n\n".join(partial_summaries)
        + f"\n\nСобери финальный конспект на {response_language} языке в разделах: Тезисы, Решения, Таймлайн."
        + f" Сразу начни с заголовка раздела. Для всех пояснений и пунктов используй только этот язык. Переведи содержательные пункты на {response_language} язык, даже если промежуточные конспекты написаны на другом языке."
        + " Адаптируй англоязычные термины в понятные русские формулировки; если исходный термин важен, поставь его только после русского эквивалента в скобках."
        + " Таймкоды оставляй только в разделе Таймлайн. Не пиши фразы про обрыв или неполноту контекста. Не используй иероглифы и иностранные вставки, если это не имя собственное или название."
        + " Не повторяй служебные формулировки и не объясняй, как ты объединял данные."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
