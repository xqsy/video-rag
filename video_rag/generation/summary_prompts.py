from __future__ import annotations

import re
from collections.abc import Sequence

from video_rag.generation.prompts import DATA_RULE, format_timestamp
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


def _clean_summary_line(line: str, section_title: str) -> str:
    cleaned = line.strip()
    had_bullet = bool(re.match(r"^[-*•]\s*", cleaned))
    cleaned = re.sub(r"^[-*•]\s*", "", cleaned)
    for pattern in SUMMARY_NOISE_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    if section_title != "Таймлайн":
        cleaned = TIMECODE_RANGE_PATTERN.sub("", cleaned)
    cleaned = re.sub(r"(?<!\S)\(\s*\)", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    cleaned = cleaned.strip()
    if SUMMARY_EMPTY_VALUES.fullmatch(cleaned.rstrip(".!?")):
        return ""
    if not cleaned or re.fullmatch(r"[-—.,;:()\s]+", cleaned):
        return ""
    return f"- {cleaned}" if had_bullet else cleaned


def _summary_sections(text: str) -> dict[str, list[str]]:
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
            if (cleaned := _clean_summary_line(line, title))
        ]
        for title, lines in sections.items()
    }


def has_complete_summary(text: str) -> bool:
    sections = _summary_sections(text)
    return bool(sections["Тезисы"]) and any(
        TIMECODE_RANGE_PATTERN.search(line) and TIMECODE_RANGE_PATTERN.sub("", line).strip("- ")
        for line in sections["Таймлайн"]
    )


def has_summary_content(text: str) -> bool:
    return any(_summary_sections(text).values())


def normalize_summary_structure(text: str) -> str:
    sections = _summary_sections(text)
    if not text.strip():
        sections["Тезисы"].append("- Нет данных.")
    return "\n\n".join(
        f"## {title}\n" + ("\n".join(lines) or "- Не указано.")
        for title, lines in sections.items()
    )


SUMMARY_FORMAT = """Пиши на русском языке независимо от языка записи. Переводи смысл терминов
по-русски. Не дублируй перевод на языке исходника в скобках. Сохраняй точное написание
кода, обозначений и названий, если оно достоверно известно. Для каждого имени используй
один вариант по всему конспекту. При ошибках распознавания сверяй написание с названием
видео. Если имя или название нельзя установить, опиши роль или назначение без догадок.
Сразу начни с первого заголовка. Верни три раздела Markdown с краткими пунктами.

## Тезисы
Раскрой ключевые идеи, аргументы, причины, результаты и существенные числа.
Отбери до 8 основных тезисов, для короткой записи достаточно одного или двух.
Каждый пункт — одна законченная мысль в одном-двух предложениях.

## Решения
Включай только явно принятые решения, договорённости и согласованные действия.
Сохраняй названные сроки и ответственных. Не выдавай предложения за принятые решения.

## Таймлайн
Расположи ключевые эпизоды по времени. Каждый пункт начинай с исходного таймкода
[mm:ss] или [hh:mm:ss]. Сохраняй связь иллюстраций с соответствующими эпизодами.
В других разделах время не ставь. Обязательно включи в таймлайн хотя бы один эпизод
с таймкодом, если есть тезисы. Охвати запись от начала до последней существенной темы.

Для пустого раздела напиши «- Не указано.». Опускай неподтверждённые детали,
повторы и случайные отступления. Не добавляй комментарии о процессе и полноте данных."""


def build_summary_messages(context: str) -> list[dict[str, str]]:
    task = (
        "Составь самостоятельный конспект только по материалам записи. "
        "Для лекции раскрывай понятия и объяснения, для инструкции — этапы и результат, "
        "для обсуждения — позиции и договорённости, для событийного видео — события и исход. "
        "Объединяй близкие по смыслу сведения."
    )
    return [
        {"role": "system", "content": "\n\n".join((task, DATA_RULE, SUMMARY_FORMAT))},
        {"role": "user", "content": f"Сформируй структурированный конспект.\n\n{context}"},
    ]


def build_reduce_summary_messages(partial_summaries: Sequence[str]) -> list[dict[str, str]]:
    task = (
        "Объедини промежуточные конспекты. Сохрани уникальные существенные сведения "
        "из каждой части. Объединяй смысловые повторы, сохраняя различающиеся детали. "
        "Различай самостоятельные эпизоды. Отрази изменение выводов и окончательный итог. "
        "Отсортируй таймлайн, убери дубли эпизодов и не создавай новых таймкодов."
    )
    return [
        {"role": "system", "content": "\n\n".join((task, DATA_RULE, SUMMARY_FORMAT))},
        {
            "role": "user",
            "content": "Собери финальный конспект.\n\n" + "\n\n---\n\n".join(partial_summaries),
        },
    ]
