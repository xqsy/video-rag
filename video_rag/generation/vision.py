from __future__ import annotations

import re
from base64 import b64encode
from collections.abc import Sequence
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING

from video_rag.generation.citations import TIMECODE, parse_timecode
from video_rag.generation.llm import Message
from video_rag.generation.prompts import DATA_RULE, format_timestamp
from video_rag.schemas import FrameReference

if TYPE_CHECKING:
    from video_rag.ingest.asr import TranscriptionSegment

VISUAL_REQUEST = re.compile(
    rf"^[ \t]*\[\[(КАДР|СЕРИЯ|ФИНАЛ)(?:[ \t]+({TIMECODE}))?\]\]",
    re.IGNORECASE | re.MULTILINE,
)
SCOPED_VISUAL_REQUEST = re.compile(
    r"^[ \t]*\[\[(КАДР|СЕРИЯ|ФИНАЛ)((?:[ \t]+S\d+)+)?\]\]",
    re.IGNORECASE | re.MULTILINE,
)
VISUAL_SEARCH_REQUEST = re.compile(
    rf"^[ \t]*\[\[ПОИСК[ \t]+(V\d+)((?:[ \t]+{TIMECODE})+)\]\]",
    re.IGNORECASE | re.MULTILINE,
)
AFTER_PHRASES = ("после этого", "затем", "дальше", "потом", "after that")
VIDEO_END = re.compile(r"\b(?:в (?:самом )?конце|под конец|в финале|at the end)\b", re.IGNORECASE)
VISUAL_SOURCE = re.compile(
    r"\b(?:с|из|по|на)\s+(?:(?:этих|этом|каком|последних|одного)\s+)?"
    r"(?:кадр\w*|экран\w*|слайд\w*|изображени\w*|картинк\w*|скриншот\w*)\b"
    r"|\b(?:посмотр(?:и(?:те)?|еть)|прочита(?:й(?:те)?|ть)|покаж(?:и(?:те)?|ет)|извле(?:ки(?:те)?|чь))"
    r"\s+(?:кадр\w*|скриншот\w*|картинк\w*|изображени\w*)\b"
    r"|\b(?:from|on) (?:the )?(?:frames?|screen|slides?|images?|screenshots?)\b",
    re.IGNORECASE,
)
VIDEO_REFERENCE = re.compile(
    r"\b(?:в|на)\s+(?:(?:этом|том|самом)\s+)?(?:видео|ролике|записи|уроке)\b"
    r"|\b(?:in|on) (?:the |this )?(?:video|clip|recording)\b",
    re.IGNORECASE,
)
DISPLAYED_CONTENT = re.compile(
    r"\b(?:показ(?:ыва|ан|ал|ат)\w*|демонстрир\w*|видно|виден|видна|видны|shown|displayed|visible)\b",
    re.IGNORECASE,
)
UNSPOKEN_CONTENT = re.compile(
    r"\bне\s+(?:озвучива|проговарива|зачитыва|произноси)\w*\b", re.IGNORECASE,
)
FINAL_RESULT = re.compile(r"\b(?:получил(?:ся|ось|ась|ись)|как выглядит|what (?:it )?looked like)\b", re.IGNORECASE)
FINAL_VISUAL_ARTIFACT = re.compile(
    r"\b(?:итогов|финальн|окончательн)\w+\s+(?:(?:вариант|верси)\w*\s+)?"
    r"(?:код|программ|скрипт|формул|черт[её]ж|таблиц|схем|диаграмм|график|слайд|макет)\w*\b"
    r"|\bfinal\s+(?:version of (?:the )?)?(?:code|program|script|formula|table|diagram|chart|slide)\b",
    re.IGNORECASE,
)
QUESTION_TIMECODE = re.compile(rf"(?<![\d:]){TIMECODE}(?![\d:])")
FRAME_WORD = re.compile(r"\b(?:кадр\w*|скриншот\w*|frames?|screenshots?)\b", re.IGNORECASE)
PREVIOUS_FRAME_REFERENCE = re.compile(
    r"\b(?:(?:тот|того|том|тому|тем|этот|этого|этом|этому|этим|предыдущ\w*|"
    r"отправлен\w*|прислан\w*|показан\w*)(?:\s+(?:тобой|вами))?\s+"
    r"(?:кадр\w*|скриншот\w*)|(?:кадр\w*|скриншот\w*)\s*,?\s+котор\w*\s+"
    r"(?:ты|вы)\s+(?:отправ\w*|присла\w*|показа\w*)|"
    r"(?:that|previous)\s+(?:frame|screenshot))\b",
    re.IGNORECASE,
)

VISUAL_ROUTING_RULE = (
    "\nПеред ответом проверь, подтверждают ли расшифровка и описания кадров сам запрошенный "
    "факт или его время с нужной точностью. Если текст неоднозначен, противоречив или неполон "
    "и изображение может помочь, запроси кадры до вывода о событии. Если пользователь прямо "
    "просит визуальную проверку, запроси кадры независимо от того, что сказано в тексте. "
    "Выбирай способ проверки по смыслу вопроса. Если ответ зависит от того, что видно, "
    "проверь изображение самостоятельно, даже когда пользователь не упоминает кадры. "
    "Учитывай, к какому моменту относится вопрос. При уточнении сохрани этот момент, "
    "если пользователь продолжает ту же тему. Не подменяй итог промежуточными сведениями. "
    "Для поиска можно выбрать фрагмент, где о событии говорят, даже если его исход ещё неясен. "
    "Если текст однозначно отвечает на вопрос и отдельной визуальной проверки не просили, "
    "отвечай по тексту. Выбирай КАДР для детали, СЕРИЯ для действия, момента изменения "
    "или проверки нескольких моментов. Если нужна серия кадров с конца записи, "
    "замени слово СЕРИЯ в маркере на ФИНАЛ. После маркера указывай только сведения, которые "
    "уже подтверждены и не зависят от визуальной проверки. Если таких сведений нет, выведи "
    "только маркер. Он запускает получение кадров автоматически."
)

SCOPED_VISUAL_ROUTING = VISUAL_ROUTING_RULE + (
    " Для конца записи используй [[ФИНАЛ S1]], где S1 указывает нужное видео. "
    "Для других моментов начни строку с [[КАДР S1]] или [[СЕРИЯ S1]], где S1 — метка "
    "рядом с нужным моментом. Для двух роликов укажи по одной метке из каждого, например "
    "[[СЕРИЯ S1 S4]]. Если в запросе рассматривается один ролик и нужный фрагмент "
    "не найден, используй [[КАДР]] или [[СЕРИЯ]] без метки."
)

VISUAL_ROUTING = VISUAL_ROUTING_RULE + (
    " Для конца записи используй [[ФИНАЛ]]. В остальных случаях начни отдельную строку "
    "с [[КАДР 00:00]] или [[СЕРИЯ 00:00]], подставив подходящий "
    "таймкод из источников. Если подходящая отметка неизвестна, используй [[КАДР]] или [[СЕРИЯ]]."
)


def image_part(path: Path) -> dict:
    data = b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def describe_frame_messages(path: Path) -> list[Message]:
    return [
        {"role": "system", "content": DATA_RULE},
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Кратко опиши видимые детали изображения по-русски для поискового индекса. "
                        "Сохрани читаемые подписи, числа и названия в оригинале. "
                        "Опиши сцену, расположение объектов и видимые действия. "
                        "Для интерфейса укажи элементы и их состояние, для слайда — заголовок "
                        "и главное содержание, для графика — оси, значения и тенденции. "
                        "Не додумывай невидимые данные."
                    ),
                },
                image_part(path),
            ],
        }
    ]


def parse_visual_request(answer: str) -> tuple[bool, float | None, str, bool] | None:
    marker = VISUAL_REQUEST.search(answer)
    if marker is None:
        return None
    timecode = marker[2]
    return (
        marker[1].upper() != "КАДР",
        parse_timecode(timecode) if timecode else None,
        (answer[:marker.start()] + answer[marker.end():]).strip(),
        marker[1].upper() == "ФИНАЛ",
    )


def parse_visual_search(answer: str) -> tuple[str, list[float], str] | None:
    marker = VISUAL_SEARCH_REQUEST.search(answer)
    if marker is None:
        return None
    timestamps = [parse_timecode(value) for value in marker[2].split()[:3]]
    return marker[1].upper(), timestamps, (answer[:marker.start()] + answer[marker.end():]).strip()


def render_visual_timeline(segments: Sequence[TranscriptionSegment]) -> str:
    lines = [f"[{format_timestamp(segment.start)}] {segment.text}" for segment in segments]
    if sum(len(line) + 1 for line in lines) > 18_000:
        stride = max(1, ceil(len(lines) / 100))
        lines = [line[:170] for line in lines[::stride]]
    return "\n".join(lines)


def direct_visual_request(
    question: str, previous_question: str
) -> tuple[float | None, bool] | None:
    final_artifact = FINAL_VISUAL_ARTIFACT.search(question)
    at_end = bool(VIDEO_END.search(question) or final_artifact)
    asks_what_is_shown = VIDEO_REFERENCE.search(question) and (
        DISPLAYED_CONTENT.search(question) or UNSPOKEN_CONTENT.search(question)
    )
    timecode = QUESTION_TIMECODE.search(question)
    if not (
        VISUAL_SOURCE.search(question)
        or asks_what_is_shown
        or final_artifact
        or PREVIOUS_FRAME_REFERENCE.search(question)
        or (timecode and FRAME_WORD.search(question))
        or (at_end and FINAL_RESULT.search(question))
    ):
        return None
    if timecode:
        return parse_timecode(timecode.group()), False
    previous_end = VIDEO_END.search(previous_question) or FINAL_VISUAL_ARTIFACT.search(
        previous_question
    )
    return None, at_end or bool(previous_end)


def visual_answer_messages(
    messages: Sequence[Message],
    images: Sequence[tuple[FrameReference, Path]],
    excerpts: str,
    labels: Sequence[str],
    *, timeline: str = "", search_remaining: int = 0,
) -> list[Message]:
    content = [
        {
            "type": "text",
            "text": (
                f"{messages[-1]['content']}\n\nРеплики в момент показа:\n"
                f"{excerpts or 'Реплик в этом интервале нет.'}"
                + (f"\n\nТаймлайн видео в области поиска:\n{timeline}" if timeline else "")
            ),
        }
    ]
    for index, (frame, path) in enumerate(images):
        label = f"[{labels[index]}] "
        content.append({"type": "text", "text": f"{label}Кадр [{format_timestamp(frame.seconds)}]"})
        content.append(image_part(path))
    return [
        {
            "role": "system",
            "content": (
                f"{messages[0]['content']} Рассмотри приложенные изображения и сопоставь "
                "видимые детали с репликами. При визуальной проверке опиши, что видно на кадрах "
                "и подтверждает ли это запрошенный факт. Отделяй сведения из речи от увиденного. "
                "Проверь, относятся ли наблюдения к тому, о чём спрашивают, и к нужному моменту. "
                "Различай возможное и фактически показанное. Если важна последовательность, "
                "сопоставь кадры по времени. Не додумывай происходившее между ними. "
                "При дословном чтении сохраняй язык, регистр, пунктуацию и переносы строк. "
                "При уточнении о ранее приложенном кадре рассмотри изображение заново. "
                "Неразборчивые части отмечай, не восстанавливая их по догадке. "
                "Ссылайся на подходящие кадры и явно укажи, "
                "какие детали невозможно установить по доступным кадрам и речи. "
                "Отсутствие детали на нескольких кадрах не доказывает её отсутствие в видео. "
                + (
                    "Если кадры не отвечают на вопрос или нужная деталь на них неразборчива, "
                    "выбери по таймлайну другой момент. Запроси до трёх новых "
                    "кадров из одного видео отдельной строкой в формате [[ПОИСК V1 02:51 02:55]]. "
                    "Используй метку V из списка видео и таймкоды в пределах этого ролика. "
                    "Выбирай новые моменты по вопросу, репликам и уже увиденному. "
                    "Ищи там, где можно проверить недостающую деталь или различить версии. "
                    f"Осталось запросов кадров: {search_remaining}. "
                    if search_remaining else "Дай итоговый ответ по проверенным кадрам. "
                )
                + "Ссылайся на кадры по их меткам [S…]."
            ),
        },
        {"role": "user", "content": content},
    ]
