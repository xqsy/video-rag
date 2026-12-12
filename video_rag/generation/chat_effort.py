import re

ANALYTICAL_QUESTION = re.compile(
    r"\b(?:почему|зачем|объясни(?:те|ть)?|сравни(?:те|ть)?|сопостав\w*|проанализиру\w*|"
    r"обосну\w*|сделай(?:те)?\s+вывод|чем\s+(?:\w+\s+){0,3}(?:отлича\w*|похож\w*)|"
    r"что\s+(?:(?:у|в)\s+них\s+)?общего|в\s+чем\s+(?:разниц\w*|различ\w*|связ\w*|сходств\w*)|"
    r"как\s+(?:\w+\s+){0,3}(?:связан\w*|влия\w*|повлия\w*|работа\w*|устроен\w*)|"
    r"перепроверь\w*|проверь\w*\s+(?:ещ[её] раз|заново)|(?:ты|вы)\s+уверен\w*|"
    r"посмотри\w*\s+ещ[её] раз|причин\w*|последстви\w*|к чему привел\w*|"
    r"в итоге справил\w*|кто (?:из них )?(?:был )?прав|пошло не по плану|"
    r"получилось ли .{0,45}обещал\w*|сравнен\w*|разниц\w* между|recheck|verify|"
    r"why|explain|compare|contrast|justify|analy[sz]e|infer|"
    r"what\s+(?:is\s+)?the\s+(?:difference|relationship))\b"
)


def chat_reasoning_effort(question: str) -> str:
    normalized = question.casefold().replace("ё", "е")
    return "high" if ANALYTICAL_QUESTION.search(normalized) else "low"


READ_TEXT = re.compile(
    r"\b(?:прочита\w*|надпис\w*|написан\w*|перепиш\w*|распозна\w*|ocr|read|transcribe)\b",
    re.IGNORECASE,
)


def visual_reasoning_effort(question: str) -> str:
    if READ_TEXT.search(question) and chat_reasoning_effort(question) == "low":
        return "low"
    return "high"
