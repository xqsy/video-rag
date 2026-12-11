import re

ANALYTICAL_QUESTION = re.compile(
    r"\b(?:почему|зачем|объясни(?:те|ть)?|сравни(?:те|ть)?|сопостав\w*|проанализиру\w*|"
    r"обосну\w*|сделай(?:те)?\s+вывод|чем\s+(?:\w+\s+){0,3}(?:отлича\w*|похож\w*)|"
    r"что\s+(?:(?:у|в)\s+них\s+)?общего|в\s+чем\s+(?:разниц\w*|различ\w*|связ\w*|сходств\w*)|"
    r"как\s+(?:\w+\s+){0,3}(?:связан\w*|влия\w*|повлия\w*|работа\w*|устроен\w*)|"
    r"why|explain|compare|contrast|justify|analy[sz]e|infer|"
    r"what\s+(?:is\s+)?the\s+(?:difference|relationship))\b"
)


def chat_reasoning_effort(question: str) -> str:
    normalized = question.casefold().replace("ё", "е")
    return "high" if ANALYTICAL_QUESTION.search(normalized) else "low"
