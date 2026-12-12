from video_rag.generation.citations import extract_citations, verify_citations
from video_rag.schemas import Chunk, RetrievalResult


def _result(start: float, end: float, rank: int = 1) -> RetrievalResult:
    return RetrievalResult(
        chunk=Chunk(
            chunk_id=f"c-{rank}",
            video_id="video-1",
            start=start,
            end=end,
            text="Budget discussion",
        ),
        score=0.9,
        rank=rank,
    )


def test_extract_citations_deduplicates_timecodes() -> None:
    text = "Бюджет обсуждался [00:10] и снова [00:10], потом [01:05]."
    assert extract_citations(text) == ["00:10", "01:05"]


def test_verify_citations_filters_invalid_ones() -> None:
    results = [_result(8.0, 20.0), _result(60.0, 80.0, rank=2)]
    text = "Ответ с [00:08], [00:10], [01:00], [01:05] и [03:33]."
    assert verify_citations(text, results) == ["00:08", "01:00"]
