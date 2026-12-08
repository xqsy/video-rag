from __future__ import annotations

from collections.abc import Sequence

from video_rag.config import settings
from video_rag.ingest.embeddings import EmbeddingEncoder
from video_rag.schemas import Chunk, FrameResult, KeyFrame, RetrievalResult
from video_rag.storage.chroma import ChromaFrameStore, ChromaVectorStore


class DenseRetriever:
    def __init__(
        self,
        embedder: EmbeddingEncoder | None = None,
        store: ChromaVectorStore | None = None,
        frame_store: ChromaFrameStore | None = None,
    ) -> None:
        self.embedder = embedder or EmbeddingEncoder()
        self.store = store or ChromaVectorStore()
        self.frames = frame_store
        if self.frames is None and isinstance(self.store, ChromaVectorStore):
            self.frames = self.store.frame_store()

    def index_chunks(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            return
        embeddings = self.embedder.embed_passages([chunk.text for chunk in chunks])
        self.store.upsert_chunks(chunks, embeddings)

    def index_frames(self, video_id: str, frames: Sequence[KeyFrame]) -> None:
        if self.frames is not None:
            described = [frame for frame in frames if frame.description]
            embeddings = self.embedder.embed_passages([frame.description for frame in described])
            self.frames.replace_frames(video_id, described, embeddings)

    def retrieve_frames(self, question: str, video_id: str | None = None, top_k: int = 5) -> list[FrameResult]:
        if self.frames is None:
            return []
        return self.frames.search(self.embedder.embed_query(question), video_id, top_k)

    def retrieve_scope(
        self, question: str, video_ids: Sequence[str], *, per_video: bool = False, top_k: int = 10,
    ) -> tuple[list[RetrievalResult], list[FrameResult]]:
        if not video_ids:
            return [], []
        embedding = self.embedder.embed_query(question)
        speech = []
        frames = []
        scopes = [[video_id] for video_id in video_ids] if per_video else [video_ids]
        for scope in scopes:
            speech.extend(self.store.search(embedding, top_k=top_k, video_ids=scope))
            if self.frames is not None:
                frames.extend(self.frames.search(embedding, top_k=top_k, video_ids=scope))
        return speech, frames

    def retrieve(
        self,
        question: str,
        video_id: str | None = None,
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        query_embedding = self.embedder.embed_query(question)
        return self.store.search(
            query_embedding=query_embedding,
            video_id=video_id,
            top_k=top_k or settings.retrieval_top_k,
        )
