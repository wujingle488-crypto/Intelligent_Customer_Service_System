# -*- coding: utf-8 -*-
from __future__ import annotations

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from sentence_transformers import SentenceTransformer

from app.config import BGE_MODEL_PATH


class BGEEmbeddingFunction(EmbeddingFunction):
    def __init__(self, model_path: str | None = None):
        path = model_path or str(BGE_MODEL_PATH)
        self.model = SentenceTransformer(path, device="cpu")

    def __call__(self, input: Documents) -> Embeddings:
        vectors = self.model.encode(
            list(input),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()


def get_bge_embedding(model_path: str | None = None) -> BGEEmbeddingFunction:
    return BGEEmbeddingFunction(model_path)
