# -*- coding: utf-8 -*-
from __future__ import annotations

import chromadb

from app.config import CHROMA_DIR, COLLECTION_NAME
from app.embedding import get_bge_embedding


class VectorStore:
    def __init__(self, persist_dir=None, collection_name: str = COLLECTION_NAME):
        self.persist_dir = str(persist_dir or CHROMA_DIR)
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.embedding_fn = get_bge_embedding()
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, documents, ids=None, metadatas=None):
        documents = list(documents)
        if ids is None:
            ids = [f"doc_{i}" for i in range(len(documents))]
        kwargs = {"documents": documents, "ids": list(ids)}
        if metadatas is not None:
            kwargs["metadatas"] = list(metadatas)
        self.collection.add(**kwargs)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        results = self.collection.query(query_texts=[query], n_results=top_k)
        output = []
        if not results["ids"] or not results["ids"][0]:
            return output
        for i in range(len(results["ids"][0])):
            metadata = {}
            if results.get("metadatas") and results["metadatas"][0]:
                metadata = results["metadatas"][0][i] or {}
            output.append(
                {
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "distance": results["distances"][0][i],
                    "metadata": metadata,
                }
            )
        return output

    def count(self) -> int:
        return self.collection.count()

    def clear(self) -> None:
        ids = self.collection.get()["ids"]
        if ids:
            self.collection.delete(ids=ids)

    def dump_embeddings(self, limit: int | None = None) -> dict:
        kwargs = {"include": ["documents", "metadatas", "embeddings"]}
        if limit is not None:
            kwargs["limit"] = limit
        return self.collection.get(**kwargs)
