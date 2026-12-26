# -*- coding: utf-8 -*-
"""初始化知识库并写入几条 RAG 对话，便于截图。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.knowledge_base import KnowledgeBase
from app.rag_service import chat, save_history
from app.vector_store import VectorStore


def main() -> None:
    vs = VectorStore()
    kb = KnowledgeBase()
    vs.clear()
    kb.load_from_directory()
    vs.add_documents(kb.documents, ids=kb.ids, metadatas=kb.metadatas)
    print(f"知识库已同步，count = {vs.count()}")

    save_history([])
    questions = [
        "怎么退货？",
        "退款多久到账？",
        "什么时候发货？",
    ]
    for q in questions:
        record = chat(q, top_k=3)
        print("=" * 50)
        print("问:", q)
        print("答:", record["answer"])
        print("命中:", record["hits"][0]["text"].replace("\n", " | "))
        print("metadata:", record["hits"][0]["metadata"])
    dump = vs.dump_embeddings(limit=3)
    print("=" * 50)
    print("embedding_metadata 样例:")
    for i, doc_id in enumerate(dump["ids"]):
        vec = dump["embeddings"][i]
        print(doc_id, dump["metadatas"][i], "dim=", len(vec), "preview=", [round(float(x), 4) for x in vec[:6]])


if __name__ == "__main__":
    main()
