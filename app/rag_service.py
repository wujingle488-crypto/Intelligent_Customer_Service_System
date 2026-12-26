# -*- coding: utf-8 -*-
"""智能客服 RAG 服务：检索知识库并构造增强提示词。"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from app.config import CHAT_LOG, ROOT
from app.knowledge_base import KnowledgeBase
from app.vector_store import VectorStore


def ensure_index(vs: VectorStore | None = None) -> VectorStore:
    vs = vs or VectorStore()
    if vs.count() == 0:
        kb = KnowledgeBase()
        kb.load_from_directory()
        vs.add_documents(kb.documents, ids=kb.ids, metadatas=kb.metadatas)
    return vs


def build_prompt(question: str, hits: list[dict]) -> str:
    context = "\n\n".join(
        f"[资料{i}] {item['text']}" for i, item in enumerate(hits, start=1)
    )
    return (
        "你是校园优选商城智能客服，请严格依据知识库资料回答。\n"
        f"知识库资料：\n{context}\n\n"
        f"用户问题：{question}\n"
        "请给出简洁准确的中文回答。"
    )


def local_answer(question: str, hits: list[dict]) -> str:
    if not hits:
        return "知识库中没有检索到相关内容，建议联系人工客服。"
    best = hits[0]["text"]
    answer = best.split("答：", 1)[-1].strip() if "答：" in best else best
    extra = ""
    if len(hits) > 1:
        extra = "\n补充参考：" + hits[1]["text"].replace("\n", " ")
    return f"{answer}{extra}"


def generate_answer(question: str, hits: list[dict], prompt: str) -> tuple[str, str]:
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY")
    if api_key:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            api_key=api_key,
            base_url=os.getenv("OPENAI_BASE_URL") or os.getenv("BASE_URL"),
            model=os.getenv("MODEL_NAME") or "deepseek-chat",
            temperature=0,
        )
        content = llm.invoke(prompt).content
        return str(content), "llm"
    return local_answer(question, hits), "retrieval"


def load_history() -> list[dict]:
    if not CHAT_LOG.exists():
        return []
    return json.loads(CHAT_LOG.read_text(encoding="utf-8"))


def save_history(history: list[dict]) -> None:
    CHAT_LOG.parent.mkdir(parents=True, exist_ok=True)
    CHAT_LOG.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


def chat(question: str, top_k: int = 3) -> dict:
    vs = ensure_index()
    hits = vs.search(question, top_k=top_k)
    prompt = build_prompt(question, hits)
    answer, mode = generate_answer(question, hits, prompt)
    record = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "question": question,
        "answer": answer,
        "mode": mode,
        "hits": hits,
        "prompt": prompt,
    }
    history = load_history()
    history.append(record)
    save_history(history)
    return record
