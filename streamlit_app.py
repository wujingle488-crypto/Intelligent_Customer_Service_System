# -*- coding: utf-8 -*-
"""校园优选智能客服系统 - Streamlit 前端。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.rag_service import chat, ensure_index, load_history
from app.vector_store import VectorStore

st.set_page_config(page_title="校园优选智能客服", page_icon="💬", layout="wide")

st.markdown(
    """
    <style>
    .main-title {font-size: 32px; font-weight: 700; color: #1f4e79; margin-bottom: 4px;}
    .sub-title {color: #555; margin-bottom: 18px;}
    .hit-box {background: #f5f8fc; border: 1px solid #d9e4f2; border-radius: 8px; padding: 10px 12px; margin-bottom: 8px;}
    </style>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

ensure_index()
vs = VectorStore()

st.markdown('<div class="main-title">校园优选智能客服系统</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">基于 Chroma + BGE 的 RAG 知识库问答，可查看对话记录与向量库 embedding_metadata。</div>',
    unsafe_allow_html=True,
)

tab_home, tab_history, tab_meta = st.tabs(
    ["客服主页", "RAG知识库对话记录", "向量知识库 embedding_metadata"]
)

with tab_home:
    col_left, col_right = st.columns([1.4, 1])
    with col_left:
        st.subheader("在线咨询")
        st.caption(f"当前知识库向量条数：{vs.count()}    嵌入模型：bge-small-zh-v1.5")
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
        question = st.chat_input("请输入您的问题，例如：怎么退货？")
        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            record = chat(question, top_k=3)
            st.session_state.messages.append({"role": "assistant", "content": record["answer"]})
            st.session_state.last_record = record
            st.rerun()
    with col_right:
        st.subheader("本轮检索结果")
        record = st.session_state.get("last_record")
        if not record:
            st.info("发送问题后，这里会显示 RAG 检索到的知识片段。")
        else:
            st.write(f"问题：{record['question']}")
            st.write(f"回答模式：{record['mode']}")
            for i, hit in enumerate(record["hits"], start=1):
                st.markdown(
                    f"<div class='hit-box'><b>Top {i}</b>　距离 {hit['distance']:.4f}<br>{hit['text']}<br>"
                    f"<small>metadata: {hit.get('metadata')}</small></div>",
                    unsafe_allow_html=True,
                )
            with st.expander("查看增强提示词"):
                st.code(record["prompt"])

with tab_history:
    st.subheader("RAG知识库对话记录")
    history = load_history()
    if not history:
        st.warning("暂无对话记录，请先在客服主页提问。")
    else:
        st.write(f"共 {len(history)} 条对话")
        for i, item in enumerate(reversed(history), start=1):
            with st.expander(f"{item['time']}  |  {item['question']}", expanded=(i == 1)):
                st.write(f"**用户：** {item['question']}")
                st.write(f"**客服：** {item['answer']}")
                st.write(f"**模式：** {item['mode']}")
                st.write("**检索片段：**")
                for hit in item.get("hits", []):
                    st.write(f"- {hit['text']}  | metadata={hit.get('metadata')}")

with tab_meta:
    st.subheader("向量知识库 embedding_metadata 数据")
    dump = vs.dump_embeddings()
    ids = dump.get("ids") or []
    docs = dump.get("documents") or []
    metas = dump.get("metadatas") or []
    embs = dump.get("embeddings")
    rows = []
    for i, doc_id in enumerate(ids):
        vector = embs[i] if embs is not None else []
        preview = ", ".join(f"{x:.4f}" for x in list(vector)[:8])
        meta = metas[i] if metas else {}
        rows.append(
            {
                "id": doc_id,
                "embedding_dim": len(vector) if vector is not None else 0,
                "embedding_preview": preview,
                "source": (meta or {}).get("source", ""),
                "type": (meta or {}).get("type", ""),
                "question": (meta or {}).get("question", ""),
                "metadata": str(meta),
                "document": docs[i] if docs else "",
            }
        )
    st.write(f"集合名称：customer_service_kb　　记录数：{len(rows)}")
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, width="stretch", height=520)
        st.caption("embedding_preview 展示每条向量的前 8 维，完整向量已持久化在本地 Chroma 数据库中。")
    else:
        st.warning("向量库为空，请先同步知识库。")
