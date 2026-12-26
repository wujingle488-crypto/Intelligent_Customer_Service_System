# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path

from app.config import KB_DIR


class KnowledgeBase:
    def __init__(self, kb_dir: Path | None = None):
        self.kb_dir = Path(kb_dir) if kb_dir else KB_DIR
        self.documents: list[str] = []
        self.metadatas: list[dict] = []
        self.ids: list[str] = []

    def load_from_directory(self) -> list[str]:
        self.documents, self.metadatas, self.ids = [], [], []
        for file_path in sorted(self.kb_dir.glob("*.txt")):
            self._load_faq_file(file_path)
        return self.documents

    def _load_faq_file(self, file_path: Path) -> None:
        text = file_path.read_text(encoding="utf-8")
        blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
        for idx, block in enumerate(blocks, start=1):
            question, answer = self._parse_block(block)
            if not question and not answer:
                continue
            content = f"问：{question}\n答：{answer}" if question else answer
            self.documents.append(content)
            self.ids.append(f"{file_path.stem}_{idx:03d}")
            self.metadatas.append(
                {
                    "source": "knowledge_base",
                    "type": "faq",
                    "file": file_path.name,
                    "question": question,
                }
            )

    @staticmethod
    def _parse_block(block: str) -> tuple[str, str]:
        question, answer = "", ""
        for line in block.splitlines():
            line = line.strip()
            if line.startswith("问：") or line.startswith("Q:"):
                question = (line.split("：", 1)[-1] if "：" in line else line.split(":", 1)[-1]).strip()
            elif line.startswith("答：") or line.startswith("A:"):
                answer = (line.split("：", 1)[-1] if "：" in line else line.split(":", 1)[-1]).strip()
            elif answer:
                answer += line
            elif question:
                question += line
        if not question and not answer:
            return "", block
        return question, answer or block
