# -*- coding: utf-8 -*-
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KB_DIR = ROOT / "knowledge_base"
CHROMA_DIR = ROOT / "chroma_db"
CHAT_LOG = ROOT / "data" / "chat_history.json"
BGE_MODEL_PATH = Path(r"D:\DevelopTools\models\bge-small-zh-v1.5")
COLLECTION_NAME = "customer_service_kb"
