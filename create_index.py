# create_index.py
import os
import re
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import logging

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Пути
KNOWLEDGE_DIR = "knowledge_base"
INDEX_PATH = "faiss_index.bin"
METADATA_PATH = "metadata.pkl"
MAPPINGS_PATH = "mappings.pkl"

# Модель — русскоязычная!
EMBEDDING_MODEL = "sberbank-ai/sbert_large_nlu_ru"


def parse_article(file_path: str) -> Dict[str, Any]:
    """Парсит .txt файл с метаданными и текстом"""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Извлекаем метаданные
    url = re.search(r"# URL: (.+)", content)
    title = re.search(r"# Title: (.+)", content)
    article_id = re.search(r"# Article ID: (\d+)", content)
    paragraphs_marker = re.search(r"############################################################", content)

    if not paragraphs_marker:
        raise ValueError(f"Неверный формат файла: {file_path}")

    metadata = {
        "url": url.group(1).strip() if url else "Неизвестно",
        "title": title.group(1).strip() if title else "Без названия",
        "article_id": int(article_id.group(1)) if article_id else -1,
        "filename": os.path.basename(file_path)
    }

    # Текст после разделителя
    text = content[paragraphs_marker.end():].strip()

    # Делим на абзацы (по пустым строкам)
    raw_paragraphs = [p.strip() for p in text.split('\n') if p.strip()]

    # Формируем чанки
    chunks = []
    current_chunk = ""
    for para in raw_paragraphs:
        if len(current_chunk) + len(para) < 500:  # ~3-4 предложения
            current_chunk += (" " + para) if current_chunk else para
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = para
    if current_chunk:
        chunks.append(current_chunk.strip())

    return metadata, chunks


def create_vector_database():
    logger.info("🔍 Загружаю модель для эмбеддингов...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    # Собираем данные
    texts = []
    metadata_store = {}
    index_to_id = {}
    id_to_index = {}

    logger.info(f"📂 Сканирую папку {KNOWLEDGE_DIR}...")

    files = sorted([f for f in os.listdir(KNOWLEDGE_DIR) if f.endswith(".txt")])
    for idx, filename in enumerate(files):
        file_path = os.path.join(KNOWLEDGE_DIR, filename)
        try:
            metadata, chunks = parse_article(file_path)
            doc_id = metadata["article_id"]

            logger.info(f"📄 Обрабатываю: {filename} (ID={doc_id})")

            for chunk_idx, chunk in enumerate(chunks):
                chunk_id = f"{doc_id}_{chunk_idx}"
                texts.append(chunk)
                metadata_store[chunk_id] = {
                    "text": chunk,
                    "metadata": metadata
                }
                index_to_id[len(texts) - 1] = chunk_id
                id_to_index[chunk_id] = len(texts) - 1

        except Exception as e:
            logger.error(f"❌ Ошибка при обработке {filename}: {e}")

    # Генерация эмбеддингов
    logger.info("🧠 Генерирую эмбеддинги...")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=8)

    # Создание FAISS индекса
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner Product (для косинусной близости)
    faiss.normalize_L2(embeddings)  # Нормализация для косинусной схожести
    index.add(embeddings.astype(np.float32))

    # Сохранение
    logger.info(f"💾 Сохраняю индекс в {INDEX_PATH}...")
    faiss.write_index(index, INDEX_PATH)

    logger.info(f"💾 Сохраняю метаданные в {METADATA_PATH}...")
    with open(METADATA_PATH, 'wb') as f:
        pickle.dump(metadata_store, f)

    logger.info(f"💾 Сохраняю маппинги в {MAPPINGS_PATH}...")
    with open(MAPPINGS_PATH, 'wb') as f:
        pickle.dump({'index_to_id': index_to_id, 'id_to_index': id_to_index}, f)

    logger.info(f"✅ Готово! Создано {len(texts)} чанков из {len(files)} файлов.")
    logger.info(f"📌 Индекс сохранён. Теперь можно запускать rag_bot.py")


if __name__ == "__main__":
    create_vector_database()
