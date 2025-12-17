# file name: retrieval_demo.py
import json
import numpy as np
import pickle
import faiss
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
import logging

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

class RetrievalDemo:
    def __init__(
        self,
        index_path: str = "faiss_index.bin",
        metadata_path: str = "metadata.pkl",
        mappings_path: str = "mappings.pkl",
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L12-v2"
    ):
        """
        Демонстрация процесса извлечения чанков в RAG-боте
        
        Args:
            index_path: Путь к FAISS индексу
            metadata_path: Путь к метаданным
            mappings_path: Путь к маппингам
            embedding_model_name: Модель для эмбеддингов
        """
        # Загрузка векторной базы
        logger.info("📂 Загружаю векторную базу...")
        self._load_vector_database(index_path, metadata_path, mappings_path)
        
        # Загрузка модели для эмбеддингов
        logger.info("🤖 Загружаю модель для эмбеддингов...")
        
        # Отключаем логирование transformers
        import transformers
        transformers.logging.set_verbosity_error()
        
        # Загружаем модель
        self.embedding_model = SentenceTransformer(
            embedding_model_name,
            device='cpu'
        )
        
        logger.info(f"✅ Загружено {self.index.ntotal} векторов")
        logger.info(f"✅ Загружено {len(self.metadata_store)} метаданных")
        logger.info("✅ Система готова к поиску чанков!")
    
    def _load_vector_database(self, index_path: str, metadata_path: str, mappings_path: str):
        """Загрузка векторной базы из файлов"""
        try:
            # Загрузка FAISS индекса
            self.index = faiss.read_index(index_path)
            
            # Загрузка метаданных
            with open(metadata_path, 'rb') as f:
                self.metadata_store = pickle.load(f)
            
            # Загрузка маппингов
            with open(mappings_path, 'rb') as f:
                mappings = pickle.load(f)
                self.index_to_id = mappings['index_to_id']
                self.id_to_index = mappings['id_to_index']
            
        except Exception as e:
            logger.error(f"❌ Ошибка загрузки векторной базы: {e}")
            raise
    
    def encode_query(self, query: str) -> np.ndarray:
        """Преобразование текстового запроса в эмбеддинг"""
        embedding = self.embedding_model.encode(query, show_progress_bar=False)
        return embedding.reshape(1, -1).astype(np.float32)
    
    def search_chunks(self, query_embedding: np.ndarray, k: int = 10) -> List[Dict[str, Any]]:
        """Поиск k наиболее релевантных чанков"""
        # Ищем чанки в FAISS индексе
        distances, indices = self.index.search(query_embedding, k)
        
        # Сбор результатов
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            if idx != -1:  # Валидный индекс
                embedding_id = self.index_to_id[idx]
                metadata = self.metadata_store.get(embedding_id, {})
                
                # Получаем информацию из метаданных
                source_file = metadata.get('metadata', {}).get('filename', 'Неизвестный файл')
                article_title = metadata.get('metadata', {}).get('title', 'Без названия')
                text = metadata.get('text', '')
                article_id = metadata.get('metadata', {}).get('article_id', '')
                chunk_index = metadata.get('chunk_index', 0)
                
                # Расчет релевантности
                similarity_score = 1.0 / (1.0 + float(distance))
                
                results.append({
                    'rank': i + 1,
                    'distance': float(distance),
                    'similarity_score': similarity_score,
                    'text': text,
                    'article_title': article_title,
                    'article_id': article_id,
                    'chunk_index': chunk_index,
                    'source_file': source_file,
                    'text_length': len(text)
                })
        
        # Сортировка по расстоянию (чем меньше расстояние, тем больше сходство)
        results.sort(key=lambda x: x['distance'])
        
        return results
    
    def answer_question(self, query: str, k: int = 10) -> Dict[str, Any]:
        """
        Демонстрационный метод для поиска чанков
        
        Args:
            query: Вопрос пользователя
            k: Количество чанков для поиска
            
        Returns:
            Словарь с найденными чанками и метаданными
        """
        print(f"\n{'='*80}")
        print(f"🔍 АНАЛИЗ ПРОЦЕССА ПОИСКА ЧАНКОВ")
        print(f"{'='*80}")
        print(f"❓ ВОПРОС: {query}")
        print(f"{'='*80}")
        
        # 1. Преобразование запроса в эмбеддинг
        print("\n1️⃣ ШАГ 1: ПРЕОБРАЗОВАНИЕ ЗАПРОСА В ЭМБЕДДИНГ")
        print("   Запрос преобразуется в векторное представление с помощью модели Sentence Transformer...")
        query_embedding = self.encode_query(query)
        print(f"   ✅ Размерность эмбеддинга: {query_embedding.shape}")
        print(f"   ✅ Тип данных: {query_embedding.dtype}")
        
        # 2. Поиск релевантных чанков
        print(f"\n2️⃣ ШАГ 2: ПОИСК В ВЕКТОРНОЙ БАЗЕ (FAISS)")
        print(f"   Ищем {k} наиболее релевантных чанков...")
        chunks = self.search_chunks(query_embedding, k)
        
        if not chunks:
            return {
                "answer": "В моей базе знаний нет информации по этому вопросу.",
                "sources": [],
                "chunks_found": 0,
                "query": query
            }
        
        print(f"   ✅ Найдено {len(chunks)} чанков")
        
        # 3. Анализ и вывод результатов
        print(f"\n3️⃣ ШАГ 3: АНАЛИЗ РЕЗУЛЬТАТОВ ПОИСКА")
        print(f"{'-'*80}")
        
        # Статистика
        avg_distance = sum(chunk['distance'] for chunk in chunks) / len(chunks)
        avg_similarity = sum(chunk['similarity_score'] for chunk in chunks) / len(chunks)
        
        print(f"📊 СТАТИСТИКА ПОИСКА:")
        print(f"   • Среднее расстояние: {avg_distance:.3f}")
        print(f"   • Средняя релевантность: {avg_similarity:.1%}")
        print(f"   • Лучшая релевантность: {chunks[0]['similarity_score']:.1%}")
        print(f"   • Худшая релевантность: {chunks[-1]['similarity_score']:.1%}")
        
        # Группировка по статьям
        articles = {}
        for chunk in chunks:
            article_id = chunk['article_id']
            if article_id not in articles:
                articles[article_id] = {
                    'title': chunk['article_title'],
                    'chunks': [],
                    'max_similarity': 0,
                    'total_chunks': 0
                }
            articles[article_id]['chunks'].append(chunk)
            articles[article_id]['max_similarity'] = max(articles[article_id]['max_similarity'], chunk['similarity_score'])
            articles[article_id]['total_chunks'] += 1
        
        print(f"\n📚 НАЙДЕННЫЕ СТАТЬИ ({len(articles)}):")
        for i, (article_id, article_data) in enumerate(articles.items(), 1):
            print(f"   {i}. {article_data['title'][:60]}...")
            print(f"      • Чанков найдено: {article_data['total_chunks']}")
            print(f"      • Макс. релевантность: {article_data['max_similarity']:.1%}")
        
        # Детальный вывод топ-5 чанков
        print(f"\n🔝 ТОП-5 НАИБОЛЕЕ РЕЛЕВАНТНЫХ ЧАНКОВ:")
        print(f"{'-'*80}")
        
        for i, chunk in enumerate(chunks[:5], 1):
            print(f"\n🏆 РАНГ #{chunk['rank']}")
            print(f"   📄 СТАТЬЯ: {chunk['article_title']}")
            print(f"   📁 ФАЙЛ: {chunk['source_file']}")
            print(f"   🔢 ID статьи: {chunk['article_id']}")
            print(f"   🔢 Индекс чанка: {chunk['chunk_index']}")
            print(f"   📏 Расстояние: {chunk['distance']:.3f}")
            print(f"   📊 Релевантность: {chunk['similarity_score']:.1%}")
            print(f"   📝 ТЕКСТ (первые 200 символов):")
            print(f"      \"{chunk['text'][:200]}...\"")
            print(f"   📏 Длина текста: {chunk['text_length']} символов")
        
        # Фильтрация по порогу релевантности
        print(f"\n4️⃣ ШАГ 4: ФИЛЬТРАЦИЯ ПО ПОРОГУ РЕЛЕВАНТНОСТИ")
        threshold = 0.5
        filtered_chunks = [chunk for chunk in chunks if chunk['similarity_score'] > threshold]
        
        print(f"   📊 Порог релевантности: {threshold:.0%}")
        print(f"   📈 Всего чанков до фильтрации: {len(chunks)}")
        print(f"   📉 Чанков после фильтрации: {len(filtered_chunks)}")
        
        if filtered_chunks:
            print(f"   ✅ {len(filtered_chunks)} чанков будут использованы для генерации ответа")
        else:
            print(f"   ⚠️  Ни один чанк не превысил порог релевантности")
            print(f"   💡 Будет использовано {min(3, len(chunks))} лучших чанка")
        
        # Формирование итогового ответа
        print(f"\n{'='*80}")
        print(f"🎯 ИТОГОВЫЕ ДАННЫЕ ДЛЯ ГЕНЕРАЦИИ ОТВЕТА")
        print(f"{'='*80}")
        
        # Используемые источники
        used_chunks = filtered_chunks if filtered_chunks else chunks[:3]
        print(f"\n📚 ИСПОЛЬЗУЕМЫЕ ИСТОЧНИКИ ({len(used_chunks)}):")
        
        for i, chunk in enumerate(used_chunks, 1):
            print(f"\n   {i}. 📄 {chunk['article_title']}")
            print(f"      📊 Релевантность: {chunk['similarity_score']:.1%}")
            print(f"      📝 Фрагмент: \"{chunk['text'][:150]}...\"")
        
        return {
            "answer": "[Демонстрационный режим: здесь был бы сгенерирован ответ]",
            "sources": [
                {
                    "article": chunk['article_title'],
                    "file_name": chunk['source_file'],
                    "relevance": f"{chunk['similarity_score']:.1%}",
                    "text_preview": chunk['text'][:120] + "..." if len(chunk['text']) > 120 else chunk['text']
                }
                for chunk in used_chunks
            ],
            "chunks_found": len(chunks),
            "chunks_used": len(used_chunks),
            "average_similarity": f"{avg_similarity:.1%}",
            "best_similarity": f"{chunks[0]['similarity_score']:.1%}",
            "query": query
        }


def main():
    """Основная функция для демонстрации извлечения чанков"""
    print("=" * 80)
    print("🤖 ДЕМОНСТРАЦИЯ ИЗВЛЕЧЕНИЯ ЧАНКОВ В RAG-СИСТЕМЕ")
    print("=" * 80)
    print("\nЭтот скрипт показывает, как RAG-бот находит релевантные фрагменты текста")
    print("в векторной базе данных на основе вашего запроса.")
    print("\nДля работы нужны файлы векторной базы:")
    print("  • faiss_index.bin")
    print("  • metadata.pkl")
    print("  • mappings.pkl")
    print("=" * 80)
    
    test_query = input("\nВведите тестовый вопрос: ").strip()
    
    print(f"\n📝 ТЕСТОВЫЙ ВОПРОС: {test_query}")
    print("=" * 80)
    
    try:
        # Инициализация демо-системы
        print("\n🚀 Инициализация системы извлечения чанков...")
        demo = RetrievalDemo(
            index_path="faiss_index.bin",
            metadata_path="metadata.pkl",
            mappings_path="mappings.pkl"
        )
        
        # Выполнение поиска
        print(f"\n🔍 Начинаю поиск релевантных чанков для вопроса...")
        result = demo.answer_question(test_query, k=10)
        
        # Вывод итоговых данных
        print(f"\n{'='*80}")
        print(f"✅ ПОИСК ЗАВЕРШЕН")
        print(f"{'='*80}")
        print(f"📊 ИТОГИ:")
        print(f"   • Найдено чанков: {result['chunks_found']}")
        print(f"   • Использовано чанков: {result['chunks_used']}")
        print(f"   • Средняя релевантность: {result['average_similarity']}")
        print(f"   • Лучшая релевантность: {result['best_similarity']}")
        
        print(f"\n💡 КАК ЭТО РАБОТАЕТ:")
        print("   1. Ваш вопрос преобразуется в вектор (эмбеддинг)")
        print("   2. Вектор сравнивается с векторами в базе FAISS")
        print("   3. Находятся наиболее похожие векторы (чанки текста)")
        print("   4. Чанки фильтруются по релевантности")
        print("   5. Самые релевантные чанки отправляются в LLM для генерации ответа")
        
        print(f"\n📁 ФАЙЛЫ ВЕКТОРНОЙ БАЗЫ:")
        print("   • faiss_index.bin - бинарный файл с векторным индексом FAISS")
        print("   • metadata.pkl - метаданные чанков (названия статей, ID и т.д.)")
        print("   • mappings.pkl - соответствия между индексами FAISS и ID чанков")
        
        print(f"\n🎓 ЧТО МОЖНО ПОКАЗАТЬ УЧИТЕЛЮ:")
        print("   1. Как запрос превращается в вектор")
        print("   2. Как работает поиск ближайших соседей в FAISS")
        print("   3. Как рассчитывается релевантность (1/(1+расстояние))")
        print("   4. Как фильтруются чанки по порогу релевантности")
        print("   5. Как выбираются наиболее релевантные источники")
        
    except FileNotFoundError as e:
        print(f"\n❌ ОШИБКА: Не найден файл векторной базы: {e}")
        print("\nУбедитесь, что в папке со скриптом есть файлы:")
        print("   • faiss_index.bin")
        print("   • metadata.pkl")
        print("   • mappings.pkl")
        print("\nЭти файлы создаются при индексации документов.")
        
    except Exception as e:
        print(f"\n❌ ОШИБКА: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()