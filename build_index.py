import json
import numpy as np
import faiss
import pickle
from typing import Dict, List, Any, Optional

class FaissVectorDB:
    def __init__(self, embedding_dim: int = 384):
        """
        Initialize FAISS vector database.
        
        Args:
            embedding_dim: Dimension of embeddings (384 for all-MiniLM-L12-v2)
        """
        self.embedding_dim = embedding_dim
        self.index = None
        self.metadata_store = {}  # embedding_id -> metadata
        self.index_to_id = []     # FAISS index position -> embedding_id
        self.id_to_index = {}     # embedding_id -> FAISS index position
        
    def load_embeddings_from_json(self, json_path: str) -> Dict[str, Any]:
        """
        Load embeddings and metadata from JSON file.
        
        Args:
            json_path: Path to embeddings.json file
            
        Returns:
            Dictionary with 'embeddings' and 'metadata' keys
        """
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Validate that embeddings and metadata arrays have same length
            if len(data['embeddings']) != len(data['metadata']):
                raise ValueError(
                    f"Mismatch between embeddings ({len(data['embeddings'])}) "
                    f"and metadata ({len(data['metadata'])}) count"
                )
            
            print(f"✅ Loaded {len(data['embeddings'])} embeddings from {json_path}")
            return data
            
        except Exception as e:
            print(f"❌ Error loading embeddings: {e}")
            raise
    
    def create_faiss_index(self, embeddings: List[List[float]]) -> faiss.Index:
        """
        Create FAISS index from embeddings.
        
        Args:
            embeddings: List of embedding vectors
            
        Returns:
            FAISS index
        """
        # Convert list of lists to numpy array
        embeddings_array = np.array(embeddings, dtype=np.float32)
        
        # Create FAISS index (using IndexFlatL2 for L2 distance/similarity)
        index = faiss.IndexFlatL2(self.embedding_dim)
        
        # Add embeddings to index
        index.add(embeddings_array)
        
        print(f"✅ Created FAISS index with {index.ntotal} vectors")
        return index
    
    def build_database(self, embeddings_data: Dict[str, Any]) -> None:
        """
        Build complete vector database with index and metadata.
        
        Args:
            embeddings_data: Dictionary with 'embeddings' and 'metadata' keys
        """
        # Create FAISS index
        self.index = self.create_faiss_index(embeddings_data['embeddings'])
        
        # Store metadata and create bidirectional mappings
        self.index_to_id = []  # Maps FAISS index position → embedding_id
        self.id_to_index = {}  # Maps embedding_id → FAISS index position
        
        for i, meta in enumerate(embeddings_data['metadata']):
            embedding_id = meta['embedding_id']
            
            # Store metadata by embedding_id
            self.metadata_store[embedding_id] = meta
            
            # Store bidirectional mappings
            self.index_to_id.append(embedding_id)
            self.id_to_index[embedding_id] = i
        
        print(f"✅ Built database with {len(self.metadata_store)} metadata entries")
        print(f"✅ Created mappings for {len(self.index_to_id)} vectors")
        
    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for similar vectors in the database.
        
        Args:
            query_embedding: Query vector (numpy array, shape: [1, embedding_dim])
            k: Number of results to return
            
        Returns:
            List of dictionaries with search results
        """
        if self.index is None:
            raise ValueError("Database not loaded. Call build_database() or load_database() first.")
        
        # Ensure query_embedding is 2D
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Search FAISS index
        distances, indices = self.index.search(query_embedding, k)
        
        # Convert to list of results
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            if idx != -1:  # FAISS returns -1 for invalid indices
                embedding_id = self.index_to_id[idx]
                metadata = self.metadata_store.get(embedding_id, {})
                
                results.append({
                    'rank': i + 1,
                    'distance': float(distance),
                    'faiss_index': int(idx),
                    'embedding_id': embedding_id,
                    'text': metadata.get('text', ''),
                    'chunk_index': metadata.get('chunk_index', 0),
                    'total_chunks': metadata.get('total_chunks', 1),
                    'article_metadata': metadata.get('metadata', {}),
                    'score': 1.0 / (1.0 + distance)  # Convert distance to similarity score
                })
        
        return results
    
    def get_text_by_embedding_id(self, embedding_id: str) -> Optional[str]:
        """
        Get text content by embedding_id.
        
        Args:
            embedding_id: The embedding ID
            
        Returns:
            Text content or None if not found
        """
        metadata = self.metadata_store.get(embedding_id)
        return metadata.get('text') if metadata else None
    
    def get_article_by_embedding_id(self, embedding_id: str) -> Optional[Dict[str, Any]]:
        """
        Get article metadata by embedding_id.
        
        Args:
            embedding_id: The embedding ID
            
        Returns:
            Article metadata or None if not found
        """
        metadata = self.metadata_store.get(embedding_id)
        return metadata.get('metadata') if metadata else None
    
    def save_database(self, index_path: str, metadata_path: str, mappings_path: str) -> None:
        """
        Save FAISS index, metadata, and mappings to disk.
        
        Args:
            index_path: Path to save FAISS index
            metadata_path: Path to save metadata
            mappings_path: Path to save index mappings
        """
        if self.index is None:
            raise ValueError("Database not built yet. Call build_database() first.")
        
        # Save FAISS index
        faiss.write_index(self.index, index_path)
        
        # Save metadata store
        with open(metadata_path, 'wb') as f:
            pickle.dump(self.metadata_store, f)
        
        # Save mappings
        mappings = {
            'index_to_id': self.index_to_id,
            'id_to_index': self.id_to_index
        }
        with open(mappings_path, 'wb') as f:
            pickle.dump(mappings, f)
        
        print(f"✅ Saved FAISS index to: {index_path}")
        print(f"✅ Saved metadata to: {metadata_path}")
        print(f"✅ Saved mappings to: {mappings_path}")
    
    def load_database(self, index_path: str, metadata_path: str, mappings_path: str) -> None:
        """
        Load FAISS index, metadata, and mappings from disk.
        
        Args:
            index_path: Path to FAISS index file
            metadata_path: Path to metadata file
            mappings_path: Path to mappings file
        """
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        
        # Load metadata
        with open(metadata_path, 'rb') as f:
            self.metadata_store = pickle.load(f)
        
        # Load mappings
        with open(mappings_path, 'rb') as f:
            mappings = pickle.load(f)
            self.index_to_id = mappings['index_to_id']
            self.id_to_index = mappings['id_to_index']
        
        print(f"✅ Loaded FAISS index with {self.index.ntotal} vectors")
        print(f"✅ Loaded {len(self.metadata_store)} metadata entries")
        print(f"✅ Loaded mappings for {len(self.index_to_id)} vectors")


# Example usage and testing
def main():
    """
    Main function to build and save the FAISS vector database.
    """
    # Configuration
    EMBEDDINGS_JSON_PATH = "embeddings.json"
    FAISS_INDEX_PATH = "faiss_index.bin"
    METADATA_PATH = "metadata.pkl"
    MAPPINGS_PATH = "mappings.pkl"
    
    try:
        # Initialize database
        vector_db = FaissVectorDB(embedding_dim=384)
        
        # Load embeddings from JSON
        print("📥 Loading embeddings...")
        embeddings_data = vector_db.load_embeddings_from_json(EMBEDDINGS_JSON_PATH)
        
        # Build database
        print("🔨 Building database...")
        vector_db.build_database(embeddings_data)
        
        # Save database to disk
        print("💾 Saving database...")
        vector_db.save_database(FAISS_INDEX_PATH, METADATA_PATH, MAPPINGS_PATH)
        
        print("\n🎉 Database creation complete!")
        print("=" * 50)
        print("Files created:")
        print(f"  📁 {FAISS_INDEX_PATH}: FAISS vector index")
        print(f"  📁 {METADATA_PATH}: Pickled metadata store")
        print(f"  📁 {MAPPINGS_PATH}: Index-to-ID mappings")
        
        # Test the database (demonstration)
        print("\n🔍 Testing database functionality...")
        
        # 1. Create a dummy query embedding for testing
        # In real use, you'd generate this from your model
        dummy_query = np.random.randn(1, 384).astype(np.float32)
        
        # 2. Search the database
        results = vector_db.search(dummy_query, k=3)
        
        print(f"Found {len(results)} results for test query:")
        for result in results:
            print(f"  - Distance: {result['distance']:.4f}")
            print(f"    Text snippet: {result['text'][:80]}...")
            print(f"    From article: {result['article_metadata'].get('title', 'Unknown')}")
            print()
        
        # 3. Test direct text retrieval
        if results:
            first_result_id = results[0]['embedding_id']
            text = vector_db.get_text_by_embedding_id(first_result_id)
            if text:
                print(f"✅ Successfully retrieved text for embedding_id: {first_result_id}")
                print(f"   First 100 chars: {text[:100]}...")
        
        # 4. Verify the database can be loaded fresh
        print("\n🔄 Testing database reload...")
        new_db = FaissVectorDB(embedding_dim=384)
        new_db.load_database(FAISS_INDEX_PATH, METADATA_PATH, MAPPINGS_PATH)
        
        # Search with reloaded database
        new_results = new_db.search(dummy_query, k=2)
        print(f"✅ Reloaded database search successful ({len(new_results)} results)")
        
    except Exception as e:
        print(f"❌ Error during database creation: {e}")
        import traceback
        traceback.print_exc()


# Helper function for quick testing
def quick_test():
    """
    Quick test to verify the database works after creation.
    """
    FAISS_INDEX_PATH = "faiss_index.bin"
    METADATA_PATH = "metadata.pkl"
    MAPPINGS_PATH = "mappings.pkl"
    
    try:
        # Load existing database
        db = FaissVectorDB(embedding_dim=384)
        db.load_database(FAISS_INDEX_PATH, METADATA_PATH, MAPPINGS_PATH)
        
        print(f"📊 Database stats:")
        print(f"  - Vectors: {db.index.ntotal}")
        print(f"  - Metadata entries: {len(db.metadata_store)}")
        print(f"  - Articles (unique): {len(set(m['metadata']['article_id'] for m in db.metadata_store.values()))}")
        
        # Show some sample data
        print(f"\n📝 Sample metadata entries:")
        for i, (embedding_id, metadata) in enumerate(list(db.metadata_store.items())[:2]):
            print(f"\nEntry {i+1}:")
            print(f"  Embedding ID: {embedding_id}")
            print(f"  Chunk {metadata['chunk_index']+1}/{metadata['total_chunks']}")
            print(f"  Article: {metadata['metadata']['title']}")
            print(f"  Text preview: {metadata['text'][:100]}...")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")


if __name__ == "__main__":
    # Run main to create database
    main()
    
    # Uncomment to run quick test after creation
    print("\n" + "="*50)
    print("Running quick test...")
    quick_test()