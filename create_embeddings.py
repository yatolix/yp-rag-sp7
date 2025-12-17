import json
import argparse
import numpy as np
from sentence_transformers import SentenceTransformer
import torch
from pathlib import Path
import hashlib
from typing import List, Dict, Any
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ChunkEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = None):
        """
        Initialize the embedding model
        
        Args:
            model_name: Name of the SentenceTransformer model
            device: Device to run model on ('cuda', 'cpu', or None for auto-detection)
        """
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_name = model_name  # Store the model name
        logger.info(f"Loading model '{model_name}' on device: {self.device}")
        self.model = SentenceTransformer(model_name, device=self.device)
        
    def create_embeddings(self, chunks: List[Dict]) -> Dict[str, Any]:
        """
        Create embeddings for all chunks
        
        Args:
            chunks: List of chunk dictionaries
            
        Returns:
            Dictionary containing embeddings and metadata
        """
        # Extract text from chunks
        texts = [chunk["text"] for chunk in chunks]
        
        logger.info(f"Creating embeddings for {len(texts)} chunks...")
        
        # Create embeddings
        embeddings = self.model.encode(
            texts,
            convert_to_tensor=False,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        
        # Prepare metadata for each chunk
        metadata_list = []
        for i, chunk in enumerate(chunks):
            metadata = {
                "chunk_id": chunk.get("chunk_id", f"chunk_{i}"),
                "chunk_index": chunk.get("chunk_index", i),
                "total_chunks": chunk.get("total_chunks", 1),
                "text": chunk["text"],
                "metadata": chunk.get("metadata", {}),
                "embedding_id": hashlib.md5(chunk["text"].encode()).hexdigest()
            }
            metadata_list.append(metadata)
        
        return {
            "embeddings": embeddings,
            "metadata": metadata_list,
            "model": self.model_name,  # Use the stored model name
            "dimension": embeddings.shape[1]
        }
    
    def save_embeddings(self, embeddings_data: Dict, output_path: str, format: str = "npz"):
        """
        Save embeddings and metadata
        
        Args:
            embeddings_data: Dictionary containing embeddings and metadata
            output_path: Path to save the embeddings
            format: Format to save ('npz' or 'json')
        """
        if format == "npz":
            # Save as numpy compressed format
            np.savez_compressed(
                output_path,
                embeddings=embeddings_data["embeddings"],
                metadata=embeddings_data["metadata"],
                model=embeddings_data["model"],
                dimension=embeddings_data["dimension"]
            )
            logger.info(f"Embeddings saved to {output_path} (NPZ format)")
            
        elif format == "json":
            # Convert embeddings to list for JSON serialization
            embeddings_list = embeddings_data["embeddings"].tolist()
            save_data = {
                "embeddings": embeddings_list,
                "metadata": embeddings_data["metadata"],
                "model": embeddings_data["model"],
                "dimension": embeddings_data["dimension"]
            }
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, ensure_ascii=False, indent=2)
            logger.info(f"Embeddings saved to {output_path} (JSON format)")
        else:
            raise ValueError(f"Unsupported format: {format}")

def load_chunks(input_file: str) -> List[Dict]:
    """
    Load chunks from JSON file
    
    Args:
        input_file: Path to JSON file containing chunks
        
    Returns:
        List of chunk dictionaries
    """
    with open(input_file, 'r', encoding='utf-8') as f:
        # Read all lines (each line is a JSON object)
        chunks = []
        for line in f:
            if line.strip():
                chunks.append(json.loads(line.strip()))
    
    logger.info(f"Loaded {len(chunks)} chunks from {input_file}")
    return chunks

def list_available_models():
    """List popular and available SentenceTransformer models"""
    print("=" * 80)
    print("POPULAR SENTENCETRANSFORMER MODELS")
    print("=" * 80)
    print("\n🔥 Lightweight Models (Fast, Good Quality):")
    print("  • all-MiniLM-L6-v2           - 384 dimensions, 80MB, recommended default")
    print("  • all-MiniLM-L12-v2          - 384 dimensions, 120MB, slightly better")
    print("  • multi-qa-MiniLM-L6-cos-v1  - 384 dimensions, optimized for QA")
    print("  • paraphrase-albert-small-v2 - 768 dimensions, 43MB")
    
    print("\n🚀 High Quality Models (Slower, Better Quality):")
    print("  • all-mpnet-base-v2          - 768 dimensions, 420MB, best quality")
    print("  • multi-qa-mpnet-base-dot-v1 - 768 dimensions, optimized for QA")
    print("  • paraphrase-multilingual-mpnet-base-v2 - 768 dimensions, multilingual")
    
    print("\n🌐 Multilingual Models:")
    print("  • paraphrase-multilingual-MiniLM-L12-v2 - 384 dimensions, 50+ languages")
    print("  • distiluse-base-multilingual-cased-v2  - 512 dimensions, 50+ languages")
    
    print("\n💬 Sentence Similarity Models:")
    print("  • all-distilroberta-v1       - 768 dimensions, 290MB")
    print("  • msmarco-distilbert-base-v4 - 768 dimensions, optimized for search")
    
    print("\n📚 Code/Technical Models:")
    print("  • all-roberta-large-v1       - 1024 dimensions, 1.3GB, high quality")
    
    print("\n" + "=" * 80)
    print("To check if a model is available, it will automatically download when first used.")
    print("Full list: https://www.sbert.net/docs/pretrained_models.html")
    print("=" * 80)

def main():
    parser = argparse.ArgumentParser(description="Create embeddings from chunked text files")
    parser.add_argument("--input", type=str, help="Input JSON file with chunks")
    parser.add_argument("--output", type=str, help="Output file path for embeddings")
    parser.add_argument("--model", type=str, default="all-MiniLM-L12-v2", help="SentenceTransformer model name")
    parser.add_argument("--format", type=str, choices=["npz", "json"], default="npz", help="Output format")
    parser.add_argument("--device", type=str, choices=["cuda", "cpu"], help="Device to run model on")
    parser.add_argument("--list-models", action="store_true", help="List available models and exit")
    
    args = parser.parse_args()
    
    if args.list_models:
        list_available_models()
        return
    
    # Validate input file if provided
    if args.input:
        if not Path(args.input).exists():
            logger.error(f"Input file not found: {args.input}")
            return
    else:
        logger.error("Please provide an input file with --input")
        return
    
    # Load chunks
    chunks = load_chunks(args.input)
    
    # Initialize embedder
    embedder = ChunkEmbedder(model_name=args.model, device=args.device)
    
    # Create embeddings
    embeddings_data = embedder.create_embeddings(chunks)
    
    # Save embeddings
    embedder.save_embeddings(embeddings_data, args.output, args.format)
    
    # Print summary
    logger.info(f"Embeddings created successfully!")
    logger.info(f"Model: {embeddings_data['model']}")
    logger.info(f"Dimension: {embeddings_data['dimension']}")
    logger.info(f"Number of embeddings: {len(embeddings_data['metadata'])}")

if __name__ == "__main__":
    main()