import os
import argparse
from pathlib import Path
from typing import List, Dict, Any
import re
from langchain.text_splitter import RecursiveCharacterTextSplitter
import json

def extract_metadata(content: str, filename: str) -> Dict[str, str]:
    """Extract metadata from article content."""
    metadata = {
        "filename": filename,
        "title": "",
        "url": "",
        "article_id": ""
    }
    
    # Extract URL
    url_match = re.search(r'# URL: (https?://[^\s]+)', content)
    if url_match:
        metadata["url"] = url_match.group(1)
    
    # Extract Title
    title_match = re.search(r'# Title: (.+)', content)
    if title_match:
        metadata["title"] = title_match.group(1)
    
    # Extract Article ID
    id_match = re.search(r'# Article ID: (\d+)', content)
    if id_match:
        metadata["article_id"] = id_match.group(1)
    
    return metadata

def extract_content(text: str) -> str:
    """Extract the actual article content after the metadata section."""
    # Find where the content starts (after the separator line)
    lines = text.split('\n')
    content_start = -1
    
    for i, line in enumerate(lines):
        if line.strip() == '############################################################':
            content_start = i + 1
            break
    
    if content_start == -1:
        # If no separator found, return the whole text
        return text
    
    # Join lines from content_start to end
    content_lines = lines[content_start:]
    return '\n'.join(content_lines).strip()

def process_article_file(file_path: Path, text_splitter: RecursiveCharacterTextSplitter) -> List[Dict[str, Any]]:
    """Process a single article file and return chunks with metadata."""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Extract metadata
    metadata = extract_metadata(content, file_path.name)
    
    # Extract actual article content
    article_content = extract_content(content)
    
    if not article_content:
        print(f"Warning: No content found in {file_path.name}")
        return []
    
    # Split the content into chunks
    chunks = text_splitter.split_text(article_content)
    
    # Create chunk objects with metadata
    chunk_objects = []
    for i, chunk_text in enumerate(chunks):
        chunk_obj = {
            "chunk_id": f"{file_path.stem}_chunk_{i+1:03d}",
            "text": chunk_text,
            "chunk_index": i,
            "total_chunks": len(chunks),
            "metadata": metadata.copy()
        }
        chunk_objects.append(chunk_obj)
    
    print(f"Processed {file_path.name}: {len(chunks)} chunks created")
    return chunk_objects

def save_chunks(chunks: List[Dict[str, Any]], output_dir: Path, format: str = "jsonl"):
    """Save chunks to output directory in specified format."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if format == "jsonl":
        output_file = output_dir / "chunks.jsonl"
        with open(output_file, 'w', encoding='utf-8') as f:
            for chunk in chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + '\n')
        print(f"Saved {len(chunks)} chunks to {output_file}")
    
    elif format == "json":
        output_file = output_dir / "chunks.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        print(f"Saved {len(chunks)} chunks to {output_file}")
    
    elif format == "txt":
        # Save each chunk as separate text file
        for i, chunk in enumerate(chunks):
            chunk_file = output_dir / f"{chunk['chunk_id']}.txt"
            with open(chunk_file, 'w', encoding='utf-8') as f:
                f.write(f"Title: {chunk['metadata']['title']}\n")
                f.write(f"URL: {chunk['metadata']['url']}\n")
                f.write(f"Article ID: {chunk['metadata']['article_id']}\n")
                f.write(f"Chunk: {chunk['chunk_index'] + 1}/{chunk['total_chunks']}\n")
                f.write("-" * 50 + "\n")
                f.write(chunk['text'])
        print(f"Saved {len(chunks)} chunks as text files to {output_dir}")
    
    else:
        raise ValueError(f"Unsupported format: {format}")

def main():
    parser = argparse.ArgumentParser(description='Chunk articles for RAG system')
    parser.add_argument('--input-dir', '-i', type=str, required=True,
                       help='Input directory containing article text files')
    parser.add_argument('--output-dir', '-o', type=str, required=True,
                       help='Output directory for chunks')
    parser.add_argument('--chunk-size', type=int, default=500,
                       help='Chunk size in characters (default: 500)')
    parser.add_argument('--chunk-overlap', type=int, default=100,
                       help='Chunk overlap in characters (default: 100)')
    parser.add_argument('--separators', type=str, nargs='+',
                       default=["\n\n", "\n", " ", ""],
                       help='Separators for text splitting (default: paragraph, line, space)')
    parser.add_argument('--format', type=str, choices=['jsonl', 'json', 'txt'], default='jsonl',
                       help='Output format (default: jsonl)')
    parser.add_argument('--file-extension', type=str, default='.txt',
                       help='File extension to look for (default: .txt)')
    
    args = parser.parse_args()
    
    # Create text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        separators=args.separators,
        length_function=len,
    )
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    
    if not input_dir.exists():
        print(f"Error: Input directory {input_dir} does not exist")
        return
    
    # Collect all article files
    article_files = list(input_dir.glob(f"*{args.file_extension}"))
    
    if not article_files:
        print(f"No {args.file_extension} files found in {input_dir}")
        return
    
    print(f"Found {len(article_files)} article files to process")
    
    # Process all articles
    all_chunks = []
    for article_file in article_files:
        chunks = process_article_file(article_file, text_splitter)
        all_chunks.extend(chunks)
    
    print(f"\nTotal chunks created: {len(all_chunks)}")
    
    # Save chunks
    save_chunks(all_chunks, output_dir, args.format)
    
    # Also save a summary
    summary_file = output_dir / "chunking_summary.txt"
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write(f"Chunking Summary\n")
        f.write(f"================\n")
        f.write(f"Input directory: {input_dir}\n")
        f.write(f"Number of articles: {len(article_files)}\n")
        f.write(f"Total chunks: {len(all_chunks)}\n")
        f.write(f"Average chunks per article: {len(all_chunks)/len(article_files):.1f}\n")
        f.write(f"Chunk size: {args.chunk_size} characters\n")
        f.write(f"Chunk overlap: {args.chunk_overlap} characters\n")
        f.write(f"Output format: {args.format}\n")
    
    print(f"\nSummary saved to {summary_file}")
    print("Chunking completed successfully!")

if __name__ == "__main__":
    main()