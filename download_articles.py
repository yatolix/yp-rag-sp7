import argparse
import requests
import os
import time
from bs4 import BeautifulSoup
from urllib.parse import urljoin
import re

def clean_text(text):
    """Clean text while preserving proper spacing."""
    # Replace multiple whitespace characters with a single space
    text = re.sub(r'\s+', ' ', text)
    # Remove leading/trailing whitespace
    text = text.strip()
    return text

def extract_title(soup):
    """Extract article title using multiple strategies."""
    # Strategy 1: Look for specific class from the listing page
    title_elem = soup.find('h1', class_='article__title')
    if title_elem:
        return clean_text(title_elem.get_text())
    
    # Strategy 2: Look for any h1 with 'title' in class
    for h1 in soup.find_all('h1'):
        if 'title' in h1.get('class', []):
            return clean_text(h1.get_text())
    
    # Strategy 3: Look for common title classes
    title_classes = [
        'post-title',
        'entry-title',
        'title',
        'article-title',
        'news-title',
        'h1-title'
    ]
    
    for class_name in title_classes:
        title_elem = soup.find(['h1', 'div', 'span'], class_=class_name)
        if title_elem:
            return clean_text(title_elem.get_text())
    
    # Strategy 4: Look for Open Graph or Twitter meta tags
    meta_selectors = [
        'meta[property="og:title"]',
        'meta[name="twitter:title"]',
        'meta[property="article:title"]'
    ]
    
    for selector in meta_selectors:
        meta_elem = soup.select_one(selector)
        if meta_elem and meta_elem.get('content'):
            return clean_text(meta_elem['content'])
    
    # Strategy 5: Use page title and clean it up
    if soup.title and soup.title.string:
        page_title = soup.title.string
        # Remove site name if present
        if '|' in page_title:
            page_title = page_title.split('|')[0].strip()
        elif '—' in page_title:
            page_title = page_title.split('—')[0].strip()
        return clean_text(page_title)
    
    # Strategy 6: Look for the first h1 on the page
    first_h1 = soup.find('h1')
    if first_h1:
        return clean_text(first_h1.get_text())
    
    # Strategy 7: Look for any element with article in the id
    for elem in soup.find_all(['h1', 'div', 'h2']):
        elem_id = elem.get('id', '')
        if 'article' in elem_id or 'title' in elem_id:
            return clean_text(elem.get_text())
    
    return "Без названия"

def download_article(url, article_num):
    """Download and parse a single article."""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Extract article title using multiple strategies
        title = extract_title(soup)
        
        # Debug: print found title
        print(f"  Found title: {title}")
        
        # Find main content - adjust selector based on actual page structure
        content_selectors = [
            'div.article-content__content',
            'div.article__content',
            'div.post-content',
            'article',
            'div.content',
            'div.entry-content',
            'div.article-text',
            'div.text'
        ]
        
        content = None
        for selector in content_selectors:
            content = soup.select_one(selector)
            if content:
                break
        
        if not content:
            # Fallback: get body content but remove common non-content elements
            content = soup.find('body')
            if content:
                # Remove header, nav, footer, sidebar, etc.
                for tag in content.find_all(['header', 'nav', 'footer', 'aside', 'script', 'style']):
                    tag.decompose()
        
        # Extract all paragraph text with better spacing preservation
        paragraphs = []
        if content:
            # Get all <p> tags
            for p in content.find_all('p'):
                # Get text without stripping internal spaces
                text = p.get_text(separator=' ', strip=False)
                text = clean_text(text)
                
                # Skip empty, very short, or navigation paragraphs
                if text and len(text) > 20 and not any(x in text.lower() for x in ['читать также', 'подписывайтесь', 'следите за новостями']):
                    paragraphs.append(text)
        
        # If no paragraphs found, try a different approach
        if not paragraphs and content:
            # Try to get text from common content classes
            for elem in content.find_all(['div', 'section']):
                elem_classes = elem.get('class', [])
                if any(x in str(elem_classes).lower() for x in ['content', 'text', 'article', 'post']):
                    text = elem.get_text(separator=' ', strip=False)
                    text = clean_text(text)
                    if text and len(text) > 50:
                        # Split into paragraphs by looking for sentence boundaries
                        chunks = re.split(r'(?<=[.!?])\s+(?=[А-ЯA-Z])', text)
                        for chunk in chunks:
                            chunk = clean_text(chunk)
                            if chunk and len(chunk) > 20:
                                paragraphs.append(chunk)
        
        # Final fallback: get all text and split intelligently
        if not paragraphs and content:
            all_text = content.get_text(separator=' ', strip=False)
            all_text = clean_text(all_text)
            
            # Split into chunks by looking for common separators
            # Preserve natural paragraph breaks
            chunks = re.split(r'\n\s*\n|[.!?]\s+(?=[А-ЯA-Z])', all_text)
            for chunk in chunks:
                chunk = clean_text(chunk)
                if chunk and len(chunk) > 30 and not any(x in chunk.lower() for x in ['cookie', 'куки', 'javascript']):
                    paragraphs.append(chunk)
        
        return {
            'url': url,
            'title': title,
            'content': '\n\n'.join(paragraphs),
            'paragraphs': paragraphs,
            'article_num': article_num
        }
    except Exception as e:
        print(f"Error downloading article {url}: {e}")
        return None

def download_articles_from_page(page_url, downloaded_urls):
    """Extract article links from a listing page."""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = requests.get(page_url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        article_links = []
        
        # Find all h2 tags with the specified class
        h2_tags = soup.find_all('h2', class_='article-teas__title')
        
        for h2 in h2_tags:
            link_tag = h2.find('a')
            if link_tag and link_tag.get('href'):
                article_url = urljoin(page_url, link_tag['href'])
                if article_url not in downloaded_urls:
                    article_links.append(article_url)
        
        # Alternative: look for any link in article teasers
        if not article_links:
            teasers = soup.find_all(class_=re.compile(r'article.*teaser|teaser.*article'))
            for teaser in teasers:
                link_tag = teaser.find('a')
                if link_tag and link_tag.get('href'):
                    article_url = urljoin(page_url, link_tag['href'])
                    if article_url not in downloaded_urls:
                        article_links.append(article_url)
        
        return article_links
    except Exception as e:
        print(f"Error processing page {page_url}: {e}")
        return []

def save_article(article_data, output_dir):
    """Save article to file with simple sequential name."""
    filename = f"article_{article_data['article_num']:03d}.txt"
    filepath = os.path.join(output_dir, filename)
    
    # Save article content
    with open(filepath, 'w', encoding='utf-8') as f:
        # Write metadata as comments
        f.write(f"# URL: {article_data['url']}\n")
        f.write(f"# Title: {article_data['title']}\n")
        f.write(f"# Article ID: {article_data['article_num']}\n")
        f.write(f"# Paragraphs: {len(article_data['paragraphs'])}\n")
        f.write("#" * 60 + "\n")
        f.write(article_data['content'])
    
    return filename

def main():
    parser = argparse.ArgumentParser(description='Download news articles for RAG preparation')
    parser.add_argument('--start-page', type=int, default=2, 
                       help='Starting page number (default: 2)')
    parser.add_argument('--num-articles', type=int, default=30,
                       help='Number of articles to download (default: 30)')
    parser.add_argument('--output-dir', type=str, default='articles',
                       help='Output directory for downloaded articles (default: articles)')
    parser.add_argument('--delay', type=float, default=1.0,
                       help='Delay between requests in seconds (default: 1.0)')
    parser.add_argument('--start-id', type=int, default=1,
                       help='Starting ID for article numbering (default: 1)')
    parser.add_argument('--debug', action='store_true',
                       help='Show debug information about text extraction')
    parser.add_argument('--test-url', type=str,
                       help='Test a single URL to see how it gets parsed')
    
    args = parser.parse_args()
    
    # Test a single URL if specified
    if args.test_url:
        print(f"Testing URL: {args.test_url}")
        article_data = download_article(args.test_url, 999)
        if article_data:
            print(f"Title found: {article_data['title']}")
            print(f"Paragraphs: {len(article_data['paragraphs'])}")
            if article_data['paragraphs']:
                print(f"First paragraph: {article_data['paragraphs'][0][:200]}")
        else:
            print("Failed to download article")
        return
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Base URL pattern
    base_url = 'https://szaopressa.ru/tags/severnoe-tushino/page/'
    
    downloaded_count = 0
    downloaded_urls = set()
    page_num = args.start_page
    article_counter = args.start_id - 1  # Will be incremented before first use
    
    print(f"Starting download from page {args.start_page}")
    print(f"Target: {args.num_articles} articles")
    print(f"Output directory: {args.output_dir}")
    print(f"Starting article ID: {args.start_id}")
    print(f"Delay between requests: {args.delay} seconds")
    print("-" * 60)
    
    while downloaded_count < args.num_articles:
        page_url = f"{base_url}{page_num}/"
        print(f"\nProcessing page {page_num}: {page_url}")
        
        # Get article links from current page
        article_links = download_articles_from_page(page_url, downloaded_urls)
        
        if not article_links:
            print(f"No articles found on page {page_num}, stopping.")
            break
        
        print(f"Found {len(article_links)} article links")
        
        # Download each article
        for article_url in article_links:
            if downloaded_count >= args.num_articles:
                break
            
            article_counter += 1
            
            print(f"\n[Article {downloaded_count + 1}/{args.num_articles}]")
            print(f"ID: {article_counter}")
            print(f"URL: {article_url}")
            
            article_data = download_article(article_url, article_counter)
            
            if article_data and article_data['content']:
                # Check if title was found
                if article_data['title'] == "Без названия":
                    print(f"⚠  Warning: No title found for article {article_counter}")
                
                # Save article with simple sequential name
                filename = save_article(article_data, args.output_dir)
                
                downloaded_urls.add(article_url)
                downloaded_count += 1
                
                print(f"✓ Saved: {filename}")
                print(f"  Title: {article_data['title'][:80]}...")
                print(f"  Paragraphs: {len(article_data['paragraphs'])}")
                
                if args.debug and article_data['paragraphs']:
                    print(f"  First paragraph preview: {article_data['paragraphs'][0][:100]}...")
                
                # Show a sample to verify spacing
                if args.debug and article_data['content']:
                    # Find a line with potential spacing issues
                    lines = article_data['content'].split('\n')
                    for line in lines:
                        if 'пройдет' in line or 'библиотека' in line:
                            print(f"  Sample check: {line[:120]}")
                            break
            else:
                print(f"✗ Skipping article (no content or error)")
                # Decrement counter since we didn't save this article
                article_counter -= 1
            
            # Delay between requests to be polite
            if args.delay > 0:
                time.sleep(args.delay)
        
        page_num += 1
    
    # Create a metadata file with mapping
    metadata_path = os.path.join(args.output_dir, 'metadata.csv')
    with open(metadata_path, 'w', encoding='utf-8') as f:
        f.write("article_id,filename,title,url,paragraph_count\n")
        # Read from saved files to get metadata
        for i in range(args.start_id, args.start_id + downloaded_count):
            filename = f"article_{i:03d}.txt"
            filepath = os.path.join(args.output_dir, filename)
            if os.path.exists(filepath):
                try:
                    with open(filepath, 'r', encoding='utf-8') as article_file:
                        lines = article_file.readlines()
                        if len(lines) >= 5:
                            url = lines[0].replace('# URL: ', '').strip()
                            title = lines[1].replace('# Title: ', '').strip()
                            # Escape quotes in title for CSV
                            title_csv = title.replace('"', '""')
                            # Get paragraph count if available
                            para_count = 0
                            for line in lines[:10]:
                                if line.startswith('# Paragraphs:'):
                                    para_count = line.replace('# Paragraphs: ', '').strip()
                                    break
                            f.write(f'{i},{filename},"{title_csv}",{url},{para_count}\n')
                except Exception as e:
                    print(f"Error reading metadata from {filename}: {e}")
    
    # Also create a simple index file
    index_path = os.path.join(args.output_dir, 'index.txt')
    with open(index_path, 'w', encoding='utf-8') as f:
        f.write(f"Articles downloaded: {downloaded_count}\n")
        f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Source: {base_url}\n")
        f.write(f"Pages processed: {page_num - args.start_page}\n")
        f.write("\nFile list:\n")
        for i in range(args.start_id, args.start_id + downloaded_count):
            filename = f"article_{i:03d}.txt"
            f.write(f"{filename}\n")
    
    print("\n" + "=" * 60)
    print(f"DOWNLOAD COMPLETED!")
    print(f"Total articles downloaded: {downloaded_count}")
    print(f"Articles saved in: {args.output_dir}/")
    print(f"Article IDs: {args.start_id} to {article_counter}")
    print(f"Metadata file: {metadata_path}")
    print(f"Index file: {index_path}")
    
    # Show statistics about titles found
    print(f"\nTitle extraction statistics:")
    no_title_count = 0
    for i in range(args.start_id, args.start_id + downloaded_count):
        filename = f"article_{i:03d}.txt"
        filepath = os.path.join(args.output_dir, filename)
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                if len(lines) > 1:
                    title_line = lines[1]
                    if "Без названия" in title_line:
                        no_title_count += 1
    
    print(f"  Articles with titles found: {downloaded_count - no_title_count}")
    print(f"  Articles without titles: {no_title_count}")

if __name__ == "__main__":
    main()