import os
import re
import json
import time
from dotenv import load_dotenv
from pypdf import PdfReader
import google.generativeai as genai
import chromadb
from chromadb.config import Settings

# Load environment variables
load_dotenv()

# --- CONFIGURATION ---
# Align dataset path with workspace structure
DATASET_FOLDER = "./Dataset"
# Align persist directory with RAG defaults or use .env VECTORSTORE_DIR
VECTOR_DB_PATH = os.getenv("VECTORSTORE_DIR", "./chroma_db")
# Use a shared collection name so queries hit the same index
COLLECTION_NAME = "indian_laws"

# --- KEY ROTATION LOGIC ---
class KeyManager:
    def __init__(self):
        # Load keys from .env
        self.keys = [
            os.getenv("GEMINI_KEY_1"),
            os.getenv("GEMINI_KEY_2"),
            os.getenv("GEMINI_KEY_3")
        ]
        # Filter out empty keys
        self.keys = [k for k in self.keys if k]
        
        if not self.keys:
            raise ValueError("No API keys found! Please set GEMINI_KEY_1, GEMINI_KEY_2, etc. in .env")
            
        self.current_index = 0

    def get_current_key(self):
        return self.keys[self.current_index]

    def rotate_key(self):
        """Switches to the next key in the list."""
        prev_key = self.current_index
        self.current_index = (self.current_index + 1) % len(self.keys)
        print(f"⚠️ Quota hit. Switching API Key: Key {prev_key + 1} -> Key {self.current_index + 1}")
        return self.get_current_key()

# Initialize KeyManager
key_manager = KeyManager()

# Map your specific filenames to readable Legal Act names
FILE_MAPPING = {
    "250883_english_01042024-2.pdf": "Bharatiya Nyaya Sanhita (BNS) - Penal Code",
    "Bharatiya_Nagarik_Suraksha_Sanhita,_2023-2.pdf": "Bharatiya Nagarik Suraksha Sanhita (BNSS) - Procedure",
    "250882_english_01042024_0-2.pdf": "Bharatiya Sakshya Adhiniyam (BSA) - Evidence",
    "laws_metadata.json": "Metadata Registry"
}

def clean_text(text):
    """
    Cleans up header/footer noise often found in Gazette PDFs.
    """
    text = re.sub(r'--- PAGE \d+ ---', '', text)
    text = re.sub(r'THE GAZETTE OF INDIA EXTRAORDINARY', '', text, flags=re.IGNORECASE)
    text = re.sub(r'PART II- Section 1', '', text, flags=re.IGNORECASE)
    return text.strip()

def process_pdf(file_path, source_name):
    """
    Strategy: Semantic/Clause-Based Chunking for New Laws
    """
    print(f"Processing PDF: {source_name}...")
    reader = PdfReader(file_path)
    
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"
    
    full_text = clean_text(full_text)

    # Regex to split by Clause/Section numbers (e.g., "1.", "103.")
    split_pattern = r'(?=\n\d+\.\s)'
    
    raw_chunks = re.split(split_pattern, full_text)
    
    documents = []
    for chunk in raw_chunks:
        if len(chunk.strip()) < 50:
            continue
            
        clause_match = re.match(r"\n?(\d+)\.", chunk.strip())
        clause_num = clause_match.group(1) if clause_match else "unknown"
        
        page_content = f"Act: {source_name}\nClause/Section: {clause_num}\nContent:\n{chunk.strip()}"
        
        metadata = {
            "source": source_name,
            "original_filename": os.path.basename(file_path),
            "clause": clause_num
        }
        
        documents.append({"content": page_content, "metadata": metadata})
        
    print(f"  - Extracted {len(documents)} clauses/chunks from {source_name}")
    return documents

def process_json(file_path):
    print(f"Processing JSON Metadata...")
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if not isinstance(data, list):
        # Fallback: single document
        text_content = json.dumps(data, indent=2)
        return [{
            "content": f"Legal Acts Metadata Registry:\n{text_content}",
            "metadata": {"source": "laws_metadata.json", "type": "metadata"}
        }]

    documents = []
    for entry in data:
        title = entry.get("title", "")
        year = entry.get("year", "")
        law_type = entry.get("type", "")
        summary = entry.get("summary", "")
        url = entry.get("official_url", "")
        notes = entry.get("notes", "")

        page_content = (
            f"Title: {title}\n"
            f"Year: {year}\n"
            f"Type: {law_type}\n"
            f"Summary: {summary}\n"
            f"Notes: {notes}\n"
            f"URL: {url}\n"
        ).strip()

        metadata = {
            "source": "laws_metadata.json",
            "type": "metadata",
            "title": title,
            "year": year,
            "law_type": law_type,
            "official_url": url,
        }
        documents.append({"content": page_content, "metadata": metadata})

    print(f"  - Extracted {len(documents)} metadata entries")
    return documents

def create_vector_db_with_rotation(documents):
    """
    Create embeddings using Google GenAI directly and store in ChromaDB
    """
    print(f"Generating embeddings for {len(documents)} documents...")
    
    # Reduced batch size for better control
    BATCH_SIZE = 10
    total_docs = len(documents)
    
    # Initialize ChromaDB client
    client = chromadb.PersistentClient(path=VECTOR_DB_PATH)
    
    # Get or create collection
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
        print(f"  Using existing collection: {COLLECTION_NAME}")
    except:
        collection = client.create_collection(
            name=COLLECTION_NAME,
            metadata={"description": "Indian Legal Acts Embeddings"}
        )
        print(f"  Created new collection: {COLLECTION_NAME}")
    
    # Process in batches
    for i in range(0, total_docs, BATCH_SIZE):
        batch = documents[i : i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        total_batches = (total_docs + BATCH_SIZE - 1) // BATCH_SIZE
        
        print(f"  Processing batch {batch_num}/{total_batches} ({len(batch)} documents)...")
        
        batch_success = False
        retry_count = 0
        max_retries = len(key_manager.keys) * 3
        base_delay = 5
        
        while not batch_success and retry_count < max_retries:
            try:
                # Configure API with current key
                genai.configure(api_key=key_manager.get_current_key())
                
                # Generate embeddings for batch
                contents = [doc["content"] for doc in batch]
                embeddings_result = genai.embed_content(
                    model="models/text-embedding-004",
                    content=contents
                )
                
                # Prepare data for ChromaDB
                ids = [f"doc_{i + idx}" for idx in range(len(batch))]
                embeddings = [emb for emb in embeddings_result["embedding"]]
                metadatas = [doc["metadata"] for doc in batch]
                documents_text = [doc["content"] for doc in batch]
                
                # Add to collection
                collection.add(
                    ids=ids,
                    embeddings=embeddings,
                    metadatas=metadatas,
                    documents=documents_text
                )
                
                batch_success = True
                print(f"    ✅ Batch completed successfully!")
                
                # Delay between batches
                if i + BATCH_SIZE < total_docs:
                    delay = 3
                    print(f"    ⏳ Waiting {delay}s before next batch...")
                    time.sleep(delay)
                
            except Exception as e:
                error_str = str(e)
                
                # Check if it's a rate limit error
                if "429" in error_str or "quota" in error_str.lower() or "rate" in error_str.lower():
                    print(f"    ⚠️  Rate limit hit: {error_str[:100]}...")
                    key_manager.rotate_key()
                    retry_count += 1
                    
                    backoff_delay = base_delay * (2 ** (retry_count // len(key_manager.keys)))
                    print(f"    ⏳ Backing off for {backoff_delay}s before retry {retry_count}/{max_retries}...")
                    time.sleep(backoff_delay)
                else:
                    # Critical error
                    print(f"  ❌ Critical Error: {type(e).__name__}: {str(e)[:200]}")
                    import traceback
                    traceback.print_exc()
                    batch_success = True  # Skip this batch
                    break
        
        if not batch_success:
            print("❌ Failed to process a batch after all retries.")
            print("💡 Suggestions:")
            print("   1. Wait 60 seconds and try again")
            print("   2. Check API keys are valid")
            print("   3. Reduce batch size further")
            return
    
    print(f"\n✅ Success! Database created at {VECTOR_DB_PATH}")
    print(f"📊 Total documents indexed: {collection.count()}")

def main():
    all_documents = []
    
    # Iterate through files
    for filename in os.listdir(DATASET_FOLDER):
        file_path = os.path.join(DATASET_FOLDER, filename)
        
        if filename in FILE_MAPPING:
            readable_name = FILE_MAPPING[filename]
            
            if filename.endswith(".pdf"):
                all_documents.extend(process_pdf(file_path, readable_name))
            elif filename.endswith(".json"):
                all_documents.extend(process_json(file_path))
        else:
            print(f"Skipping unknown file: {filename}")
    
    print(f"\nTotal chunks created: {len(all_documents)}")
    
    if len(all_documents) > 0:
        create_vector_db_with_rotation(all_documents)
    else:
        print("No documents found to process.")

if __name__ == "__main__":
    main()