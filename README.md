# 🏛️ Indian Legal AI Assistant - Advanced RAG System

A production-grade Retrieval-Augmented Generation (RAG) system for querying Indian legal acts including **Bharatiya Nyaya Sanhita (BNS)**, **Bharatiya Nagarik Suraksha Sanhita (BNSS)**, and **Bharatiya Sakshya Adhiniyam (BSA)**. Built with modern architecture using Streamlit for the UI, ChromaDB for vector storage, and Google Gemini for embeddings and generation.

---

## 🌟 Features

### Core RAG Capabilities

- **Hybrid Search**: Combines semantic vector search with intelligent keyword matching for comprehensive recall
- **Multi-Stage Re-Ranking**: Sophisticated relevance scoring considering source quality, section specificity, and semantic similarity
- **Citation Tracking**: Every response includes numbered source citations with clause references and relevance scores
- **Conversational Memory**: Multi-turn dialogue support with conversation history context
- **Smart Context Management**: Optimized document chunking, cleaning, and formatting for LLM consumption

### User Experience

- **Modern Streamlit Interface**: Clean, responsive, tab-based UI with native components
- **Real-Time Analysis**: Inspect retrieved documents, relevance scores, and full LLM prompts
- **Database Explorer**: Search and browse the entire legal document collection
- **Configurable Search Parameters**: Adjust retrieval count and context window size dynamically
- **Session Statistics**: Track document count, query count, and system metrics

### Technical Excellence

- **ChromaDB Vector Store**: High-performance persistent storage with 1,091 indexed legal document chunks
- **Google Gemini Integration**: 
  - `text-embedding-004` for 768-dimensional semantic embeddings
  - `gemini-2.5-flash` for fast, accurate response generation
- **Modular Architecture**: Clean separation between UI (`app.py`), RAG engine (`rag_engine.py`), and data ingestion
- **Error Handling**: Graceful degradation with informative error messages and fallback mechanisms

---

## 📊 Architecture

### High-Level RAG Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                     User Query Input                         │
│  "What is the punishment for murder under BNS?"              │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│               Query Processing Layer                         │
│  • Extract legal keywords (section, clause, act names)       │
│  • Identify section/clause numbers using regex               │
│  • Build search terms (BNS, BNSS, BSA, murder, etc.)        │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│                 Hybrid Search (n=10-20)                      │
│  1. Generate query embedding (text-embedding-004)            │
│  2. Semantic search in ChromaDB vector store                 │
│  3. Keyword boosting (+10% per legal term match)             │
│  4. Distance → relevance score conversion                    │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│            Multi-Signal Re-Ranking (top_k=3-10)              │
│  • Boost primary acts over metadata (+20%)                   │
│  • Boost specific sections/clauses (+15%)                    │
│  • Combine with semantic similarity                          │
│  • Sort by final composite score                             │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│              Context Formatting & Citations                  │
│  • Add citation markers: [1], [2], [3]...                    │
│  • Clean content (remove extra whitespace/newlines)          │
│  • Format: "[N] Source: X (Clause: Y)\nContent..."           │
│  • Store citation metadata (source, clause, relevance)       │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│          Response Generation (Gemini 2.5 Flash)              │
│  • Construct legal-expert prompt template                    │
│  • Include conversation history (last 3 turns)               │
│  • Add retrieved context with citations                      │
│  • Generate comprehensive legal answer                       │
│  • Append source reference list                              │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│                    Final Response                            │
│  • Main answer with inline citations [1], [2]...             │
│  • Source reference list at bottom                           │
│  • Metadata: retrieved_docs, context, citations              │
└─────────────────────────────────────────────────────────────┘
```

### System Components

```
┌─────────────────────────────────────────────────────────────┐
│                      Streamlit UI (app.py)                   │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐                   │
│  │   Chat   │  │ Analysis │  │ Database │                   │
│  │   Tab    │  │   Tab    │  │ Explorer │                   │
│  └──────────┘  └──────────┘  └──────────┘                   │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│              RAG Engine (rag_engine.py)                      │
│  ┌────────────────────────────────────────────────┐          │
│  │  LegalRAGEngine Class                          │          │
│  │  • search_hybrid()     : Vector + keyword      │          │
│  │  • re_rank_results()   : Multi-signal scoring  │          │
│  │  • format_context()    : Citation builder      │          │
│  │  • generate_response() : Gemini integration    │          │
│  │  • query()             : Main pipeline         │          │
│  └────────────────────────────────────────────────┘          │
└───────────────────────┬─────────────────────────────────────┘
                        │
            ┌───────────┴───────────┐
            │                       │
            ▼                       ▼
┌─────────────────────┐  ┌──────────────────────┐
│  ChromaDB           │  │  Google Gemini API   │
│  (chroma_db/)       │  │  • Embeddings        │
│  • 1,091 documents  │  │  • Generation        │
│  • Persistent store │  │  • API key auth      │
└─────────────────────┘  └──────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- **Python**: Version 3.11 or higher
- **Virtual Environment**: Activated Python environment
- **API Key**: Valid Google Gemini API key ([Get one here](https://makersuite.google.com/app/apikey))
- **OS**: Windows with PowerShell 5.1 (commands provided for this environment)

### Installation Steps

1. **Navigate to Project Directory**:

```powershell
cd D:\SecondYearRAG
```

2. **Activate Virtual Environment**:

```powershell
.venv311\Scripts\Activate.ps1
```

3. **Verify Required Packages** (should already be installed):

```powershell
pip list | Select-String -Pattern "streamlit|chromadb|google|python-dotenv"
```

Expected output:
```
chromadb                  0.x.x
google-generativeai       0.x.x
python-dotenv             1.x.x
streamlit                 1.x.x
```

4. **Configure API Key**:

Create/edit `.env` file in project root:

```env
GEMINI_KEY_1=your_google_gemini_api_key_here
```

### Launch Application

```powershell
streamlit run app.py
```

The application will automatically open in your browser at `http://localhost:8501`

---

## 📁 Project Structure

```
D:\SecondYearRAG/
├── app.py                          # Streamlit UI - Main entry point
├── rag_engine.py                   # Core RAG pipeline implementation
├── ingest.py                       # Data ingestion & ChromaDB population
├── test_rag.py                     # RAG engine testing utilities
├── verify_db.py                    # Database verification script
├── .env                            # API keys (DO NOT COMMIT TO GIT)
├── README.md                       # This file
│
├── chroma_db/                      # Persistent vector database
│   ├── chroma.sqlite3             # SQLite metadata store
│   └── 2bc8f41f-.../              # Vector embeddings storage
│
├── Dataset/                        # Source legal documents
│   ├── 250882_english_01042024_0-2.pdf                    # BSA Act
│   ├── 250883_english_01042024-2.pdf                      # BNS Act
│   ├── Bharatiya_Nagarik_Suraksha_Sanhita,_2023-2.pdf    # BNSS Act
│   └── laws_metadata.json         # Structured metadata for ingestion
│
└── __pycache__/                   # Python bytecode cache
```

### Key Files Description

| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI with 3 tabs: Chat, Analysis, Database Explorer |
| `rag_engine.py` | `LegalRAGEngine` class - hybrid search, re-ranking, generation |
| `ingest.py` | Parses PDFs/JSON, chunks documents, generates embeddings, populates ChromaDB |
| `verify_db.py` | Quick sanity checks on database contents |
| `test_rag.py` | Automated tests for RAG pipeline |

---

## 🎯 Usage Examples

### Web UI Usage

#### 1. Chat Interface (Main Tab)

**Quick Start Questions** (click buttons):
- 🔪 Murder (BNS)
- 🔓 Bail (BNSS)
- 📋 Section 302
- 📝 FIR Filing

**Custom Questions** (type in chat):

```
What is the punishment for murder under BNS?
```

**Response Format**:
```
Under the Bharatiya Nyaya Sanhita (BNS), the punishment for murder is 
outlined in Section 103 [1]. The offense is punishable with:

1. Death penalty, or
2. Imprisonment for life, and
3. Fine

Murder is defined as causing death with the intention of causing death 
or causing such bodily injury as is likely to cause death [2]...

**Sources Referenced:**
[1] Bharatiya Nyaya Sanhita (BNS) - Clause 103
[2] Bharatiya Nyaya Sanhita (BNS) - Clause 100
```

#### 2. Analysis Tab

Inspect the RAG pipeline internals:
- **Retrieved Documents**: See all documents used with relevance scores
- **Document Content**: Full text of each retrieved chunk
- **Metadata**: Source, clause, type information
- **LLM Context**: Exact prompt sent to Gemini including context and instructions

#### 3. Database Explorer Tab

- **Keyword Search**: Search across all 1,091 documents
- **System Registry**: View database statistics and model information

### Programmatic Usage

#### Basic Query

```python
from rag_engine import LegalRAGEngine

# Initialize engine
engine = LegalRAGEngine()

# Query with default parameters
result = engine.query(
    "What is the punishment for murder under BNS?",
    n_results=10,    # Retrieve 10 initial documents
    top_k=5          # Use top 5 after re-ranking
)

# Access response
print(result['response'])
```

#### Advanced Usage with Analysis

```python
from rag_engine import LegalRAGEngine

engine = LegalRAGEngine()

# Custom query with analysis
result = engine.query(
    "Explain bail provisions in BNSS",
    n_results=15,
    top_k=7
)

# Detailed analysis
print("=== Response ===")
print(result['response'])

print("\n=== Citations ===")
for cite in result['citations']:
    print(f"[{cite['index']}] {cite['source']} - Clause {cite['clause']}")
    print(f"    Relevance: {cite['relevance']:.4f}")

print("\n=== Retrieved Documents ===")
for doc in result['retrieved_docs']:
    print(f"Score: {doc['final_score']:.4f}")
    print(f"Source: {doc['metadata']['source']}")
    print(f"Content: {doc['content'][:200]}...")
    print()

print("\n=== Full Context Sent to LLM ===")
print(result['context'])
```

#### Multi-Turn Conversation

```python
engine = LegalRAGEngine()

# First query
result1 = engine.query("What is Section 103 in BNS?")
print(result1['response'])

# Follow-up (uses conversation history automatically)
result2 = engine.query("What are the defenses available?")
print(result2['response'])

# Clear history when starting new topic
engine.clear_history()
```

### Example Queries by Category

#### Specific Provisions
```
- "What is the punishment for murder under BNS?"
- "Explain Section 302 of BNS"
- "What is Clause 94 in BSA about?"
- "What are the provisions for theft in BNS?"
```

#### Procedural Questions
```
- "How to file an FIR under BNSS?"
- "What are the bail provisions in BNSS?"
- "Explain the arrest procedures"
- "What is the process for conducting a trial?"
```

#### Comparative Analysis
```
- "Compare theft and robbery in BNS"
- "Difference between IPC and BNS for murder"
- "How does BNSS differ from CrPC?"
```

#### Evidence & Trial
```
- "What is admissible evidence in BSA?"
- "How to cross-examine witnesses?"
- "What are the rules for electronic evidence?"
```

---

## 📈 Performance

### System Metrics

| Metric | Value |
|--------|-------|
| **Database Size** | 1,091 documents |
| **Embedding Dimension** | 768 (text-embedding-004) |
| **Vector Store** | ChromaDB (persistent SQLite) |
| **Semantic Search Latency** | ~0.5-1.0s |
| **LLM Generation Latency** | ~2-5s |
| **Total Query Time** | ~3-6s |
| **Concurrent Users** | 1 (single Streamlit instance) |

### Performance Tuning

**For Faster Responses**:
```python
result = engine.query(
    query,
    n_results=5,   # Reduce initial retrieval (default: 10)
    top_k=3        # Reduce context size (default: 5)
)
```

**For Better Accuracy**:
```python
result = engine.query(
    query,
    n_results=20,  # More comprehensive search
    top_k=10       # More context for LLM
)
```

---

## ⚙️ Configuration

### Environment Variables (.env)

```env
# Primary API key (required)
GEMINI_KEY_1=your_google_gemini_api_key

# Optional: Backup keys for rotation
GEMINI_KEY_2=backup_key_1
GEMINI_KEY_3=backup_key_2
```

### UI Configuration (Sidebar Settings)

**Initial Retrieval** (5-20):
- Number of documents retrieved from vector database
- Higher = more comprehensive but slower
- Default: 10

**Context Window** (3-10):
- Number of top documents sent to LLM after re-ranking
- Higher = more context but higher token cost
- Default: 5

### Code Configuration

#### Change Models

Edit `rag_engine.py`:

```python
# Change embedding model
query_embedding = genai.embed_content(
    model="models/text-embedding-004",  # Or: embedding-001
    content=query
)

# Change generation model
self.model = genai.GenerativeModel('gemini-2.5-flash')  # Or: gemini-pro
```

#### Adjust Search Behavior

Edit `rag_engine.py`:

```python
# More aggressive keyword boosting
def _boost_keyword_matches(self, results, keywords):
    boost_factor += 0.2  # Increased from 0.1

# Different re-ranking weights
def re_rank_results(self, query, results, top_k):
    if result["metadata"].get("type") != "metadata":
        score *= 1.5  # Increased from 1.2
```

#### Customize Prompt Template

Edit `rag_engine.py` in `generate_response()`:

```python
prompt = f"""You are an expert legal assistant specializing in Indian law.

[Your custom instructions here]

User Question: {query}
Context: {context}

Your custom output format...
"""
```

---

## 🐛 Troubleshooting

### Common Issues & Solutions

#### 1. API Key Errors

**Symptoms**:
```
Error generating response: API key not valid
```

**Solutions**:
- Verify `.env` file exists in project root
- Check API key is valid at [Google AI Studio](https://makersuite.google.com/app/apikey)
- Ensure no extra spaces or quotes around key in `.env`
- Try regenerating API key

#### 2. Database Not Found

**Symptoms**:
```
Collection 'indian_laws' not found
```

**Solution**:
```powershell
python ingest.py
```

This will rebuild the ChromaDB database from source documents.

#### 3. Slow Response Times

**Symptoms**:
- Queries taking >10 seconds
- UI freezing during search

**Solutions**:
1. Reduce search parameters in sidebar:
   - Initial Retrieval: 5-8
   - Context Window: 3-4

2. Check network connection to Google API

3. Verify database size:
```powershell
python verify_db.py
```

#### 4. Port Already in Use

**Symptoms**:
```
Address already in use: 8501
```

**Solution**:
```powershell
streamlit run app.py --server.port 8502
```

#### 5. Empty/Irrelevant Results

**Symptoms**:
- No citations returned
- Response says "context doesn't answer the question"

**Solutions**:
1. Increase `n_results` in sidebar (try 15-20)
2. Rephrase query with more specific legal terms
3. Include section/clause numbers if known
4. Verify database content:
```powershell
python verify_db.py
```

#### 6. Module Import Errors

**Symptoms**:
```
ModuleNotFoundError: No module named 'chromadb'
```

**Solution**:
```powershell
pip install -r requirements.txt
```

Or install individually:
```powershell
pip install streamlit chromadb google-generativeai python-dotenv
```

---

## 🔧 Advanced Topics

### Rebuilding the Database

If you add new documents or modify existing ones:

```powershell
# Backup existing database (optional)
Copy-Item -Recurse chroma_db chroma_db_backup

# Rebuild database
python ingest.py

# Verify new database
python verify_db.py
```

### Testing RAG Engine

Run automated tests:

```powershell
python test_rag.py
```

Or test specific queries:

```python
from rag_engine import LegalRAGEngine

engine = LegalRAGEngine()

test_queries = [
    "What is the punishment for murder under BNS?",
    "Explain bail provisions in BNSS",
    "What is admissible evidence in BSA?"
]

for query in test_queries:
    result = engine.query(query)
    print(f"\nQuery: {query}")
    print(f"Response: {result['response'][:200]}...")
    print(f"Citations: {len(result['citations'])}")
```

### Exporting Conversations

```python
import json
from rag_engine import LegalRAGEngine

engine = LegalRAGEngine()

# Have some conversations...
engine.query("Question 1")
engine.query("Question 2")

# Export history
with open("conversation_history.json", "w") as f:
    json.dump(engine.chat_history, f, indent=2)
```

---

## 📚 Best Practices Implemented

This system follows production RAG best practices:

1. **Hybrid Search**: Combines semantic embeddings with keyword matching for better recall
2. **Multi-Stage Retrieval**: Initial broad search → focused re-ranking for precision
3. **Citation Tracking**: Maintains source provenance throughout pipeline
4. **Context Optimization**: Balances comprehensive context vs. token efficiency
5. **Conversational Memory**: Leverages prior turns for coherent multi-turn dialogue
6. **Error Handling**: Graceful degradation with informative error messages
7. **Modular Architecture**: Clear separation of concerns for maintainability
8. **Prompt Engineering**: Legal-domain-specific prompts for accurate responses
9. **Metadata Preservation**: Tracks source, clause, relevance at each stage
10. **User Experience**: Real-time feedback, configurable parameters, analysis tools

---

## 📄 License & Disclaimer

**Educational Use Only**: This system is designed for informational and educational purposes. It does not constitute legal advice, legal representation, or any form of professional legal service.

**Limitations**:
- Responses are generated by AI and may contain errors or omissions
- Legal interpretations should be verified with qualified legal professionals
- Not a substitute for proper legal counsel
- Database may not reflect latest amendments or interpretations

**Usage**: By using this system, you acknowledge that you understand these limitations and will not rely solely on AI-generated responses for legal decisions.

---

## 🙏 Acknowledgments

**Technologies**:
- [Streamlit](https://streamlit.io/) - Modern web UI framework
- [ChromaDB](https://www.trychroma.com/) - High-performance vector database
- [Google Gemini](https://deepmind.google/technologies/gemini/) - State-of-the-art AI models
- [Python](https://www.python.org/) - Core programming language

**Legal Documents**:
- Bharatiya Nyaya Sanhita (BNS) - Indian Penal Code replacement
- Bharatiya Nagarik Suraksha Sanhita (BNSS) - Criminal Procedure Code replacement
- Bharatiya Sakshya Adhiniyam (BSA) - Indian Evidence Act replacement

---

**Built with ❤️ for accessible legal information**
