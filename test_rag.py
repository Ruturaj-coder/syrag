from rag_engine import LegalRAGEngine

print("🔧 Initializing RAG Engine...")
engine = LegalRAGEngine()

print("✅ Engine initialized!")
print(f"📊 Total documents: {engine.get_stats()['total_documents']}")

print("\n" + "="*80)
print("🧪 Testing query: 'What is the punishment for murder under BNS?'")
print("="*80 + "\n")

result = engine.query('What is the punishment for murder under BNS?', n_results=5, top_k=3)

print("📝 Response:")
print(result['response'])
print(f"\n📚 Number of citations: {len(result['citations'])}")
