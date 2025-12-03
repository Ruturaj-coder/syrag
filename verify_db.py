import chromadb

client = chromadb.PersistentClient(path='./chroma_db')
collection = client.get_collection('indian_laws')

print(f'✅ Total documents in vector DB: {collection.count()}')
print(f'\n📄 Sample documents:')

result = collection.peek(3)
for i in range(min(3, len(result['ids']))):
    print(f'\n  Document {i+1}:')
    print(f'    ID: {result["ids"][i]}')
    print(f'    Source: {result["metadatas"][i]["source"]}')
    print(f'    Content: {result["documents"][i][:200]}...')
