"""
Advanced RAG Engine for Indian Legal Acts
Implements best practices: Hybrid search, re-ranking, citation tracking, context management
"""

import os
import re
from typing import List, Dict, Tuple
from dotenv import load_dotenv
import google.generativeai as genai
import chromadb
from chromadb.config import Settings

load_dotenv()

class LegalRAGEngine:
    def __init__(self, db_path: str = "./chroma_db", collection_name: str = "indian_laws"):
        """Initialize RAG engine with ChromaDB and Gemini"""
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_collection(name=collection_name)
        
        # Initialize Gemini for generation
        self.api_key = os.getenv("GEMINI_KEY_1")
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel('gemini-2.5-flash')
        
        # Chat history for conversational context
        self.chat_history = []
        
    def search_hybrid(self, query: str, n_results: int = 10) -> List[Dict]:
        """
        Hybrid search: Semantic + keyword matching
        Returns diverse, relevant results
        """
        
        # Generate query embedding
        genai.configure(api_key=self.api_key)
        query_embedding = genai.embed_content(
            model="models/text-embedding-004",
            content=query
        )["embedding"]
        
        # Semantic search with ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        formatted_results = []
        for i in range(len(results["ids"][0])):
            formatted_results.append({
                "id": results["ids"][0][i],
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
                "relevance_score": 1 / (1 + results["distances"][0][i])  # Convert distance to score
            })
        
        # Simple keyword boosting for legal terms
        legal_keywords = self._extract_legal_keywords(query)
        if legal_keywords:
            formatted_results = self._boost_keyword_matches(formatted_results, legal_keywords)
        
        # Sort by relevance score
        formatted_results.sort(key=lambda x: x["relevance_score"], reverse=True)
        
        return formatted_results
    
    def _extract_legal_keywords(self, query: str) -> List[str]:
        """Extract important legal keywords from query"""
        legal_terms = [
            "section", "clause", "act", "bns", "bnss", "bsa",
            "bharatiya nyaya sanhita", "bharatiya nagarik suraksha sanhita",
            "bharatiya sakshya adhiniyam", "ipc", "crpc", "evidence act",
            "punishment", "offense", "bail", "arrest", "trial", "appeal",
            "murder", "theft", "assault", "defamation", "fraud"
        ]
        
        query_lower = query.lower()
        found_keywords = [term for term in legal_terms if term in query_lower]
        
        # Extract section/clause numbers (e.g., "section 302", "clause 94")
        section_matches = re.findall(r'\b(?:section|clause)\s+(\d+)\b', query_lower)
        found_keywords.extend(section_matches)
        
        return found_keywords
    
    def _boost_keyword_matches(self, results: List[Dict], keywords: List[str]) -> List[Dict]:
        """Boost relevance score for documents containing keywords"""
        for result in results:
            content_lower = result["content"].lower()
            boost_factor = 1.0
            
            for keyword in keywords:
                if keyword in content_lower:
                    boost_factor += 0.1  # 10% boost per keyword match
            
            result["relevance_score"] *= boost_factor
        
        return results
    
    def re_rank_results(self, query: str, results: List[Dict], top_k: int = 5) -> List[Dict]:
        """
        Re-rank results using more sophisticated relevance scoring
        Considers: semantic similarity, keyword overlap, source quality
        """
        
        for result in results:
            score = result["relevance_score"]
            
            # Boost primary legal acts over metadata
            if result["metadata"].get("type") != "metadata":
                score *= 1.2
            
            # Boost specific sections/clauses over general content
            if "Clause/Section:" in result["content"] and "unknown" not in result["content"]:
                score *= 1.15
            
            result["final_score"] = score
        
        # Sort by final score
        results.sort(key=lambda x: x["final_score"], reverse=True)
        
        return results[:top_k]
    
    def format_context(self, results: List[Dict]) -> Tuple[str, List[Dict]]:
        """
        Format retrieved documents into context for LLM
        Returns: (context_string, citations)
        """
        context_parts = []
        citations = []
        
        for idx, result in enumerate(results, 1):
            source = result["metadata"].get("source", "Unknown")
            clause = result["metadata"].get("clause", "N/A")
            content = result["content"]
            
            # Clean and format content
            content_lines = content.split("\n")
            clean_content = "\n".join(line.strip() for line in content_lines if line.strip())
            
            # Add to context with citation marker
            context_parts.append(f"[{idx}] Source: {source} (Clause: {clause})\n{clean_content}\n")
            
            # Store citation info
            citations.append({
                "index": idx,
                "source": source,
                "clause": clause,
                "relevance": result.get("final_score", result.get("relevance_score", 0))
            })
        
        context = "\n---\n".join(context_parts)
        return context, citations
    
    def generate_response(self, query: str, context: str, citations: List[Dict]) -> str:
        """
        Generate response using Gemini with retrieved context
        Includes citation handling and legal-aware prompting
        """
        
        # Build conversation history context
        history_context = ""
        if self.chat_history:
            recent_history = self.chat_history[-3:]  # Last 3 turns
            history_context = "\n".join([
                f"Previous Q: {h['query']}\nPrevious A: {h['response'][:200]}..."
                for h in recent_history
            ])
        
        # Construct prompt with legal expertise guidance
        prompt = f"""You are an expert legal assistant specializing in Indian law, particularly the new Bharatiya Nyaya Sanhita (BNS), Bharatiya Nagarik Suraksha Sanhita (BNSS), and Bharatiya Sakshya Adhiniyam (BSA).

{f"Previous Conversation Context:{chr(10)}{history_context}{chr(10)}" if history_context else ""}

User Question: {query}

Retrieved Legal Context:
{context}

Instructions:
1. Answer the question accurately based on the provided legal context
2. Cite sources using [1], [2], etc. when referencing specific provisions
3. Explain legal concepts in clear, accessible language
4. If the context doesn't fully answer the question, state what's missing
5. Highlight important legal implications or procedures
6. Use proper legal terminology but explain complex terms
7. Structure your response clearly with headings if needed

Provide a comprehensive, accurate response:"""

        # Generate response with streaming support
        try:
            response = self.model.generate_content(prompt)
            answer = response.text
            
            # Add citation details at the end
            if citations:
                citation_text = "\n\n**Sources Referenced:**\n"
                for cite in citations:
                    citation_text += f"[{cite['index']}] {cite['source']} - Clause {cite['clause']}\n"
                answer += citation_text
            
            return answer
            
        except Exception as e:
            return f"Error generating response: {str(e)}\n\nPlease try rephrasing your question or check your API key."
    
    def query(self, user_query: str, n_results: int = 10, top_k: int = 5) -> Dict:
        """
        Main RAG pipeline: Search -> Re-rank -> Generate -> Track citations
        """
        
        # Step 1: Hybrid search
        search_results = self.search_hybrid(user_query, n_results=n_results)
        
        # Step 2: Re-rank results
        top_results = self.re_rank_results(user_query, search_results, top_k=top_k)
        
        # Step 3: Format context with citations
        context, citations = self.format_context(top_results)
        
        # Step 4: Generate response
        response = self.generate_response(user_query, context, citations)
        
        # Step 5: Store in chat history
        self.chat_history.append({
            "query": user_query,
            "response": response,
            "citations": citations
        })
        
        return {
            "response": response,
            "citations": citations,
            "retrieved_docs": top_results,
            "context": context
        }
        
        # Step 2: Re-rank results
        top_results = self.re_rank_results(user_query, search_results, top_k=top_k)
        
        # Step 3: Format context with citations
        context, citations = self.format_context(top_results)
        
        # Step 4: Generate response
        response = self.generate_response(user_query, context, citations)
        
        # Step 5: Store in chat history
        self.chat_history.append({
            "query": user_query,
            "response": response,
            "citations": citations
        })
        
        return {
            "response": response,
            "citations": citations,
            "retrieved_docs": top_results,
            "context": context
        }
    
    def clear_history(self):
        """Clear conversation history"""
        self.chat_history = []
    
    def get_stats(self) -> Dict:
        """Get database statistics"""
        return {
            "total_documents": self.collection.count(),
            "chat_turns": len(self.chat_history),
            "collection_name": self.collection.name
        }


# Standalone function for quick testing
def test_rag():
    """Test the RAG engine"""
    engine = LegalRAGEngine()
    
    test_queries = [
        "What is the punishment for murder under BNS?",
        "Explain the bail provisions in BNSS",
        "What is the evidence admissibility criteria in BSA?"
    ]
    
    for query in test_queries:
        print(f"\n{'='*80}")
        print(f"Query: {query}")
        print(f"{'='*80}")
        
        result = engine.query(query)
        print(result["response"])
        print(f"\nCitations: {len(result['citations'])} sources used")


if __name__ == "__main__":
    test_rag()
