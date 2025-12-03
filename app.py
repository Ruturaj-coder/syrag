import streamlit as st
import time
from rag_engine import LegalRAGEngine
import chromadb

# 1. Page Configuration: Clean and Simple
st.set_page_config(
    page_title="Indian Legal AI",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Initialize Session State (Logic remains the same)
if "rag_engine" not in st.session_state:
    with st.spinner("Initializing System..."):
        st.session_state.rag_engine = LegalRAGEngine()
        st.session_state.chat_history = []
        st.session_state.query_count = 0

if "search_params" not in st.session_state:
    st.session_state.search_params = {"n_results": 10, "top_k": 5}

if "selected_question" not in st.session_state:
    st.session_state.selected_question = None

# 3. Sidebar: Native Streamlit Controls
with st.sidebar:
    st.header("⚙️ Settings")
    
    with st.expander("Search Configuration"):
        st.session_state.search_params["n_results"] = st.slider(
            "Initial Retrieval", 5, 20, st.session_state.search_params["n_results"]
        )
        st.session_state.search_params["top_k"] = st.slider(
            "Context Window", 3, 10, st.session_state.search_params["top_k"]
        )

    st.divider()
    
    # Native Metrics
    stats = st.session_state.rag_engine.get_stats()
    col1, col2 = st.columns(2)
    col1.metric("Docs", stats["total_documents"])
    col2.metric("Chats", st.session_state.query_count)

    st.divider()
    
    # Simple Actions
    if st.button("Clear Conversation", use_container_width=True, type="primary"):
        st.session_state.rag_engine.clear_history()
        st.session_state.chat_history = []
        st.session_state.query_count = 0
        st.rerun()
        
    st.markdown("---")
    st.caption(f"Backend: Gemini 2.5 Flash | Vector DB: ChromaDB")

# 4. Main Interface
st.title("⚖️ Indian Legal AI Assistant")
st.caption("Expert guidance on BNS, BNSS & BSA")

# Tabs for organization
tab_chat, tab_context, tab_explore = st.tabs(["💬 Chat", "🔍 Analysis", "📂 Database"])

# --- TAB 1: CHAT INTERFACE ---
with tab_chat:
    # Quick Prompts (Using standard columns)
    if not st.session_state.chat_history:
        st.info("👋 Select a topic or type your question below.")
        q_col1, q_col2, q_col3, q_col4 = st.columns(4)
        if q_col1.button("🔪 Murder (BNS)", use_container_width=True):
            st.session_state.selected_question = "What is the punishment for murder under BNS?"
        if q_col2.button("🔓 Bail (BNSS)", use_container_width=True):
            st.session_state.selected_question = "Explain bail provisions in BNSS"
        if q_col3.button("📋 Section 302", use_container_width=True):
            st.session_state.selected_question = "What is Section 302 about?"
        if q_col4.button("📝 FIR Filing", use_container_width=True):
            st.session_state.selected_question = "How to file an FIR?"

    # Display Chat History using st.chat_message (Native Component)
    for chat in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(chat['query'])
        
        with st.chat_message("assistant"):
            st.write(chat['response'])
            
            # Citations in a clean native expander
            if chat.get('citations'):
                with st.expander(f"Reference Sources ({len(chat['citations'])})"):
                    for cite in chat['citations']:
                        st.markdown(f"**[{cite['index']}] {cite['source']}** (Clause {cite['clause']})")
                        st.caption(f"Relevance: {cite['relevance']:.2f}")

    # Input Area
    user_input = st.chat_input("Ask a legal question...")
    
    # Handle Input (Text or Button)
    active_query = user_input or st.session_state.selected_question
    
    if active_query:
        st.session_state.selected_question = None # Reset button state
        
        # Display immediately
        with st.chat_message("user"):
            st.write(active_query)

        # Process
        with st.chat_message("assistant"):
            # st.status is the modern replacement for spinner
            with st.status("Analyzing legal documents...", expanded=True) as status:
                start_time = time.time()
                
                status.write("🔍 Searching Vector DB...")
                result = st.session_state.rag_engine.query(
                    active_query,
                    n_results=st.session_state.search_params["n_results"],
                    top_k=st.session_state.search_params["top_k"]
                )
                
                status.write("🧠 Generating answer with Gemini...")
                elapsed = time.time() - start_time
                status.update(label=f"Complete ({elapsed:.2f}s)", state="complete", expanded=False)

            st.write(result['response'])
            
            # Save history
            st.session_state.chat_history.append({
                'query': active_query,
                'response': result['response'],
                'citations': result['citations'],
                'retrieved_docs': result['retrieved_docs'],
                'context': result['context'],
                'elapsed_time': elapsed
            })
            st.session_state.query_count += 1
            st.rerun()

# --- TAB 2: ANALYSIS ---
with tab_context:
    if st.session_state.chat_history:
        last_chat = st.session_state.chat_history[-1]
        
        st.subheader("Context Analysis")
        st.text(f"Query: {last_chat['query']}")
        
        # Display retrieved docs as a clean list
        for i, doc in enumerate(last_chat['retrieved_docs']):
            with st.expander(f"📄 {doc['metadata']['source']} - Clause {doc['metadata'].get('clause', '?')}"):
                st.markdown(f"**Score:** {doc.get('final_score', 0):.4f}")
                st.markdown("---")
                st.caption(doc['content'])
                st.json(doc['metadata'])
                
        st.subheader("Raw LLM Context")
        with st.expander("Show Full Prompt Context"):
            st.code(last_chat['context'])
    else:
        st.info("Start a chat to see analysis here.")

# --- TAB 3: EXPLORE ---
with tab_explore:
    st.subheader("Database Explorer")
    
    col_search, col_act = st.columns([3, 1])
    search_term = col_search.text_input("Keyword Search", placeholder="Search within documents...")
    
    if search_term:
        results = st.session_state.rag_engine.search_hybrid(search_term, n_results=5)
        for res in results:
            st.markdown(f"**{res['metadata']['source']}**")
            st.caption(res['content'][:300] + "...")
            st.divider()
            
    # Quick Stats
    with st.expander("System Registry"):
        st.json({
            "Total Documents": 1091,
            "Models": ["Gemini 2.5 Flash", "text-embedding-004"],
            "Database": "ChromaDB"
        })