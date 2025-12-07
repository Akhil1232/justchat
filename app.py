import streamlit as st
import pandas as pd
import os
from whatsapp_processor import WhatsAppProcessor
from vector_store import EnhancedVectorStore
from rag_agent import WhatsAppRAGAgent
from config import Config
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json
from preprocess_whatsapp import WhatsAppPreprocessor

# Page configuration
st.set_page_config(
    page_title="WhatsApp Chat Analyzer with AI",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)
def make_json_serializable(obj):
    """Convert pandas/datetime objects to JSON-serializable format"""
    import pandas as pd
    from datetime import datetime, date
    
    if isinstance(obj, dict):
        return {
            str(k): make_json_serializable(v) 
            for k, v in obj.items()
        }
    elif isinstance(obj, list):
        return [make_json_serializable(item) for item in obj]
    elif isinstance(obj, (datetime, date, pd.Timestamp)):
        return obj.isoformat()
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    else:
        return str(obj)

# Initialize session state
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'rag_agent' not in st.session_state:
    st.session_state.rag_agent = None
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'whatsapp_data' not in st.session_state:
    st.session_state.whatsapp_data = None
if 'analytics' not in st.session_state:
    st.session_state.analytics = {}
if 'processor' not in st.session_state:
    st.session_state.processor = None

# ✨ AUTO-LOAD EXISTING DATA ON STARTUP
if 'auto_load_attempted' not in st.session_state:
    st.session_state.auto_load_attempted = False

if not st.session_state.auto_load_attempted and not st.session_state.data_loaded:
    try:
        from chromadb import PersistentClient
        from chromadb.config import Settings
        
        client = PersistentClient(
            path=Config.CHROMA_DB_PATH,
            settings=Settings(anonymized_telemetry=False, allow_reset=True)
        )
        
        collections = client.list_collections()
        target_exists = any(c.name == Config.COLLECTION_NAME for c in collections)
        
        if target_exists:
            vector_store = EnhancedVectorStore(collection_name=Config.COLLECTION_NAME)
            
            if vector_store.get_collection_count() > 0:
                st.session_state.vector_store = vector_store
                agent = WhatsAppRAGAgent(vector_store)
                
                # ✅ LOAD ANALYTICS FROM FILE
                analytics_file = os.path.join(Config.CHROMA_DB_PATH, 'analytics.json')
                if os.path.exists(analytics_file):
                    with open(analytics_file, 'r') as f:
                        agent.analytics_data = json.load(f)
                        st.session_state.analytics = agent.analytics_data
                    print(f"✓ Analytics loaded from {analytics_file}")
                else:
                    agent.analytics_data = {}
                    print("⚠ No analytics file found")
                
                st.session_state.rag_agent = agent
                st.session_state.data_loaded = True
    
    except Exception as e:
        pass  # Silently fail
    
    finally:
        st.session_state.auto_load_attempted = True

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #25D366 0%, #128C7E 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        animation: fadeIn 0.3s;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .user-message {
        background: linear-gradient(135deg, #E3F2FD 0%, #BBDEFB 100%);
        border-left: 4px solid #2196F3;
    }
    .assistant-message {
        background: linear-gradient(135deg, #F1F8E9 0%, #DCEDC8 100%);
        border-left: 4px solid #4CAF50;
    }
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #128C7E;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #666;
        margin-top: 0.5rem;
    }
    .source-box {
        background-color: #FFF9C4;
        border: 1px solid #FBC02D;
        border-radius: 0.3rem;
        padding: 0.75rem;
        margin-top: 0.5rem;
        font-size: 0.85rem;
    }
    .success-box {
        background: linear-gradient(135deg, #D4EDDA 0%, #C3E6CB 100%);
        border-left: 4px solid #28A745;
        padding: 1rem;
        border-radius: 0.3rem;
        margin: 1rem 0;
    }
    .info-box {
        background: linear-gradient(135deg, #D1ECF1 0%, #BEE5EB 100%);
        border-left: 4px solid #17A2B8;
        padding: 1rem;
        border-radius: 0.3rem;
        margin: 1rem 0;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #25D366 0%, #128C7E 100%);
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        border-radius: 0.3rem;
        font-weight: 600;
        transition: transform 0.2s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="main-header">💬 WhatsApp Chat Analyzer with AI</div>', unsafe_allow_html=True)
# st.markdown('<div class="sub-header">Powered by LangChain, LangGraph & GPT-4</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Configuration")
    
    # ========== DATA STATUS INDICATOR ==========
    st.markdown("---")
    if st.session_state.data_loaded:
        st.success("✅ **Data Loaded & Ready**")
        if st.session_state.vector_store:
            doc_count = st.session_state.vector_store.get_collection_count()
            st.metric("📊 Documents", f"{doc_count:,}")
        
        with st.expander("🗄️ Database Info"):
            st.write(f"**Collection:** {Config.COLLECTION_NAME}")
            st.write(f"**Path:** {Config.CHROMA_DB_PATH}")
            st.write(f"**Embedding:** {Config.EMBEDDING_MODEL}")
    else:
        st.info("ℹ️ **No Data Loaded**")
    
    st.markdown("---")
    
    # ========== LOAD EXISTING DATA (if not loaded) ==========
    if not st.session_state.data_loaded:
        st.subheader("💾 Load Existing Data")
        
        try:
            from chromadb import PersistentClient
            from chromadb.config import Settings
            
            client = PersistentClient(
                path=Config.CHROMA_DB_PATH,
                settings=Settings(anonymized_telemetry=False, allow_reset=True)
            )
            
            collections = client.list_collections()
            
            if collections:
                for collection in collections:
                    col_count = collection.count()
                    if col_count > 0:
                        st.info(f"📊 **{collection.name}**: {col_count:,} docs")
                
                if st.button("📂 Load Existing Data", type="primary", use_container_width=True):
                    with st.spinner("Loading existing data..."):
                        try:
                            vector_store = EnhancedVectorStore(collection_name=Config.COLLECTION_NAME)
                            
                            if vector_store.get_collection_count() > 0:
                                st.session_state.vector_store = vector_store
                                agent = WhatsAppRAGAgent(vector_store)
                                
                                # ✅ LOAD ANALYTICS FROM FILE
                                analytics_file = os.path.join(Config.CHROMA_DB_PATH, 'analytics.json')
                                if os.path.exists(analytics_file):
                                    with open(analytics_file, 'r') as f:
                                        agent.analytics_data = json.load(f)
                                        st.session_state.analytics = agent.analytics_data
                                    print(f"✓ Analytics loaded from {analytics_file}")
                                else:
                                    agent.analytics_data = {}
                                    print("⚠ No analytics file found")
                                
                                st.session_state.rag_agent = agent
                                st.session_state.data_loaded = True
                                
                                st.success("✅ Loaded successfully!")
                                st.balloons()
                                st.rerun()
                            else:
                                st.error("❌ Collection is empty!")
                        
                        except Exception as e:
                            st.error(f"❌ Error: {str(e)}")
            else:
                st.warning("⚠️ No existing data found")
        
        except Exception as e:
            st.info("ℹ️ No previous data detected")
        
        st.markdown("---")
    
    # ========== FILE UPLOAD ==========
    if not st.session_state.data_loaded:
        st.subheader("📤 Upload New Data")
        uploaded_file = st.file_uploader(
            "Upload WhatsApp Chat CSV",
            type=['csv'],
            help="Upload your WhatsApp chat data"
        )
    else:
        st.markdown("---")
        st.subheader("📤 Upload New Data")
        
        st.warning("⚠️ **Warning:** Uploading will REPLACE existing data!")
        
        show_upload = st.checkbox("I want to replace existing data")
        
        if show_upload:
            uploaded_file = st.file_uploader(
                "Upload WhatsApp Chat CSV",
                type=['csv'],
                help="This will REPLACE all existing data"
            )
        else:
            uploaded_file = None
    
    # ========== PROCESSING OPTIONS (only if file uploaded) ==========
    if uploaded_file is not None:
        st.subheader("📊 Processing Options")
        
        strategy = st.selectbox(
            "Chunking Strategy",
            options=['conversation', 'temporal', 'hybrid'],
            index=0,
            help="How to organize messages for analysis"
        )
        
        chunk_size = st.slider(
            "Messages per Chunk",
            min_value=5,
            max_value=30,
            value=15,
            help="Number of messages in each conversation chunk"
        )
        
        time_gap = st.slider(
            "Conversation Gap (minutes)",
            min_value=15,
            max_value=180,
            value=60,
            help="Time gap to consider as new conversation"
        )
        
        if st.button("🚀 Process WhatsApp Data", type="primary", use_container_width=True):
            # ADD THESE PROGRESS INDICATORS:
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                status_text.text("📂 Saving uploaded file...")
                progress_bar.progress(5)
                
                # Save uploaded file temporarily
                from pathlib import Path

                from pathlib import Path

                safe_temp_dir = Path.home() / "justchat_temp"
                safe_temp_dir.mkdir(exist_ok=True)

                temp_file_path = safe_temp_dir / uploaded_file.name  # ✅ full file path

                with open(temp_file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                status_text.text("📊 Loading and validating WhatsApp data...")
                progress_bar.progress(10)
                
                # Process WhatsApp data
                processor = WhatsAppProcessor()
                df = processor.load_file(temp_file_path)
                preproc = WhatsAppPreprocessor(enable_lang_detect=True, merge_short_msgs=True)
                df = preproc.preprocess_dataframe(df)
                # 🧹 Advanced WhatsApp message cleanup
                import re

                # Define unwanted patterns to drop
                unwanted_patterns = [
                    r'^\[Media',                  # [Media omitted], [Media/No Text]
                    r'^\[Sticker',                # Stickers
                    r'^\[Photo',                  # Photos
                    r'^Messages and calls are end-to-end encrypted',  # system message
                    r'.*joined using invite link.*',  # joined messages
                    r'.*left.*',                  # left group
                    r'^This message was deleted', # deleted messages
                    r'^You deleted this message', # self-deleted messages
                    r'^Missed voice call',        # missed calls
                    r'^Missed video call',        # missed calls
                    r'^\s*$',                     # empty rows
                ]

                # Combine into one regex
                unwanted_regex = re.compile('|'.join(unwanted_patterns), re.IGNORECASE)

                # Remove rows matching unwanted patterns
                before = len(df)
                df = df[~df["Message_Content"].astype(str).str.match(unwanted_regex, na=False)]
                after = len(df)

                print(f"🧹 Cleaned WhatsApp data: removed {before - after} unwanted messages, kept {after}")

                if "Language" in df.columns:
                    lang_counts = df["Language"].value_counts().to_dict()
                    print(f"🌐 Detected Languages: {lang_counts}")

                    st.info("🌐 **Language Detection Summary**")
                    st.write(pd.DataFrame({
                        "Language": list(lang_counts.keys()),
                        "Message Count": list(lang_counts.values())
                    }))
                
                st.session_state.whatsapp_data = df
                st.session_state.processor = processor
                
                status_text.text("📈 Generating analytics...")
                progress_bar.progress(20)
                
                # Get analytics
                st.session_state.analytics = processor.get_analytics_summary()
                # ✅ Add language distribution to analytics
                if "Language" in df.columns:
                    st.session_state.analytics["language_distribution"] = df["Language"].value_counts().to_dict()

                # ✅ SAVE ANALYTICS TO FILE
                analytics_file = os.path.join(Config.CHROMA_DB_PATH, 'analytics.json')
                os.makedirs(Config.CHROMA_DB_PATH, exist_ok=True)  # ← ADD THIS LINE
                serializable_analytics = make_json_serializable(st.session_state.analytics)
                with open(analytics_file, 'w') as f:
                    json.dump(serializable_analytics, f, indent=2)
                print(f"✓ Analytics saved to {analytics_file}")

                status_text.text(f"🧵 Preparing documents with '{strategy}' strategy...")
                progress_bar.progress(30)
                
                # Terminal logging
                print("\n" + "="*70)
                print("🚀 STARTING WHATSAPP CHAT PROCESSING")
                print("="*70)
                print(f"📁 File: {uploaded_file.name}")
                print(f"📊 Total messages: {len(df):,}")
                print(f"🧵 Strategy: {strategy}")
                print(f"📦 Chunk size: {chunk_size}")
                print(f"⏱️  Time gap: {time_gap} minutes")
                print("="*70 + "\n")
                
                documents = processor.prepare_documents(
                    strategy=strategy,
                    conversation_size=chunk_size,
                    time_gap_minutes=time_gap
                )
                
                status_text.text(f"✅ Created {len(documents)} document chunks")
                progress_bar.progress(50)
                
                status_text.text("🗄️ Initializing vector store...")
                progress_bar.progress(55)
                
                # Initialize vector store
                vector_store = EnhancedVectorStore()
                
                status_text.text("🧠 Generating embeddings (this may take a few minutes)...")
                progress_bar.progress(60)
                
                # Add documents with progress
                vector_store.add_documents(documents, show_progress=True)
                
                status_text.text("💾 Storing vectors in database...")
                progress_bar.progress(85)
                
                st.session_state.vector_store = vector_store
                
                status_text.text("🤖 Initializing AI agent...")
                progress_bar.progress(90)
                
                # Initialize RAG agent
                agent = WhatsAppRAGAgent(vector_store)
                agent.analytics_data = st.session_state.analytics  # ✅ Add this
                st.session_state.rag_agent = agent
                st.session_state.data_loaded = True
                
                status_text.text("🧹 Cleaning up...")
                progress_bar.progress(95)
                
                # Clean up temp file
                os.remove(temp_file_path)
                
                status_text.text("✅ Processing complete!")
                progress_bar.progress(100)
                
                print("\n" + "="*70)
                print("✅ WHATSAPP CHAT PROCESSING COMPLETE")
                print("="*70)
                
                st.success("✅ WhatsApp data processed successfully!")
                st.balloons()
                
                # Clear progress indicators after 2 seconds
                import time
                time.sleep(2)
                progress_bar.empty()
                status_text.empty()
                
                st.rerun()
                
            except Exception as e:
                progress_bar.empty()
                status_text.empty()
                st.error(f"❌ Error processing file: {str(e)}")
                print(f"\n❌ ERROR: {str(e)}\n")
                import traceback
                print(traceback.format_exc())
                if os.path.exists(temp_file_path):
                    os.remove(temp_file_path)

    if st.session_state.data_loaded:
        st.markdown("---")
        st.subheader("📈 Data Overview")
        
        if st.session_state.analytics:
            overview = st.session_state.analytics.get('overview', {})
            
            if overview:
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Messages", f"{overview.get('total_messages', 0):,}")
                with col2:
                    st.metric("Contacts", overview.get('unique_contacts', 0))
        
        # Analytics Report
        if st.button("📊 Generate AI Report", use_container_width=True):
            with st.spinner("Generating report..."):
                try:
                    if st.session_state.analytics:
                        report = st.session_state.rag_agent.generate_analytics_report(
                            st.session_state.analytics
                        )
                        st.info(report)
                    else:
                        st.warning("No analytics available")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
        
        # Clear data button
        st.markdown("---")
        if st.button("🗑️ Clear All Data", key="clear_data_btn_1", use_container_width=True):
            if st.session_state.vector_store:
                st.session_state.vector_store.clear_collection()
            st.session_state.data_loaded = False
            st.session_state.chat_history = []
            st.session_state.whatsapp_data = None
            st.session_state.analytics = {}
            st.success("✅ Data cleared!")
            st.rerun()
    

# Main content area
if not st.session_state.data_loaded:
    # Welcome screen
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("""
            <div class="info-box">
                <h3>👋 Welcome to WhatsApp Chat Analyzer!</h3>
                <p><strong>How to get started:</strong></p>
                <ol>
                    <li>Export your WhatsApp chat data as CSV</li>
                    <li>Upload the CSV file using the sidebar</li>
                    <li>Click "Process WhatsApp Data"</li>
                    <li>Start asking questions about your chats!</li>
                </ol>
            </div>
        """, unsafe_allow_html=True)
        
    

else:
    # Create tabs
    tab1, = st.tabs(["💬 Chat"])
    
    with tab1:
        # Chat interface
        st.subheader("Ask questions about your WhatsApp chats")
        
        # Suggested questions
        # Suggested questions
        # if not st.session_state.chat_history:
        #     with st.expander("💡 Suggested Questions", expanded=True):
        #         try:
        #             suggested = st.session_state.rag_agent.get_suggested_questions(
        #                 st.session_state.analytics
        #             )
        #             cols = st.columns(2)
        #             for i, question in enumerate(suggested):
        #                 with cols[i % 2]:
        #                     if st.button(question, key=f"suggested_{i}"):
        #                         # Add to chat
        #                         st.session_state.chat_history.append({
        #                             'role': 'user',
        #                             'content': question
        #                         })
                                
        #                         # Generate answer
        #                         with st.spinner("Analyzing..."):
        #                             result = st.session_state.rag_agent.generate_answer(question)
                                    
        #                             st.session_state.chat_history.append({
        #                                 'role': 'assistant',
        #                                 'content': result['answer'],
        #                                 'sources': result['sources'],
        #                                 'metadata': result.get('metadata', {})
        #                             })
                                
        #                         st.rerun()
        #         except Exception as e:
        #             st.info("💡 Try asking questions like:\n- What were the main topics discussed?\n- Who were the most active participants?\n- Show me recent conversations")
        
        # Display chat history
        chat_container = st.container()
        with chat_container:
            for message in st.session_state.chat_history:
                if message['role'] == 'user':
                    st.markdown(f"""
                        <div class="chat-message user-message">
                            <strong>🙋 You:</strong><br>{message['content']}
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                        <div class="chat-message assistant-message">
                            <strong>🤖 AI Assistant:</strong><br>{message['content']}
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Show sources if available
                    if 'sources' in message and message['sources']:
                        with st.expander(f"📚 View {len(message['sources'])} Sources"):
                            for i, source in enumerate(message['sources'][:3], 1):
                                st.markdown(f"**Source {i}** (Relevance: {1-source.get('score', 0):.2f})")
                                st.text(source['content'][:300] + "...")
                                if 'metadata' in source:
                                    st.json(source['metadata'])
                                st.markdown("---")
        
        # Chat input
        query = st.chat_input("Ask a question about your WhatsApp chats...")
        
        if query:
            # Add user message
            st.session_state.chat_history.append({
                'role': 'user',
                'content': query
            })
            
            # Generate answer
            with st.spinner("🤔 Thinking..."):
                result = st.session_state.rag_agent.generate_answer(query)
                
                st.session_state.chat_history.append({
                    'role': 'assistant',
                    'content': result['answer'],
                    'sources': result['sources'],
                    'metadata': result.get('metadata', {})
                })
            
            st.rerun()
        
        # Clear chat button
        if st.session_state.chat_history:
            if st.button("🗑️ Clear Chat History"):
                st.session_state.chat_history = []
                st.session_state.rag_agent.clear_conversation_history()
                st.rerun()
    


# Footer
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.9rem; padding: 1rem;">
       
    </div>
""", unsafe_allow_html=True)