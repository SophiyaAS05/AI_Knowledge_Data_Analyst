import streamlit as st
import os
import io
import pandas as pd
from modules import data_analysis, document_processor, embeddings, rag_pipeline, llm_integration, chatbot
from modules import visualization
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="AI Knowledge Data Analyst", 
    layout='wide',
    initial_sidebar_state='expanded'
)

# Custom CSS
st.markdown("""
    <style>
    .main { padding: 0rem 0rem; }
    .stTabs [data-baseweb="tab-list"] button { font-size: 1.1em; padding: 0.8rem 1.5rem; }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white; padding: 1.5rem; border-radius: 10px; margin: 0.5rem 0;
    }
    .success-box {
        background-color: #d4edda; color: #155724; padding: 1rem; border-radius: 5px;
        border-left: 4px solid #28a745;
    }
    h1 { text-align: center; color: #333; margin-bottom: 0.5rem; }
    .subtitle { text-align: center; color: #666; margin-bottom: 2rem; }
    </style>
""", unsafe_allow_html=True)

VECTOR_PATH = os.getenv('VECTOR_STORE_PATH', 'vectorstore/faiss.index')
META_PATH = 'vectorstore/metadata.pkl'

def get_file_type_from_upload(file):
    """Determine file type"""
    file_ext = file.name.split('.')[-1].lower()
    mime_type = file.type
    
    if file_ext == 'csv' or mime_type == 'text/csv': return 'csv'
    elif file_ext in ['xlsx', 'xls'] or 'spreadsheet' in mime_type: return 'excel'
    elif file_ext == 'json' or mime_type == 'application/json': return 'json'
    elif file_ext == 'pdf' or mime_type == 'application/pdf': return 'pdf'
    elif file_ext == 'docx' or 'word' in mime_type: return 'docx'
    elif file_ext == 'pptx' or 'presentation' in mime_type: return 'pptx'
    elif file_ext == 'txt' or mime_type == 'text/plain': return 'txt'
    else: return 'unknown'

def sidebar_uploads():
    st.sidebar.markdown("---")
    st.sidebar.header("📁 Upload Files")
    
    uploaded_files = {'data': None, 'document': None}
    
    st.sidebar.subheader("📊 Data Files (CSV, Excel, JSON)")
    data_file = st.sidebar.file_uploader("Upload data file", type=['csv', 'xlsx', 'xls', 'json'], key='data_uploader')
    uploaded_files['data'] = data_file
    
    st.sidebar.subheader("📄 Documents (PDF, Word, Text, PPTX)")
    doc_file = st.sidebar.file_uploader("Upload document", type=['pdf', 'txt', 'docx', 'pptx'], key='doc_uploader')
    uploaded_files['document'] = doc_file
    
    return uploaded_files

def initialize_state():
    defaults = {
        'chat_session': chatbot.ChatSession(),
        'dataset_df': None,
        'dataset_file_type': None,
        'document_text': '',
        'document_chunks': [],
        'document_file_type': None,
        'document_file_name': None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

def store_uploaded_dataset(file):
    """Store uploaded dataset"""
    if file is None: return
    
    file_type = get_file_type_from_upload(file)
    try:
        if file_type == 'csv':
            df = data_analysis.read_csv(file)
        elif file_type == 'excel':
            df = pd.read_excel(file)
        elif file_type == 'json':
            df = pd.read_json(file)
        else:
            st.error(f"Unsupported data file type: {file_type}")
            return
        
        st.session_state['dataset_df'] = df
        st.session_state['dataset_file_type'] = file_type
        st.success(f"✅ Loaded {file_type.upper()} successfully!")
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")

def store_uploaded_document(file):
    """Store uploaded document"""
    if file is None: return
    
    file_type = get_file_type_from_upload(file)
    
    try:
        if file_type == 'pdf':
            raw = document_processor.extract_text_from_pdf(file)
        elif file_type == 'docx':
            raw = document_processor.extract_text_from_docx(file)
        elif file_type == 'pptx':
            raw = document_processor.extract_text_from_pptx(file)
        elif file_type == 'json':
            raw = document_processor.extract_text_from_json(file)
        elif file_type == 'excel':
            raw = document_processor.extract_text_from_excel(file)
        else:
            raw = document_processor.read_txt(file)
        
        if raw and len(raw) > 10:
            cleaned = document_processor.clean_text(raw)
            st.session_state['document_text'] = cleaned
            st.session_state['document_chunks'] = document_processor.chunk_text(cleaned, chunk_size=200, overlap=40)
            st.session_state['document_file_type'] = file_type
            st.session_state['document_file_name'] = file.name
            st.success(f"✅ Loaded {file_type.upper()} successfully!")
        else:
            st.error("Could not extract text from document")
    except Exception as e:
        st.error(f"Error: {str(e)}")

def main():
    initialize_state()
    
    st.markdown("<h1>🤖 AI Knowledge-Driven Data Analyst</h1>", unsafe_allow_html=True)
    st.markdown("""<div class='subtitle'>Upload files and ask questions. Works with CSV, Excel, JSON, PDF, Word & PPTX files.</div>""", unsafe_allow_html=True)
    
    uploaded_files = sidebar_uploads()
    
    if uploaded_files['data'] is not None:
        store_uploaded_dataset(uploaded_files['data'])
    if uploaded_files['document'] is not None:
        store_uploaded_document(uploaded_files['document'])
    
    dataset_df = st.session_state.get('dataset_df')
    document_chunks = st.session_state.get('document_chunks', [])
    document_text = st.session_state.get('document_text', '')
    
    # Tabs
    tab_overview, tab_eda, tab_viz, tab_docs, tab_about, tab_chat = st.tabs([
        "📈 Overview", "📊 EDA", "📉 Visualizations", "📄 Documents", "ℹ️ About", "💬 Chat"
    ])
    
    with tab_overview:
        col1, col2 = st.columns(2)
        with col1:
            if dataset_df is not None:
                st.subheader("📊 Dataset")
                st.dataframe(dataset_df.head(10), use_container_width=True)
                st.metric("Rows", dataset_df.shape[0])
                st.metric("Columns", dataset_df.shape[1])
            else:
                st.info("📤 Upload CSV, Excel, or JSON to see overview")
        
        with col2:
            if document_text:
                st.subheader("📄 Document")
                doc_summary = document_processor.get_document_summary(document_text, st.session_state.get('document_file_type', 'document'))
                st.write(f"**Type:** {doc_summary['file_type'].upper()}")
                st.write(f"**Words:** {doc_summary['word_count']}")
                st.write(f"**Characters:** {doc_summary['character_count']}")
            else:
                st.info("📤 Upload PDF, Word, PPTX, or Text to see overview")
    
    with tab_eda:
        if dataset_df is not None:
            st.subheader("📊 Summary Statistics")
            st.dataframe(data_analysis.summary_statistics(dataset_df), use_container_width=True)
            st.subheader("⚠️ Missing Values")
            st.dataframe(data_analysis.missing_value_report(dataset_df), use_container_width=True)
        else:
            st.info("📤 Upload a data file to see EDA")
    
    with tab_viz:
        if dataset_df is not None:
            df = dataset_df
            numeric_cols = df.select_dtypes(include='number').columns.tolist()
            viz_type = st.selectbox("📊 Chart Type", ["Histogram", "Bar Chart", "Scatter Plot", "Correlation Heatmap"])
            
            if viz_type == 'Histogram' and numeric_cols:
                col = st.selectbox("Select column", numeric_cols)
                st.plotly_chart(visualization.plot_histogram(df, col), use_container_width=True)
            elif viz_type == 'Bar Chart':
                cat_cols = df.select_dtypes(exclude='number').columns.tolist()
                if cat_cols:
                    col = st.selectbox("Select column", cat_cols)
                    st.plotly_chart(visualization.plot_bar(df, col), use_container_width=True)
            elif viz_type == 'Scatter Plot' and len(numeric_cols) >= 2:
                x = st.selectbox("X-axis", numeric_cols, index=0)
                y = st.selectbox("Y-axis", numeric_cols, index=min(1, len(numeric_cols)-1))
                st.plotly_chart(visualization.plot_scatter(df, x, y), use_container_width=True)
            else:
                st.plotly_chart(visualization.plot_missing_values(df), use_container_width=True)
        else:
            st.info("📤 Upload a data file to create visualizations")
    
    with tab_docs:
        if document_text:
            st.subheader(f"📄 {st.session_state.get('document_file_name', 'Document')}")
            col1, col2, col3 = st.columns(3)
            with col1: st.metric("Chunks", len(document_chunks))
            with col2: st.metric("Words", len(document_text.split()))
            with col3: st.metric("Characters", len(document_text))
            
            st.subheader("📝 Preview")
            st.text_area("Content", document_text[:2000], height=250, disabled=True)
            
            if st.button("🔄 Create Embeddings", use_container_width=True):
                if not document_chunks:
                    st.error("No chunks available")
                else:
                    with st.spinner("Creating embeddings..."):
                        try:
                            model = embeddings.load_model()
                            embs = embeddings.embed_texts(document_chunks, model=model)
                            index = embeddings.create_faiss_index(embs)
                            embeddings.save_faiss(index, VECTOR_PATH)
                            embeddings.save_metadata(document_chunks, META_PATH)
                            st.markdown("<div class='success-box'>✅ Embeddings created!</div>", unsafe_allow_html=True)
                        except Exception as e:
                            st.error(f"Error: {str(e)}")
        else:
            st.info("📤 Upload a document to see contents")
    
    with tab_about:
        st.subheader("ℹ️ About Your Data")
        col1, col2 = st.columns(2)
        with col1:
            if dataset_df is not None:
                with st.expander("📊 Dataset Summary", expanded=True):
                    st.text(data_analysis.dataset_context_summary(dataset_df))
            else:
                st.info("No dataset loaded")
        with col2:
            if document_text:
                with st.expander("📄 Document Summary", expanded=True):
                    st.text(data_analysis.document_context_summary(document_text))
            else:
                st.info("No document loaded")
    
    with tab_chat:
        st.subheader("💬 Chat with Your Data & Documents")
        sess = st.session_state['chat_session']
        
        # Display chat history
        for msg in sess.get_history():
            with st.chat_message(msg['role']):
                st.markdown(msg['content'])
    
    # CHAT INPUT OUTSIDE TABS
    user_input = st.chat_input("Ask a question about your data or documents...")
    
    if user_input:
        sess = st.session_state['chat_session']
        sess.add_user(user_input)
        
        # Show user message
        with st.chat_message('user'):
            st.markdown(user_input)
        
        # Generate response
        with st.spinner("🤔 Thinking..."):
            dataset_df = st.session_state.get('dataset_df')
            document_chunks = st.session_state.get('document_chunks', [])
            
            # GET CONTEXT
            context_parts = []
            if dataset_df is not None:
                context_parts.append(data_analysis.dataset_context_summary(dataset_df))
            
            if document_chunks:
                if os.path.exists(VECTOR_PATH):
                    try:
                        index = embeddings.load_faiss(VECTOR_PATH)
                        model = embeddings.load_model()
                        q_emb = embeddings.embed_texts([user_input], model=model)[0]
                        ids, _ = rag_pipeline.retrieve(index, q_emb, k=5)
                        meta = embeddings.load_metadata(META_PATH)
                        retrieved = [meta[i] for i in ids if i < len(meta)]
                        context_parts.extend(retrieved)
                    except:
                        context_parts.extend(document_chunks[:5])
                else:
                    context_parts.extend(document_chunks[:5])
            
            # CONVERSATION HISTORY
            history_text = ""
            for chat in sess.get_history()[:-1]:
                history_text += f"""
User:
{chat['user']}