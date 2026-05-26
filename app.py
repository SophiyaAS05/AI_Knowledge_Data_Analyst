import streamlit as st
import os
import pandas as pd
from modules import data_analysis, document_processor, embeddings, rag_pipeline, llm_integration, chatbot
from modules import visualization
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="AI Knowledge Data Analyst", layout='wide', initial_sidebar_state='expanded')

st.markdown("""<style>
.main { padding: 0rem 0rem; }
.stTabs [data-baseweb="tab-list"] button { font-size: 1.1em; padding: 0.8rem 1.5rem; }
.metric-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 1.5rem; border-radius: 10px; margin: 0.5rem 0; }
.success-box { background-color: #d4edda; color: #155724; padding: 1rem; border-radius: 5px; border-left: 4px solid #28a745; }
h1 { text-align: center; color: #333; margin-bottom: 0.5rem; }
.subtitle { text-align: center; color: #666; margin-bottom: 2rem; }
</style>""", unsafe_allow_html=True)

VECTOR_PATH = os.getenv('VECTOR_STORE_PATH', 'vectorstore/faiss.index')
META_PATH = 'vectorstore/metadata.pkl'

DATASET_HINTS = (
    'csv', 'excel', 'json', 'data', 'dataset', 'table', 'row', 'rows', 'column', 'columns',
    'chart', 'graph', 'plot', 'visual', 'statistics', 'stats', 'summary', 'analyze', 'analysis',
    'correlation', 'missing', 'numeric', 'categorical', 'outlier', 'trend'
)

DOCUMENT_HINTS = (
    'pdf', 'doc', 'docx', 'ppt', 'pptx', 'document', 'file', 'report', 'page', 'slide', 'section',
    'paragraph', 'chapter', 'summarize', 'summary', 'explain the document', 'about the document',
    'activities', 'activity', 'what does it say', 'what is written', 'describe the document'
)

def infer_query_scope(user_input: str):
    text = user_input.lower()
    dataset_score = sum(1 for hint in DATASET_HINTS if hint in text)
    document_score = sum(1 for hint in DOCUMENT_HINTS if hint in text)

    if dataset_score > document_score:
        return 'dataset'
    if document_score > dataset_score:
        return 'document'
    return 'mixed'

def get_file_type_from_upload(file):
    file_ext = file.name.split('.')[-1].lower()
    mime_type = file.type
    
    if file_ext == 'csv': return 'csv'
    elif file_ext in ['xlsx', 'xls']: return 'excel'
    elif file_ext == 'json': return 'json'
    elif file_ext == 'pdf': return 'pdf'
    elif file_ext == 'docx': return 'docx'
    elif file_ext == 'pptx': return 'pptx'
    else: return 'txt'

def sidebar_uploads():
    st.sidebar.markdown("---")
    st.sidebar.header("📁 Upload Files")
    
    st.sidebar.subheader("📊 Data Files")
    data_file = st.sidebar.file_uploader("Upload CSV/Excel/JSON", type=['csv', 'xlsx', 'xls', 'json'], key='data_uploader')
    
    st.sidebar.subheader("📄 Documents")
    doc_file = st.sidebar.file_uploader("Upload PDF/Word/PPTX", type=['pdf', 'txt', 'docx', 'pptx'], key='doc_uploader')
    
    return data_file, doc_file

def initialize_state():
    if 'chat_session' not in st.session_state:
        st.session_state['chat_session'] = chatbot.ChatSession()
    if 'dataset_df' not in st.session_state:
        st.session_state['dataset_df'] = None
    if 'document_text' not in st.session_state:
        st.session_state['document_text'] = ''
    if 'document_chunks' not in st.session_state:
        st.session_state['document_chunks'] = []

def main():
    initialize_state()
    
    st.markdown("<h1>🤖 AI Knowledge-Driven Data Analyst</h1>", unsafe_allow_html=True)
    st.markdown("""<div class='subtitle'>Ask questions about your data and documents. Supports all file formats.</div>""", unsafe_allow_html=True)
    
    data_file, doc_file = sidebar_uploads()
    
    # Process uploads
    if data_file:
        try:
            file_type = get_file_type_from_upload(data_file)
            if file_type == 'csv':
                st.session_state['dataset_df'] = pd.read_csv(data_file)
            elif file_type == 'excel':
                st.session_state['dataset_df'] = pd.read_excel(data_file)
            elif file_type == 'json':
                st.session_state['dataset_df'] = pd.read_json(data_file)
            st.success(f"✅ Loaded {file_type.upper()}")
        except Exception as e:
            st.error(f"Error: {str(e)}")
    
    if doc_file:
        try:
            file_type = get_file_type_from_upload(doc_file)
            if file_type == 'pdf':
                raw = document_processor.extract_text_from_pdf(doc_file)
            elif file_type == 'docx':
                raw = document_processor.extract_text_from_docx(doc_file)
            elif file_type == 'pptx':
                raw = document_processor.extract_text_from_pptx(doc_file)
            elif file_type == 'json':
                raw = document_processor.extract_text_from_json(doc_file)
            else:
                raw = document_processor.read_txt(doc_file)
            
            if raw and len(raw) > 10:
                cleaned = document_processor.clean_text(raw)
                st.session_state['document_text'] = cleaned
                st.session_state['document_chunks'] = document_processor.chunk_text(cleaned, chunk_size=200, overlap=40)
                st.success(f"✅ Loaded {file_type.upper()}")
        except Exception as e:
            st.error(f"Error: {str(e)}")
    
    dataset_df = st.session_state.get('dataset_df')
    document_chunks = st.session_state.get('document_chunks', [])
    document_text = st.session_state.get('document_text', '')
    
    # Tabs
    tab_overview, tab_eda, tab_viz, tab_docs, tab_chat = st.tabs(["📈 Overview", "📊 EDA", "📉 Visualizations", "📄 Documents", "💬 Chat"])
    
    with tab_overview:
        col1, col2 = st.columns(2)
        with col1:
            if dataset_df is not None:
                st.subheader("📊 Dataset")
                st.dataframe(dataset_df.head(10), use_container_width=True)
                st.metric("Rows", dataset_df.shape[0])
                st.metric("Columns", dataset_df.shape[1])
            else:
                st.info("Upload a data file")
        with col2:
            if document_text:
                st.subheader("📄 Document")
                doc_summary = document_processor.get_document_summary(document_text)
                st.write(f"**Words:** {doc_summary['word_count']}")
                st.write(f"**Characters:** {doc_summary['character_count']}")
                st.text(doc_summary['preview'])
            else:
                st.info("Upload a document")
    
    with tab_eda:
        if dataset_df is not None:
            st.subheader("📊 Summary Statistics")
            st.dataframe(data_analysis.summary_statistics(dataset_df))
            st.subheader("Missing Values")
            st.dataframe(data_analysis.missing_value_report(dataset_df))
        else:
            st.info("Upload a data file")
    
    with tab_viz:
        if dataset_df is not None:
            numeric_cols = dataset_df.select_dtypes(include='number').columns.tolist()
            if numeric_cols:
                col = st.selectbox("Select column", numeric_cols)
                st.plotly_chart(visualization.plot_histogram(dataset_df, col), use_container_width=True)
        else:
            st.info("Upload a data file")
    
    with tab_docs:
        if document_text:
            st.subheader("📝 Document Content")
            st.metric("Chunks", len(document_chunks))
            st.text_area("Preview", document_text[:2000], height=300, disabled=True)
            
            if st.button("🔄 Create Embeddings"):
                if document_chunks:
                    with st.spinner("Creating embeddings..."):
                        try:
                            model = embeddings.load_model()
                            embs = embeddings.embed_texts(document_chunks, model=model)
                            index = embeddings.create_faiss_index(embs)
                            embeddings.save_faiss(index, VECTOR_PATH)
                            embeddings.save_metadata(document_chunks, META_PATH)
                            st.success("✅ Embeddings created!")
                        except Exception as e:
                            st.error(f"Error: {str(e)}")
        else:
            st.info("Upload a document")
    
    with tab_chat:
        st.subheader("💬 Chat with Your Data")
        sess = st.session_state['chat_session']
        
        for msg in sess.get_history():
            with st.chat_message(msg['role']):
                st.markdown(msg['content'])
    
    # CHAT INPUT - OUTSIDE TABS
    user_input = st.chat_input("Ask a question...")
    
    if user_input:
        sess = st.session_state['chat_session']
        sess.add_user(user_input)
        
        with st.chat_message('user'):
            st.markdown(user_input)
        
        with st.spinner("🤔 Thinking..."):
            # BUILD CONTEXT
            query_scope = infer_query_scope(user_input)
            context_parts = []

            # Build dataset context only when relevant
            if dataset_df is not None and query_scope in ('dataset', 'mixed'):
                dataset_summary = data_analysis.dataset_context_summary(dataset_df)
                context_parts.append(f"DATASET CONTEXT\n{dataset_summary}")

            # Build document context first for document questions
            if document_chunks and query_scope in ('document', 'mixed'):
                if os.path.exists(VECTOR_PATH):
                    try:
                        index = embeddings.load_faiss(VECTOR_PATH)
                        model = embeddings.load_model()
                        q_emb = embeddings.embed_texts([user_input], model=model)[0]
                        ids, _ = rag_pipeline.retrieve(index, q_emb, k=5)
                        meta = embeddings.load_metadata(META_PATH)
                        retrieved = [meta[i] for i in ids if i < len(meta)]
                        if retrieved:
                            context_parts.append("DOCUMENT CONTEXT\n" + "\n---\n".join(retrieved))
                    except Exception:
                        context_parts.append("DOCUMENT CONTEXT\n" + "\n---\n".join(document_chunks[:5]))
                else:
                    context_parts.append("DOCUMENT CONTEXT\n" + "\n---\n".join(document_chunks[:5]))

            # If no signal matched, prefer document context when a document exists
            if not context_parts and document_chunks:
                context_parts.append("DOCUMENT CONTEXT\n" + "\n---\n".join(document_chunks[:5]))
            elif not context_parts and dataset_df is not None:
                context_parts.append("DATASET CONTEXT\n" + data_analysis.dataset_context_summary(dataset_df))
            
            # BUILD FINAL PROMPT
            system_prompt = f"""You are an advanced AI Knowledge-Driven Data Analyst Assistant.
Your responsibilities:
- Analyze structured datasets
- Understand documents (PDF, Excel, JSON, DOCX, PPTX, TXT)
- Detect trends and anomalies
- Explain insights clearly
- Generate professional summaries
- Provide contextual reasoning

Follow these rules strictly:
- If the question is about a document, answer only from DOCUMENT CONTEXT.
- If the question is about data tables, answer only from DATASET CONTEXT.
- If both are present, use only the relevant context for the question.
- Do not default to dataset information when the question asks about a document.
- If the context is insufficient, say what is missing and ask for clarification.

Answer style requirements:
- Give a clear direct answer first.
- Follow with short sections such as Overview, Key Points, and Conclusion when the question is about a document.
- Keep the answer specific to the question and avoid repeating the same summary for every query.
- Use the retrieved context as evidence, not as a raw dump.

Current question scope: {query_scope}

Answer user questions based on the provided context."""
            
            # Get response
            resp = llm_integration.ask_openrouter(system_prompt, context_parts, user_input)
            answer = resp.get('answer', 'No response generated')
            sess.add_assistant(answer)
        
        with st.chat_message('assistant'):
            if answer.startswith('❌') or answer.startswith('⚠️'):
                st.error(answer)
            else:
                st.markdown(answer)
        
        st.experimental_rerun()

if __name__ == '__main__':
    main()
