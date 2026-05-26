import numpy as np
import os
from . import embeddings

def retrieve(index, query_embedding, k=5):
    D, I = index.search(np.array([query_embedding], dtype='float32'), k)
    return I[0].tolist(), D[0].tolist()

def retrieve_context(user_query, document_chunks=None, dataset_summary=None, vector_path=None, metadata_path=None):
    """
    Retrieve relevant context from documents and dataset for a user query.
    
    Args:
        user_query: The user's question
        document_chunks: List of document chunks
        dataset_summary: Summary of the dataset
        vector_path: Path to FAISS index
        metadata_path: Path to metadata pickle file
    
    Returns:
        Formatted context string with dataset and document info
    """
    context_parts = []
    
    # Add dataset context
    if dataset_summary:
        context_parts.append(f"📊 DATASET CONTEXT:\n{dataset_summary}")
    
    # Add document context using retrieval
    if document_chunks and vector_path and os.path.exists(vector_path):
        try:
            model = embeddings.load_model()
            q_emb = embeddings.embed_texts([user_query], model=model)[0]
            index = embeddings.load_faiss(vector_path)
            ids, _ = retrieve(index, q_emb, k=5)
            
            if metadata_path and os.path.exists(metadata_path):
                meta = embeddings.load_metadata(metadata_path)
                retrieved = [meta[i] for i in ids if i < len(meta)]
                if retrieved:
                    context_parts.append("📄 DOCUMENT CONTEXT:\n" + "\n---\n".join(retrieved))
        except Exception as e:
            # Fallback: use raw document chunks
            if document_chunks:
                context_parts.append("📄 DOCUMENT CONTEXT:\n" + "\n---\n".join(document_chunks[:5]))
    elif document_chunks:
        context_parts.append("📄 DOCUMENT CONTEXT:\n" + "\n---\n".join(document_chunks[:5]))
    
    return "\n\n".join(context_parts) if context_parts else ""
