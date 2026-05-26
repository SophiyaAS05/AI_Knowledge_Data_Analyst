import os
import numpy as np
import faiss
import pickle

_model = None

def load_model(model_name="all-MiniLM-L6-v2"):
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise RuntimeError(
                "sentence-transformers could not be imported. Reinstall dependencies with a compatible "
                "sentence-transformers / huggingface-hub pair."
            ) from exc
        _model = SentenceTransformer(model_name)
    return _model

def embed_texts(texts, model=None):
    model = model or load_model()
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings.astype('float32')

def create_faiss_index(embeddings, dim=None):
    if dim is None and len(embeddings) > 0:
        dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings, dtype='float32'))
    return index

def save_faiss(index, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    faiss.write_index(index, path)

def load_faiss(path):
    return faiss.read_index(path)

def save_metadata(meta, path):
    with open(path, 'wb') as f:
        pickle.dump(meta, f)

def load_metadata(path):
    with open(path, 'rb') as f:
        return pickle.load(f)
