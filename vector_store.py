import faiss
import numpy as np

def normalize_embeddings(embeddings):
    norms=np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / norms

def create_faiss_index(embeddings):
    dimension=embeddings.shape[1]
    index=faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    return index

def search_index(index, query_embedding, top_k=3):
    distances, indices=index.search(query_embedding, top_k)
    return distances, indices

print("Vector Store Loaded Successfully")