import os
from sentence_transformers import SentenceTransformer
import numpy as np
from vector_store import normalize_embeddings, create_faiss_index, search_index

def load_documents(data_folder):
    documents = []

    if not os.path.exists(data_folder):
        print(f"Error: Folder '{data_folder}' does not exist.")
        return documents

    for filename in os.listdir(data_folder):
        if filename.endswith(".txt"):
            file_path = os.path.join(data_folder, filename)

            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
                documents.append(text)

    return documents

def chunk_text(text, chunk_size=100, overlap=20):
    words=text.split()
    chunks=[]
    start=0
    total_words=len(words)

    while start<total_words:
        end=start+chunk_size
        chunk_words=words[start:end]
        chunk=" ".join(chunk_words)
        chunks.append(chunk)
        start+=chunk_size-overlap

    return chunks

def chunk_documents(documents, chunk_size=100, overlap=20):
    all_chunks=[]

    for doc in documents:
        chunks=chunk_text(doc, chunk_size, overlap)
        all_chunks.extend(chunks)
    return all_chunks

def prepare_rag_system(data_folder="data", chunk_size=100, overlap=20):

    docs=load_documents(data_folder)

    if len(docs) == 0:
        raise ValueError("No text documents found in the folder.")
    
    print(f"Loaded {len(docs)} document(s)")
    print("Total words across all documents:",
          sum(len(doc.split()) for doc in docs))
    
    all_chunks=chunk_documents(docs, chunk_size, overlap)

    print("\nLoading Embedding Model...")
    model=SentenceTransformer("all-MiniLM-L6-v2")

    print("Generating Embeddings...")
    embeddings=model.encode(all_chunks)

    embeddings=np.array(embeddings).astype("float32")
    embeddings=normalize_embeddings(embeddings)

    index=create_faiss_index(embeddings)

    print("\n FAISS index created successfully.")
    print(f"Total vectors in index:{index.ntotal}")

    return all_chunks, index, model

if __name__=="__main__":
    all_chunks, index, model = prepare_rag_system()
    print("\nRAG system prepared successfully.")


        


