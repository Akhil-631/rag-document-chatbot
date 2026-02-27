# 🔍 RAG Document Chatbot (Modular, Grounded, Production-Ready Design)

A Retrieval-Augmented Generation (RAG) chatbot built from scratch using a modular architecture and local embeddings.

This project demonstrates practical implementation of:

- Document ingestion
- Word-based chunking with overlap
- Embedding generation
- Vector similarity search (FAISS)
- Cosine similarity via normalization
- Prompt construction & hallucination control
- LLM integration (Groq API)
- Streamlit user interface

---

## 🧠 System Architecture

User Query  
→ Query Embedding (SentenceTransformers)  
→ FAISS Vector Search (Top-K retrieval)  
→ Context Assembly  
→ Structured Prompt Construction  
→ LLM Generation (Groq API)  
→ Grounded Response  

---

## ⚙️ Key Engineering Decisions

### 1️⃣ Word-Based Chunking
- Avoided character-level splitting
- Prevented broken words and overlap corruption
- Improved semantic continuity

### 2️⃣ Cosine Similarity Implementation
- Converted embeddings to `float32`
- Normalized vectors (unit length)
- Used FAISS `IndexFlatIP`
- Inner product becomes cosine similarity

### 3️⃣ Modular Code Structure

- `ingest.py` → Document loading + chunking
- `vector_store.py` → Normalization + FAISS indexing
- `rag_pipeline.py` → Retrieval + prompt construction
- `llm_client.py` → LLM API interface
- `app.py` → Streamlit UI

This enables isolated upgrades without breaking the pipeline.

### 4️⃣ Hallucination Control

Strict system instruction:

- Answer ONLY from retrieved context
- If answer not found → return "I don't know."

This enforces grounding behavior.

---

## 🖥️ How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 📌 Example Query

> Define Retrieval-Augmented Generation in simple terms

---

## 🚀 Future Improvements

- PDF ingestion support
- Hybrid search (BM25 + vector)
- Reranking layer
- Query expansion
- RAG evaluation (RAGAS)
- Caching & production optimization

---

Built as part of a structured GenAI Engineer preparation roadmap.