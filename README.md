# RAG Document Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built from scratch using a modular architecture.

## 🚀 Tech Stack

- SentenceTransformers (all-MiniLM-L6-v2)
- FAISS (IndexFlatIP with cosine similarity)
- Groq LLM API (OpenAI-compatible client)
- Streamlit (UI)
- Python

---

## 🧠 Architecture

User Query  
→ Query Embedding  
→ FAISS Similarity Search (Top-K)  
→ Context Retrieval  
→ Prompt Construction  
→ LLM Generation  
→ Grounded Response  

---

## 🔍 Key Design Decisions

- Word-based chunking (to avoid broken tokens)
- Overlap strategy for semantic continuity
- Embedding normalization for cosine similarity
- Modular separation:
  - ingest.py
  - vector_store.py
  - rag_pipeline.py
  - llm_client.py
  - app.py
- Strict hallucination control via system prompting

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

## 🎯 Future Improvements

- PDF support
- Hybrid search (BM25 + vector)
- Reranking layer
- Query expansion
- Evaluation layer (RAGAS)

---

Built as part of a structured GenAI Engineer preparation roadmap.