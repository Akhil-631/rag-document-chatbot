import streamlit as st
from ingest import prepare_rag_system
from rag_pipeline import answer_query

st.set_page_config(page_title="RAG Document Chatbot")

st.title("RAG Document Chatbot")

#Initialize RAG system only once
if "rag_ready" not in st.session_state:
    with st.spinner("Preparing RAG System..."):
        all_chunks, index, model=prepare_rag_system()
        st.session_state.all_chunks=all_chunks
        st.session_state.index=index
        st.session_state.model=model
        st.session_state.rag_ready=True

query=st.text_input("Ask a question about your documents:")

if st.button("Submit"):
    if query.strip() !="":
        with st.spinner("Generating Answer..."):
            response, distances=answer_query(
                query,
                st.session_state.all_chunks,
                st.session_state.index,
                st.session_state.model
            )
        
        st.subheader("Answer:")
        st.write(response)

        st.caption(f"Similarity Scores: {distances[0]}")
    else:
        st.warning("Please enter a question.")
