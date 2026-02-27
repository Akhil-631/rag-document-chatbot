from ingest import prepare_rag_system
from vector_store import normalize_embeddings, search_index
from llm_client import call_llm
import numpy as np



def build_prompt(query, retrieved_chunks):

    context="\n\n".join(retrieved_chunks)

    system_instruction=(
        "You are a helpful AI assistant.\n"
        "Answer the question using ONLY the information provided in the context.\n"
        "If the answer is not present in the context, say 'I don't know.'"
    )
    user_message=f"""   
Context:
-------------
{context}
-------------

Question:
{query}
"""
    return system_instruction, user_message

def generate_prompt(query, index, model, all_chunks, top_k=3):

    query_embedding=model.encode([query])
    query_embedding=np.array(query_embedding).astype("float32")

    query_embedding=normalize_embeddings(query_embedding)

    distances, indices=search_index(index, query_embedding, top_k)

    retrieved_chunks=[all_chunks[i] for i in indices[0]]

    system_msg, user_msg=build_prompt(query, retrieved_chunks)

    return system_msg, user_msg, distances

def answer_query(query, all_chunks, index, model, top_k=3):

    system_msg, user_msg, distances = generate_prompt(
        query, index, model, all_chunks, top_k
    )

    response = call_llm(system_msg, user_msg)

    return response, distances

if __name__=="__main__":

    all_chunks, index, model=prepare_rag_system()

    print("\n RAG system ready.\n")

    while True:
        query=input("Enter your query(or type 'exit'): ")

        if query.lower() == "exit":
            break

        system_msg, user_msg, distances=generate_prompt(
            query, index, model, all_chunks, top_k=3)
        
        response=call_llm(system_msg, user_msg)

        print("\n---FINAL ANSWER---\n")
        print(response)

        print("\nSimilarity Scores:", distances[0])
        print("\n----------------\n")

    
        
